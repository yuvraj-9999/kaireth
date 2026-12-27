
import json

from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from kaireth.data.export import (
    atomic_write,
    export_jsonl,
    sha256_file,
)
from kaireth.data.review import (
    ReviewDecision,
    load_review_ledger,
)
from kaireth.data.revisions import (
    CandidateRevision,
    load_revision_history,
    validate_revision_history,
)
from kaireth.data.scenario_history import load_scenario_history
from kaireth.data.scenario_resolution import (
    resolve_scenario_versions,
    reconstruct_scenario_prompt,
)
from kaireth.data.schemas import TrainingExample


@dataclass(frozen=True)
class CurationBuild:
    """Records and provenance produced by the curation process."""

    examples: tuple[TrainingExample, ...]
    included: tuple[dict, ...]
    excluded: tuple[dict, ...]


def _load_candidates(path: Path) -> list[TrainingExample]:
    """Load and validate original candidate records from JSONL."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Candidate dataset not found: {path}"
        )

    candidates: list[TrainingExample] = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                payload = json.loads(line)
                candidate = TrainingExample.model_validate(payload)
                candidates.append(candidate)

            except Exception as exc:
                raise ValueError(
                    f"Invalid candidate at line {line_number}: {exc}"
                ) from exc

    if not candidates:
        raise ValueError("Candidate dataset is empty.")

    return candidates


def _build_unique_index(
    records: list,
    attribute: str,
    label: str,
) -> dict:
    """Index records while rejecting duplicate identifiers."""

    indexed = {}

    for record in records:
        identifier = getattr(record, attribute)

        if identifier in indexed:
            raise ValueError(
                f"Duplicate {label} identifier: {identifier}"
            )

        indexed[identifier] = record

    return indexed


def _replace_user_content(
    candidate: TrainingExample,
    user_content: str,
) -> TrainingExample:
    """Create a copy with only the user message replaced."""

    payload = candidate.model_dump(mode="json")

    user_indexes = [
        index
        for index, message in enumerate(payload["messages"])
        if message["role"] == "user"
    ]

    if len(user_indexes) != 1:
        raise ValueError(
            f"Candidate '{candidate.id}' must contain exactly "
            "one user message."
        )

    payload["messages"][user_indexes[0]]["content"] = user_content

    return TrainingExample.model_validate(payload)


def _replace_assistant_content(
    candidate: TrainingExample,
    assistant_content: str,
) -> TrainingExample:
    """
    Produce a new approved example.

    All original messages and metadata are preserved, except:
    - The single assistant response is replaced.
    - review_status becomes approved.
    """

    payload = candidate.model_dump(mode="json")

    assistant_indexes = [
        index
        for index, message in enumerate(payload["messages"])
        if message["role"] == "assistant"
    ]

    if len(assistant_indexes) != 1:
        raise ValueError(
            f"Candidate '{candidate.id}' must contain exactly one "
            f"assistant message; found {len(assistant_indexes)}."
        )

    assistant_index = assistant_indexes[0]

    payload["messages"][assistant_index]["content"] = assistant_content
    payload["metadata"]["review_status"] = "approved"

    return TrainingExample.model_validate(payload)


def build_curated_examples(
    candidates: list[TrainingExample],
    reviews: list[ReviewDecision],
    revisions: list[CandidateRevision],
    scenario_provenance: dict[str, dict] | None = None,
) -> CurationBuild:
    """
    Select approved records and integrate their latest approved revisions.

    Initial decisions:
    - rejected: exclude
    - needs_revision: require an approved latest revision
    - approved: include original answer unless a revision exists

    The latest confirmed revision always controls eligibility.
    """

    if not candidates:
        raise ValueError("Cannot curate an empty candidate collection.")

    validate_revision_history(revisions)

    candidate_index = _build_unique_index(
        candidates,
        "id",
        "candidate",
    )

    review_index = _build_unique_index(
        reviews,
        "example_id",
        "review",
    )

    missing_reviews = set(candidate_index) - set(review_index)
    unknown_reviews = set(review_index) - set(candidate_index)

    if missing_reviews or unknown_reviews:
        raise ValueError(
            "Candidate/review mismatch. "
            f"Missing reviews: {sorted(missing_reviews)}. "
            f"Unknown review IDs: {sorted(unknown_reviews)}."
        )

    revisions_by_example: dict[
        str, list[CandidateRevision]
    ] = defaultdict(list)

    for revision in revisions:
        if revision.example_id not in candidate_index:
            raise ValueError(
                "Revision references an unknown candidate: "
                f"{revision.example_id}"
            )

        revisions_by_example[revision.example_id].append(revision)

    curated_examples: list[TrainingExample] = []
    included: list[dict] = []
    excluded: list[dict] = []

    for candidate in candidates:
        example_id = candidate.id
        review = review_index[example_id]

        if (
            review.status != "confirmed"
            or review.confirmed_decision is None
        ):
            raise ValueError(
                f"Candidate '{example_id}' has no confirmed review."
            )

        initial_decision = review.confirmed_decision
        candidate_revisions = revisions_by_example.get(
            example_id,
            [],
        )

        # A rejected initial candidate cannot be restored by revision.
        if initial_decision == "rejected":
            if candidate_revisions:
                raise ValueError(
                    f"Initially rejected candidate '{example_id}' "
                    "unexpectedly has revision records."
                )

            excluded.append({
                "example_id": example_id,
                "initial_decision": initial_decision,
                "reason": "initial_review_rejected",
            })
            continue

        latest_revision = (
            max(
                candidate_revisions,
                key=lambda revision: revision.revision_number,
            )
            if candidate_revisions
            else None
        )

        # A revision is mandatory for initially flagged examples.
        if (
            initial_decision == "needs_revision"
            and latest_revision is None
        ):
            excluded.append({
                "example_id": example_id,
                "initial_decision": initial_decision,
                "reason": "approved_revision_missing",
            })
            continue

        if latest_revision is not None:
            if latest_revision.confirmed_decision != "approved":
                excluded.append({
                    "example_id": example_id,
                    "initial_decision": initial_decision,
                    "latest_revision_id": latest_revision.revision_id,
                    "latest_revision_decision": (
                        latest_revision.confirmed_decision
                    ),
                    "reason": "latest_revision_not_approved",
                })
                continue

            final_content = latest_revision.assistant_content

            provenance = {
                "example_id": example_id,
                "initial_decision": initial_decision,
                "decision_source": "approved_revision",
                "revision_id": latest_revision.revision_id,
                "revision_number": latest_revision.revision_number,
            }

        elif initial_decision == "approved":
            final_content = candidate.messages[-1].content

            provenance = {
                "example_id": example_id,
                "initial_decision": initial_decision,
                "decision_source": "initial_approval",
                "revision_id": None,
                "revision_number": None,
            }

        else:
            raise ValueError(
                f"Unsupported initial decision for '{example_id}': "
                f"{initial_decision}"
            )

        if candidate.metadata.source_split != "train":
            raise ValueError(
                f"Candidate '{example_id}' is not from the "
                "training source split."
            )

        if scenario_provenance is not None:
            scenario_details = scenario_provenance.get(example_id)

            if scenario_details is None:
                raise ValueError(
                    f"Missing scenario provenance for '{example_id}'."
                )

            provenance.update(scenario_details)

        curated = _replace_assistant_content(
            candidate,
            final_content,
        )

        curated_examples.append(curated)
        included.append(provenance)

    return CurationBuild(
        examples=tuple(curated_examples),
        included=tuple(included),
        excluded=tuple(excluded),
    )


def export_curated_dataset(
    candidates_path: str | Path,
    reviews_path: str | Path,
    revisions_path: str | Path,
    output_path: str | Path,
    manifest_path: str | Path,
    additional_candidates_paths: list[str | Path] | None = None,
    scenario_candidates_path: str | Path | None = None,
    scenario_history_path: str | Path | None = None,
) -> dict:
    """
    Build the approved research subset and export its provenance manifest.

    Supports multiple candidate batches and optional verified
    scenario-version resolution.
    """

    candidates_path = Path(candidates_path)
    reviews_path = Path(reviews_path)
    revisions_path = Path(revisions_path)
    output_path = Path(output_path)
    manifest_path = Path(manifest_path)

    additional_paths = [
        Path(path)
        for path in (additional_candidates_paths or [])
    ]

    candidate_paths = [
        candidates_path,
        *additional_paths,
    ]

    resolved_candidate_paths = [
        path.resolve()
        for path in candidate_paths
    ]

    if len(set(resolved_candidate_paths)) != len(resolved_candidate_paths):
        raise ValueError("Duplicate candidate input paths.")

    source_paths = set(resolved_candidate_paths)

    source_paths.update({
        reviews_path.resolve(),
        revisions_path.resolve(),
    })

    if scenario_history_path is not None:
        scenario_history_path = Path(scenario_history_path)
        source_paths.add(scenario_history_path.resolve())

    for output in (output_path, manifest_path):
        if output.resolve() in source_paths:
            raise ValueError(
                "Output cannot overwrite a source file."
            )

    if output_path.resolve() == manifest_path.resolve():
        raise ValueError(
            "Dataset and manifest must have different output paths."
        )

    # Load and combine candidate batches.
    candidates = []
    batch_hashes = {}

    for path in candidate_paths:
        batch_candidates = _load_candidates(path)

        candidates.extend(batch_candidates)
        batch_hashes[path.resolve()] = sha256_file(path)

    # Reject duplicate IDs across all candidate batches.
    _build_unique_index(
        candidates,
        "id",
        "candidate",
    )

    reviews = load_review_ledger(reviews_path)
    revisions = load_revision_history(revisions_path)

    # Default provenance: legacy candidates retain their original prompts.
    scenario_provenance = {}

    for path in candidate_paths:
        batch_candidates = _load_candidates(path)

        for candidate in batch_candidates:
            scenario_provenance[candidate.id] = {
                "scenario_resolution_status": "legacy_unversioned",
                "scenario_version": None,
                "scenario_sha256": None,
                "scenario_source_batch_sha256": None,
            }

    # Resolve versioned scenario candidates when configured.
    if scenario_candidates_path is not None:
        if scenario_history_path is None:
            raise ValueError(
                "Scenario history path is required when "
                "scenario candidates are supplied."
            )

        scenario_candidates_path = Path(scenario_candidates_path)

        if scenario_candidates_path.resolve() not in source_paths:
            raise ValueError(
                "Scenario candidate file must also be included "
                "in candidate input paths."
            )

        scenario_candidates = _load_candidates(
            scenario_candidates_path
        )

        history = load_scenario_history(scenario_history_path)

        batch_hash = sha256_file(scenario_candidates_path)

        resolutions = resolve_scenario_versions(
            candidates=scenario_candidates,
            history_entries=history,
            source_batch_sha256=batch_hash,
        )

        original_versions = {
            (entry.arm, entry.scenario_id): entry
            for entry in history
            if entry.version == 1
        }

        candidate_lookup = {
            candidate.id: candidate
            for candidate in candidates
        }

        for scenario_candidate in scenario_candidates:
            candidate = candidate_lookup[scenario_candidate.id]

            key = (
                candidate.metadata.arm,
                candidate.metadata.scenario_id,
            )

            original_entry = original_versions.get(key)
            resolution = resolutions.get(key)

            if original_entry is None or resolution is None:
                raise ValueError(
                    f"Missing scenario history for {key}."
                )

            resolved_prompt = reconstruct_scenario_prompt(
                candidate,
                original_entry.scenario_text,
                resolution,
            )

            # This modifies only the in-memory candidate copy.
            candidate_lookup[candidate.id] = _replace_user_content(
                candidate,
                resolved_prompt,
            )

            scenario_provenance[candidate.id] = {
                "scenario_resolution_status": "verified_versioned",
                "scenario_version": resolution.version,
                "scenario_sha256": resolution.scenario_sha256,
                "scenario_source_batch_sha256": (
                    resolution.source_batch_sha256
                ),
            }

        candidates = [
            candidate_lookup[candidate.id]
            for candidate in candidates
        ]

    result = build_curated_examples(
        candidates=candidates,
        reviews=reviews,
        revisions=revisions,
        scenario_provenance=scenario_provenance,
    )

    if not result.examples:
        raise ValueError(
            "Curation produced zero eligible examples."
        )

    # Export the curated training examples.
    exported_count = export_jsonl(
        result.examples,
        output_path,
    )

    scenario_counts = Counter(
        example.metadata.scenario_id
        for example in result.examples
    )

    framework_counts = Counter(
        example.metadata.framework_code or "UNSPECIFIED"
        for example in result.examples
    )

    initial_decision_counts = Counter(
        review.confirmed_decision
        for review in reviews
    )

    revision_decision_counts = Counter(
        revision.confirmed_decision
        for revision in revisions
    )

    resolution_counts = Counter(
        record["scenario_resolution_status"]
        for record in result.included
    )

    manifest = {
        "manifest_version": 2,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset_type": "curated_research_subset",
        "training_ready": False,
        "training_readiness_note": (
            "This is not a train/validation split. "
            "Expand scenario diversity before meaningful "
            "scenario-level evaluation or training claims."
        ),
        "curation_policy": {
            "initially_rejected": "excluded",
            "initially_needs_revision": (
                "included only when its latest confirmed revision "
                "is approved"
            ),
            "initially_approved": (
                "included with its original answer unless revised"
            ),
            "revision_policy": (
                "The latest confirmed revision controls eligibility."
            ),
            "source_preservation": (
                "Original candidate files and review ledgers remain "
                "unchanged. Approved scenario prompts are assembled "
                "in memory during curation."
            ),
            "scenario_version_policy": (
                "Versioned scenarios require verified source-batch "
                "hashes, exact source IDs, original scenario text "
                "and approved latest history entries."
            ),
        },
        "review_limitation": (
            "Review decisions reflect the project's internal rubric "
            "and confirmation process, not independent external "
            "expert validation."
        ),
        "summary": {
            "candidate_records": len(candidates),
            "confirmed_reviews": len(reviews),
            "revision_records": len(revisions),
            "included_records": exported_count,
            "excluded_records": len(result.excluded),
            "distinct_scenarios": len(scenario_counts),
            "scenario_resolution_counts": dict(
                sorted(resolution_counts.items())
            ),
            "initial_decision_counts": dict(
                sorted(initial_decision_counts.items())
            ),
            "revision_decision_counts": dict(
                sorted(revision_decision_counts.items())
            ),
            "scenario_counts": dict(
                sorted(scenario_counts.items())
            ),
            "framework_counts": dict(
                sorted(framework_counts.items())
            ),
        },
        "source_files": {
            "candidate_batches": [
                {
                    "filename": path.name,
                    "sha256": batch_hashes[path.resolve()],
                    "records": len(_load_candidates(path)),
                }
                for path in candidate_paths
            ],
            "reviews": {
                "filename": reviews_path.name,
                "sha256": sha256_file(reviews_path),
            },
            "revisions": {
                "filename": revisions_path.name,
                "sha256": sha256_file(revisions_path),
            },
            "scenario_history": (
                {
                    "filename": scenario_history_path.name,
                    "sha256": sha256_file(scenario_history_path),
                }
                if scenario_history_path is not None
                else None
            ),
        },
        "output": {
            "filename": output_path.name,
            "sha256": sha256_file(output_path),
        },
        "included": list(result.included),
        "excluded": list(result.excluded),
    }

    # Write the manifest last to identify a completed export.
    def write_manifest(handle) -> None:
        json.dump(
            manifest,
            handle,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        handle.write("\n")

    atomic_write(manifest_path, write_manifest)

    return manifest
