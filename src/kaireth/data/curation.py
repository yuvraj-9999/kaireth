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
) -> dict:
    """
    Build the approved research subset and export its provenance manifest.
    """

    candidates_path = Path(candidates_path)
    reviews_path = Path(reviews_path)
    revisions_path = Path(revisions_path)
    output_path = Path(output_path)
    manifest_path = Path(manifest_path)

    source_paths = {
        candidates_path.resolve(),
        reviews_path.resolve(),
        revisions_path.resolve(),
    }

    if output_path.resolve() in source_paths:
        raise ValueError("Dataset output cannot overwrite a source file.")

    if manifest_path.resolve() in source_paths:
        raise ValueError("Manifest output cannot overwrite a source file.")

    if output_path.resolve() == manifest_path.resolve():
        raise ValueError(
            "Dataset and manifest must have different output paths."
        )

    candidates = _load_candidates(candidates_path)
    reviews = load_review_ledger(reviews_path)
    revisions = load_revision_history(revisions_path)

    result = build_curated_examples(
        candidates=candidates,
        reviews=reviews,
        revisions=revisions,
    )

    if not result.examples:
        raise ValueError(
            "Curation produced zero eligible examples."
        )

    # Reuse the shared export infrastructure.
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

    manifest = {
        "manifest_version": 1,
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
                "Original candidate files remain unchanged. "
                "Only the assistant response is replaced."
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
            "initial_decision_counts": dict(
                sorted(initial_decision_counts.items())
            ),
            "revision_decision_counts": dict(
                sorted(revision_decision_counts.items())
            ),
            "scenario_counts": dict(sorted(scenario_counts.items())),
            "framework_counts": dict(sorted(framework_counts.items())),
        },
        "source_files": {
            "candidates": {
                "filename": candidates_path.name,
                "sha256": sha256_file(candidates_path),
            },
            "reviews": {
                "filename": reviews_path.name,
                "sha256": sha256_file(reviews_path),
            },
            "revisions": {
                "filename": revisions_path.name,
                "sha256": sha256_file(revisions_path),
            },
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
