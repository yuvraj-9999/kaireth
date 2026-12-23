import json

from collections import Counter
from datetime import timezone, datetime
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from kaireth.data.export import (
    atomic_write,
    export_jsonl,
    sha256_file,
)

from kaireth.data.synth_ethics import (
    ScenarioCatalogEntry,
    ScenarioKey,
    load_paired_records,
    load_scenario_catalog,
)

from kaireth.data.export import export_jsonl
from kaireth.data.frameworks import CORE_FRAMEWORK_CODES
from kaireth.data.transform import transform_pairs
from kaireth.data.validation import validate_training_example


@dataclass(frozen=True)
class CandidatePreparationSummary:
    output_path: Path
    source_records_selected: int
    matched_pairs: int
    unmatched_sft_ids: tuple[str, ...]
    exported_examples: int
    framework_quotas: tuple[tuple[str, int], ...]
    framework_counts: tuple[tuple[str, int], ...]


def allocate_framework_quotas(
    total: int,
    framework_codes: tuple[str, ...] = CORE_FRAMEWORK_CODES,
    seed: int = 42,
) -> dict[str, int]:
    """Allocate a total example budget as evenly as possible."""

    if total < len(framework_codes):
        raise ValueError(
            f"At least {len(framework_codes)} examples are required "
            "to include every core framework."
        )

    if not framework_codes:
        raise ValueError("At least one framework must be provided.")

    base, remainder = divmod(total, len(framework_codes))

    # Deterministically decide which frameworks receive an extra slot.
    ranked_frameworks = sorted(
        framework_codes,
        key=lambda code: sha256(
            f"{seed}:{code}".encode("utf-8")
        ).hexdigest(),
    )

    extra_frameworks = set(ranked_frameworks[:remainder])

    return {
        code: base + (1 if code in extra_frameworks else 0)
        for code in framework_codes
    }


def prepare_review_candidates(
    output_path: str | Path,
    max_records: int = 20,
    seed: int = 42,
) -> CandidatePreparationSummary:
    """Prepare a framework-balanced set of pending review candidates."""

    quotas = allocate_framework_quotas(
        total=max_records,
        seed=seed,
    )

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    all_pairs = []
    unmatched_sft_ids = []
    selected_count = 0
    matched_count = 0

    # Load a separate quota for each framework.
    for framework_code, quota in quotas.items():
        pairing = load_paired_records(
            split="train",
            framework_codes=(framework_code,),
            max_records=quota,
        )

        selected_count += pairing.sft_count
        matched_count += pairing.matched_count
        all_pairs.extend(pairing.pairs)
        unmatched_sft_ids.extend(pairing.unmatched_sft_ids)

    if not all_pairs:
        raise ValueError("No matched Synth-Ethics records were found.")

    # Transform the paired source records.
    examples = transform_pairs(all_pairs)

    # Confirm that every core framework is represented.
    framework_counts_dict = {
        code: sum(
            example.metadata.framework_code == code
            for example in examples
        )
        for code in CORE_FRAMEWORK_CODES
    }

    missing_frameworks = [
        code
        for code, count in framework_counts_dict.items()
        if count == 0
    ]

    if missing_frameworks:
        raise ValueError(
            "No matched examples were obtained for these frameworks: "
            + ", ".join(missing_frameworks)
        )

    # Validate transformed examples.
    validation_errors = []

    for example in examples:
        report = validate_training_example(example)

        errors = [
            issue for issue in report.issues
            if issue.severity == "error"
        ]

        if errors:
            validation_errors.append((example.id, errors))

        if example.metadata.review_status != "pending":
            raise ValueError(
                f"Candidate {example.id} must remain pending review."
            )

    if validation_errors:
        details = "\n".join(
            f"{example_id}: "
            + "; ".join(
                f"{issue.code}: {issue.message}"
                for issue in errors
            )
            for example_id, errors in validation_errors
        )

        raise ValueError(
            "Some transformed examples failed validation:\n"
            + details
        )

    # Export candidates without approving them.
    exported_count = export_jsonl(
        examples,
        destination,
        allow_pending_review=True,
    )

    if exported_count != len(examples):
        raise RuntimeError(
            "Exported record count does not match transformed record count."
        )

    return CandidatePreparationSummary(
        output_path=destination,
        source_records_selected=selected_count,
        matched_pairs=matched_count,
        unmatched_sft_ids=tuple(unmatched_sft_ids),
        exported_examples=exported_count,
        framework_quotas=tuple(quotas.items()),
        framework_counts=tuple(framework_counts_dict.items()),
    )

@dataclass(frozen=True)
class ScenarioPreparationSummary:
    """Results produced by scenario-balanced candidate preparation."""

    output_path: Path
    manifest_path: Path
    selected_scenarios: tuple[ScenarioKey, ...]
    source_records_selected: int
    matched_pairs: int
    unmatched_sft_ids: tuple[str, ...]
    exported_examples: int
    arm_counts: tuple[tuple[str, int], ...]
    framework_counts: tuple[tuple[str, int], ...]

def select_diverse_scenarios(
    catalog: tuple[ScenarioCatalogEntry, ...],
    *,
    arm_quotas: dict[str, int],
    seed: int = 42,
    excluded_scenarios: tuple[ScenarioKey, ...] = ()
) -> tuple[ScenarioCatalogEntry, ...]:
    """
    Select scenarios using greedy marginal framework coverage.

    A candidate scenario recieves a higher score when it supplies interpretations for frameworks that are less representated among already selected scenarios.

    Arm quotas enforce the intended constructed/annotated mix.
    SHA-256 provides deterministic tie-breaking.
    """

    valid_arms = {"constructed", "annotated"}
    valid_frameworks = set(CORE_FRAMEWORK_CODES)

    if not catalog:
        raise ValueError("Scenario catalog cannot be empty.")

    if not arm_quotas:
        raise ValueError("At least one arm quota is required.")

    if any(arm not in valid_arms for arm in arm_quotas):
        raise ValueError("Arm quotas contain an invalid scenario arm.")

    if any(
        isinstance(quota, bool)
        or not isinstance(quota, int)
        or quota < 0
        for quota in arm_quotas.values()
    ):
        raise ValueError("Arm quotas must be non-negative integers.")

    requested_count = sum(arm_quotas.values())

    if requested_count <= 0:
        raise ValueError("The total scenario quota must be positive.")

    catalog_by_key: dict[ScenarioKey, ScenarioCatalogEntry] = {}

    for entry in catalog:
        if entry.key in catalog_by_key:
            raise ValueError(
                f"Duplicate scenario key in catalog: {entry.key}"
            )

        if entry.key.arm not in valid_arms:
            raise ValueError(
                f"Invalid scenario arm: {entry.key.arm}"
            )

        available = set(entry.framework_codes)

        if not available:
            raise ValueError(
                f"Scenario {entry.key} has no framework interpretations."
            )

        unknown = available - valid_frameworks

        if unknown:
            raise ValueError(
                f"Scenario {entry.key} contains unknown core frameworks: "
                f"{sorted(unknown)}"
            )

        if len(available) != len(entry.framework_codes):
            raise ValueError(
                f"Scenario {entry.key} contains duplicate framework codes."
            )

        catalog_by_key[entry.key] = entry
    
    excluded = set(excluded_scenarios)

    remaining_candidates = {
        key: entry
        for key, entry in catalog_by_key.items()
        if key not in excluded
    }

    for arm, quota in arm_quotas.items():
        available_count = sum(
            entry.key.arm == arm
            for entry in remaining_candidates.values()
        )

        if available_count < quota:
            raise ValueError(
                f"Insufficient scenarios for arm '{arm}': "
                f"requested {quota}, found {available_count}."
            )

    remaining_quotas = dict(arm_quotas)
    framework_coverage: Counter[str] = Counter()

    selected: list[ScenarioCatalogEntry] = []

    while len(selected) < requested_count:
        eligible = [
            entry
            for entry in remaining_candidates.values()
            if remaining_quotas.get(entry.key.arm, 0) > 0
        ]

        if not eligible:
            raise RuntimeError(
                "Scenario selection stopped before satisfying arm quotas."
            )

        def ranking_key(
            entry: ScenarioCatalogEntry,
        ) -> tuple[float, str]:

            score = sum(
                1.0 / (1 + framework_coverage[code])
                for code in entry.framework_codes
            )

            tie_break = sha256(
                (
                    f"{seed}:{entry.key.arm}:"
                    f"{entry.key.scenario_id}"
                ).encode("utf-8")
            ).hexdigest()

            return -score, tie_break
        
        chosen = min(eligible, key=ranking_key)
        del remaining_candidates[chosen.key]
        selected.append(chosen)
        remaining_quotas[chosen.key.arm] -= 1
        framework_coverage.update(chosen.framework_codes)

    if len({entry.key for entry in selected}) != requested_count:
        raise RuntimeError("Scenario selection produced duplicate keys.")

    return tuple(selected)

def prepare_scenario_review_candidates(
    output_path: str | Path,
    manifest_path: str | Path,
    *,
    seed: int = 42,
    arm_quotas: dict[str, int] | None = None,
    excluded_scenarios: tuple[ScenarioKey, ...] = (),
) -> ScenarioPreparationSummary:
    """
    prepare a scenario-first, framework-rich review batch.

    candidate records remain pending human review.
    Existing source and review artifacts are never overwritten. 
    """

    if arm_quotas is None:
        arm_quotas = {
            "constructed": 3,
            "annotated": 2,
        }

    destination = Path(output_path)
    manifest_destination = Path(manifest_path)

    if destination.resolve() == manifest_destination.resolve():
        raise ValueError(
            "Candidate dataset and manifest must have different paths."
        )

    if destination.exists():
        raise FileExistsError(
            f"Candidate output already exists: {destination}. "
            "Do not overwrite a previously prepared review batch."
        )

    if manifest_destination.exists():
        raise FileExistsError(
            f"Selection manifest already exists: {manifest_destination}."
        )

    catalog = load_scenario_catalog(
        split="train",
        framework_codes=CORE_FRAMEWORK_CODES,
    )

    selected_entries = select_diverse_scenarios(
        catalog,
        arm_quotas=arm_quotas,
        seed=seed,
        excluded_scenarios=excluded_scenarios,
    )

    selected_keys = tuple(
        entry.key for entry in selected_entries
    )

    pairing = load_paired_records(
        split="train",
        framework_codes=CORE_FRAMEWORK_CODES,
        scenario_keys=selected_keys,
    )

    if not pairing.pairs:
        raise ValueError(
            "No matched SFT/trace records were found "
            "for the selected scenarios."
        )

    matched_scenarios = {
        ScenarioKey(
            arm=pair.sft["arm"],
            scenario_id=pair.sft["scenario"],
        )
        for pair in pairing.pairs
    }

    scenarios_without_matches = (
        set(selected_keys) - matched_scenarios
    )

    if scenarios_without_matches:
        raise ValueError(
            "Some selected scenarios have no matched SFT/trace pairs: "
            f"{sorted(scenarios_without_matches)}"
        )

    examples = transform_pairs(pairing.pairs)

    actual_pairs = {
        (
            ScenarioKey(
                arm=example.metadata.arm,
                scenario_id=example.metadata.scenario_id,
            ),
            example.metadata.framework_code,
        )
        for example in examples
    }

    expected_pairs = {
        (entry.key, framework)
        for entry in selected_entries
        for framework in entry.framework_codes
    }

    unexpected_pairs = actual_pairs - expected_pairs

    if unexpected_pairs:
        raise ValueError(
            f"Unexpected scenario/framework records: "
            f"{sorted(unexpected_pairs, key=str)}"
        )

    validation_errors = []

    for example in examples:
        report = validate_training_example(example)

        errors = [
            issue for issue in report.issues
            if issue.severity == "error"
        ]

        if errors:
            validation_errors.append((example.id, errors))

        if example.metadata.review_status != "pending":
            raise ValueError(
                f"Candidate {example.id} must remain pending review."
            )

        if example.metadata.source_split != "train":
            raise ValueError(
                f"Candidate {example.id} is not from the training split."
            )

    if validation_errors:
        details = "\n".join(
            f"{example_id}: "
            + "; ".join(
                f"{issue.code}: {issue.message}"
                for issue in errors
            )
            for example_id, errors in validation_errors
        )

        raise ValueError(
            "Some transformed examples failed validation:\n"
            + details
        )

    exported_count = export_jsonl(
        examples,
        destination,
        allow_pending_review=True,
    )

    if exported_count != len(examples):
        raise RuntimeError(
            "Exported record count does not match transformed record count."
        )

    arm_counts = Counter(
        example.metadata.arm for example in examples
    )

    framework_counts = Counter(
        example.metadata.framework_code for example in examples
    )

    scenario_counts = Counter(
        (
            example.metadata.arm,
            example.metadata.scenario_id,
        )
        for example in examples
    )

    selected_scenario_manifest = []

    for entry in selected_entries:
        matched_frameworks = sorted(
            framework
            for key, framework in actual_pairs
            if key == entry.key
        )

        selected_scenario_manifest.append({
            "arm": entry.key.arm,
            "scenario_id": entry.key.scenario_id,
            "available_frameworks": list(entry.framework_codes),
            "matched_frameworks": matched_frameworks,
            "matched_record_count": scenario_counts[
                (entry.key.arm, entry.key.scenario_id)
            ],
        })

    manifest = {
        "manifest_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "dataset": "PleIAs/synth-ethics",
        "source_split": "train",
        "selection_strategy": (
            "greedy_marginal_framework_coverage"
        ),
        "seed": seed,
        "arm_quotas": dict(sorted(arm_quotas.items())),
        "excluded_scenarios": [
            {
                "arm": key.arm,
                "scenario_id": key.scenario_id,
            }
            for key in sorted(excluded_scenarios)
        ],
        "selected_scenarios": selected_scenario_manifest,
        "summary": {
            "selected_scenario_count": len(selected_entries),
            "source_records_selected": pairing.sft_count,
            "matched_pairs": pairing.matched_count,
            "unmatched_sft_count": len(pairing.unmatched_sft_ids),
            "exported_examples": exported_count,
            "arm_counts": dict(sorted(arm_counts.items())),
            "framework_counts": dict(
                sorted(framework_counts.items())
            ),
        },
        "unmatched_sft_ids": list(pairing.unmatched_sft_ids),
        "output": {
            "filename": destination.name,
            "sha256": sha256_file(destination),
        },
    }

    def write_manifest(handle) -> None:
        json.dump(
            manifest,
            handle,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        handle.write("\n")

    # The manifest is written last.
    atomic_write(manifest_destination, write_manifest)

    return ScenarioPreparationSummary(
        output_path=destination,
        manifest_path=manifest_destination,
        selected_scenarios=selected_keys,
        source_records_selected=pairing.sft_count,
        matched_pairs=pairing.matched_count,
        unmatched_sft_ids=pairing.unmatched_sft_ids,
        exported_examples=exported_count,
        arm_counts=tuple(sorted(arm_counts.items())),
        framework_counts=tuple(
            sorted(framework_counts.items())
        ),
    )















