
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from kaireth.data.export import export_jsonl
from kaireth.data.frameworks import CORE_FRAMEWORK_CODES
from kaireth.data.synth_ethics import load_paired_records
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
