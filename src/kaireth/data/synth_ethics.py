from dataclasses import dataclass
from typing import Any, Collection

from datasets import load_dataset

from kaireth.data.frameworks import (
    CORE_FRAMEWORK_CODES,
    FRAMEWORKS,
)

DATASET_ID = "PleIAs/synth-ethics"

VALID_SPLITS = {"train", "test"}
VALID_ARMS = {"constructed", "annoted"}

@dataclass(frozen=True)
class SourcePair:
    """A matched SFT record and its detailed reasoning trace."""

    sft: dict[str, Any]
    trace: dict[str, Any]

@dataclass(frozen=True)
class PairingResult:
    """Results of joining SFT and trace records."""

    pairs: tuple[SourcePair, ...]
    unmatched_sft_ids: tuple[str, ...]

    @property
    def sft_count(self) -> int:
        return len(self.pairs) + len(self.unmatched_sft_ids)

    @property
    def matched_count(self) -> int:
        return len(self.pairs)

def _load_subset(subset: str, split: str):
    """Load a dataset subset as a streaming iterable."""

    return load_dataset(
        DATASET_ID,
        subset,
        split=split,
        streaming=True,
    )

def load_paired_records(
    split: str = "train",
    framework_codes: Collection[str] | None = CORE_FRAMEWORK_CODES,
    arms: Collection[str] | None = None,
    scenario_ids: Collection[str] | None = None,
    max_records: int | None = None,
    allow_test_split: bool = False,
) -> PairingResult:

    """
    Load SFT records and join them with their detailed traces.

    By default:
    - Uses the training split.
    - Excludes the constitutional framework (6A).
    - Includes both constructed and annotated scenarios.
    - Streams records instead of downloading the full dataset.

    max_records limits the number of SFT records selected.
    It selects a deterministic prefix, not a random sample.
    """

    if split not in VALID_SPLITS:
        raise ValueError(
            f"Invalid split '{split}'."
            f"Expected one of {sorted(VALID_SPLITS)}."
        )

    if split == "test" and not allow_test_split:
        raise ValueError(
            "The test split is reserved for final evaluation. "
            "Set allow_test_split=True explicitly when needed."
        )

    if max_records is not None and max_records <= 0:
        raise ValueError("max_records must be a positive integer.")

    selected_frameworks = (
        set(FRAMEWORKS)
        if framework_codes is None
        else set(framework_codes)
    )

    unknown_frameworks = (
        selected_frameworks - set(FRAMEWORKS)
    )

    if unknown_frameworks:
        raise ValueError(
            f"Unkown framework codes: {sorted(unknown_frameworks)}"
        )

    selected_arms = None if arms is None else set(arms)

    if selected_arms is not None:
        invalid_arms = selected_arms - VALID_ARMS

        if invalid_arms:
            raise ValueError(
                f"Invalid scenarion arms: {sorted(invalid_arms)}"
            )

    selected_scenarios = (
        None if scenario_ids is None else set(scenario_ids)
    )

    sft_records: dict[str, dict[str, Any]] = {}

    sft_dataset = _load_subset("sft", split)

    for record in sft_dataset:

        if record.get("framework") not in selected_frameworks:
            continue

        if (
            selected_arms is not None 
            and record.get("arm") not in selected_arms
        ):
            continue

        if (
            selected_scenarios is not None
            and record.get("scenario") not in selected_scenarios
        ):
            continue

        synth_id = record.get("synth_id")

        if not isinstance(synth_id, str) or not synth_id.strip():
            raise ValueError(
                "Encountered an SFT record without a valid synth-id."
            )

        if synth_id in sft_records:
            raise ValueError(
                f"Duplicate SFT synth_id encountered: {synth_id}"
            )

        sft_records[synth_id] = dict(record)

        if (
            max_records is not None
            and len(sft_records) >= max_records
        ):
            break

    if not sft_records:
        return PairingResult(
            pairs=(),
            unmatched_sft_ids=(),
        )

    expected_ids = set(sft_records)

    trace_records: dict[str, dict[str, Any]] = {}

    trace_dataset = _load_subset("traces", split)

    for record in trace_dataset:

        synth_id = record.get("synth_id")

        if synth_id not in expected_ids:
            continue

        if synth_id in trace_records:
            raise ValueError(
                f"Duplicate trace synth_id encountered: {synth_id}"
            )

        trace_records[synth_id] = dict(record)

        if len(trace_records) == len(sft_records):
            break

    pairs = []
    unmatched_ids = []

    for synth_id, sft_record in sft_records.items():

        trace_record = trace_records.get(synth_id)

        if trace_record is None:
            unmatched_ids.append(synth_id)
            continue

        matching_fields = [
            "split",
            "arm",
            "scenario",
            "framework",
        ]

        for field in matching_fields:

            if sft_record.get(field) != trace_record.get(field):
                raise ValueError(
                    f"Metadata mismatch for {synth_id}: "
                    f"field: '{field}' differs."
                )

        sft_verdict = sft_record.get("source_resolution")
        trace_verdict = trace_record.get("resolution")

        if not sft_verdict or sft_verdict != trace_verdict:
            raise ValueError(
                f"Verdict mismatch for {synth_id}: "
                f"SFT={sft_verdict!r}, "
                f"trace={trace_verdict!r}"
            )

        pairs.append(
            SourcePair(
                sft=sft_record,
                trace=trace_record,
            )
        )

    return PairingResult(
        pairs=tuple(pairs),
        unmatched_sft_ids=tuple(unmatched_ids),
    )
    
