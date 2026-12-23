from dill.detect import code
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Collection

from datasets import load_dataset

from kaireth.data.frameworks import (
    CORE_FRAMEWORK_CODES,
    FRAMEWORKS,
)

DATASET_ID = "PleIAs/synth-ethics"

VALID_SPLITS = {"train", "test"}
VALID_ARMS = {"constructed", "annotated"}

@dataclass(frozen=True, order=True)
class ScenarioKey:
    """
    Identifies a scenario unambiguously

    Scenario IDs are unique only within an arm, so both fields are required for scenario identity.
    """

    arm: str
    scenario_id: str

@dataclass(frozen=True)
class ScenarioCatalogEntry:
    """Framework availability for one source scenario."""

    key: ScenarioKey
    framework_codes: tuple[str, ...]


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

def build_scenario_catalog(
    sft_records: Iterable[dict[str, Any]],
    framework_codes: Collection[str] | None = CORE_FRAMEWORK_CODES,
) -> tuple[ScenarioCatalogEntry, ...]:
    """
    Build a compact catalog of scenarios and their available frameworks.

    This function does not retain complete SFT records. It only stores scenario identity and framework availability.
    """

    selected_frameworks = (
        set(FRAMEWORKS)
        if framework_codes is None
        else set(framework_codes)
    )

    unknown_frameworks = selected_frameworks - set(FRAMEWORKS)

    if unknown_frameworks:
        raise ValueError(
            f"Unknown framework codes: {sorted(unknown_frameworks)}"
        )

    framework_order = tuple(
        code for code in FRAMEWORKS
        if code in selected_frameworks
    )

    scenario_frameworks: dict[ScenarioKey, set[str]] = defaultdict(set)

    seen_synth_ids = set[str] = set()

    for record in sft_records:
        framework = record.get("framework")

        if framework not in selected_frameworks:
            continue

        arm = record.get("arm")
        scenario_id = record.get("scenario")
        synth_id = record.get("synth_id")

        if arm not in VALID_ARMS:
            raise ValueError(
                f"Invalid scenario arm: {arm!r}"
            )

        if not isinstance(scenario_id, str) or not scenario_id.strip():
            raise ValueError(
                "Encountered an SFT record without a valid scenario ID."
            )

        if not isinstance(synth_id, str) or not synth_id.strip():
            raise ValueError(
                "Encountered an SFT record without a valid synth_id."
            )

        if synth_id in seen_synth_ids:
            raise ValueError(
                f"Duplicate synth-id encountered: {synth_id}"
            )

        seen_synth_ids.add(synth_id)

        key = ScenarioKey(
            arm=arm,
            scenario_id=scenario_id,
        )

        if framework in scenario_frameworks[key]:
            raise ValueError(
                "Duplicate framework record for scenario "
                f"{key} and framework {framework}."
            )

        scenario_frameworks[key].add(framework)

    catalog = []

    for key, available_frameworks in scenario_frameworks.items():
        ordered_frameworks = tuple(
            code
            for code in framework_order
            if code in available_frameworks
        )

        catalog.append(
            ScenarioCatalogEntry(
                key=key,
                framework_codes=ordered_frameworks,
            )
        )

    return tuple(
        sorted(
            catalog,
            key=lambda entry: entry.key,
        )
    )


from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Collection

from datasets import load_dataset

from kaireth.data.frameworks import (
    CORE_FRAMEWORK_CODES,
    FRAMEWORKS,
)

DATASET_ID = "PleIAs/synth-ethics"

VALID_SPLITS = {"train", "test"}
VALID_ARMS = {"constructed", "annotated"}


@dataclass(frozen=True, order=True)
class ScenarioKey:
    """
    Identifies a scenario unambiguously.

    Scenario IDs are unique only within an arm, so both fields
    are required for scenario identity.
    """

    arm: str
    scenario_id: str


@dataclass(frozen=True)
class ScenarioCatalogEntry:
    """Framework availability for one source scenario."""

    key: ScenarioKey
    framework_codes: tuple[str, ...]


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


def build_scenario_catalog(
    sft_records: Iterable[dict[str, Any]],
    framework_codes: Collection[str] | None = CORE_FRAMEWORK_CODES,
) -> tuple[ScenarioCatalogEntry, ...]:
    """
    Build a compact catalog of scenarios and their available frameworks.

    This function does not retain complete SFT records. It stores only
    scenario identity and framework availability.
    """

    selected_frameworks = (
        set(FRAMEWORKS)
        if framework_codes is None
        else set(framework_codes)
    )

    unknown_frameworks = selected_frameworks - set(FRAMEWORKS)

    if unknown_frameworks:
        raise ValueError(
            f"Unknown framework codes: {sorted(unknown_frameworks)}"
        )

    framework_order = tuple(
        code for code in FRAMEWORKS
        if code in selected_frameworks
    )

    scenario_frameworks: dict[
        ScenarioKey, set[str]
    ] = defaultdict(set)

    seen_synth_ids: set[str] = set()

    for record in sft_records:
        framework = record.get("framework")

        if framework not in FRAMEWORKS:
            raise ValueError(
                f"Unknown source framework code: {framework!r}"
            )

        if framework not in selected_frameworks:
            continue

        arm = record.get("arm")
        scenario_id = record.get("scenario")
        synth_id = record.get("synth_id")

        if arm not in VALID_ARMS:
            raise ValueError(
                f"Invalid scenario arm: {arm!r}"
            )

        if not isinstance(scenario_id, str) or not scenario_id.strip():
            raise ValueError(
                "Encountered an SFT record without a valid scenario ID."
            )

        if not isinstance(synth_id, str) or not synth_id.strip():
            raise ValueError(
                "Encountered an SFT record without a valid synth_id."
            )

        if synth_id in seen_synth_ids:
            raise ValueError(
                f"Duplicate SFT synth_id encountered: {synth_id}"
            )

        seen_synth_ids.add(synth_id)

        key = ScenarioKey(
            arm=arm,
            scenario_id=scenario_id,
        )

        if framework in scenario_frameworks[key]:
            raise ValueError(
                "Duplicate framework record for scenario "
                f"{key} and framework {framework}."
            )

        scenario_frameworks[key].add(framework)

    catalog = []

    for key, available_frameworks in scenario_frameworks.items():
        ordered_frameworks = tuple(
            code
            for code in framework_order
            if code in available_frameworks
        )

        catalog.append(
            ScenarioCatalogEntry(
                key=key,
                framework_codes=ordered_frameworks,
            )
        )

    return tuple(
        sorted(
            catalog,
            key=lambda entry: entry.key,
        )
    )
    

def load_scenario_catalog(
    split: str = "train",
    framework_codes: Collection[str] | None = CORE_FRAMEWORK_CODES,
    arms: Collection[str] | None = None,
) -> tuple[ScenarioCatalogEntry, ...]:
    """Stream the SFT source and build a scenario availability catalog."""

    if split not in VALID_SPLITS:
        raise ValueError(
            f"Invalid split '{split}'. "
            f"Expected one of {sorted(VALID_SPLITS)}."
        )

    if split == "test":
        raise ValueError(
            "The test split is reserved for final evaluation. "
            "Scenario discovery for candidate preparation must use train."
        )

    selected_arms = None if arms is None else set(arms)

    if selected_arms is not None:
        invalid_arms = selected_arms - VALID_ARMS

        if invalid_arms:
            raise ValueError(
                f"Invalid scenario arms: {sorted(invalid_arms)}"
            )

    catalog = build_scenario_catalog(
        _load_subset("sft", split),
        framework_codes=framework_codes,
    )

    if selected_arms is not None:
        catalog = tuple(
            entry
            for entry in catalog
            if entry.key.arm in selected_arms
        )

    return catalog




def load_paired_records(
    split: str = "train",
    framework_codes: Collection[str] | None = CORE_FRAMEWORK_CODES,
    arms: Collection[str] | None = None,
    scenario_ids: Collection[str] | None = None,
    scenario_keys: Collection[ScenarioKey] | None = None,
    max_records: int | None = None,
    allow_test_split: bool = False,
) -> PairingResult:
    """
    Load SFT records and join them with their detailed traces.

    scenario_keys uses composite (arm, scenario_id) identity.
    It is preferred over scenario_ids because IDs are only unique
    within their respective arms.

    max_records limits the number of SFT records selected.
    It selects a deterministic prefix, not a random sample.
    """

    if split not in VALID_SPLITS:
        raise ValueError(
            f"Invalid split '{split}'. "
            f"Expected one of {sorted(VALID_SPLITS)}."
        )

    if split == "test" and not allow_test_split:
        raise ValueError(
            "The test split is reserved for final evaluation. "
            "Set allow_test_split=True explicitly when needed."
        )

    if max_records is not None and max_records <= 0:
        raise ValueError("max_records must be a positive integer.")

    if scenario_ids is not None and scenario_keys is not None:
        raise ValueError(
            "Use scenario_keys or scenario_ids, not both."
        )

    selected_frameworks = (
        set(FRAMEWORKS)
        if framework_codes is None
        else set(framework_codes)
    )

    unknown_frameworks = selected_frameworks - set(FRAMEWORKS)

    if unknown_frameworks:
        raise ValueError(
            f"Unknown framework codes: {sorted(unknown_frameworks)}"
        )

    selected_arms = None if arms is None else set(arms)

    if selected_arms is not None:
        invalid_arms = selected_arms - VALID_ARMS

        if invalid_arms:
            raise ValueError(
                f"Invalid scenario arms: {sorted(invalid_arms)}"
            )

    selected_scenario_ids = (
        None if scenario_ids is None else set(scenario_ids)
    )

    selected_scenario_keys = (
        None if scenario_keys is None else set(scenario_keys)
    )

    if selected_scenario_keys is not None:
        if not selected_scenario_keys:
            raise ValueError("scenario_keys cannot be empty.")

        for key in selected_scenario_keys:
            if not isinstance(key, ScenarioKey):
                raise TypeError(
                    "scenario_keys must contain ScenarioKey objects."
                )

            if key.arm not in VALID_ARMS:
                raise ValueError(
                    f"Invalid arm in scenario key: {key.arm!r}"
                )

            if not key.scenario_id.strip():
                raise ValueError(
                    "Scenario keys must contain non-empty scenario IDs."
                )

    sft_records: dict[str, dict[str, Any]] = {}

    sft_dataset = _load_subset("sft", split)

    for record in sft_dataset:
        framework = record.get("framework")

        if framework not in selected_frameworks:
            continue

        arm = record.get("arm")
        scenario_id = record.get("scenario")

        if (
            selected_arms is not None
            and arm not in selected_arms
        ):
            continue

        if selected_scenario_ids is not None:
            if scenario_id not in selected_scenario_ids:
                continue

        if selected_scenario_keys is not None:
            key = ScenarioKey(
                arm=arm,
                scenario_id=scenario_id,
            )

            if key not in selected_scenario_keys:
                continue

        synth_id = record.get("synth_id")

        if not isinstance(synth_id, str) or not synth_id.strip():
            raise ValueError(
                "Encountered an SFT record without a valid synth_id."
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

    pairs: list[SourcePair] = []
    unmatched_ids: list[str] = []

    for synth_id, sft_record in sft_records.items():
        trace_record = trace_records.get(synth_id)

        if trace_record is None:
            unmatched_ids.append(synth_id)
            continue

        matching_fields = (
            "split",
            "arm",
            "scenario",
            "framework",
        )

        for field in matching_fields:
            if sft_record.get(field) != trace_record.get(field):
                raise ValueError(
                    f"Metadata mismatch for {synth_id}: "
                    f"field '{field}' differs."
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
