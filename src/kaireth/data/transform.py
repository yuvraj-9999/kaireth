from collections.abc import Mapping, Sequence
from typing import Any

from kaireth.data.frameworks import get_framework
from kaireth.data.schemas import (
    ChatMessage,
    DatasetMetadata,
    TrainingExample,
)
from kaireth.data.synth_ethics import SourcePair

SOURCE_NAME = "PleIAs/synth-ethics"
SOURCE_SUBSET = "sft"
SOURCE_LICENSE = "Apache-2.0"

SYSTEM_PROMPT = (
    "You are Kaireth, an assistant for philosophical analysis. "
    "Analyze ethical questions through the explicitly specified "
    "philosophical framework. Explain the relevant principles and "
    "how they apply to the situation. Distinguish framework-specific "
    "conclusions from universal moral claims. Provide a clear, "
    "appropriately qualified conclusion."
)

PAIR_METADATA_FIELDS = (
    "synth_id",
    "split",
    "arm",
    "scenario",
    "framework",
)

def _required_text(
    record: Mapping[str, Any],
    field: str,
) -> str:
    """Retrieve a required non-empty string from a source record."""

    value = record.get(field)

    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"Source field '{field}' must be a non-empty string."
        )

    return value.strip()

def _validate_pair(pair: SourcePair) -> None:
    """Ensure the SFT record and trace belong to the same source example."""

    for field in PAIR_METADATA_FIELDS:
        sft_value = _required_text(pair.sft, field)
        trace_value = _required_text(pair.trace, field)

        if sft_value != trace_value:
            raise ValueError(
                f"Source pair mismatch for '{field}': "
                f"SFT has {sft_value!r}, "
                f"trace has {trace_value!r}."
            )

def transform_pair(pair: SourcePair) -> TrainingExample:
    """Convert one paired Synth-Ethics record into a Kaireth example."""

    _validate_pair(pair)

    synth_id = _required_text(pair.sft, "synth_id")
    source_split = _required_text(pair.sft, "split")
    arm = _required_text(pair.sft, "arm")
    scenario_id = _required_text(pair.sft, "scenario")
    framework_code = _required_text(pair.sft, "framework")

    query = _required_text(pair.sft, "query")
    reasoning = _required_text(
        pair.sft,
        "synthetic_reasoning",
    )
    answer = _required_text(
        pair.sft,
        "synthetic_answer",
    )

    framework = get_framework(framework_code)
    framework_name = framework["name"]

    user_prompt = (
        f"Apply {framework_name} ({framework_code}) "
        f"to the following ethical question:\n\n"
        f"{query}"
    )

    assistant_response = (
        f"Reasoning summary:\n{reasoning}\n\n"
        f"Conclusion:\n{answer}"
    )

    example_id = (
        f"synth-ethics:{synth_id}:{framework_code}"
    )

    return TrainingExample(
        id=example_id,
        messages=[
            ChatMessage(
                role="system",
                content=SYSTEM_PROMPT,
            ),
            ChatMessage(
                role="user",
                content=user_prompt,
            ),
            ChatMessage(
                role="assistant",
                content=assistant_response,
            ),
        ],
        metadata=DatasetMetadata(
            source=SOURCE_NAME,
            source_subset=SOURCE_SUBSET,
            source_license=SOURCE_LICENSE,
            source_id=synth_id,
            scenario_id=scenario_id,
            arm=arm,
            framework_code=framework_code,
            framework_name=framework_name,
            capability="ethical_reasoning",
            source_split=source_split,
            review_status="pending",
        ),
    )

def transform_pairs(
    pairs: Sequence[SourcePair],
) -> list[TrainingExample]:
    """Transform multiple paired records and reject duplicate IDs."""

    examples = [transform_pair(pair) for pair in pairs]

    example_ids = [example.id for example in examples]

    if len(example_ids) != len(set(example_ids)):
        raise ValueError(
            "Duplicate training example IDs detected during transformation."
        )

    return examples








