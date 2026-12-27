from collections import defaultdict
from dataclasses import dataclass

from kaireth.data.scenario_history import (
    ScenarioHistoryEntry,
    build_scenario_hash,
    validate_scenario_history,
)
from kaireth.data.schemas import TrainingExample


@dataclass(frozen=True)
class ScenarioResolution:
    """Verified scenario version selected for curation."""

    arm: str
    scenario_id: str
    version: int
    scenario_text: str
    scenario_sha256: str
    source_batch_sha256: str
    source_example_ids: tuple[str, ...]


def resolve_scenario_versions(
    candidates: list[TrainingExample],
    history_entries: list[ScenarioHistoryEntry],
    source_batch_sha256: str,
) -> dict[tuple[str, str], ScenarioResolution]:
    """
    Resolve the latest approved version for every scenario.

    The supplied candidates must represent the complete source batch
    referenced by the scenario-history records.
    """

    if not candidates:
        raise ValueError("Scenario candidate batch cannot be empty.")

    if not history_entries:
        raise ValueError("Scenario history cannot be empty.")

    validate_scenario_history(history_entries)

    candidates_by_scenario = defaultdict(list)

    for candidate in candidates:
        key = (
            candidate.metadata.arm,
            candidate.metadata.scenario_id,
        )
        candidates_by_scenario[key].append(candidate)

    history_by_scenario = defaultdict(list)

    for entry in history_entries:
        key = (entry.arm, entry.scenario_id)
        history_by_scenario[key].append(entry)

        if entry.source_batch_sha256 != source_batch_sha256:
            raise ValueError(
                f"Source batch hash mismatch for {key}."
            )

    if set(candidates_by_scenario) != set(history_by_scenario):
        raise ValueError(
            "Candidate scenario groups do not match "
            "scenario-history groups."
        )

    resolutions = {}

    for key, scenario_candidates in candidates_by_scenario.items():
        entries = sorted(
            history_by_scenario[key],
            key=lambda item: item.version,
        )

        candidate_ids = {
            candidate.id for candidate in scenario_candidates
        }

        latest = entries[-1]

        history_ids = set(latest.source_example_ids)

        if candidate_ids != history_ids:
            raise ValueError(
                f"Source candidate IDs do not match history for {key}."
            )

        if latest.confirmed_decision != "approved":
            raise ValueError(
                f"Latest scenario version is not approved for {key}."
            )

        if build_scenario_hash(latest.scenario_text) != (
            latest.scenario_sha256
        ):
            raise ValueError(
                f"Scenario hash verification failed for {key}."
            )

        resolutions[key] = ScenarioResolution(
            arm=latest.arm,
            scenario_id=latest.scenario_id,
            version=latest.version,
            scenario_text=latest.scenario_text,
            scenario_sha256=latest.scenario_sha256,
            source_batch_sha256=latest.source_batch_sha256,
            source_example_ids=latest.source_example_ids,
        )

    return resolutions


def reconstruct_scenario_prompt(
    candidate: TrainingExample,
    original_scenario_text: str,
    resolution: ScenarioResolution,
) -> str:
    """
    Replace the scenario body while preserving the framework instruction.

    The original prompt must match the historical scenario exactly.
    """

    framework_name = candidate.metadata.framework_name
    framework_code = candidate.metadata.framework_code

    if not framework_name or not framework_code:
        raise ValueError(
            f"Missing framework metadata for '{candidate.id}'."
        )

    expected_prefix = (
        f"Apply {framework_name} ({framework_code}) "
        "to the following ethical question:"
    )

    user_messages = [
        message
        for message in candidate.messages
        if message.role == "user"
    ]

    if len(user_messages) != 1:
        raise ValueError(
            f"Candidate '{candidate.id}' must have exactly "
            "one user message."
        )

    original_prompt = user_messages[0].content

    prefix, separator, original_body = original_prompt.partition(
        "\n\n"
    )

    if not separator or prefix != expected_prefix:
        raise ValueError(
            f"Unexpected framework prompt structure for "
            f"'{candidate.id}'."
        )

    if original_body != original_scenario_text:
        raise ValueError(
            f"Original scenario text mismatch for "
            f"'{candidate.id}'."
        )

    return f"{expected_prefix}\n\n{resolution.scenario_text}"