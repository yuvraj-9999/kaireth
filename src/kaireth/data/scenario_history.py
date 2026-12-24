from datetime import datetime
from hashlib import sha256
from os import fsync, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


ScenarioArm = Literal["constructed", "annotated"]

ScenarioDecision = Literal[
    "approved",
    "needs_revision",
    "rejected",
]

def build_scenario_hash(scenario_text: str) -> str:
    """Build a SHA-256 fingerprint of the exact scenario text."""

    return sha256(scenario_text.encode("utf-8")).hexdigest()

class ScenarioFinding(BaseModel):
    """One issue identified during a scenario audit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str = Field(min_length=1)
    severity: Literal["low", "medium", "high", "critical"]
    description: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_text(self):
        if not self.code.strip():
            raise ValueError("Finding code cannot be blank.")

        if not self.description.strip():
            raise ValueError("Finding description cannot be blank.")

        return self

class ScenarioHistoryEntry(BaseModel):
    """
    One human-confirmed, immutable version of a scenario.

    Pending audit proposals belong in the review-drafts area,
    not in this permanent history ledger.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    arm: ScenarioArm
    scenario_id: str = Field(min_length=1)
    version: int = Field(ge=1)

    scenario_text: str = Field(min_length=1)
    scenario_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")

    source_example_ids: tuple[str, ...] = Field(min_length=1)
    source_batch_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")

    previous_version_sha256: str | None = Field(
        default=None,
        pattern=r"^[a-f0-9]{64}$",
    )

    change_summary: str = Field(min_length=1)
    findings: tuple[ScenarioFinding, ...] = ()

    recommended_decision: ScenarioDecision
    confirmed_decision: ScenarioDecision

    assessor: str = Field(min_length=1)
    assessed_at: datetime

    reviewer: str = Field(min_length=1)
    reviewed_at: datetime

    override_reason: str | None = None

    @model_validator(mode="after")
    def validate_entry(self):
        text_fields = (
            "scenario_id",
            "scenario_text",
            "change_summary",
            "assessor",
            "reviewer",
        )

        for field_name in text_fields:
            if not getattr(self, field_name).strip():
                raise ValueError(
                    f"{field_name} must not be empty."
                )

        if not self.source_example_ids:
            raise ValueError(
                "At least one source example ID is required."
            )

        if len(set(self.source_example_ids)) != len(
            self.source_example_ids
        ):
            raise ValueError(
                "Source example IDs must be unique."
            )

        if any(not item.strip() for item in self.source_example_ids):
            raise ValueError(
                "Source example IDs cannot be blank."
            )

        expected_hash = build_scenario_hash(self.scenario_text)

        if self.scenario_sha256 != expected_hash:
            raise ValueError(
                "Scenario SHA-256 does not match scenario_text."
            )

        if self.version == 1:
            if self.previous_version_sha256 is not None:
                raise ValueError(
                    "Version 1 cannot have a previous-version hash."
                )
        elif self.previous_version_sha256 is None:
            raise ValueError(
                "Revised scenarios require a previous-version hash."
            )

        for field_name in ("assessed_at", "reviewed_at"):
            timestamp = getattr(self, field_name)

            if (
                timestamp.tzinfo is None
                or timestamp.utcoffset() is None
            ):
                raise ValueError(
                    f"{field_name} must include timezone information."
                )

        if self.reviewed_at < self.assessed_at:
            raise ValueError(
                "reviewed_at cannot precede assessed_at."
            )

        if self.confirmed_decision != self.recommended_decision:
            if (
                not self.override_reason
                or not self.override_reason.strip()
            ):
                raise ValueError(
                    "Overriding a scenario recommendation requires "
                    "an explanation."
                )

        return self


def validate_scenario_history(
    entries: list[ScenarioHistoryEntry],
) -> None:
    """Validate unique versions, sequential history, and parent hashes."""

    versions_by_scenario: dict[
        tuple[str, str],
        list[ScenarioHistoryEntry],
    ] = {}

    seen_versions: set[tuple[str, str, int]] = set()

    for entry in entries:
        scenario_key = (entry.arm, entry.scenario_id)

        version_key = (
            entry.arm,
            entry.scenario_id,
            entry.version,
        )

        if version_key in seen_versions:
            raise ValueError(
                f"Duplicate scenario version: {version_key}"
            )

        seen_versions.add(version_key)

        versions_by_scenario.setdefault(
            scenario_key,
            [],
        ).append(entry)

    for scenario_key, scenario_entries in versions_by_scenario.items():
        ordered = sorted(
            scenario_entries,
            key=lambda item: item.version,
        )

        versions = [entry.version for entry in ordered]
        expected = list(range(1, len(ordered) + 1))

        if versions != expected:
            raise ValueError(
                f"Versions for {scenario_key} must be sequential. "
                f"Found: {versions}"
            )

        for index in range(1, len(ordered)):
            previous = ordered[index - 1]
            current = ordered[index]

            if previous.confirmed_decision != "needs_revision":
                raise ValueError(
                    f"Scenario {scenario_key} can only be revised "
                    "after a confirmed needs_revision decision."
                )

            if (
                current.previous_version_sha256
                != previous.scenario_sha256
            ):
                raise ValueError(
                    f"Broken version chain for {scenario_key} "
                    f"at version {current.version}."
                )

            if current.scenario_sha256 == previous.scenario_sha256:
                raise ValueError(
                    f"Version {current.version} for {scenario_key} "
                    "does not change the scenario text."
                )

            if current.source_example_ids != previous.source_example_ids:
                raise ValueError(
                    f"Source example IDs changed across versions "
                    f"for {scenario_key}."
                )

            if (
                current.source_batch_sha256
                != previous.source_batch_sha256
            ):
                raise ValueError(
                    f"Source batch hash changed across versions "
                    f"for {scenario_key}."
                )


def load_scenario_history(
    input_path: str | Path,
) -> list[ScenarioHistoryEntry]:
    """Load and validate the scenario-history JSONL ledger."""

    source = Path(input_path)
    entries: list[ScenarioHistoryEntry] = []

    with source.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                entry = ScenarioHistoryEntry.model_validate_json(line)
            except Exception as exc:
                raise ValueError(
                    f"Invalid scenario-history record at line "
                    f"{line_number}: {exc}"
                ) from exc

            entries.append(entry)

    validate_scenario_history(entries)
    return entries


def append_scenario_history_batch(
    output_path: str | Path,
    entries: list[ScenarioHistoryEntry],
) -> None:
    """Atomically append a batch of confirmed scenario versions."""

    if not entries:
        raise ValueError("Scenario-history batch cannot be empty.")

    destination = Path(output_path)

    existing_entries = (
        load_scenario_history(destination)
        if destination.exists()
        else []
    )

    # Only one new version per scenario in a single batch.
    batch_keys = [
        (entry.arm, entry.scenario_id)
        for entry in entries
    ]

    if len(set(batch_keys)) != len(batch_keys):
        raise ValueError(
            "A batch cannot contain multiple versions of the same scenario."
        )

    latest_by_key: dict[
        tuple[str, str],
        ScenarioHistoryEntry,
    ] = {}

    for entry in existing_entries:
        key = (entry.arm, entry.scenario_id)
        current = latest_by_key.get(key)

        if current is None or entry.version > current.version:
            latest_by_key[key] = entry

    for entry in entries:
        key = (entry.arm, entry.scenario_id)
        previous = latest_by_key.get(key)

        expected_version = (
            previous.version + 1
            if previous is not None
            else 1
        )

        if entry.version != expected_version:
            raise ValueError(
                f"Expected version {expected_version} for {key}, "
                f"received {entry.version}."
            )

        expected_previous_hash = (
            previous.scenario_sha256
            if previous is not None
            else None
        )

        if entry.previous_version_sha256 != expected_previous_hash:
            raise ValueError(
                f"Previous-version hash mismatch for {key}."
            )

    updated_entries = [*existing_entries, *entries]

    # Validate the complete history before modifying the ledger.
    validate_scenario_history(updated_entries)

    destination.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = None

    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=destination.parent,
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

            for entry in updated_entries:
                temporary_file.write(entry.model_dump_json())
                temporary_file.write("\n")

            temporary_file.flush()
            fsync(temporary_file.fileno())

        replace(temporary_path, destination)

    finally:
        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()

