from datetime import datetime
from hashlib import sha256
from os import fsync, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


ScenarioSplit = Literal["train", "evaluation"]


def build_scenario_hash(scenario_text: str) -> str:
    """Fingerprint the exact scenario text."""
    return sha256(scenario_text.encode("utf-8")).hexdigest()


class OriginalScenario(BaseModel):
    """An approved, immutable version of an original Kaireth scenario."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scenario_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    domain: str = Field(min_length=1)

    scenario_text: str = Field(min_length=1)
    scenario_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")

    version: int = Field(ge=1)
    previous_version_sha256: str | None = Field(
        default=None,
        pattern=r"^[a-f0-9]{64}$",
    )

    split: ScenarioSplit

    source: Literal["kaireth"] = "kaireth"
    source_subset: Literal["original_scenarios"] = "original_scenarios"
    source_license: Literal["CC-BY-4.0"] = "CC-BY-4.0"

    authored_by: str = Field(min_length=1)
    created_at: datetime

    approved_by: str = Field(min_length=1)
    approved_at: datetime

    @model_validator(mode="after")
    def validate_entry(self):
        for field_name in (
            "scenario_id",
            "title",
            "domain",
            "scenario_text",
            "authored_by",
            "approved_by",
        ):
            if not getattr(self, field_name).strip():
                raise ValueError(f"{field_name} cannot be blank.")

        expected_hash = build_scenario_hash(self.scenario_text)

        if self.scenario_sha256 != expected_hash:
            raise ValueError("Scenario SHA-256 does not match its text.")

        if self.version == 1 and self.previous_version_sha256 is not None:
            raise ValueError("Version 1 cannot have a previous-version hash.")

        if self.version > 1 and self.previous_version_sha256 is None:
            raise ValueError("Revised scenarios require a previous-version hash.")

        for field_name in ("created_at", "approved_at"):
            timestamp = getattr(self, field_name)
            if timestamp.tzinfo is None or timestamp.utcoffset() is None:
                raise ValueError(f"{field_name} must be timezone-aware.")

        if self.approved_at < self.created_at:
            raise ValueError("Approval cannot precede scenario creation.")

        return self


def validate_scenario_catalog(
    entries: list[OriginalScenario],
) -> None:
    """Validate unique scenario versions and their hash chains."""

    grouped: dict[str, list[OriginalScenario]] = {}
    seen: set[tuple[str, int]] = set()

    for entry in entries:
        key = (entry.scenario_id, entry.version)

        if key in seen:
            raise ValueError(f"Duplicate scenario version: {key}")

        seen.add(key)
        grouped.setdefault(entry.scenario_id, []).append(entry)

    for scenario_id, versions in grouped.items():
        ordered = sorted(versions, key=lambda item: item.version)

        actual = [entry.version for entry in ordered]
        expected = list(range(1, len(ordered) + 1))

        if actual != expected:
            raise ValueError(
                f"Non-sequential versions for {scenario_id}: {actual}"
            )

        original_split = ordered[0].split

        for previous, current in zip(ordered, ordered[1:]):
            if current.split != original_split:
                raise ValueError(
                    f"Scenario split cannot change across versions "
                    f"for {scenario_id}."
                )

            if current.previous_version_sha256 != previous.scenario_sha256:
                raise ValueError(
                    f"Broken version chain for {scenario_id}."
                )

            if current.scenario_sha256 == previous.scenario_sha256:
                raise ValueError(
                    f"Scenario version {current.version} for {scenario_id} "
                    f"does not contain any text changes."
                )

            if current.approved_at < previous.approved_at:
                raise ValueError(
                    f"Approval timestamps cannot move backwards "
                    f"for {scenario_id}."
                )

def load_scenario_catalog(
    input_path: str | Path,
) -> list[OriginalScenario]:
    """Load and validate the approved scenario catalogue."""

    source = Path(input_path)
    entries = []

    with source.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                entries.append(OriginalScenario.model_validate_json(line))
            except Exception as exc:
                raise ValueError(
                    f"Invalid scenario catalogue record at line {line_number}."
                ) from exc

    validate_scenario_catalog(entries)
    return entries


def append_scenario_catalog_entry(
    output_path: str | Path,
    entry: OriginalScenario,
) -> None:
    """Atomically append one approved scenario version."""

    destination = Path(output_path)

    existing = (
        load_scenario_catalog(destination)
        if destination.exists()
        else []
    )

    matching = [
        item for item in existing
        if item.scenario_id == entry.scenario_id
    ]

    latest = max(matching, key=lambda item: item.version) if matching else None

    expected_version = latest.version + 1 if latest else 1
    expected_previous_hash = latest.scenario_sha256 if latest else None

    if entry.version != expected_version:
        raise ValueError(
            f"Expected version {expected_version}, received {entry.version}."
        )

    if entry.previous_version_sha256 != expected_previous_hash:
        raise ValueError("Previous-version hash mismatch.")

    updated = [*existing, entry]
    validate_scenario_catalog(updated)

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

            for item in updated:
                temporary_file.write(item.model_dump_json())
                temporary_file.write("\n")

            temporary_file.flush()
            fsync(temporary_file.fileno())

        replace(temporary_path, destination)

    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def validate_original_scenario_training_split(
    examples,
    catalog_entries: list[OriginalScenario],
) -> None:
    """
    Ensure Kaireth original-scenario examples belong exclusively
    to registered training scenarios.

    The latest catalogue version is authoritative.
    Synth-Ethics and other sources are unaffected.
    """

    latest_entries: dict[str, OriginalScenario] = {}

    for entry in catalog_entries:
        current = latest_entries.get(entry.scenario_id)

        if current is None or entry.version > current.version:
            latest_entries[entry.scenario_id] = entry

    for example in examples:
        metadata = example.metadata

        # This guard applies only to original Kaireth scenarios.
        if (
            metadata.source != "kaireth"
            or metadata.source_subset != "original_scenarios"
        ):
            continue

        scenario_id = metadata.scenario_id
        catalog_entry = latest_entries.get(scenario_id)

        if catalog_entry is None:
            raise ValueError(
                f"Original Kaireth scenario '{scenario_id}' "
                "is missing from the registered scenario catalogue."
            )

        if catalog_entry.split != "train":
            raise ValueError(
                f"Original Kaireth scenario '{scenario_id}' "
                f"is registered as '{catalog_entry.split}' and "
                "cannot enter the training or validation dataset."
            )

        if metadata.source_split != "train":
            raise ValueError(
                f"Original Kaireth scenario '{scenario_id}' has "
                f"record split '{metadata.source_split}', but its "
                "registered training split requires 'train'."
            )
