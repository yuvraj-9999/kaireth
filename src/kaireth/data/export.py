
import hashlib
import json
import os

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TextIO

from kaireth.data.schemas import TrainingExample
from kaireth.data.splitting import DatasetPartitions
from kaireth.data.validation import validate_training_example
from kaireth.data.scenario_catalog import (
    load_scenario_catalog,
    validate_original_scenario_training_split,
)

@dataclass(frozen=True)
class ExportSummary:
    """Paths and record counts produced by dataset export."""

    train_path: Path
    validation_path: Path
    manifest_path: Path
    train_count: int
    validation_count: int


def atomic_write(
    path: str | Path,
    writer: Callable[[TextIO], None],
) -> None:
    """
    Atomically write a text file using a temporary file in the
    destination directory.

    The destination is replaced only after writing and flushing
    the temporary file successfully.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path: Path | None = None

    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)

            writer(handle)

            handle.flush()
            os.fsync(handle.fileno())

        os.replace(temporary_path, path)
        temporary_path = None

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def sha256_file(path: str | Path) -> str:
    """Calculate the SHA-256 checksum of a file."""
    path = Path(path)
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


# Retain the previous private helper names for compatibility.
_atomic_write = atomic_write
_sha256_file = sha256_file


def _check_export_eligibility(
    example: TrainingExample,
    allow_pending_review: bool,
) -> None:
    """Check whether an example may be exported."""

    report = validate_training_example(example)

    if not report.is_valid:
        details = [
            f"{issue.code}: {issue.message}"
            for issue in report.errors
        ]

        raise ValueError(
            f"Example '{example.id}' has validation errors: {details}"
        )

    if report.training_eligible:
        return

    if (
        allow_pending_review
        and example.metadata.review_status == "pending"
    ):
        other_warnings = [
            issue.code
            for issue in report.warnings
            if issue.code != "example_not_approved"
        ]

        if not other_warnings:
            return

    warning_details = [
        f"{issue.code}: {issue.message}"
        for issue in report.warnings
    ]

    raise ValueError(
        f"Example '{example.id}' is not eligible for this export. "
        f"Findings: {warning_details}"
    )



def export_jsonl(
    examples: Sequence[TrainingExample],
    output_path: str | Path,
    *,
    allow_pending_review: bool = False,
    scenario_catalog_path: str | Path | None = None,
) -> int:
    """
    Export examples as one JSON object per line.

    Kaireth original-scenario records require a registered
    scenario catalogue and must belong to training scenarios.

    By default, every record must be training-eligible.

    allow_pending_review=True permits structurally valid,
    genuinely pending examples to be exported for human review.
    """

    if not examples:
        raise ValueError("Cannot export an empty dataset.")

    path = Path(output_path)

    if path.suffix.lower() != ".jsonl":
        raise ValueError("Output file must have a .jsonl extension.")

    seen_ids: set[str] = set()

    for example in examples:
        if example.id in seen_ids:
            raise ValueError(
                f"Duplicate example ID: {example.id}"
            )

        seen_ids.add(example.id)

        _check_export_eligibility(
            example,
            allow_pending_review=allow_pending_review,
        )

    # Enforce registered scenario splits for original Kaireth records.
    contains_original_scenarios = any(
        example.metadata.source == "kaireth"
        and example.metadata.source_subset == "original_scenarios"
        for example in examples
    )

    if contains_original_scenarios:
        if scenario_catalog_path is None:
            raise ValueError(
                "A scenario catalogue path is required when "
                "exporting Kaireth original-scenario records."
            )

        catalog_entries = load_scenario_catalog(
            scenario_catalog_path
        )

        validate_original_scenario_training_split(
            examples,
            catalog_entries,
        )

    def write_records(handle: TextIO) -> None:
        for example in examples:
            payload = example.model_dump(mode="json")

            handle.write(
                json.dumps(
                    payload,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
            )
            handle.write("\n")

    atomic_write(path, write_records)

    return len(examples)


def export_partitions(
    partitions: DatasetPartitions,
    output_dir: str | Path,
    *,
    seed: int,
    validation_fraction: float,
    source_dataset: str,
    scenario_catalog_path: str | Path | None = None,
) -> ExportSummary:
    """
    Export approved training and validation partitions.

    Creates:
        train.jsonl
        validation.jsonl
        manifest.json
    """

    if not partitions.train or not partitions.validation:
        raise ValueError(
            "Both training and validation partitions must be non-empty."
        )

    if not 0 < validation_fraction < 1:
        raise ValueError(
            "validation_fraction must be greater than 0 "
            "and less than 1."
        )

    train_scenarios = {
        example.metadata.scenario_id
        for example in partitions.train
    }

    validation_scenarios = {
        example.metadata.scenario_id
        for example in partitions.validation
    }

    if train_scenarios & validation_scenarios:
        raise ValueError(
            "Scenario leakage detected during export."
        )

    if train_scenarios != set(partitions.train_scenario_ids):
        raise ValueError(
            "Training scenario IDs do not match the partition contents."
        )

    if validation_scenarios != set(partitions.validation_scenario_ids):
        raise ValueError(
            "Validation scenario IDs do not match the partition contents."
        )

    # Validate original Kaireth scenarios across BOTH partitions
    # before writing either output file.
    all_examples = (
        *partitions.train,
        *partitions.validation,
    )

    contains_original_scenarios = any(
        example.metadata.source == "kaireth"
        and example.metadata.source_subset == "original_scenarios"
        for example in all_examples
    )

    if contains_original_scenarios:
        if scenario_catalog_path is None:
            raise ValueError(
                "A scenario catalogue path is required when "
                "exporting Kaireth original-scenario records."
            )

        catalog_entries = load_scenario_catalog(
            scenario_catalog_path
        )

        validate_original_scenario_training_split(
            all_examples,
            catalog_entries,
        )

    for example in (*partitions.train, *partitions.validation):
        _check_export_eligibility(
            example,
            allow_pending_review=False,
        )

    output_directory = Path(output_dir)

    train_path = output_directory / "train.jsonl"
    validation_path = output_directory / "validation.jsonl"
    manifest_path = output_directory / "manifest.json"

    train_count = export_jsonl(
        partitions.train,
        train_path,
        scenario_catalog_path=scenario_catalog_path,
    )

    validation_count = export_jsonl(
        partitions.validation,
        validation_path,
        scenario_catalog_path=scenario_catalog_path
    )

    manifest = {
        "format": "kaireth-conversational-jsonl-v1",
        "source_dataset": source_dataset,
        "split_strategy": "scenario-sha256",
        "seed": seed,
        "validation_fraction": validation_fraction,
        "partitions": {
            "train": {
                "file": train_path.name,
                "example_count": train_count,
                "scenario_count": len(train_scenarios),
                "sha256": sha256_file(train_path),
            },
            "validation": {
                "file": validation_path.name,
                "example_count": validation_count,
                "scenario_count": len(validation_scenarios),
                "sha256": sha256_file(validation_path),
            },
        },
    }

    def write_manifest(handle: TextIO) -> None:
        json.dump(
            manifest,
            handle,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        handle.write("\n")

    atomic_write(manifest_path, write_manifest)

    return ExportSummary(
        train_path=train_path,
        validation_path=validation_path,
        manifest_path=manifest_path,
        train_count=train_count,
        validation_count=validation_count,
    )
