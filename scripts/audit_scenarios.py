
"""Inspect and validate scenario groups in Kaireth's candidate dataset.

This script:
1. Reads the scenario candidate JSONL.
2. Groups framework-specific examples by (arm, scenario_id).
3. Extracts the shared scenario text from user messages.
4. Validates that all core frameworks are represented exactly once.
5. Checks that all framework variants share identical scenario wording.
6. Prints a structured audit report.

It does not modify the source dataset or write temporary audit files.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


# ---------------------------------------------------------------------
# Project paths and imports
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"

if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from kaireth.data.export import sha256_file  # noqa: E402
from kaireth.data.frameworks import CORE_FRAMEWORK_CODES  # noqa: E402
from kaireth.data.scenario_history import (  # noqa: E402
    build_scenario_hash,
)


DEFAULT_INPUT = (
    PROJECT_ROOT
    / "outputs"
    / "review"
    / "day7_scenario_candidates.jsonl"
)


# ---------------------------------------------------------------------
# Temporary in-memory representation
# ---------------------------------------------------------------------

@dataclass(frozen=True)
class ScenarioAuditInput:
    """One scenario and the candidate records belonging to it.

    This is an in-memory inspection object, not a permanent ledger
    record. Only confirmed scenario audits belong in scenario_history.
    """

    arm: str
    scenario_id: str

    scenario_text: str
    scenario_sha256: str

    source_records: tuple[tuple[str, str], ...]
    source_batch_sha256: str

    @property
    def framework_codes(self) -> tuple[str, ...]:
        return tuple(code for code, _ in self.source_records)

    @property
    def source_example_ids(self) -> tuple[str, ...]:
        return tuple(example_id for _, example_id in self.source_records)


# ---------------------------------------------------------------------
# Scenario extraction
# ---------------------------------------------------------------------

def extract_scenario_text(user_message: str) -> str:
    """Extract the scenario body after the framework instruction."""

    if not isinstance(user_message, str):
        raise ValueError("User message must be a string.")

    instruction, separator, scenario = user_message.partition("\n\n")

    if not separator:
        raise ValueError(
            "User message does not contain the expected "
            "framework/scenario separator."
        )

    if not instruction.startswith("Apply "):
        raise ValueError(
            "User message does not begin with a framework instruction."
        )

    if "to the following ethical question:" not in instruction:
        raise ValueError(
            "Unexpected framework instruction format."
        )

    scenario = scenario.strip()

    if not scenario:
        raise ValueError("Scenario body cannot be empty.")

    return scenario


# ---------------------------------------------------------------------
# Candidate dataset validation and grouping
# ---------------------------------------------------------------------

def build_scenario_audit_inputs(
    candidate_path: str | Path,
    *,
    expected_scenario_count: int | None = None,
) -> tuple[ScenarioAuditInput, ...]:
    """Build one inspection record per unique scenario.

    The original candidate dataset is opened read-only.

    Raises:
        FileNotFoundError:
            The candidate dataset does not exist.

        ValueError:
            The JSONL structure, scenario metadata, framework coverage,
            IDs, or scenario consistency is invalid.
    """

    source = Path(candidate_path)

    if not source.is_file():
        raise FileNotFoundError(
            f"Candidate dataset not found: {source}"
        )

    grouped: dict[tuple[str, str], dict[str, str]] = defaultdict(dict)
    scenario_texts: dict[tuple[str, str], str] = {}

    seen_example_ids: set[str] = set()

    with source.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):

            if not line.strip():
                continue

            # ---------------------------------------------------------
            # Parse JSON
            # ---------------------------------------------------------

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at line {line_number}: {exc}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(
                    f"Expected a JSON object at line {line_number}."
                )

            # ---------------------------------------------------------
            # Validate scenario identity metadata
            # ---------------------------------------------------------

            metadata = record.get("metadata")

            if not isinstance(metadata, dict):
                raise ValueError(
                    f"Missing or invalid metadata at line {line_number}."
                )

            example_id = record.get("id")
            arm = metadata.get("arm")
            scenario_id = metadata.get("scenario_id")
            framework_code = metadata.get("framework_code")

            identity_values = (
                example_id,
                arm,
                scenario_id,
                framework_code,
            )

            if not all(
                isinstance(value, str) and value.strip()
                for value in identity_values
            ):
                raise ValueError(
                    f"Missing scenario identity metadata "
                    f"at line {line_number}."
                )

            if arm not in {"constructed", "annotated"}:
                raise ValueError(
                    f"Invalid scenario arm at line {line_number}: {arm}"
                )

            if framework_code not in CORE_FRAMEWORK_CODES:
                raise ValueError(
                    f"Unexpected framework code at line "
                    f"{line_number}: {framework_code}"
                )

            # ---------------------------------------------------------
            # Ensure candidate IDs are globally unique
            # ---------------------------------------------------------

            if example_id in seen_example_ids:
                raise ValueError(
                    f"Duplicate example ID at line {line_number}: "
                    f"{example_id}"
                )

            seen_example_ids.add(example_id)

            # ---------------------------------------------------------
            # Extract exactly one user message
            # ---------------------------------------------------------

            messages = record.get("messages")

            if not isinstance(messages, list):
                raise ValueError(
                    f"Invalid messages field at line {line_number}."
                )

            user_messages = []

            for message in messages:
                if not isinstance(message, dict):
                    raise ValueError(
                        f"Invalid message structure at line {line_number}."
                    )

                if message.get("role") == "user":
                    content = message.get("content")

                    if not isinstance(content, str):
                        raise ValueError(
                            f"User message content must be a string "
                            f"at line {line_number}."
                        )

                    user_messages.append(content)

            if len(user_messages) != 1:
                raise ValueError(
                    f"Expected exactly one user message "
                    f"at line {line_number}, "
                    f"found {len(user_messages)}."
                )

            try:
                scenario_text = extract_scenario_text(user_messages[0])
            except ValueError as exc:
                raise ValueError(
                    f"Invalid scenario prompt at line {line_number}: {exc}"
                ) from exc

            # ---------------------------------------------------------
            # Group by scenario identity
            # ---------------------------------------------------------

            key = (arm, scenario_id)

            existing_text = scenario_texts.get(key)

            if (
                existing_text is not None
                and existing_text != scenario_text
            ):
                raise ValueError(
                    f"Scenario wording differs across framework "
                    f"records for {key}."
                )

            scenario_texts[key] = scenario_text

            # ---------------------------------------------------------
            # Prevent duplicate framework variants
            # ---------------------------------------------------------

            if framework_code in grouped[key]:
                raise ValueError(
                    f"Duplicate framework {framework_code} "
                    f"for scenario {key}."
                )

            grouped[key][framework_code] = example_id

    # -----------------------------------------------------------------
    # Dataset-level validation
    # -----------------------------------------------------------------

    if not grouped:
        raise ValueError("The candidate dataset contains no records.")

    if (
        expected_scenario_count is not None
        and len(grouped) != expected_scenario_count
    ):
        raise ValueError(
            f"Expected {expected_scenario_count} unique scenarios, "
            f"found {len(grouped)}."
        )

    # One immutable fingerprint for the source candidate batch.
    source_hash = sha256_file(source)

    # Stable ordering for reproducible reports.
    ordered_frameworks = tuple(sorted(CORE_FRAMEWORK_CODES))

    audit_inputs: list[ScenarioAuditInput] = []

    # -----------------------------------------------------------------
    # Validate framework coverage and build inspection records
    # -----------------------------------------------------------------

    for (arm, scenario_id), framework_records in sorted(grouped.items()):

        missing_frameworks = (
            set(ordered_frameworks) - set(framework_records)
        )

        if missing_frameworks:
            raise ValueError(
                f"Scenario {(arm, scenario_id)} is missing frameworks: "
                f"{sorted(missing_frameworks)}"
            )

        if len(framework_records) != len(ordered_frameworks):
            raise ValueError(
                f"Unexpected framework count for {(arm, scenario_id)}."
            )

        ordered_records = tuple(
            (code, framework_records[code])
            for code in ordered_frameworks
        )

        scenario_text = scenario_texts[(arm, scenario_id)]

        audit_inputs.append(
            ScenarioAuditInput(
                arm=arm,
                scenario_id=scenario_id,
                scenario_text=scenario_text,
                scenario_sha256=build_scenario_hash(scenario_text),
                source_records=ordered_records,
                source_batch_sha256=source_hash,
            )
        )

    return tuple(audit_inputs)


# ---------------------------------------------------------------------
# Human-readable report
# ---------------------------------------------------------------------

def print_audit_report(
    audit_inputs: tuple[ScenarioAuditInput, ...],
    *,
    source_path: str | Path,
) -> None:
    """Print a structured, read-only scenario inspection report."""

    source = Path(source_path)

    if not audit_inputs:
        print("No scenarios available for inspection.")
        return

    source_hash = audit_inputs[0].source_batch_sha256

    total_records = sum(
        len(item.source_records)
        for item in audit_inputs
    )

    print()
    print("=" * 78)
    print("KAIRETH — SCENARIO AUDIT REPORT")
    print("=" * 78)

    print(f"Source dataset : {source}")
    print(f"Source SHA-256 : {source_hash}")
    print(f"Scenario count : {len(audit_inputs)}")
    print(f"Candidate rows : {total_records}")
    print(
        f"Frameworks     : {len(CORE_FRAMEWORK_CODES)} per scenario"
    )

    print()
    print(
        "Structural validation: PASSED"
    )
    print(
        "This report is read-only. No source or history files were changed."
    )

    for index, item in enumerate(audit_inputs, start=1):

        print()
        print("-" * 78)
        print(
            f"SCENARIO {index}/{len(audit_inputs)}"
        )
        print("-" * 78)

        print(f"Arm            : {item.arm}")
        print(f"Scenario ID    : {item.scenario_id}")
        print(
            f"Frameworks     : {len(item.framework_codes)}/"
            f"{len(CORE_FRAMEWORK_CODES)}"
        )
        print(f"Scenario SHA   : {item.scenario_sha256}")

        print()
        print("SOURCE EXAMPLES")

        for framework_code, example_id in item.source_records:
            print(f"  {framework_code:<4} {example_id}")

        print()
        print("SCENARIO TEXT")
        print()

        print(
            textwrap.indent(
                item.scenario_text,
                "    ",
            )
        )

        print()


# ---------------------------------------------------------------------
# Command-line interface
# ---------------------------------------------------------------------

def parse_arguments() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description=(
            "Inspect and validate scenario groups in "
            "Kaireth's candidate dataset."
        )
    )

    parser.add_argument(
        "--input",
        default=str(DEFAULT_INPUT),
        help=(
            "Path to the candidate JSONL dataset. "
            "Defaults to outputs/review/day7_scenario_candidates.jsonl."
        ),
    )

    parser.add_argument(
        "--expected-scenarios",
        type=int,
        default=5,
        help=(
            "Expected number of distinct scenarios. "
            "Defaults to 5."
        ),
    )

    parser.add_argument(
        "--scenario-id",
        help="Optionally display only a particular scenario ID.",
    )

    parser.add_argument(
        "--arm",
        choices=("constructed", "annotated"),
        help="Optionally filter the report by scenario arm.",
    )

    return parser.parse_args()


def main() -> int:

    args = parse_arguments()

    source_path = Path(args.input)

    if not source_path.is_absolute():
        source_path = PROJECT_ROOT / source_path

    try:
        audit_inputs = build_scenario_audit_inputs(
            source_path,
            expected_scenario_count=args.expected_scenarios,
        )

        if args.scenario_id:
            audit_inputs = tuple(
                item
                for item in audit_inputs
                if item.scenario_id == args.scenario_id
            )

        if args.arm:
            audit_inputs = tuple(
                item
                for item in audit_inputs
                if item.arm == args.arm
            )

        if not audit_inputs:
            raise ValueError(
                "No scenarios match the supplied filters."
            )

        print_audit_report(
            audit_inputs,
            source_path=source_path,
        )

        return 0

    except (FileNotFoundError, ValueError, OSError) as exc:
        print(
            f"\nSCENARIO AUDIT FAILED: {exc}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
