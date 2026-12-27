
import argparse
import json
from collections import Counter
from pathlib import Path

from kaireth.data.review import (
    ConfirmedDecision,
    confirm_review_entries,
    load_review_ledger,
    write_review_ledger,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CANDIDATE_PATH = (
    PROJECT_ROOT / "outputs/review/day7_scenario_candidates.jsonl"
)

DEFAULT_LEDGER_PATH = (
    PROJECT_ROOT / "data/review/review_decisions.jsonl"
)

EXPECTED_SCENARIO_RECORDS = 15

VALID_DECISIONS = {
    "approved",
    "needs_revision",
    "rejected",
}


def load_scenario_candidate_ids(
    path: Path,
    scenario_id: str,
) -> set[str]:
    """Load candidate IDs belonging to exactly one scenario."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Candidate dataset not found: {path}"
        )

    all_ids = set()
    selected_ids = set()

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid candidate JSON at line {line_number}."
                ) from exc

            example_id = record.get("id")
            metadata = record.get("metadata")

            if (
                not isinstance(example_id, str)
                or not example_id.strip()
            ):
                raise ValueError(
                    f"Invalid candidate ID at line {line_number}."
                )

            if example_id in all_ids:
                raise ValueError(
                    f"Duplicate candidate ID: {example_id}"
                )

            all_ids.add(example_id)

            if not isinstance(metadata, dict):
                raise ValueError(
                    f"Invalid metadata at line {line_number}."
                )

            if metadata.get("scenario_id") == scenario_id:
                selected_ids.add(example_id)

    if len(selected_ids) != EXPECTED_SCENARIO_RECORDS:
        raise ValueError(
            f"Expected {EXPECTED_SCENARIO_RECORDS} candidates "
            f"for {scenario_id}, found {len(selected_ids)}."
        )

    return selected_ids


def parse_assignments(
    values: list[str],
    argument_name: str,
) -> dict[str, str]:
    """Parse repeated EXAMPLE_ID=VALUE CLI arguments."""

    assignments = {}

    for value in values:
        if "=" not in value:
            raise ValueError(
                f"Invalid {argument_name}: {value}. "
                "Expected EXAMPLE_ID=VALUE."
            )

        example_id, assigned_value = value.split("=", 1)

        example_id = example_id.strip()
        assigned_value = assigned_value.strip()

        if not example_id or not assigned_value:
            raise ValueError(
                f"Empty ID or value in {argument_name}: {value}"
            )

        if example_id in assignments:
            raise ValueError(
                f"Duplicate {argument_name} for {example_id}."
            )

        assignments[example_id] = assigned_value

    return assignments


def confirm_scenario(
    entries,
    candidate_ids: set[str],
    decisions: dict[str, ConfirmedDecision],
    override_reasons: dict[str, str],
    reviewer: str,
):
    """Confirm pending entries while preserving existing confirmations."""

    ledger_by_id = {
        entry.example_id: entry
        for entry in entries
    }

    ledger_ids = set(ledger_by_id)

    missing_reviews = candidate_ids - ledger_ids

    if missing_reviews:
        raise ValueError(
            f"Missing ledger entries: {sorted(missing_reviews)}"
        )

    if set(decisions) != candidate_ids:
        raise ValueError(
            "Explicit decisions must cover exactly the selected "
            "scenario IDs. "
            f"Missing: {sorted(candidate_ids - set(decisions))}; "
            f"unknown: {sorted(set(decisions) - candidate_ids)}"
        )

    invalid_decisions = {
        example_id: decision
        for example_id, decision in decisions.items()
        if decision not in VALID_DECISIONS
    }

    if invalid_decisions:
        raise ValueError(
            f"Invalid confirmed decisions: {invalid_decisions}"
        )

    if not set(override_reasons).issubset(candidate_ids):
        raise ValueError(
            "Override reasons contain IDs outside the selected scenario."
        )

    selected_entries = [
        ledger_by_id[example_id]
        for example_id in candidate_ids
    ]

    pending_entries = [
        entry
        for entry in selected_entries
        if entry.status == "awaiting_human_confirmation"
    ]

    existing_confirmed = [
        entry
        for entry in selected_entries
        if entry.status == "confirmed"
    ]

    # Existing decisions must agree with the supplied decisions.
    for entry in existing_confirmed:
        requested = decisions[entry.example_id]

        if entry.confirmed_decision != requested:
            raise ValueError(
                f"Existing confirmation mismatch for "
                f"'{entry.example_id}': "
                f"ledger={entry.confirmed_decision}, "
                f"requested={requested}."
            )

    invalid_statuses = [
        entry.example_id
        for entry in selected_entries
        if entry.status not in {
            "awaiting_human_confirmation",
            "confirmed",
        }
    ]

    if invalid_statuses:
        raise ValueError(
            f"Unsupported review statuses: {invalid_statuses}"
        )

    # Only pending records are passed to the confirmation function.
    pending_decisions = {
        example_id: decision
        for example_id, decision in decisions.items()
        if example_id in {
            entry.example_id for entry in pending_entries
        }
    }

    pending_override_reasons = {
        example_id: reason
        for example_id, reason in override_reasons.items()
        if example_id in pending_decisions
    }

    newly_confirmed = []

    if pending_entries:
        newly_confirmed = confirm_review_entries(
            pending_entries,
            reviewer=reviewer,
            decisions=pending_decisions,
            override_reasons=pending_override_reasons,
        )

    confirmed_by_id = {
        entry.example_id: entry
        for entry in newly_confirmed
    }

    # Preserve existing confirmations and all unrelated records.
    merged_entries = [
        confirmed_by_id.get(entry.example_id, entry)
        for entry in entries
    ]

    final_selected = [
        next(
            entry
            for entry in merged_entries
            if entry.example_id == example_id
        )
        for example_id in candidate_ids
    ]

    return merged_entries, final_selected, newly_confirmed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Confirm human review decisions for one scenario."
    )

    parser.add_argument(
        "--scenario-id",
        required=True,
        help="Scenario ID, e.g. SE-02226.",
    )

    parser.add_argument(
        "--candidate-path",
        type=Path,
        default=DEFAULT_CANDIDATE_PATH,
    )

    parser.add_argument(
        "--ledger-path",
        type=Path,
        default=DEFAULT_LEDGER_PATH,
    )

    parser.add_argument(
        "--decision",
        action="append",
        default=[],
        metavar="EXAMPLE_ID=DECISION",
        help="Explicit human decision. Repeat for every selected record.",
    )

    parser.add_argument(
        "--override-reason",
        action="append",
        default=[],
        metavar="EXAMPLE_ID=REASON",
    )

    parser.add_argument(
        "--reviewer",
        default="user",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and preview without writing the ledger.",
    )

    args = parser.parse_args()

    decisions = parse_assignments(
        args.decision,
        "--decision",
    )

    override_reasons = parse_assignments(
        args.override_reason,
        "--override-reason",
    )

    candidate_ids = load_scenario_candidate_ids(
        args.candidate_path,
        args.scenario_id,
    )

    entries = load_review_ledger(args.ledger_path)

    original_count = len(entries)

    merged_entries, selected_entries, newly_confirmed = (
        confirm_scenario(
            entries=entries,
            candidate_ids=candidate_ids,
            decisions=decisions,
            override_reasons=override_reasons,
            reviewer=args.reviewer,
        )
    )

    decision_counts = Counter(
        entry.confirmed_decision
        for entry in selected_entries
    )

    print("\nKAIRETH — SCENARIO REVIEW CONFIRMATION\n")
    print(f"Scenario: {args.scenario_id}")
    print(f"Candidate records: {len(candidate_ids)}")
    print(f"Already confirmed: {len(selected_entries) - len(newly_confirmed)}")
    print(f"Newly confirmed: {len(newly_confirmed)}")
    print(f"Approved: {decision_counts['approved']}")
    print(f"Needs revision: {decision_counts['needs_revision']}")
    print(f"Rejected: {decision_counts['rejected']}")
    print(f"Overrides: {len(override_reasons)}")

    if args.dry_run:
        print("\nDRY RUN: no files were modified.")
        return

    write_review_ledger(
        args.ledger_path,
        merged_entries,
    )

    # Verify the persisted ledger.
    verified_entries = load_review_ledger(args.ledger_path)

    if len(verified_entries) != original_count:
        raise RuntimeError(
            "Ledger record count changed unexpectedly."
        )

    verified_by_id = {
        entry.example_id: entry
        for entry in verified_entries
    }

    original_by_id = {
        entry.example_id: entry
        for entry in entries
    }

    for example_id, original in original_by_id.items():
        verified = verified_by_id.get(example_id)

        if verified is None:
            raise RuntimeError(
                f"Ledger record disappeared: {example_id}"
            )

        if example_id in candidate_ids:
            expected = next(
                entry
                for entry in merged_entries
                if entry.example_id == example_id
            )

            if verified != expected:
                raise RuntimeError(
                    f"Selected record verification failed: {example_id}"
                )

        elif verified != original:
            raise RuntimeError(
                f"Unselected record changed: {example_id}"
            )

    print(f"\nLedger verified: {len(verified_entries)} records")
    print(f"Ledger updated: {args.ledger_path}")
    print("\nScenario confirmation successful!\n")


if __name__ == "__main__":
    main()
