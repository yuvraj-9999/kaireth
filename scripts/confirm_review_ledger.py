
import json
from collections import Counter
from pathlib import Path

from kaireth.data.review import (
    confirm_review_entries,
    load_review_ledger,
    write_review_ledger,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CANDIDATE_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "review"
    / "synth_ethics_candidates.jsonl"
)

LEDGER_PATH = (
    PROJECT_ROOT
    / "data"
    / "review"
    / "review_decisions.jsonl"
)

EXPECTED_RECORDS = 20

EXPECTED_RECOMMENDATIONS = Counter({
    "needs_revision": 15,
    "reject": 5,
})


def load_candidate_ids(path: Path) -> set[str]:
    """Load and validate all candidate IDs."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Candidate dataset not found: {path}"
        )

    ids = set()

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            record = json.loads(line)
            example_id = record.get("id")

            if not isinstance(example_id, str) or not example_id.strip():
                raise ValueError(
                    f"Invalid candidate ID at line {line_number}."
                )

            if example_id in ids:
                raise ValueError(
                    f"Duplicate candidate ID: {example_id}"
                )

            ids.add(example_id)

    return ids


def main() -> None:
    print("\nKAIRETH — BATCH REVIEW CONFIRMATION\n")

    if not LEDGER_PATH.is_file():
        raise FileNotFoundError(
            f"Review ledger not found: {LEDGER_PATH}"
        )

    # Load all existing pending decisions.
    entries = load_review_ledger(LEDGER_PATH)

    if len(entries) != EXPECTED_RECORDS:
        raise ValueError(
            f"Expected {EXPECTED_RECORDS} records, "
            f"found {len(entries)}."
        )

    recommendations = Counter(
        entry.recommended_decision for entry in entries
    )

    if recommendations != EXPECTED_RECOMMENDATIONS:
        raise ValueError(
            f"Unexpected recommendation distribution: "
            f"{recommendations}"
        )

    # Verify that every ledger ID belongs to a real candidate.
    candidate_ids = load_candidate_ids(CANDIDATE_PATH)
    ledger_ids = {entry.example_id for entry in entries}

    if candidate_ids != ledger_ids:
        raise ValueError(
            "Candidate and review-ledger IDs do not match.\n"
            f"Missing reviews: {sorted(candidate_ids - ledger_ids)}\n"
            f"Unknown reviews: {sorted(ledger_ids - candidate_ids)}"
        )

    # Confirm every decision using the user's batch confirmation.
    confirmed_entries = confirm_review_entries(
        entries,
        reviewer="user",
    )

    # Atomically persist the confirmed records.
    write_review_ledger(
        LEDGER_PATH,
        confirmed_entries,
    )

    # Read the file again to verify persistence.
    verified_entries = load_review_ledger(LEDGER_PATH)

    if len(verified_entries) != EXPECTED_RECORDS:
        raise RuntimeError("Post-write record count verification failed.")

    if not all(
        entry.status == "confirmed"
        for entry in verified_entries
    ):
        raise RuntimeError("Some review records remain unconfirmed.")

    final_counts = Counter(
        entry.confirmed_decision
        for entry in verified_entries
    )

    print(f"Candidate IDs verified: {len(candidate_ids)}")
    print(f"Confirmed records: {len(verified_entries)}")
    print(f"Approved: {final_counts['approved']}")
    print(f"Needs revision: {final_counts['needs_revision']}")
    print(f"Rejected: {final_counts['rejected']}")
    print(f"\nLedger updated: {LEDGER_PATH}")
    print("\nBatch confirmation successful!\n")


if __name__ == "__main__":
    main()
