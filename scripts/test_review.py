import tempfile
import unittest

from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from kaireth.data.review import (
    CriterionScores,
    ReviewDecision,
    load_review_ledger,
    validate_unique_ids,
    write_review_ledger,
    confirm_review_entries,
)


def make_entry(
    example_id: str = "example-001",
    scores: tuple[int, int, int, int, int] = (2, 2, 2, 1, 1),
    **overrides,
) -> ReviewDecision:

    criterion_scores = CriterionScores(
        framework_fidelity=scores[0],
        conceptual_accuracy=scores[1],
        logical_coherence=scores[2],
        contextual_reasoning=scores[3],
        epistemic_humility=scores[4],
    )

    total = criterion_scores.total

    defaults = {
        "example_id": example_id,
        "scores": criterion_scores,
        "total_score": total,
        "recommended_decision": (
            "approve" if total >= 8
            else "needs_revision" if total >= 5
            else "reject"
        ),
        "rationale": "Test review rationale.",
    }

    defaults.update(overrides)

    return ReviewDecision(**defaults)


class TestReviewDecision(unittest.TestCase):

    def test_valid_approval_recommendation(self):
        entry = make_entry(scores=(2, 2, 2, 2, 2))
        self.assertEqual(entry.total_score, 10)
        self.assertEqual(entry.recommended_decision, "approve")

    def test_valid_revision_recommendation(self):
        entry = make_entry(scores=(1, 1, 1, 1, 1))
        self.assertEqual(entry.total_score, 5)
        self.assertEqual(
            entry.recommended_decision,
            "needs_revision",
        )

    def test_valid_rejection_recommendation(self):
        entry = make_entry(scores=(0, 1, 0, 1, 0))
        self.assertEqual(entry.total_score, 2)
        self.assertEqual(entry.recommended_decision, "reject")

    def test_rejects_incorrect_total(self):
        with self.assertRaises(ValidationError):
            make_entry(total_score=9)

    def test_rejects_out_of_range_score(self):
        with self.assertRaises(ValidationError):
            CriterionScores(
                framework_fidelity=3,
                conceptual_accuracy=2,
                logical_coherence=2,
                contextual_reasoning=2,
                epistemic_humility=1,
            )

    def test_rejects_inconsistent_recommendation(self):
        with self.assertRaises(ValidationError):
            make_entry(
                scores=(2, 2, 2, 2, 2),
                recommended_decision="reject",
            )

    def test_pending_entry_cannot_be_confirmed(self):
        with self.assertRaises(ValidationError):
            make_entry(
                confirmed_decision="approved",
            )

    def test_confirmed_entry_requires_reviewer(self):
        with self.assertRaises(ValidationError):
            make_entry(
                scores=(2, 2, 2, 2, 2),
                status="confirmed",
                confirmed_decision="approved",
                reviewed_at=datetime.now(timezone.utc),
            )

    def test_override_requires_explanation(self):
        with self.assertRaises(ValidationError):
            make_entry(
                scores=(2, 2, 2, 2, 2),
                status="confirmed",
                confirmed_decision="rejected",
                reviewer="human-reviewer",
                reviewed_at=datetime.now(timezone.utc),
            )

    def test_duplicate_ids_are_rejected(self):
        first = make_entry(example_id="same-id")
        second = make_entry(example_id="same-id")

        with self.assertRaises(ValueError):
            validate_unique_ids([first, second])

    def test_ledger_round_trip(self):
        entries = [
            make_entry(example_id="example-001"),
            make_entry(
                example_id="example-002",
                scores=(1, 1, 1, 1, 1),
            ),
        ]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "review_decisions.jsonl"

            write_review_ledger(path, entries)
            loaded = load_review_ledger(path)

            self.assertEqual(len(loaded), 2)
            self.assertEqual(
                loaded[0].example_id,
                "example-001",
            )
            self.assertEqual(
                loaded[1].recommended_decision,
                "needs_revision",
            )

    def test_batch_confirmation_preserves_decisions(self):
        entries = [
            make_entry("approve-001", (2, 2, 2, 2, 2)),
            make_entry("revise-001", (1, 1, 1, 1, 1)),
            make_entry("reject-001", (0, 1, 0, 1, 0)),
        ]

        confirmed = confirm_review_entries(
            entries,
            reviewer="user",
        )

        self.assertEqual(
            [e.confirmed_decision for e in confirmed],
            ["approved", "needs_revision", "rejected"],
        )

        self.assertTrue(
            all(e.status == "confirmed" for e in confirmed)
        )

        # Original objects remain unchanged.
        self.assertTrue(
            all(
                e.status == "awaiting_human_confirmation"
                for e in entries
            )
        )


    def test_batch_confirmation_rejects_reconfirmation(self):
        entries = [make_entry()]

        confirmed = confirm_review_entries(
            entries,
            reviewer="user",
        )

        with self.assertRaises(ValueError):
            confirm_review_entries(
                confirmed,
                reviewer="user",
            )


    def test_batch_confirmation_requires_reviewer(self):
        with self.assertRaises(ValueError):
            confirm_review_entries(
                [make_entry()],
                reviewer=" ",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)