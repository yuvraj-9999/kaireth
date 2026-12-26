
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
    recommendation_for_score,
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

    defaults = {
        "example_id": example_id,
        "scores": criterion_scores,
        "total_score": criterion_scores.total,
        "critical_issue": False,
        "rationale": "Test review rationale.",
    }

    defaults.update(overrides)

    if "recommended_decision" not in defaults:
        defaults["recommended_decision"] = recommendation_for_score(
            defaults["total_score"],
            critical_issue=defaults["critical_issue"],
        )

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

    def test_critical_issue_prevents_approval(self):
        entry = make_entry(
            scores=(2, 2, 2, 2, 2),
            critical_issue=True,
        )

        self.assertEqual(entry.total_score, 10)
        self.assertEqual(
            entry.recommended_decision,
            "needs_revision",
        )

    def test_critical_issue_does_not_override_low_score_rejection(self):
        entry = make_entry(
            scores=(0, 1, 0, 1, 0),
            critical_issue=True,
        )

        self.assertEqual(entry.total_score, 2)
        self.assertEqual(
            entry.recommended_decision,
            "reject",
        )

    def test_rejects_approval_when_critical_issue_exists(self):
        with self.assertRaises(ValidationError):
            make_entry(
                scores=(2, 2, 2, 2, 2),
                critical_issue=True,
                recommended_decision="approve",
            )

    def test_critical_issue_does_not_affect_recommendation_below_approval_threshold(self):
        self.assertEqual(
            recommendation_for_score(5, critical_issue=True),
            "needs_revision",
        )


    def test_recommendation_score_boundaries(self):
        self.assertEqual(recommendation_for_score(4), "reject")
        self.assertEqual(recommendation_for_score(5), "needs_revision")
        self.assertEqual(recommendation_for_score(7), "needs_revision")
        self.assertEqual(recommendation_for_score(8), "approve")
        self.assertEqual(recommendation_for_score(10), "approve")

    def test_invalid_recommendation_scores_are_rejected(self):
        for score in (True, -1, 11, 5.0, "5"):
            with self.subTest(score=score):
                with self.assertRaises(ValueError):
                    recommendation_for_score(score)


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

    def test_legacy_entry_defaults_critical_issue_to_false(self):
        entry = make_entry()

        legacy_payload = entry.model_dump()
        legacy_payload.pop("critical_issue")

        restored = ReviewDecision.model_validate(legacy_payload)

        self.assertFalse(restored.critical_issue)
        self.assertEqual(
            restored.recommended_decision,
            "approve",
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
            make_entry(
                example_id="example-003",
                scores=(2, 2, 2, 2, 2),
                critical_issue=True,
            ),
        ]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "review_decisions.jsonl"

            write_review_ledger(path, entries)
            loaded = load_review_ledger(path)

            self.assertEqual(len(loaded), 3)
            self.assertEqual(
                loaded[0].example_id,
                "example-001",
            )
            self.assertEqual(
                loaded[1].recommended_decision,
                "needs_revision",
            )
            self.assertTrue(loaded[2].critical_issue)
            self.assertEqual(
                loaded[2].recommended_decision,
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


    def test_human_override_is_recorded(self):
        entry = make_entry(
            "override-001",
            scores=(1, 1, 1, 1, 1),
        )

        confirmed = confirm_review_entries(
            [entry],
            reviewer="user",
            decisions={"override-001": "rejected"},
            override_reasons={
                "override-001": (
                    "Fundamental misapplication of the assigned framework."
                )
            },
        )

        self.assertEqual(
            confirmed[0].confirmed_decision,
            "rejected",
        )
        self.assertEqual(
            confirmed[0].override_reason,
            "Fundamental misapplication of the assigned framework.",
        )

    def test_override_requires_explanation(self):
        entry = make_entry(
            "override-002",
            scores=(1, 1, 1, 1, 1),
        )

        with self.assertRaises(ValueError):
            confirm_review_entries(
                [entry],
                reviewer="user",
                decisions={"override-002": "rejected"},
            )

    def test_unknown_decision_id_is_rejected(self):
        entry = make_entry("known-001")

        with self.assertRaises(ValueError):
            confirm_review_entries(
                [entry],
                reviewer="user",
                decisions={"unknown-001": "rejected"},
            )

    def test_unknown_override_reason_id_is_rejected(self):
        entry = make_entry("known-002")

        with self.assertRaises(ValueError):
            confirm_review_entries(
                [entry],
                reviewer="user",
                override_reasons={
                    "unknown-002": "Unknown record."
                },
            )

    def test_override_reason_requires_explicit_decision(self):
        entry = make_entry("known-003")

        with self.assertRaises(ValueError):
            confirm_review_entries(
                [entry],
                reviewer="user",
                override_reasons={
                    "known-003": "Unnecessary override."
                },
            )

    def test_selective_confirmation_leaves_unselected_records_unchanged(self):
        entries = [
            make_entry("selected-001"),
            make_entry(
                "unselected-001",
                scores=(1, 1, 1, 1, 1),
            ),
        ]

        selected = confirm_review_entries(
            [entries[0]],
            reviewer="user",
        )

        updated = [selected[0], entries[1]]

        self.assertEqual(updated[0].status, "confirmed")
        self.assertEqual(
            updated[1].status,
            "awaiting_human_confirmation",
        )
        self.assertIsNone(updated[1].confirmed_decision)



if __name__ == "__main__":
    unittest.main(verbosity=2)
