
import tempfile
import unittest

from datetime import datetime, timezone
from pathlib import Path

from pydantic import ValidationError

from kaireth.data.review import CriterionScores, recommendation_for_score
from kaireth.data.revisions import (
    CandidateRevision,
    append_revision_record,
    build_revision_id,
    load_revision_history,
    validate_revision_history,
    append_revision_records
)


DECISION_MAPPING = {
    "approve": "approved",
    "needs_revision": "needs_revision",
    "reject": "rejected",
}


def make_revision(
    example_id: str = "example-001",
    revision_number: int = 1,
    score_values: tuple[int, int, int, int, int] = (2, 2, 2, 2, 1),
    **overrides,
) -> CandidateRevision:

    now = datetime.now(timezone.utc)

    scores = CriterionScores(
        framework_fidelity=score_values[0],
        conceptual_accuracy=score_values[1],
        logical_coherence=score_values[2],
        contextual_reasoning=score_values[3],
        epistemic_humility=score_values[4],
    )

    recommendation = recommendation_for_score(scores.total)

    defaults = {
        "revision_id": build_revision_id(
            example_id,
            revision_number,
        ),
        "example_id": example_id,
        "revision_number": revision_number,
        "assistant_content": "Revised philosophical answer.",
        "change_summary": "Improved framework application and reasoning.",
        "created_at": now,
        "scores": scores,
        "total_score": scores.total,
        "recommended_decision": recommendation,
        "confirmed_decision": DECISION_MAPPING[recommendation],
        "review_rationale": "The revised answer was evaluated.",
        "reviewer": "user",
        "reviewed_at": now,
    }

    defaults.update(overrides)

    return CandidateRevision(**defaults)


class TestCandidateRevision(unittest.TestCase):

    def test_valid_revision(self):
        entry = make_revision()

        self.assertEqual(entry.total_score, 9)
        self.assertEqual(entry.recommended_decision, "approve")
        self.assertEqual(entry.confirmed_decision, "approved")

    def test_rejects_incorrect_total(self):
        with self.assertRaises(ValidationError):
            make_revision(total_score=8)

    def test_rejects_inconsistent_recommendation(self):
        with self.assertRaises(ValidationError):
            make_revision(recommended_decision="reject")

    def test_rejects_incorrect_revision_id(self):
        with self.assertRaises(ValidationError):
            make_revision(revision_id="wrong-id")

    def test_override_requires_explanation(self):
        with self.assertRaises(ValidationError):
            make_revision(
                confirmed_decision="rejected",
            )

    def test_rejects_naive_timestamp(self):
        with self.assertRaises(ValidationError):
            make_revision(
                reviewed_at=datetime.now(),
            )

    def test_rejects_non_sequential_history(self):
        revision_two = make_revision(revision_number=2)

        with self.assertRaises(ValueError):
            validate_revision_history([revision_two])

    def test_rejects_duplicate_revision_ids(self):
        first = make_revision()
        second = make_revision()

        with self.assertRaises(ValueError):
            validate_revision_history([first, second])

    def test_revision_history_round_trip(self):
        first = make_revision(revision_number=1)
        second = make_revision(revision_number=2)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate_revisions.jsonl"

            append_revision_record(path, first)
            append_revision_record(path, second)

            loaded = load_revision_history(path)

            self.assertEqual(len(loaded), 2)
            self.assertEqual(
                [entry.revision_number for entry in loaded],
                [1, 2],
            )

    def test_append_rejects_skipped_revision(self):
        first = make_revision(revision_number=1)
        third = make_revision(revision_number=3)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate_revisions.jsonl"

            append_revision_record(path, first)

            with self.assertRaises(ValueError):
                append_revision_record(path, third)

    def test_append_supports_different_examples(self):
        first = make_revision(
            example_id="example-001",
            revision_number=1,
        )
        second = make_revision(
            example_id="example-002",
            revision_number=1,
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate_revisions.jsonl"

            append_revision_record(path, first)
            append_revision_record(path, second)

            loaded = load_revision_history(path)

            self.assertEqual(len(loaded), 2)

    def test_batch_append_preserves_existing_history(self):
        first = make_revision(
        example_id="example-001",
        revision_number=1,
    )

        second = make_revision(
        example_id="example-002",
        revision_number=1,
    )

        third = make_revision(
        example_id="example-003",
        revision_number=1,
    )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate_revisions.jsonl"

            append_revision_record(path, first)

            append_revision_records(
                path,
                [second, third],
            )

            loaded = load_revision_history(path)

            self.assertEqual(len(loaded), 3)

            self.assertEqual(
                {entry.example_id for entry in loaded},
                {"example-001", "example-002", "example-003"},
            )


    def test_batch_rejects_duplicate_examples(self):
        first = make_revision(
        example_id="example-001",
        revision_number=1,
    )

        second = make_revision(
        example_id="example-001",
        revision_number=2,
    )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate_revisions.jsonl"

            with self.assertRaises(ValueError):
                append_revision_records(
                path,
                [first, second],
            )

            self.assertFalse(path.exists())


    def test_batch_failure_preserves_existing_history(self):
        existing = make_revision(
            example_id="example-001",
        revision_number=1,
    )

        valid_new = make_revision(
        example_id="example-002",
        revision_number=1,
    )

        invalid_new = make_revision(
        example_id="example-003",
        revision_number=2,
    )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "candidate_revisions.jsonl"

            append_revision_record(path, existing)

            original_content = path.read_text(encoding="utf-8")

            with self.assertRaises(ValueError):
                append_revision_records(
                    path,
                    [valid_new, invalid_new],
                )

            self.assertEqual(
                path.read_text(encoding="utf-8"),
                original_content,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
