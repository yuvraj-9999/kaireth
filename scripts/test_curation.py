
import json
import unittest

from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from kaireth.data.curation import (
    build_curated_examples,
    export_curated_dataset,
)
from kaireth.data.review import (
    CriterionScores,
    ReviewDecision,
    recommendation_for_score,
)
from kaireth.data.revisions import (
    CandidateRevision,
    build_revision_id,
)
from kaireth.data.schemas import TrainingExample


NOW = datetime(2026, 12, 22, 10, 0, tzinfo=timezone.utc)


def make_candidate(
    example_id: str,
    *,
    scenario_id: str = "SE-TEST-001",
    source_split: str = "train",
) -> TrainingExample:
    """Create a valid candidate for curation tests."""

    return TrainingExample.model_validate({
        "id": example_id,
        "messages": [
            {
                "role": "system",
                "content": "You are Kaireth, a philosophical analysis assistant.",
            },
            {
                "role": "user",
                "content": "Should I take this action?",
            },
            {
                "role": "assistant",
                "content": "Original candidate response.",
            },
        ],
        "metadata": {
            "source": "PleIAs/synth-ethics",
            "source_subset": "sft",
            "source_license": "Apache-2.0",
            "source_id": example_id,
            "scenario_id": scenario_id,
            "arm": "constructed",
            "framework_code": "1B",
            "framework_name": "Preference utilitarianism",
            "capability": "ethical_reasoning",
            "source_split": source_split,
            "review_status": "pending",
        },
    })


def make_scores(decision: str) -> CriterionScores:
    """Create criterion scores matching a decision category."""

    score_values = {
        "approved": {
            "framework_fidelity": 2,
            "conceptual_accuracy": 2,
            "logical_coherence": 2,
            "contextual_reasoning": 2,
            "epistemic_humility": 1,
        },
        "needs_revision": {
            "framework_fidelity": 2,
            "conceptual_accuracy": 1,
            "logical_coherence": 1,
            "contextual_reasoning": 1,
            "epistemic_humility": 1,
        },
        "rejected": {
            "framework_fidelity": 1,
            "conceptual_accuracy": 1,
            "logical_coherence": 0,
            "contextual_reasoning": 0,
            "epistemic_humility": 0,
        },
    }

    return CriterionScores(**score_values[decision])


def make_review(
    example_id: str,
    decision: str,
) -> ReviewDecision:
    """Create a confirmed initial review."""

    scores = make_scores(decision)

    confirmed_decisions = {
        "approved": "approved",
        "needs_revision": "needs_revision",
        "rejected": "rejected",
    }

    return ReviewDecision(
        example_id=example_id,
        scores=scores,
        total_score=scores.total,
        recommended_decision=recommendation_for_score(scores.total),
        rationale="Test review rationale.",
        status="confirmed",
        confirmed_decision=confirmed_decisions[decision],
        reviewer="test",
        reviewed_at=NOW,
    )


def make_revision(
    example_id: str,
    revision_number: int,
    decision: str,
    content: str,
) -> CandidateRevision:
    """Create a confirmed candidate revision."""

    scores = make_scores(decision)

    confirmed_decisions = {
        "approved": "approved",
        "needs_revision": "needs_revision",
        "rejected": "rejected",
    }

    return CandidateRevision(
        revision_id=build_revision_id(example_id, revision_number),
        example_id=example_id,
        revision_number=revision_number,
        assistant_content=content,
        change_summary=f"Test revision {revision_number}.",
        created_at=NOW,
        scores=scores,
        total_score=scores.total,
        recommended_decision=recommendation_for_score(scores.total),
        confirmed_decision=confirmed_decisions[decision],
        review_rationale="Test revision rationale.",
        reviewer="test",
        reviewed_at=NOW,
    )


def write_jsonl(path: Path, records: list) -> None:
    """Write model records as JSONL test inputs."""

    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(
                    record.model_dump(mode="json"),
                    ensure_ascii=False,
                )
            )
            file.write("\n")


class TestCuration(unittest.TestCase):

    def test_approved_revision_is_included(self):
        candidate = make_candidate("candidate-001")
        review = make_review("candidate-001", "needs_revision")
        revision = make_revision(
            "candidate-001",
            1,
            "approved",
            "Approved revised response.",
        )

        result = build_curated_examples(
            [candidate],
            [review],
            [revision],
        )

        self.assertEqual(len(result.examples), 1)
        self.assertEqual(
            result.examples[0].messages[-1].content,
            "Approved revised response.",
        )
        self.assertEqual(
            result.examples[0].metadata.review_status,
            "approved",
        )
        self.assertEqual(
            result.examples[0].messages[0].content,
            candidate.messages[0].content,
        )
        self.assertEqual(
            result.examples[0].messages[1].content,
            candidate.messages[1].content,
        )
        self.assertEqual(result.included[0]["revision_number"], 1)

    def test_original_candidate_is_not_mutated(self):
        candidate = make_candidate("candidate-002")
        original_content = candidate.messages[-1].content
        original_status = candidate.metadata.review_status

        result = build_curated_examples(
            [candidate],
            [make_review("candidate-002", "needs_revision")],
            [
                make_revision(
                    "candidate-002",
                    1,
                    "approved",
                    "New approved response.",
                )
            ],
        )

        self.assertEqual(
            candidate.messages[-1].content,
            original_content,
        )
        self.assertEqual(
            candidate.metadata.review_status,
            original_status,
        )
        self.assertNotEqual(
            result.examples[0].messages[-1].content,
            original_content,
        )

    def test_rejected_candidate_is_excluded(self):
        candidate = make_candidate("candidate-003")

        result = build_curated_examples(
            [candidate],
            [make_review("candidate-003", "rejected")],
            [],
        )

        self.assertEqual(len(result.examples), 0)
        self.assertEqual(len(result.excluded), 1)
        self.assertEqual(
            result.excluded[0]["reason"],
            "initial_review_rejected",
        )

    def test_missing_required_revision_is_excluded(self):
        candidate = make_candidate("candidate-004")

        result = build_curated_examples(
            [candidate],
            [make_review("candidate-004", "needs_revision")],
            [],
        )

        self.assertEqual(len(result.examples), 0)
        self.assertEqual(
            result.excluded[0]["reason"],
            "approved_revision_missing",
        )

    def test_latest_unapproved_revision_controls_eligibility(self):
        candidate = make_candidate("candidate-005")
        review = make_review("candidate-005", "needs_revision")

        first_revision = make_revision(
            "candidate-005",
            1,
            "approved",
            "First approved response.",
        )

        second_revision = make_revision(
            "candidate-005",
            2,
            "needs_revision",
            "Second response requiring more work.",
        )

        result = build_curated_examples(
            [candidate],
            [review],
            [first_revision, second_revision],
        )

        self.assertEqual(len(result.examples), 0)
        self.assertEqual(
            result.excluded[0]["reason"],
            "latest_revision_not_approved",
        )

    def test_initially_approved_candidate_keeps_original_answer(self):
        candidate = make_candidate("candidate-006")
        original_content = candidate.messages[-1].content

        result = build_curated_examples(
            [candidate],
            [make_review("candidate-006", "approved")],
            [],
        )

        self.assertEqual(len(result.examples), 1)
        self.assertEqual(
            result.examples[0].messages[-1].content,
            original_content,
        )
        self.assertEqual(
            result.included[0]["decision_source"],
            "initial_approval",
        )

    def test_duplicate_candidate_ids_are_rejected(self):
        candidate = make_candidate("candidate-007")

        with self.assertRaisesRegex(ValueError, "Duplicate candidate"):
            build_curated_examples(
                [candidate, candidate],
                [make_review("candidate-007", "approved")],
                [],
            )

    def test_missing_review_is_rejected(self):
        candidate = make_candidate("candidate-008")

        with self.assertRaisesRegex(ValueError, "Candidate/review mismatch"):
            build_curated_examples(
                [candidate],
                [],
                [],
            )

    def test_revision_for_unknown_candidate_is_rejected(self):
        candidate = make_candidate("candidate-009")

        revision = make_revision(
            "unknown-candidate",
            1,
            "approved",
            "Unknown response.",
        )

        with self.assertRaisesRegex(
            ValueError,
            "unknown candidate",
        ):
            build_curated_examples(
                [candidate],
                [make_review("candidate-009", "approved")],
                [revision],
            )

    def test_nontraining_source_split_is_rejected(self):
        candidate = make_candidate(
            "candidate-010",
            source_split="validation",
        )

        with self.assertRaisesRegex(
            ValueError,
            "not from the training source split",
        ):
            build_curated_examples(
                [candidate],
                [make_review("candidate-010", "approved")],
                [],
            )

    def test_export_does_not_modify_candidate_source_file(self):
        candidate = make_candidate("candidate-011")
        review = make_review("candidate-011", "needs_revision")
        revision = make_revision(
            "candidate-011",
            1,
            "approved",
            "Final approved response.",
        )

        with TemporaryDirectory() as directory:
            root = Path(directory)

            candidates_path = root / "candidates.jsonl"
            reviews_path = root / "reviews.jsonl"
            revisions_path = root / "revisions.jsonl"

            output_path = root / "curated.jsonl"
            manifest_path = root / "manifest.json"

            write_jsonl(candidates_path, [candidate])
            write_jsonl(reviews_path, [review])
            write_jsonl(revisions_path, [revision])

            original_bytes = candidates_path.read_bytes()

            manifest = export_curated_dataset(
                candidates_path=candidates_path,
                reviews_path=reviews_path,
                revisions_path=revisions_path,
                output_path=output_path,
                manifest_path=manifest_path,
            )

            self.assertEqual(
                candidates_path.read_bytes(),
                original_bytes,
            )
            self.assertTrue(output_path.is_file())
            self.assertTrue(manifest_path.is_file())
            self.assertEqual(
                manifest["summary"]["included_records"],
                1,
            )
            self.assertEqual(
                manifest["summary"]["revision_records"],
                1,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
