
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from kaireth.data.review import (
    CriterionScores,
    load_review_ledger,
    recommendation_for_score,
)
from kaireth.data.revisions import (
    CandidateRevision,
    RevisionDecision,
    append_revision_record,
    build_revision_id,
    load_revision_history,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CANDIDATE_PATH = (
    PROJECT_ROOT / "outputs/review/synth_ethics_candidates.jsonl"
)

REVIEW_PATH = (
    PROJECT_ROOT / "data/review/review_decisions.jsonl"
)

REVISION_PATH = (
    PROJECT_ROOT / "data/review/candidate_revisions.jsonl"
)

DRAFT_PATH = (
    PROJECT_ROOT / "data/review/current_revision.json"
)


class RevisionDraft(BaseModel):
    """Input schema for one human-approved revision."""

    model_config = ConfigDict(extra="forbid")

    example_id: str = Field(min_length=1)
    assistant_content: str = Field(min_length=1)
    change_summary: str = Field(min_length=1)

    scores: CriterionScores
    confirmed_decision: RevisionDecision

    review_rationale: str = Field(min_length=1)
    reviewer: str = Field(min_length=1)

    override_reason: str | None = None

    @model_validator(mode="after")
    def validate_draft(self):
        text_fields = (
            "example_id",
            "assistant_content",
            "change_summary",
            "review_rationale",
            "reviewer",
        )

        for field_name in text_fields:
            if not getattr(self, field_name).strip():
                raise ValueError(
                    f"{field_name} must not be empty."
                )

        recommendation = recommendation_for_score(
            self.scores.total
        )

        decision_mapping = {
            "approve": "approved",
            "needs_revision": "needs_revision",
            "reject": "rejected",
        }

        expected_decision = decision_mapping[recommendation]

        if self.confirmed_decision != expected_decision:
            if (
                not self.override_reason
                or not self.override_reason.strip()
            ):
                raise ValueError(
                    "Confirmed decision differs from the score-based "
                    "recommendation. An override explanation is required."
                )

        return self


def load_candidate_ids() -> set[str]:
    """Load and validate IDs from the original candidate dataset."""

    if not CANDIDATE_PATH.is_file():
        raise FileNotFoundError(
            f"Candidate dataset not found: {CANDIDATE_PATH}"
        )

    ids = set()

    with CANDIDATE_PATH.open("r", encoding="utf-8") as file:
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
    print("\nKAIRETH — RECORD APPROVED REVISION\n")

    # 1. Check that the working draft exists.
    if not DRAFT_PATH.is_file():
        raise FileNotFoundError(
            f"Revision draft not found: {DRAFT_PATH}"
        )

    # 2. Load and validate the draft.
    draft = RevisionDraft.model_validate_json(
        DRAFT_PATH.read_text(encoding="utf-8")
    )

    # 3. Verify the original candidate.
    candidate_ids = load_candidate_ids()

    if draft.example_id not in candidate_ids:
        raise ValueError("Original candidate not found.")

    # 4. Verify the confirmed initial screening decision.
    reviews = load_review_ledger(REVIEW_PATH)

    matching_reviews = [
        entry for entry in reviews
        if entry.example_id == draft.example_id
    ]

    if len(matching_reviews) != 1:
        raise ValueError(
            "Expected exactly one initial review record."
        )

    initial_review = matching_reviews[0]

    if (
        initial_review.status != "confirmed"
        or initial_review.confirmed_decision != "needs_revision"
    ):
        raise ValueError(
            "Candidate does not have a confirmed initial "
            "needs_revision decision."
        )

    # 5. Load existing revision history.
    history = (
        load_revision_history(REVISION_PATH)
        if REVISION_PATH.exists()
        else []
    )

    example_history = [
        entry for entry in history
        if entry.example_id == draft.example_id
    ]

    # 6. Prevent accidental duplicate recording.
    if any(
        entry.assistant_content == draft.assistant_content
        for entry in example_history
    ):
        raise ValueError(
            "This exact revised answer is already recorded."
        )

    # 7. Automatically determine the next revision number.
    revision_number = (
        max(
            (entry.revision_number for entry in example_history),
            default=0,
        ) + 1
    )

    now = datetime.now(timezone.utc)

    # 8. Construct the validated revision record.
    revision = CandidateRevision(
        revision_id=build_revision_id(
            draft.example_id,
            revision_number,
        ),
        example_id=draft.example_id,
        revision_number=revision_number,
        assistant_content=draft.assistant_content,
        change_summary=draft.change_summary,
        created_at=now,
        scores=draft.scores,
        total_score=draft.scores.total,
        recommended_decision=recommendation_for_score(
            draft.scores.total
        ),
        confirmed_decision=draft.confirmed_decision,
        review_rationale=draft.review_rationale,
        reviewer=draft.reviewer,
        reviewed_at=now,
        override_reason=draft.override_reason,
    )

    # 9. Save without overwriting previous revisions.
    append_revision_record(REVISION_PATH, revision)

    # 10. Verify persistence.
    updated_history = load_revision_history(REVISION_PATH)

    matching_saved = [
        entry for entry in updated_history
        if entry.revision_id == revision.revision_id
    ]

    if len(matching_saved) != 1:
        raise RuntimeError(
            "Revision persistence verification failed."
        )

    print("Original candidate: verified")
    print("Initial review: verified")
    print(f"Revision number: {revision_number}")
    print(f"Score: {revision.total_score}/10")
    print(f"Decision: {revision.confirmed_decision}")
    print(f"Saved revision records: {len(updated_history)}")
    print(f"Output: {REVISION_PATH}")
    print("\nRevision recorded successfully!")


if __name__ == "__main__":
    main()
