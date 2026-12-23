import argparse
import json

from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from kaireth.data.review import (
    CriterionScores,
    load_review_ledger,
    recommendation_for_score,
)

from kaireth.data.revisions import (
    CandidateRevision,
    RevisionDecision,
    append_revision_records,
    build_revision_id,
    load_revision_history,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CANDIDATE_PATH = (
    PROJECT_ROOT / "outputs/review/day7_scenario_candidates.jsonl"
)

DEFAULT_REVIEW_PATH = (
    PROJECT_ROOT / "data/review/review_decisions.jsonl"
)

DEFAULT_REVISION_PATH = (
    PROJECT_ROOT / "data/review/candidate_revisions.jsonl"
)


class RevisionDraft(BaseModel):
    """One evaluated and human-confirmed revision draft."""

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
                    "Confirmed decision differs from recommendation. "
                    "An override explanation is required."
                )

        return self


def load_revision_drafts(
    input_path: Path,
) -> list[RevisionDraft]:
    """Load and validate a JSONL revision batch."""

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Revision draft file not found: {input_path}"
        )

    drafts = []

    with input_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                draft = RevisionDraft.model_validate_json(line)
            except Exception as exc:
                raise ValueError(
                    f"Invalid revision draft at line "
                    f"{line_number}: {exc}"
                ) from exc

            drafts.append(draft)

    if not drafts:
        raise ValueError("No revision drafts were found.")

    return drafts


def load_candidate_ids(
    candidate_path: Path,
) -> set[str]:
    """Load and validate IDs from the selected candidate batch."""

    if not candidate_path.is_file():
        raise FileNotFoundError(
            f"Candidate dataset not found: {candidate_path}"
        )

    ids = set()

    with candidate_path.open("r", encoding="utf-8") as file:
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

            if (
                not isinstance(example_id, str)
                or not example_id.strip()
            ):
                raise ValueError(
                    f"Invalid candidate ID at line {line_number}."
                )

            if example_id in ids:
                raise ValueError(
                    f"Duplicate candidate ID: {example_id}"
                )

            ids.add(example_id)

    return ids


def prepare_revision_batch(
    drafts: list[RevisionDraft],
    candidate_ids: set[str],
    review_entries: list,
    existing_history: list[CandidateRevision],
) -> list[CandidateRevision]:
    """Validate every draft and build revisions without writing."""

    reviews_by_id = defaultdict(list)

    for review in review_entries:
        reviews_by_id[review.example_id].append(review)

    seen_draft_ids = set()
    revisions = []

    for draft in drafts:
        example_id = draft.example_id

        # 1. Prevent duplicate drafts.
        if example_id in seen_draft_ids:
            raise ValueError(
                f"Duplicate revision draft: {example_id}"
            )

        seen_draft_ids.add(example_id)

        # 2. Verify original candidate.
        if example_id not in candidate_ids:
            raise ValueError(
                f"Original candidate not found: {example_id}"
            )

        # 3. Verify exactly one initial review.
        matching_reviews = reviews_by_id.get(example_id, [])

        if len(matching_reviews) != 1:
            raise ValueError(
                f"Expected exactly one initial review for "
                f"'{example_id}', found {len(matching_reviews)}."
            )

        initial_review = matching_reviews[0]

        if (
            initial_review.status != "confirmed"
            or initial_review.confirmed_decision != "needs_revision"
        ):
            raise ValueError(
                f"'{example_id}' does not have a confirmed "
                f"initial needs_revision decision."
            )

        # 4. Find previous revisions.
        example_history = [
            entry
            for entry in existing_history
            if entry.example_id == example_id
        ]

        # 5. Prevent identical content from being recorded again.
        if any(
            entry.assistant_content == draft.assistant_content
            for entry in example_history
        ):
            raise ValueError(
                f"Identical revision already exists for {example_id}."
            )

        # 6. Assign the next revision number automatically.
        revision_number = max(
            (
                entry.revision_number
                for entry in example_history
            ),
            default=0,
        ) + 1

        now = datetime.now(timezone.utc)

        revision = CandidateRevision(
            revision_id=build_revision_id(
                example_id,
                revision_number,
            ),
            example_id=example_id,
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

        revisions.append(revision)

    return revisions


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate and record a batch of Kaireth revisions."
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="JSONL file containing revision drafts.",
    )

    parser.add_argument(
        "--candidates",
        type=Path,
        default=DEFAULT_CANDIDATE_PATH,
    )

    parser.add_argument(
        "--reviews",
        type=Path,
        default=DEFAULT_REVIEW_PATH,
    )

    parser.add_argument(
        "--revisions",
        type=Path,
        default=DEFAULT_REVISION_PATH,
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate the batch without modifying the revision ledger.",
    )

    args = parser.parse_args()

    print("\nKAIRETH — BATCH REVISION RECORDER\n")

    # 1. Load every input before making changes.
    drafts = load_revision_drafts(args.input)
    candidate_ids = load_candidate_ids(args.candidates)

    reviews = load_review_ledger(args.reviews)

    history = (
        load_revision_history(args.revisions)
        if args.revisions.exists()
        else []
    )

    # 2. Validate and construct the entire batch in memory.
    revisions = prepare_revision_batch(
        drafts=drafts,
        candidate_ids=candidate_ids,
        review_entries=reviews,
        existing_history=history,
    )

    decision_counts = Counter(
        revision.confirmed_decision
        for revision in revisions
    )

    print(f"Drafts loaded: {len(drafts)}")
    print(f"Candidates verified: {len(revisions)}")
    print(f"Existing revisions: {len(history)}")
    print(f"New revisions prepared: {len(revisions)}")

    for decision in (
        "approved",
        "needs_revision",
        "rejected",
    ):
        print(
            f"  {decision}: {decision_counts[decision]}"
        )

    if args.dry_run:
        print("\nDRY RUN: No files were modified.")
        return

    # 3. Perform one atomic write.
    append_revision_records(
        args.revisions,
        revisions,
    )

    # 4. Reload and verify persistence.
    updated_history = load_revision_history(args.revisions)

    saved_ids = {
        entry.revision_id
        for entry in updated_history
    }

    expected_ids = {
        entry.revision_id
        for entry in revisions
    }

    if not expected_ids.issubset(saved_ids):
        raise RuntimeError(
            "Batch persistence verification failed."
        )

    print(f"\nTotal saved revisions: {len(updated_history)}")
    print(f"Output: {args.revisions}")
    print("\nBatch revision recording successful!")


if __name__ == "__main__":
    main()