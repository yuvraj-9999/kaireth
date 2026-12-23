from datetime import datetime, timezone
from os import fsync, replace
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from kaireth.data.review import (
    CriterionScores,
    DecisionRecommendation,
    recommendation_for_score,
)


RevisionDecision = Literal[
    "approved",
    "needs_revision",
    "rejected",
]

def build_revision_id(example_id: str, revision_number: int) -> str:
    """Build a deterministic ID for one candidate."""

    return f"{example_id}:revision:{revision_number}"

class CandidateRevision(BaseModel):
    """A revised answer and its confiremd evaluation."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    revision_id: str = Field(min_length=1)
    example_id: str = Field(min_length=1)
    revision_number: int = Field(ge=1)

    assistant_content: str = Field(min_length=1)
    change_summary: str = Field(min_length=1)

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    scores: CriterionScores
    total_score: int = Field(ge=0, le=10)

    recommended_decision: DecisionRecommendation
    confirmed_decision: RevisionDecision

    review_rationale: str = Field(min_length=1)
    reviewer: str = Field(min_length=1)
    reviewed_at: datetime

    override_reason: str | None = None

    @model_validator(mode="after")
    def validate_revision(self):
        # Require meaningful text rather than whitespace.
        text_fields = (
            "example_id",
            "assistant_content",
            "change_summary",
            "review_rationale",
            "reviewer",
        )

        for field_name in text_fields:
            value = getattr(self, field_name)

            if not value.strip():
                raise ValueError(
                    f"{field_name} must not be empty."
                )

        # The revision ID must match its candidate and version.
        expected_id = build_revision_id(
            self.example_id,
            self.revision_number,
        )

        if self.revision_id != expected_id:
            raise ValueError(
                f"Expected revision ID '{expected_id}'."
            )

        # Validate the scoring calculation.
        if self.total_score != self.scores.total:
            raise ValueError(
                "total_score does not match individual criterion scores."
            )

        # Validate the score-based recommendation.
        expected_recommendation = recommendation_for_score(
            self.total_score
        )

        if self.recommended_decision != expected_recommendation:
            raise ValueError(
                f"Score {self.total_score} requires recommendation "
                f"'{expected_recommendation}'."
            )

        # The confirmed decision must agree with the recommendation,
        # unless a human explicitly documents an override.
        decision_mapping = {
            "approve": "approved",
            "needs_revision": "needs_revision",
            "reject": "rejected",
        }

        expected_confirmation = decision_mapping[
            self.recommended_decision
        ]

        if self.confirmed_decision != expected_confirmation:
            if (
                not self.override_reason
                or not self.override_reason.strip()
            ):
                raise ValueError(
                    "Overriding a recommendation requires "
                    "an explanation."
                )

        # Timestamps must be timezone-aware.
        for field_name in ("created_at", "reviewed_at"):
            timestamp = getattr(self, field_name)

            if (
                timestamp.tzinfo is None
                or timestamp.utcoffset() is None
            ):
                raise ValueError(
                    f"{field_name} must include timezone information."
                )

        if self.reviewed_at < self.created_at:
            raise ValueError(
                "reviewed_at cannot precede created_at."
            )

        return self

def validate_revision_history(
    entries: list[CandidateRevision],
) -> None:
    """Valiadte unique IDs and sequential revisions per candidate"""

    seen_revision_ids: set[str] = set()
    versions_by_example: dict[str, list[int]] = {}

    for entry in entries:
        if entry.revision_id in seen_revision_ids:
            raise ValueError(
                f"Duplicate revision ID: {entry.revision_id}"
            )

        seen_revision_ids.add(entry.revision_id)

        versions_by_example.setdefault(
            entry.example_id, []
        ).append(entry.revision_number) 

    for example_id, versions in versions_by_example.items():
        ordered_versions = sorted(versions)

        expected_versions = list(
            range(1, len(ordered_versions) + 1)
        )

        if ordered_versions != expected_versions:
            raise ValueError(
                f"Revision numbers for '{example_id}' must be "
                f"sequential starting from 1. Found: {ordered_versions}"
            )

def load_revision_history(
    input_path: str | Path,
) -> list[CandidateRevision]:
    """Load and validate the revision-history JSONL file."""

    source = Path(input_path)
    entries: list[CandidateRevision] = []

    with source.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                entry = CandidateRevision.model_validate_json(line)
            except Exception as exc:
                raise ValueError(
                    f"Invalid revision record at line {line_number}: {exc}"
                ) from exc

            entries.append(entry)

    validate_revision_history(entries)

    return entries

def append_revision_records(
    output_path: str | Path,
    entries: list[CandidateRevision],
) -> None:
    """Validate and atomically append a batch of revisions."""

    if not entries:
        raise ValueError("Revision batch cannot be empty.")

    destination = Path(output_path)

    existing_entries = (
        load_revision_history(destination)
        if destination.exists()
        else []
    )

    # One revision per example in each batch.
    # Further revisions can be submitted in a later batch.
    batch_example_ids: set[str] = set()

    for entry in entries:
        if entry.example_id in batch_example_ids:
            raise ValueError(
                f"Duplicate example in revision batch: "
                f"{entry.example_id}"
            )

        batch_example_ids.add(entry.example_id)

        existing_versions = [
            item.revision_number
            for item in existing_entries
            if item.example_id == entry.example_id
        ]

        expected_number = max(existing_versions, default=0) + 1

        if entry.revision_number != expected_number:
            raise ValueError(
                f"Expected revision number {expected_number} for "
                f"'{entry.example_id}', received "
                f"{entry.revision_number}."
            )

    updated_entries = [*existing_entries, *entries]

    # Validate the complete history before touching the file.
    validate_revision_history(updated_entries)

    destination.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = None

    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="\n",
            dir=destination.parent,
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)

            for revision in updated_entries:
                temporary_file.write(
                    revision.model_dump_json()
                )
                temporary_file.write("\n")

            temporary_file.flush()
            fsync(temporary_file.fileno())

        replace(temporary_path, destination)

    finally:
        if (
            temporary_path is not None
            and temporary_path.exists()
        ):
            temporary_path.unlink()


def append_revision_record(
    output_path: str | Path,
    entry: CandidateRevision,
) -> None:
    """Append one revision through the shared batch implementation."""

    append_revision_records(output_path, [entry])