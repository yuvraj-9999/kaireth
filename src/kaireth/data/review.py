from datetime import datetime, timezone
from collections.abc import Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile
from os import replace
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

DecisionRecommendation = Literal[
    "approve",
    "needs_revision",
    "reject",
]

ConfirmedDecision = Literal[
    "approved",
    "needs_revision",
    "rejected",
]


def recommendation_for_score(
    score: int,
    *,
    critical_issue: bool = False,
) -> DecisionRecommendation:
    """Return a review recommendation using score and critical issues.

    A critical issue prevents approval, regardless of numerical score.
    Scores below 5 remain rejected.
    """

    if isinstance(score, bool) or not isinstance(score, int):
        raise ValueError("Review score must be an integer.")

    if not 0 <= score <= 10:
        raise ValueError("Review score must be between 0 and 10.")

    if score < 5:
        return "reject"

    if critical_issue:
        return "needs_revision"

    if score >= 8:
        return "approve"

    return "needs_revision"


class CriterionScores(BaseModel):
    "Individual human-review criterion scores." 

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    framework_fidelity: int = Field(ge=0, le=2)
    conceptual_accuracy: int = Field(ge=0, le=2)
    logical_coherence: int = Field(ge=0, le=2)
    contextual_reasoning: int = Field(ge=0, le=2)
    epistemic_humility: int = Field(ge=0, le=2)

    @property 
    def total(self) -> int:
        return (
            self.framework_fidelity +
            self.conceptual_accuracy +
            self.logical_coherence +
            self.contextual_reasoning +
            self.epistemic_humility
        )

class ReviewDecision(BaseModel):
    """Auditable review record for on training candidate"""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    example_id: str = Field(min_length=1)
    scores: CriterionScores

    total_score: int = Field(ge=0, le=10)

    recommended_decision: DecisionRecommendation

    critical_issue: bool = False

    rationale: str = Field(min_length=1)

    status: Literal[
        "awaiting_human_confirmation",
        "confirmed",
    ] = "awaiting_human_confirmation"

    confirmed_decision: ConfirmedDecision | None = None
    reviewer: str | None = None
    reviewed_at: datetime | None = None
    override_reason: str | None = None

    @model_validator(mode="after")
    def validate_review_record(self):
        if self.total_score != self.scores.total:
            raise ValueError(
                "total_score does not match individual criterion score"
            )

        expected = recommendation_for_score(
                    self.total_score,
                    critical_issue=self.critical_issue,
                )

        if self.recommended_decision != expected:
            raise ValueError(
                f"Score {self.total_score} requires recommendation "
                f"'{expected}'."
            )

        if self.status == "awaiting_human_confirmation":
            if any(
                value is not None
                for value in (
                    self.confirmed_decision,
                    self.reviewer,
                    self.reviewed_at,
                    self.override_reason,
                )
            ):
                raise ValueError(
                    "Pending reviews cannot contain confirmed decisions."
                )

        if self.status == "confirmed":
            if self.confirmed_decision is None:
                raise ValueError(
                    "Confirmed reviews require a confirmed decision."
                )

            if not self.reviewer or not self.reviewer.strip():
                raise ValueError(
                    "Confirmed reviews require a reviewer."
                )

            if self.reviewed_at is None:
                raise ValueError(
                    "Confirmed reviews require a timestamp."
                )

            if (
                self.reviewed_at.tzinfo is None
                or self.reviewed_at.utcoffset() is None
            ):
                raise ValueError(
                    "reviewed_at must include timezone information."
                )

            decision_mapping = {
                "approve": "approved",
                "needs_revision": "needs_revision",
                "reject": "rejected",
            }

            expected_confirmation = decision_mapping[
                self.recommended_decision
            ]

            if self.confirmed_decision != expected_confirmation:
                if not self.override_reason or not self.override_reason.strip():
                    raise ValueError(
                        "Overriding a recommendation requires "
                        "an explanation."
                    )

        return self

def validate_unique_ids(entries: list[ReviewDecision]) -> None:
    """Reject duplicate candidate IDs in a review ledger"""

    seen: set[str] = set()

    for entry in entries:
        if entry.example_id in seen:
            raise ValueError(
                f"Duplicate review entry: {entry.example_id}"
            )

        seen.add(entry.example_id)

def write_review_ledger(
    output_path: str | Path,
    entries: list[ReviewDecision],
) -> None:
    """Write a complete JSONL Ledger using an atomic replacement."""

    validate_unique_ids(entries)

    destination = Path(output_path)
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

            for entry in entries:
                temporary_file.write(entry.model_dump_json())
                temporary_file.write("\n")

            temporary_file.flush()

        replace(temporary_path, destination)

    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

def load_review_ledger(
    input_path: str | Path,
) -> list[ReviewDecision]:
    """Load and validate an exsiting JSONL review ledger."""

    source = Path(input_path)
    entries: list[ReviewDecision] = []

    with source.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                entry = ReviewDecision.model_validate_json(line)
            except Exception as exc:
                raise ValueError(
                    f"Invalid review entry at line {line_number}: {exc}"
                ) from exc

            entries.append(entry)

    validate_unique_ids(entries)

    return entries



def confirm_review_entries(
    entries: list[ReviewDecision],
    reviewer: str,
    reviewed_at: datetime | None = None,
    decisions: Mapping[str, ConfirmedDecision] | None = None,
    override_reasons: Mapping[str, str] | None = None,
) -> list[ReviewDecision]:
    """Confirm pending reviews using recommendations or explicit human decisions."""

    if not reviewer or not reviewer.strip():
        raise ValueError("Reviewer must not be empty.")

    if not entries:
        raise ValueError("Cannot confirm an empty review batch.")

    validate_unique_ids(entries)

    for entry in entries:
        if entry.status != "awaiting_human_confirmation":
            raise ValueError(
                f"Review entry already processed: {entry.example_id}"
            )

    timestamp = reviewed_at or datetime.now(timezone.utc)

    if timestamp.tzinfo is None or timestamp.utcoffset() is None:
        raise ValueError("Review timestamp must be timezone-aware.")

    decisions = decisions or {}
    override_reasons = override_reasons or {}

    entry_ids = {entry.example_id for entry in entries}

    unknown_decisions = set(decisions) - entry_ids
    unknown_reasons = set(override_reasons) - entry_ids

    if unknown_decisions:
        raise ValueError(
            f"Decisions contain unknown IDs: {sorted(unknown_decisions)}"
        )

    if unknown_reasons:
        raise ValueError(
            f"Override reasons contain unknown IDs: {sorted(unknown_reasons)}"
        )

    if set(override_reasons) - set(decisions):
        raise ValueError(
            "Override reasons must correspond to explicitly supplied decisions."
        )

    decision_mapping = {
        "approve": "approved",
        "needs_revision": "needs_revision",
        "reject": "rejected",
    }

    valid_decisions = set(decision_mapping.values())
    confirmed_entries = []

    for entry in entries:
        recommended = decision_mapping[entry.recommended_decision]
        confirmed = decisions.get(entry.example_id, recommended)

        if confirmed not in valid_decisions:
            raise ValueError(
                f"Invalid confirmed decision for {entry.example_id}: "
                f"{confirmed}"
            )

        override_reason = override_reasons.get(entry.example_id)

        if confirmed != recommended:
            if not override_reason or not override_reason.strip():
                raise ValueError(
                    f"Override explanation required for {entry.example_id}."
                )

        data = entry.model_dump(mode="python")

        data.update({
            "status": "confirmed",
            "confirmed_decision": confirmed,
            "reviewer": reviewer.strip(),
            "reviewed_at": timestamp,
            "override_reason": override_reason,
        })

        confirmed_entries.append(
            ReviewDecision.model_validate(data)
        )

    return confirmed_entries
