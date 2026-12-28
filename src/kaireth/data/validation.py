
from dataclasses import dataclass
from typing import Literal

from kaireth.data.schemas import TrainingExample
from kaireth.data.frameworks import (
    CORE_FRAMEWORK_CODES,
    FRAMEWORKS,
)

SYNTH_ETHICS_SOURCE = "PleIAs/synth-ethics"
KAIRETH_SOURCE = "kaireth"

VALID_SYNTH_ETHICS_SPLITS = {"train", "test"}

# Explicit source-to-licence registry.
# Add new sources here only after verifying their licensing terms.
SOURCE_LICENSES = {
    KAIRETH_SOURCE: "cc-by-4.0",
    SYNTH_ETHICS_SOURCE: "apache-2.0",
}

UNVERIFIED_LICENSE_VALUES = {
    "",
    "unknown",
    "unverified",
    "not specified",
    "none",
}


@dataclass(frozen=True)
class ValidationIssue:
    """A single validation finding."""

    code: str
    message: str
    severity: Literal["error", "warning"]


@dataclass(frozen=True)
class ValidationReport:
    """Validation findings and training eligibility for an example."""

    example_id: str
    issues: tuple[ValidationIssue, ...]
    training_eligible: bool

    @property
    def errors(self) -> tuple[ValidationIssue, ...]:
        return tuple(
            issue for issue in self.issues
            if issue.severity == "error"
        )

    @property
    def warnings(self) -> tuple[ValidationIssue, ...]:
        return tuple(
            issue for issue in self.issues
            if issue.severity == "warning"
        )

    @property
    def is_valid(self) -> bool:
        return len(self.errors) == 0


def validate_training_example(
    example: TrainingExample,
) -> ValidationReport:
    """
    Validate metadata and determine whether an example
    is eligible for Kaireth's initial training dataset.

    This function does not attempt to judge philosophical
    correctness or answer quality.
    """

    issues: list[ValidationIssue] = []
    eligible = True

    metadata = example.metadata

    def add_issue(
        code: str,
        message: str,
        severity: Literal["error", "warning"],
    ) -> None:
        nonlocal eligible

        issues.append(
            ValidationIssue(
                code=code,
                message=message,
                severity=severity,
            )
        )

        if severity == "error":
            eligible = False

    def add_warning(code: str, message: str) -> None:
        nonlocal eligible

        issues.append(
            ValidationIssue(
                code=code,
                message=message,
                severity="warning",
            )
        )
        eligible = False

    # --------------------------------------------------
    # Source-specific licence validation
    # --------------------------------------------------

    source_value = metadata.source.strip()
    license_value = (
        metadata.source_license or ""
    ).strip().lower()

    if license_value in UNVERIFIED_LICENSE_VALUES:
        add_issue(
            code="license_unverified",
            message=(
                "A verified licence declaration is required "
                "before an example can enter training."
            ),
            severity="error",
        )

    elif source_value not in SOURCE_LICENSES:
        add_issue(
            code="license_source_unregistered",
            message=(
                f"Source '{source_value}' has no registered "
                "licensing policy. Verify and register the "
                "source before using its examples."
            ),
            severity="error",
        )

    elif license_value != SOURCE_LICENSES[source_value]:
        add_issue(
            code="license_source_mismatch",
            message=(
                f"Source '{source_value}' expects licence "
                f"'{SOURCE_LICENSES[source_value]}', "
                f"but received '{license_value}'."
            ),
            severity="error",
        )

    # --------------------------------------------------
    # Review status
    # --------------------------------------------------

    if metadata.review_status == "rejected":
        add_issue(
            code="example_rejected",
            message="This example has been explicitly rejected.",
            severity="error",
        )

    elif metadata.review_status != "approved":
        add_warning(
            code="example_not_approved",
            message=(
                f"Review status is '{metadata.review_status}'. "
                "Only approved examples can enter training."
            ),
        )

    # --------------------------------------------------
    # Dataset split
    # --------------------------------------------------

    if metadata.source_split != "train":
        add_warning(
            code="not_training_split",
            message=(
                f"Source split is '{metadata.source_split}'. "
                "Only training-split examples are eligible."
            ),
        )

    # --------------------------------------------------
    # Framework validation
    # --------------------------------------------------

    framework_code = metadata.framework_code
    framework_name = metadata.framework_name

    if (framework_code is None) != (framework_name is None):
        add_issue(
            code="incomplete_framework_metadata",
            message=(
                "Framework code and framework name must "
                "either both be present or both be absent."
            ),
            severity="error",
        )

    elif framework_code is not None:

        if framework_code not in FRAMEWORKS:
            add_issue(
                code="unknown_frameworks",
                message=(
                    f"Framework code '{framework_code}' "
                    "does not exist in the Kaireth registry."
                ),
                severity="error",
            )

        elif framework_name != FRAMEWORKS[framework_code]["name"]:
            add_issue(
                code="framework_name_mismatch",
                message=(
                    f"Framework code '{framework_code}' corresponds "
                    f"to '{FRAMEWORKS[framework_code]['name']}', "
                    f"not '{framework_name}'."
                ),
                severity="error",
            )

        elif framework_code not in CORE_FRAMEWORK_CODES:
            add_warning(
                code="framework_outside_core_scope",
                message=(
                    f"Framework '{framework_code}' is not part "
                    "of the initial 15-framework experiment."
                ),
            )

    # --------------------------------------------------
    # Synth-Ethics-specific validation
    # --------------------------------------------------

    if source_value == SYNTH_ETHICS_SOURCE:

        if metadata.source_subset == "traces":
            add_warning(
                code="trace_subset_not_for_training",
                message=(
                    "Detailed traces are retained for auditing "
                    "and review, not used directly as training input."
                ),
            )

        elif metadata.source_subset != "sft":
            add_issue(
                code="unsupported_source_subset",
                message=(
                    "Unsupported Synth-Ethics subset: "
                    f"'{metadata.source_subset}'. "
                    "The initial pipeline expects the SFT subset."
                ),
                severity="error",
            )

        if metadata.framework_code is None:
            add_issue(
                code="synth_ethics_framework_required",
                message=(
                    "Synth-Ethics examples must identify "
                    "their philosophical framework."
                ),
                severity="error",
            )

        if metadata.source_split not in VALID_SYNTH_ETHICS_SPLITS:
            add_issue(
                code="invalid_source_split",
                message=(
                    f"Unexpected Synth-Ethics split: "
                    f"'{metadata.source_split}'."
                ),
                severity="error",
            )

    return ValidationReport(
        example_id=example.id,
        issues=tuple(issues),
        training_eligible=eligible,
    )
