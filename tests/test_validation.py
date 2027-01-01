
from kaireth.data.schemas import (
    ChatMessage,
    DatasetMetadata,
    TrainingExample,
)
from kaireth.data.validation import validate_training_example


def make_example(
    *,
    source="PleIAs/synth-ethics",
    framework_code="1A",
    framework_name="Classical utilitarianism",
    source_split="train",
    source_subset="sft",
    review_status="approved",
    source_license="Apache-2.0",
):
    return TrainingExample(
        id="kaireth-test-001",
        messages=[
            ChatMessage(
                role="user",
                content="Analyse this ethical dilemma.",
            ),
            ChatMessage(
                role="assistant",
                content=(
                    "A utilitarian analysis considers "
                    "the consequences for everyone affected."
                ),
            ),
        ],
        metadata=DatasetMetadata(
            source=source,
            source_subset=source_subset,
            source_license=source_license,
            source_id="ethical_reasoning_SE-01466__1A",
            scenario_id="SE-01466",
            arm="constructed",
            framework_code=framework_code,
            framework_name=framework_name,
            capability="ethical_reasoning",
            source_split=source_split,
            review_status=review_status,
        ),
    )


def main():

    print("KAIRETH — VALIDATION TESTS")

    # Test 1: Approved, licensed Synth-Ethics example.
    example = make_example()
    report = validate_training_example(example)

    assert report.is_valid
    assert report.training_eligible

    print("\n[PASS] Approved Synth-Ethics example is training-eligible.")

    # Test 2: Pending review.
    example = make_example(review_status="pending")
    report = validate_training_example(example)

    assert report.is_valid
    assert not report.training_eligible
    assert any(
        issue.code == "example_not_approved"
        for issue in report.warnings
    )

    print("[PASS] Pending example is excluded from training.")

    # Test 3: Held-out test split.
    example = make_example(source_split="test")
    report = validate_training_example(example)

    assert report.is_valid
    assert not report.training_eligible

    print("[PASS] Test-split example is excluded from training.")

    # Test 4: Incorrect framework name.
    example = make_example(
        framework_code="1A",
        framework_name="Kantian ethics",
    )
    report = validate_training_example(example)

    assert not report.is_valid
    assert not report.training_eligible

    print("[PASS] Framework-name mismatch is rejected.")

    # Test 5: Detailed reasoning traces.
    example = make_example(source_subset="traces")
    report = validate_training_example(example)

    assert report.is_valid
    assert not report.training_eligible

    print("[PASS] Detailed traces are excluded from direct training.")

    # Test 6: Constitutional framework.
    example = make_example(
        framework_code="6A",
        framework_name="Claude's constitution",
    )
    report = validate_training_example(example)

    assert report.is_valid
    assert not report.training_eligible

    print("[PASS] Framework 6A is excluded from the core experiment.")

    # Test 7: Missing licence.
    example = make_example(source_license=None)
    report = validate_training_example(example)

    assert not report.is_valid
    assert not report.training_eligible

    print("[PASS] Missing licence information is rejected.")

    # Test 8: Unknown framework code.
    example = make_example(
        framework_code="99Z",
        framework_name="Unknown philosophy",
    )
    report = validate_training_example(example)

    assert not report.is_valid
    assert not report.training_eligible

    print("[PASS] Unknown framework code is rejected.")

    # Test 9: Original Kaireth material with CC BY 4.0.
    example = make_example(
        source="kaireth",
        source_subset="original_scenarios",
        source_license="CC-BY-4.0",
    )
    report = validate_training_example(example)

    assert report.is_valid
    assert report.training_eligible

    print("[PASS] Kaireth CC BY 4.0 material is accepted.")

    # Test 10: Incorrect licence assigned to Kaireth.
    example = make_example(
        source="kaireth",
        source_subset="original_scenarios",
        source_license="Apache-2.0",
    )
    report = validate_training_example(example)

    assert not report.is_valid
    assert any(
        issue.code == "license_source_mismatch"
        for issue in report.errors
    )

    print("[PASS] Incorrect Kaireth licence is rejected.")

    # Test 11: Incorrect licence assigned to Synth-Ethics.
    example = make_example(
        source_license="CC-BY-4.0",
    )
    report = validate_training_example(example)

    assert not report.is_valid
    assert any(
        issue.code == "license_source_mismatch"
        for issue in report.errors
    )

    print("[PASS] Incorrect Synth-Ethics licence is rejected.")

    # Test 12: Unknown source.
    example = make_example(
        source="unknown-dataset",
        source_license="Apache-2.0",
    )
    report = validate_training_example(example)

    assert not report.is_valid
    assert any(
        issue.code == "license_source_unregistered"
        for issue in report.errors
    )

    print("[PASS] Unregistered source is rejected.")

    print("\nAll validation tests passed!")


if __name__ == "__main__":
    main()
