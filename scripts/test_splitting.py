
from kaireth.data.schemas import (
    ChatMessage,
    DatasetMetadata,
    TrainingExample,
)
from kaireth.data.splitting import split_by_scenario


FRAMEWORKS = {
    "1A": "Classical utilitarianism",
    "2A": "Kantian ethics",
}


def build_examples(number_of_scenarios=10):

    examples = []

    for index in range(1, number_of_scenarios + 1):

        scenario_id = f"SE-{index:05d}"

        for framework_code, framework_name in FRAMEWORKS.items():

            example = TrainingExample(
                id=f"{scenario_id}-{framework_code}",
                messages=[
                    ChatMessage(
                        role="user",
                        content="Analyse this ethical dilemma.",
                    ),
                    ChatMessage(
                        role="assistant",
                        content=(
                            "Consider the relevant philosophical "
                            "principles before reaching a conclusion."
                        ),
                    ),
                ],
                metadata=DatasetMetadata(
                    source="PleIAs/synth-ethics",
                    source_subset="sft",
                    source_license="Apache-2.0",
                    source_id=(
                        f"ethical_reasoning_"
                        f"{scenario_id}__{framework_code}"
                    ),
                    scenario_id=scenario_id,
                    arm="constructed",
                    framework_code=framework_code,
                    framework_name=framework_name,
                    capability="ethical_reasoning",
                    source_split="train",
                    review_status="approved",
                ),
            )

            examples.append(example)

    return examples


def main():

    print("KAIRETH — SCENARIO SPLITTING TESTS")

    examples = build_examples()

    # Test 1: Basic partition sizes.
    result = split_by_scenario(
        examples,
        validation_fraction=0.2,
        seed=42,
    )

    assert len(result.train_scenario_ids) == 8
    assert len(result.validation_scenario_ids) == 2

    assert len(result.train) == 16
    assert len(result.validation) == 4

    print("\n[PASS] Correct training and validation partition sizes.")

    # Test 2: No scenario leakage.
    overlap = (
        set(result.train_scenario_ids)
        & set(result.validation_scenario_ids)
    )

    assert len(overlap) == 0

    print("[PASS] No scenario leakage between partitions.")

    # Test 3: Every scenario is preserved.
    all_original_scenarios = {
        example.metadata.scenario_id
        for example in examples
    }

    all_partitioned_scenarios = (
        set(result.train_scenario_ids)
        | set(result.validation_scenario_ids)
    )

    assert all_original_scenarios == all_partitioned_scenarios

    print("[PASS] All scenarios are preserved.")

    # Test 4: All examples from a scenario stay together.
    for scenario_id in all_original_scenarios:

        in_train = any(
            example.metadata.scenario_id == scenario_id
            for example in result.train
        )

        in_validation = any(
            example.metadata.scenario_id == scenario_id
            for example in result.validation
        )

        assert in_train != in_validation

    print("[PASS] Complete scenario groups remain together.")

    # Test 5: Same seed produces the same assignment.
    repeated = split_by_scenario(
        examples,
        validation_fraction=0.2,
        seed=42,
    )

    assert (
        result.validation_scenario_ids
        == repeated.validation_scenario_ids
    )

    print("[PASS] Splitting is deterministic.")

    # Test 6: Input order does not affect assignment.
    reversed_result = split_by_scenario(
        list(reversed(examples)),
        validation_fraction=0.2,
        seed=42,
    )

    assert (
        set(result.validation_scenario_ids)
        == set(reversed_result.validation_scenario_ids)
    )

    print("[PASS] Input ordering does not affect assignment.")

    # Test 7: Unapproved records cannot enter splitting.
    unapproved = build_examples(number_of_scenarios=2)

    metadata = unapproved[0].metadata.model_copy(
        update={"review_status": "pending"}
    )

    unapproved[0] = unapproved[0].model_copy(
        update={"metadata": metadata}
    )

    try:
        split_by_scenario(unapproved)

    except ValueError:
        print("[PASS] Unapproved records are rejected.")

    else:
        raise AssertionError(
            "Unapproved records should not be accepted."
        )

    print("\nAll splitting tests passed!")


if __name__ == "__main__":
    main()
