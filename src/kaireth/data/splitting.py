from dataclasses import dataclass
from hashlib import sha256
from collections.abc import Sequence

from kaireth.data.schemas import TrainingExample
from kaireth.data.validation import validate_training_example

@dataclass(frozen=True)
class DatasetPartitions:
    """Scenario-separated training and validation partitions."""

    train: tuple[TrainingExample, ...]
    validation: tuple[TrainingExample, ...]

    train_scenario_ids: tuple[str, ...]
    validation_scenario_ids: tuple[str, ...]

def _scenario_rank(scenario_id: str, seed: int) -> str:
    """
    Generate a deterministic ranking for a scenario>

    Unlike assigning scenarios using input order, hashing will ensures the same scenario receives the same ranking across runs.
    """

    value = f"{seed}:{scenario_id}".encode("utf-8")

    return sha256(value).hexdigest()

def split_by_scenario(
    examples: Sequence[TrainingExample],
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> DatasetPartitions:
    """
    Split approved training examples by scenario_id.

    Every example belonging to a scenario is assigned exactly one partition.

    Only examples that pass the Kaireth training_eligibility rules are accepted.

    The validation farction applies approximately to the number of scenarios, not necessarily the number of individul examples.
    """

    if not 0 < validation_fraction < 1:
        raise ValueError(
            "validation_fraction must be greater than 0 and lesser than 1."
        )

    if not examples:
        raise ValueError("Cannot split an empty dataset.")


    seen_example_ids: set[str] = set()
    scenario_groups: dict[str, list[TrainingExample]] = {}

    for example in examples:

        if example.id in seen_example_ids:
            raise ValueError(
                f"Duplicate example ID encountered: {example.id}"
            )

        seen_example_ids.add(example.id)

        report = validate_training_example(example)

        if not report.is_valid or not report.training_eligible:

            issue_details = [
                f"{issue.code}: {issue.message}"
                for issue in report.issues
            ]

            raise ValueError(
                f"Example '{example.id}' is not eligible for dataset splitting. Findings: {issue_details}"
            )

        scenario_id = example.metadata.scenario_id

        scenario_groups.setdefault(
            scenario_id,
            [],
        ).append(example)

    scenario_ids = list(scenario_groups)

    if len(scenario_ids) < 2:
        raise ValueError(
            "At least two unique scenarios are required "
            "to create separate training and validation partitions."
        )

    ranked_scenarios = sorted(
        scenario_ids,
        key=lambda scenario_id: _scenario_rank(
            scenario_id,
            seed,
        ),
    )

    validation_scenario_count = max(
        1,
        int(len(ranked_scenarios) * validation_fraction + 0.5),
    )

    validation_scenario_count = min(
        validation_scenario_count,
        len(ranked_scenarios) - 1,
    )

    validation_scenario_ids = set(
        ranked_scenarios[:validation_scenario_count]
    )

    train_scenario_ids = (
        set(ranked_scenarios) - validation_scenario_ids
    )

    train_example_list = []
    valiadtion_examples_list = []

    for scenario_id, group in scenario_groups.items():

        if scenario_id in validation_scenario_ids:
            valiadtion_examples_list.extend(group)
        else:
            train_example_list.extend(group)

    train_examples = tuple(train_example_list)
    validation_examples = tuple(valiadtion_examples_list)

    original_example_ids = {
        example.id for example in examples
    }

    partitioned_example_ids = [
        example.id
        for example in (*train_examples, *validation_examples)
    ]

    if len(partitioned_example_ids) != len(examples):
        raise RuntimeError(
            "Dataset splitting changed the example count: "
            f"original={len(examples)}, "
            f"partitioned={len(partitioned_example_ids)}."
        )

    if len(set(partitioned_example_ids)) != len(partitioned_example_ids):
        raise RuntimeError(
            "Duplicate examples detected across partitions."
        )

    if set(partitioned_example_ids) != original_example_ids:
        raise RuntimeError(
            "The partitioned dataset does not match "
            "the original dataset."
        )

    train_ids = {
        example.metadata.scenario_id
        for example in train_examples
    }

    validation_ids = {
        example.metadata.scenario_id
        for example in validation_examples
    }

    if train_ids & validation_ids:
        raise RuntimeError(
            "Scenario leakage detected between partitions."
        )

    return DatasetPartitions(
        train=train_examples,
        validation=validation_examples,
        train_scenario_ids=tuple(sorted(train_scenario_ids)),
        validation_scenario_ids=tuple(sorted(validation_scenario_ids)),
    )
