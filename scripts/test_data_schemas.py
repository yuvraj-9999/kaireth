from pydantic import ValidationError

from kaireth.data.frameworks import get_framework

from kaireth.data.schemas import (
    ChatMessage,
    DatasetMetadata,
    TrainingExample,
)


def main():

    framework = get_framework("1A")

    example = TrainingExample(

        id="kaireth_000001",

        messages=[
            ChatMessage(
                role="user",
                content=(
                    "Analyse this dilemma from the perspective "
                    "of classical utilitarianism."
                ),
            ),
            ChatMessage(
                role="assistant",
                content=(
                    "A utilitarian analysis considers the "
                    "expected consequences for everyone affected."
                ),
            ),
        ],

        metadata=DatasetMetadata(
            source="PleIAs/synth-ethics",
            source_subset="sft",
            source_license="Apache-2.0",
            source_id="ethical_reasoning_SE-01466__1A",
            scenario_id="SE-01466",
            arm="constructed",
            framework_code="1A",
            framework_name=framework["name"],
            capability="ethical_reasoning",
            source_split="train",
            review_status="pending",
        ),
    )

    print("VALID RECORD")
    print(example.model_dump_json(indent=2))

    print("\nTesting invalid record...")

    try:

        TrainingExample(
            id="invalid_example",
            messages=[
                ChatMessage(
                    role="user",
                    content="This record has no assistant response.",
                )
            ],
            metadata=example.metadata,
        )

    except ValidationError as error:

        print("Invalid record correctly rejected.")
        print(error)



    print("\nTesting invalid message ordering...")

    try:
        TrainingExample(
            id="invalid_order",
            messages=[
                ChatMessage(
                    role="assistant",
                    content="Hello!",
                ),
                ChatMessage(
                    role="user",
                    content="Hello!",
                ),
            ],
            metadata=example.metadata,
        )

    except ValidationError:
        print("Invalid message ordering correctly rejected.")

    print("\nSchema tests completed successfully.")

if __name__ == "__main__":
    main()