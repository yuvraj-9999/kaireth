
import json
import tempfile

from pathlib import Path

from kaireth.data.export import (
    export_jsonl,
    export_partitions,
)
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

            examples.append(
                TrainingExample(
                    id=f"synth-ethics:{scenario_id}:{framework_code}",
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
            )

    return examples


def main():

    print("KAIRETH — DATASET EXPORT TESTS")

    with tempfile.TemporaryDirectory() as temporary_directory:

        root = Path(temporary_directory)

        # Test 1: Pending examples cannot enter a normal export.
        approved = build_examples(2)[0]

        pending_metadata = approved.metadata.model_copy(
            update={"review_status": "pending"}
        )

        pending = approved.model_copy(
            update={"metadata": pending_metadata}
        )

        rejected_path = root / "should_not_exist.jsonl"

        try:
            export_jsonl([pending], rejected_path)

        except ValueError:
            assert not rejected_path.exists()
            print(
                "\n[PASS] Pending records cannot enter "
                "normal JSONL exports."
            )

        else:
            raise AssertionError(
                "Normal export accepted a pending record."
            )

        # Test 2: Pending examples can be exported for review.
        candidate_path = root / "candidates.jsonl"

        count = export_jsonl(
            [pending],
            candidate_path,
            allow_pending_review=True,
        )

        assert count == 1

        candidate_record = json.loads(
            candidate_path.read_text(encoding="utf-8")
        )

        assert (
            candidate_record["metadata"]["review_status"]
            == "pending"
        )

        print(
            "[PASS] Pending candidates can be exported "
            "without changing their review status."
        )

        # Test 3: Approved examples are split and exported.
        examples = build_examples()

        partitions = split_by_scenario(
            examples,
            validation_fraction=0.2,
            seed=42,
        )

        output_directory = root / "final_dataset"

        summary = export_partitions(
            partitions,
            output_directory,
            seed=42,
            validation_fraction=0.2,
            source_dataset="PleIAs/synth-ethics",
        )

        assert summary.train_count == 16
        assert summary.validation_count == 4

        print(
            "[PASS] Training and validation JSONL "
            "files exported successfully."
        )

        # Test 4: Every output line is valid JSON.
        train_records = [
            json.loads(line)
            for line in summary.train_path.read_text(
                encoding="utf-8"
            ).splitlines()
        ]

        validation_records = [
            json.loads(line)
            for line in summary.validation_path.read_text(
                encoding="utf-8"
            ).splitlines()
        ]

        assert len(train_records) == 16
        assert len(validation_records) == 4

        print("[PASS] Every exported line is valid JSON.")

        # Test 5: Manifest contains correct counts and files.
        manifest = json.loads(
            summary.manifest_path.read_text(encoding="utf-8")
        )

        assert manifest["seed"] == 42
        assert manifest["validation_fraction"] == 0.2

        assert (
            manifest["partitions"]["train"]["example_count"]
            == 16
        )

        assert (
            manifest["partitions"]["validation"]["example_count"]
            == 4
        )

        assert summary.train_path.exists()
        assert summary.validation_path.exists()
        assert summary.manifest_path.exists()

        print("[PASS] Export manifest contains correct metadata.")

        # Test 6: Checksums are present.
        train_hash = manifest["partitions"]["train"]["sha256"]
        validation_hash = manifest["partitions"]["validation"]["sha256"]

        assert len(train_hash) == 64
        assert len(validation_hash) == 64

        print("[PASS] SHA-256 checksums were generated.")

    print("\nAll export tests passed!")


if __name__ == "__main__":
    main()
