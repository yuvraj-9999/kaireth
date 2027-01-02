
from datetime import datetime, timezone

import pytest

from kaireth.data.export import export_jsonl, export_partitions
from kaireth.data.schemas import (
    ChatMessage,
    DatasetMetadata,
    TrainingExample,
)
from kaireth.data.scenario_catalog import (
    OriginalScenario,
    append_scenario_catalog_entry,
    build_scenario_hash,
)
from kaireth.data.splitting import DatasetPartitions

def make_catalog_entry(
    scenario_id: str,
    split: str,
) -> OriginalScenario:
    scenario_text = f"Ethical scenario: {scenario_id}."

    now = datetime.now(timezone.utc)

    return OriginalScenario(
        scenario_id=scenario_id,
        title=f"Scenario {scenario_id}",
        domain="Ethics",
        scenario_text=scenario_text,
        scenario_sha256=build_scenario_hash(scenario_text),
        version=1,
        previous_version_sha256=None,
        split=split,
        authored_by="Kaireth",
        created_at=now,
        approved_by="Project owner",
        approved_at=now,
    )


def make_example(
    scenario_id: str,
    source: str = "kaireth",
    source_subset: str = "original_scenarios",
) -> TrainingExample:
    example_id = f"kaireth:{scenario_id}:1A"

    return TrainingExample(
        id=example_id,
        messages=[
            ChatMessage(
                role="user",
                content="Analyse this ethical dilemma.",
            ),
            ChatMessage(
                role="assistant",
                content="Consider the relevant ethical principles.",
            ),
        ],
        metadata=DatasetMetadata(
            source=source,
            source_subset=source_subset,
            source_license=(
                "CC-BY-4.0"
                if source == "kaireth"
                else "Apache-2.0"
            ),
            source_id=example_id,
            scenario_id=scenario_id,
            framework_code="1A",
            framework_name="Classical utilitarianism",
            capability="ethical_reasoning",
            source_split="train",
            review_status="approved",
        ),
    )


def write_catalog(tmp_path, entries):
    path = tmp_path / "original_scenarios.jsonl"

    for entry in entries:
        append_scenario_catalog_entry(path, entry)

    return path


class TestExportCatalogIsolation:

    def test_registered_training_scenario_exports(self, tmp_path):
        example = make_example("KR-TEST-0001")

        catalog_path = write_catalog(
            tmp_path,
            [make_catalog_entry("KR-TEST-0001", "train")],
        )

        output_path = tmp_path / "train.jsonl"

        count = export_jsonl(
            [example],
            output_path,
            scenario_catalog_path=catalog_path,
        )

        assert count == 1
        assert output_path.exists()

    def test_evaluation_scenario_is_rejected(self, tmp_path):
        example = make_example("KR-EVAL-0001")

        catalog_path = write_catalog(
            tmp_path,
            [make_catalog_entry("KR-EVAL-0001", "evaluation")],
        )

        output_path = tmp_path / "train.jsonl"

        with pytest.raises(ValueError, match="cannot enter"):
            export_jsonl(
                [example],
                output_path,
                scenario_catalog_path=catalog_path,
            )

        assert not output_path.exists()

    def test_missing_catalogue_is_rejected(self, tmp_path):
        example = make_example("KR-TEST-0001")
        output_path = tmp_path / "train.jsonl"

        with pytest.raises(ValueError, match="catalogue path is required"):
            export_jsonl(
                [example],
                output_path,
            )

        assert not output_path.exists()

    def test_unknown_original_scenario_is_rejected(self, tmp_path):
        example = make_example("KR-UNKNOWN-0001")

        catalog_path = write_catalog(
            tmp_path,
            [make_catalog_entry("KR-TEST-0001", "train")],
        )

        output_path = tmp_path / "train.jsonl"

        with pytest.raises(ValueError, match="missing"):
            export_jsonl(
                [example],
                output_path,
                scenario_catalog_path=catalog_path,
            )

        assert not output_path.exists()

    def test_synth_ethics_export_needs_no_original_catalogue(
        self,
        tmp_path,
    ):
        example = make_example(
            "SE-00001",
            source="PleIAs/synth-ethics",
            source_subset="sft",
        )

        output_path = tmp_path / "synth.jsonl"

        count = export_jsonl(
            [example],
            output_path,
        )

        assert count == 1
        assert output_path.exists()

    def test_evaluation_rejection_does_not_overwrite_existing_file(
        self,
        tmp_path,
    ):
        example = make_example("KR-EVAL-0001")

        catalog_path = write_catalog(
            tmp_path,
            [make_catalog_entry("KR-EVAL-0001", "evaluation")],
        )

        output_path = tmp_path / "existing.jsonl"
        original_content = '{"existing": true}\n'
        output_path.write_text(
            original_content,
            encoding="utf-8",
        )

        with pytest.raises(ValueError, match="cannot enter"):
            export_jsonl(
                [example],
                output_path,
                scenario_catalog_path=catalog_path,
            )

        assert output_path.read_text(encoding="utf-8") == original_content

    def test_evaluation_scenario_in_validation_partition_is_rejected_before_writes(
        self,
        tmp_path,
    ):
        train_example = make_example("KR-TRAIN-0001")
        evaluation_example = make_example("KR-EVAL-0001")

        catalog_path = write_catalog(
            tmp_path,
            [
                make_catalog_entry("KR-TRAIN-0001", "train"),
                make_catalog_entry("KR-EVAL-0001", "evaluation"),
            ],
        )

        partitions = DatasetPartitions(
            train=(train_example,),
            validation=(evaluation_example,),
            train_scenario_ids=("KR-TRAIN-0001",),
            validation_scenario_ids=("KR-EVAL-0001",),
        )

        output_directory = tmp_path / "partition_output"

        with pytest.raises(ValueError, match="cannot enter"):
            export_partitions(
                partitions,
                output_directory,
                seed=42,
                validation_fraction=0.2,
                source_dataset="kaireth",
                scenario_catalog_path=catalog_path,
            )

        assert not (output_directory / "train.jsonl").exists()
        assert not (output_directory / "validation.jsonl").exists()
        assert not (output_directory / "manifest.json").exists()
