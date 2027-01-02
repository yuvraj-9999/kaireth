
from datetime import datetime, timedelta, timezone

import pytest

from kaireth.data.schemas import (
    ChatMessage,
    DatasetMetadata,
    TrainingExample,
)

from kaireth.data.scenario_catalog import (
    OriginalScenario,
    append_scenario_catalog_entry,
    build_scenario_hash,
    load_scenario_catalog,
    validate_original_scenario_training_split,
    validate_scenario_catalog,
)


BASE_TIME = datetime(2027, 1, 1, 10, 0, tzinfo=timezone.utc)


def make_entry(
    *,
    scenario_id="KR-TEST-0001",
    title="Test scenario",
    text="Original scenario text.",
    version=1,
    previous_hash=None,
    split="train",
    created_at=BASE_TIME,
    approved_at=BASE_TIME,
):
    return OriginalScenario(
        scenario_id=scenario_id,
        title=title,
        domain="Ethics",
        scenario_text=text,
        scenario_sha256=build_scenario_hash(text),
        version=version,
        previous_version_sha256=previous_hash,
        split=split,
        authored_by="Kaireth",
        created_at=created_at,
        approved_by="Human reviewer",
        approved_at=approved_at,
    )


def make_training_example(
    *,
    scenario_id="KR-TEST-0001",
    source="kaireth",
    source_subset="original_scenarios",
    source_split="train",
):
    return TrainingExample(
        id=f"test:{scenario_id}",
        messages=[
            ChatMessage(
                role="user",
                content="Consider this ethical dilemma.",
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
            source_id=f"test:{scenario_id}",
            scenario_id=scenario_id,
            capability="ethical_reasoning",
            source_split=source_split,
            review_status="approved",
        ),
    )


class TestOriginalScenario:

    def test_valid_entry(self):
        entry = make_entry()

        assert entry.scenario_id == "KR-TEST-0001"
        assert entry.version == 1
        assert entry.split == "train"

    def test_rejects_incorrect_hash(self):
        with pytest.raises(ValueError):
            OriginalScenario(
                **{
                    **make_entry().model_dump(),
                    "scenario_sha256": "0" * 64,
                }
            )

    def test_rejects_naive_timestamp(self):
        with pytest.raises(ValueError):
            make_entry(
                created_at=datetime(2027, 1, 1, 10, 0),
            )

    def test_rejects_approval_before_creation(self):
        with pytest.raises(ValueError):
            make_entry(
                created_at=BASE_TIME + timedelta(hours=1),
                approved_at=BASE_TIME,
            )

    def test_rejects_blank_title(self):
        with pytest.raises(ValueError):
            make_entry(title=" ")


class TestOriginalScenarioCatalog:

    def test_accepts_valid_version_chain(self):
        first = make_entry()

        revised_text = "Revised scenario text."
        second = make_entry(
            text=revised_text,
            version=2,
            previous_hash=first.scenario_sha256,
            created_at=BASE_TIME + timedelta(hours=1),
            approved_at=BASE_TIME + timedelta(hours=2),
        )

        validate_scenario_catalog([first, second])

    def test_rejects_duplicate_versions(self):
        first = make_entry()

        with pytest.raises(ValueError, match="Duplicate"):
            validate_scenario_catalog([first, first])

    def test_rejects_skipped_versions(self):
        first = make_entry()

        third = make_entry(
            text="Third version.",
            version=3,
            previous_hash=first.scenario_sha256,
        )

        with pytest.raises(ValueError, match="Non-sequential"):
            validate_scenario_catalog([first, third])

    def test_rejects_broken_hash_chain(self):
        first = make_entry()

        second = make_entry(
            text="Revised scenario.",
            version=2,
            previous_hash="a" * 64,
        )

        with pytest.raises(ValueError, match="Broken version chain"):
            validate_scenario_catalog([first, second])

    def test_rejects_split_change_between_versions(self):
        first = make_entry()

        second = make_entry(
            text="Revised scenario.",
            version=2,
            previous_hash=first.scenario_sha256,
            split="evaluation",
        )

        with pytest.raises(ValueError, match="split cannot change"):
            validate_scenario_catalog([first, second])

    def test_rejects_unchanged_revision(self):
        first = make_entry()

        second = make_entry(
            version=2,
            previous_hash=first.scenario_sha256,
        )

        with pytest.raises(
            ValueError,
            match="does not contain any text changes",
        ):
            validate_scenario_catalog([first, second])

    def test_rejects_backwards_approval_timestamp(self):
        first = make_entry(
            approved_at=BASE_TIME + timedelta(hours=2),
        )

        second = make_entry(
            text="Revised scenario.",
            version=2,
            previous_hash=first.scenario_sha256,
            approved_at=BASE_TIME + timedelta(hours=1),
        )

        with pytest.raises(
            ValueError,
            match="timestamps cannot move backwards",
        ):
            validate_scenario_catalog([first, second])


class TestOriginalScenarioPersistence:

    def test_append_and_load_round_trip(self, tmp_path):
        path = tmp_path / "data" / "scenarios" / "original_scenarios.jsonl"
        entry = make_entry()

        append_scenario_catalog_entry(path, entry)

        loaded = load_scenario_catalog(path)

        assert loaded == [entry]

    def test_append_rejects_incorrect_version(self, tmp_path):
        path = tmp_path / "original_scenarios.jsonl"

        first = make_entry()
        append_scenario_catalog_entry(path, first)

        invalid_second = make_entry(
            text="Second scenario.",
            version=3,
            previous_hash=first.scenario_sha256,
        )

        with pytest.raises(ValueError, match="Expected version 2"):
            append_scenario_catalog_entry(path, invalid_second)

        assert load_scenario_catalog(path) == [first]


class TestOriginalScenarioTrainingSplit:

    def test_accepts_registered_training_scenario(self):
        example = make_training_example()
        catalog = [make_entry(split="train")]

        validate_original_scenario_training_split(
            [example],
            catalog,
        )

    def test_rejects_evaluation_scenario_even_if_record_says_train(self):
        example = make_training_example()
        catalog = [make_entry(split="evaluation")]

        with pytest.raises(ValueError, match="cannot enter"):
            validate_original_scenario_training_split(
                [example],
                catalog,
            )

    def test_rejects_unregistered_scenario(self):
        example = make_training_example(
            scenario_id="KR-UNKNOWN-0001",
        )
        catalog = [make_entry()]

        with pytest.raises(ValueError, match="missing"):
            validate_original_scenario_training_split(
                [example],
                catalog,
            )

    def test_rejects_record_with_non_training_split(self):
        example = make_training_example(
            source_split="evaluation",
        )
        catalog = [make_entry(split="train")]

        with pytest.raises(ValueError, match="record split"):
            validate_original_scenario_training_split(
                [example],
                catalog,
            )

    def test_uses_latest_catalogue_version(self):
        first = make_entry()

        revised_text = "Revised training scenario text."
        second = make_entry(
            text=revised_text,
            version=2,
            previous_hash=first.scenario_sha256,
            created_at=BASE_TIME + timedelta(hours=1),
            approved_at=BASE_TIME + timedelta(hours=2),
        )

        example = make_training_example()

        validate_original_scenario_training_split(
            [example],
            [first, second],
        )

    def test_synth_ethics_examples_are_unaffected(self):
        example = make_training_example(
            scenario_id="SE-00001",
            source="PleIAs/synth-ethics",
            source_subset="sft",
        )

        validate_original_scenario_training_split(
            [example],
            [],
        )
