
import unittest

from kaireth.data.synth_ethics import (
    ScenarioKey,
    build_scenario_catalog,
)

from kaireth.data.schemas import (
    ChatMessage,
    DatasetMetadata,
    TrainingExample,
)

from kaireth.data.scenario_catalog import (
    validate_original_scenario_training_split,
)


def make_record(
    synth_id: str,
    arm: str,
    scenario: str,
    framework: str,
) -> dict:
    return {
        "synth_id": synth_id,
        "arm": arm,
        "scenario": scenario,
        "framework": framework,
    }


class TestScenarioCatalog(unittest.TestCase):

    def test_groups_frameworks_under_same_scenario(self):
        records = [
            make_record("id-1", "constructed", "SE-001", "1A"),
            make_record("id-2", "constructed", "SE-001", "1B"),
            make_record("id-3", "constructed", "SE-001", "2A"),
        ]

        catalog = build_scenario_catalog(records)

        self.assertEqual(len(catalog), 1)
        self.assertEqual(
            catalog[0].key,
            ScenarioKey("constructed", "SE-001"),
        )
        self.assertEqual(
            set(catalog[0].framework_codes),
            {"1A", "1B", "2A"},
        )

    def test_same_scenario_id_in_different_arms_is_separate(self):
        records = [
            make_record("id-1", "constructed", "SE-001", "1A"),
            make_record("id-2", "annotated", "SE-001", "1B"),
        ]

        catalog = build_scenario_catalog(records)

        self.assertEqual(len(catalog), 2)
        self.assertEqual(
            {entry.key.arm for entry in catalog},
            {"constructed", "annotated"},
        )

    def test_catalog_is_deterministically_sorted(self):
        records = [
            make_record("id-1", "constructed", "SE-002", "1A"),
            make_record("id-2", "constructed", "SE-001", "1B"),
        ]

        first = build_scenario_catalog(records)
        second = build_scenario_catalog(list(reversed(records)))

        self.assertEqual(first, second)

    def test_duplicate_synth_ids_are_rejected(self):
        records = [
            make_record("duplicate", "constructed", "SE-001", "1A"),
            make_record("duplicate", "constructed", "SE-002", "1B"),
        ]

        with self.assertRaisesRegex(ValueError, "Duplicate SFT synth_id"):
            build_scenario_catalog(records)

    def test_duplicate_framework_for_same_scenario_is_rejected(self):
        records = [
            make_record("id-1", "constructed", "SE-001", "1A"),
            make_record("id-2", "constructed", "SE-001", "1A"),
        ]

        with self.assertRaisesRegex(
            ValueError,
            "Duplicate framework record",
        ):
            build_scenario_catalog(records)

    def test_invalid_arm_is_rejected(self):
        records = [
            make_record("id-1", "annoted", "SE-001", "1A"),
        ]

        with self.assertRaisesRegex(ValueError, "Invalid scenario arm"):
            build_scenario_catalog(records)

    def test_unknown_framework_selection_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "Unknown framework codes",
        ):
            build_scenario_catalog([], framework_codes=("UNKNOWN",))

    def test_unselected_frameworks_are_not_counted(self):
        records = [
            make_record("id-1", "constructed", "SE-001", "1A"),
            make_record("id-2", "constructed", "SE-001", "6A"),
        ]

        catalog = build_scenario_catalog(
            records,
            framework_codes=("1A",),
        )

        self.assertEqual(len(catalog), 1)
        self.assertEqual(catalog[0].framework_codes, ("1A",))




if __name__ == "__main__":
    unittest.main(verbosity=2)
