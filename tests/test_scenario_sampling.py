
import unittest

from kaireth.data.frameworks import CORE_FRAMEWORK_CODES
from kaireth.data.pipeline import select_diverse_scenarios
from kaireth.data.synth_ethics import (
    ScenarioCatalogEntry,
    ScenarioKey,
)


def make_entry(
    arm: str,
    scenario_id: str,
    frameworks: tuple[str, ...],
) -> ScenarioCatalogEntry:
    return ScenarioCatalogEntry(
        key=ScenarioKey(arm, scenario_id),
        framework_codes=frameworks,
    )


class TestScenarioSelection(unittest.TestCase):

    def setUp(self):
        self.full_frameworks = tuple(CORE_FRAMEWORK_CODES)

        self.catalog = (
            make_entry(
                "constructed",
                "SE-001",
                self.full_frameworks,
            ),
            make_entry(
                "constructed",
                "SE-002",
                self.full_frameworks,
            ),
            make_entry(
                "constructed",
                "SE-003",
                self.full_frameworks,
            ),
            make_entry(
                "constructed",
                "SE-004",
                self.full_frameworks,
            ),
            make_entry(
                "annotated",
                "SE-001",
                self.full_frameworks,
            ),
            make_entry(
                "annotated",
                "SE-002",
                self.full_frameworks,
            ),
            make_entry(
                "annotated",
                "SE-003",
                self.full_frameworks,
            ),
        )

    def test_selection_respects_arm_quotas(self):
        selected = select_diverse_scenarios(
            self.catalog,
            arm_quotas={
                "constructed": 3,
                "annotated": 2,
            },
        )

        arm_counts = {}

        for entry in selected:
            arm_counts[entry.key.arm] = (
                arm_counts.get(entry.key.arm, 0) + 1
            )

        self.assertEqual(
            arm_counts,
            {
                "constructed": 3,
                "annotated": 2,
            },
        )

    def test_selection_is_deterministic(self):
        first = select_diverse_scenarios(
            self.catalog,
            arm_quotas={"constructed": 2, "annotated": 2},
            seed=42,
        )

        second = select_diverse_scenarios(
            self.catalog,
            arm_quotas={"constructed": 2, "annotated": 2},
            seed=42,
        )

        self.assertEqual(first, second)

    def test_input_order_does_not_change_selection(self):
        first = select_diverse_scenarios(
            self.catalog,
            arm_quotas={"constructed": 2, "annotated": 2},
            seed=42,
        )

        second = select_diverse_scenarios(
            tuple(reversed(self.catalog)),
            arm_quotas={"constructed": 2, "annotated": 2},
            seed=42,
        )

        self.assertEqual(first, second)

    def test_previously_reviewed_scenarios_are_excluded(self):
        excluded = (
            ScenarioKey("constructed", "SE-001"),
            ScenarioKey("annotated", "SE-001"),
        )

        selected = select_diverse_scenarios(
            self.catalog,
            arm_quotas={"constructed": 2, "annotated": 2},
            excluded_scenarios=excluded,
        )

        selected_keys = {entry.key for entry in selected}

        self.assertTrue(selected_keys.isdisjoint(excluded))
        self.assertEqual(len(selected), 4)

    def test_prefers_scenario_with_more_framework_coverage(self):
        catalog = (
            make_entry("constructed", "SE-010", ("1A",)),
            make_entry("constructed", "SE-011", ("1A", "1B")),
            make_entry("constructed", "SE-012", ("1C",)),
        )

        selected = select_diverse_scenarios(
            catalog,
            arm_quotas={"constructed": 1},
            seed=42,
        )

        self.assertEqual(
            selected[0].key,
            ScenarioKey("constructed", "SE-011"),
        )

    def test_insufficient_arm_candidates_are_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "Insufficient scenarios",
        ):
            select_diverse_scenarios(
                self.catalog,
                arm_quotas={
                    "constructed": 5,
                    "annotated": 2,
                },
            )

    def test_duplicate_scenario_keys_are_rejected(self):
        duplicate_catalog = self.catalog + (self.catalog[0],)

        with self.assertRaisesRegex(
            ValueError,
            "Duplicate scenario key",
        ):
            select_diverse_scenarios(
                duplicate_catalog,
                arm_quotas={"constructed": 1},
            )

    def test_invalid_framework_codes_are_rejected(self):
        catalog = (
            make_entry("constructed", "SE-020", ("UNKNOWN",)),
        )

        with self.assertRaisesRegex(
            ValueError,
            "unknown core frameworks",
        ):
            select_diverse_scenarios(
                catalog,
                arm_quotas={"constructed": 1},
            )

    def test_zero_total_quota_is_rejected(self):
        with self.assertRaisesRegex(
            ValueError,
            "positive",
        ):
            select_diverse_scenarios(
                self.catalog,
                arm_quotas={"constructed": 0, "annotated": 0},
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
