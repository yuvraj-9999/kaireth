import tempfile
import unittest

from datetime import datetime, timedelta, timezone
from pathlib import Path

from pydantic import ValidationError

from kaireth.data.scenario_history import (
    ScenarioFinding,
    ScenarioHistoryEntry,
    append_scenario_history_batch,
    build_scenario_hash,
    load_scenario_history,
    validate_scenario_history,
)


BASE_TIME = datetime(2026, 12, 23, 10, 0, tzinfo=timezone.utc)

SOURCE_IDS = tuple(
    f"synth-ethics:example-{index}"
    for index in range(15)
)

SOURCE_BATCH_HASH = "a" * 64


def make_entry(
    *,
    version: int = 1,
    scenario_id: str = "SE-00778",
    scenario_text: str | None = None,
    previous_hash: str | None = None,
    decision: str | None = None,
    **overrides,
) -> ScenarioHistoryEntry:

    text = scenario_text or (
        "Original scenario wording."
        if version == 1
        else "Revised scenario wording."
    )

    confirmed_decision = decision or (
        "needs_revision" if version == 1 else "approved"
    )

    assessed_at = BASE_TIME + timedelta(days=version)
    reviewed_at = assessed_at + timedelta(hours=1)

    defaults = {
        "arm": "constructed",
        "scenario_id": scenario_id,
        "version": version,
        "scenario_text": text,
        "scenario_sha256": build_scenario_hash(text),
        "source_example_ids": SOURCE_IDS,
        "source_batch_sha256": SOURCE_BATCH_HASH,
        "previous_version_sha256": previous_hash,
        "change_summary": (
            "Original source scenario captured for audit."
            if version == 1
            else "Clarified the scenario's causal assumptions."
        ),
        "findings": (
            ScenarioFinding(
                code="AMBIGUOUS_PREMISE",
                severity="high",
                description="The original causal mechanism is unclear.",
            ),
        ),
        "recommended_decision": confirmed_decision,
        "confirmed_decision": confirmed_decision,
        "assessor": "AI-assisted preliminary assessment",
        "assessed_at": assessed_at,
        "reviewer": "user",
        "reviewed_at": reviewed_at,
    }

    defaults.update(overrides)

    return ScenarioHistoryEntry(**defaults)


class TestScenarioHistoryEntry(unittest.TestCase):

    def test_valid_original_scenario(self):
        entry = make_entry()

        self.assertEqual(entry.version, 1)
        self.assertEqual(entry.confirmed_decision, "needs_revision")
        self.assertIsNone(entry.previous_version_sha256)

    def test_valid_revised_scenario(self):
        first = make_entry()

        second = make_entry(
            version=2,
            previous_hash=first.scenario_sha256,
        )

        validate_scenario_history([first, second])

        self.assertEqual(second.version, 2)
        self.assertEqual(
            second.previous_version_sha256,
            first.scenario_sha256,
        )

    def test_rejects_incorrect_scenario_hash(self):
        with self.assertRaises(ValidationError):
            make_entry(
                scenario_sha256="b" * 64,
            )

    def test_rejects_missing_previous_hash(self):
        with self.assertRaises(ValidationError):
            make_entry(version=2)

    def test_rejects_override_without_explanation(self):
        with self.assertRaises(ValidationError):
            make_entry(
                recommended_decision="needs_revision",
                confirmed_decision="approved",
            )

    def test_rejects_naive_timestamp(self):
        with self.assertRaises(ValidationError):
            make_entry(
                reviewed_at=datetime(2026, 12, 23, 12, 0),
            )


class TestScenarioHistoryValidation(unittest.TestCase):

    def test_rejects_skipped_version(self):
        first = make_entry()
        third = make_entry(
            version=3,
            previous_hash=first.scenario_sha256,
        )

        with self.assertRaises(ValueError):
            validate_scenario_history([first, third])

    def test_rejects_broken_hash_chain(self):
        first = make_entry()

        second = make_entry(
            version=2,
            previous_hash="b" * 64,
        )

        with self.assertRaises(ValueError):
            validate_scenario_history([first, second])

    def test_rejects_revision_after_approval(self):
        first = make_entry(decision="approved")

        second = make_entry(
            version=2,
            previous_hash=first.scenario_sha256,
        )

        with self.assertRaises(ValueError):
            validate_scenario_history([first, second])

    def test_rejects_duplicate_versions(self):
        first = make_entry()
        duplicate = make_entry()

        with self.assertRaises(ValueError):
            validate_scenario_history([first, duplicate])


class TestScenarioHistoryPersistence(unittest.TestCase):

    def test_batch_append_and_round_trip(self):
        first = make_entry()

        second_scenario = make_entry(
            scenario_id="SE-02226",
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scenario_history.jsonl"

            append_scenario_history_batch(
                path,
                [first, second_scenario],
            )

            loaded = load_scenario_history(path)

            self.assertEqual(len(loaded), 2)

        # Verify that a revised version can be appended later.
            revised = make_entry(
                version=2,
                previous_hash=first.scenario_sha256,
            )

            append_scenario_history_batch(
                path,
                [revised],
            )

            loaded = load_scenario_history(path)

            self.assertEqual(len(loaded), 3)

            self.assertEqual(
                [
                    entry.version
                    for entry in loaded
                    if entry.scenario_id == "SE-00778"
                ],
                [1, 2],
            )

    def test_batch_rejects_duplicate_scenario_keys(self):
        first = make_entry()

        second = make_entry(
            version=2,
            previous_hash=first.scenario_sha256,
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scenario_history.jsonl"

            with self.assertRaises(ValueError):
                append_scenario_history_batch(
                    path,
                    [first, second],
                )

            self.assertFalse(path.exists())

    def test_failed_batch_preserves_existing_history(self):
        first = make_entry()

        invalid_third = make_entry(
            version=3,
            previous_hash=first.scenario_sha256,
        )

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scenario_history.jsonl"

            append_scenario_history_batch(path, [first])

            original_content = path.read_text(encoding="utf-8")

            with self.assertRaises(ValueError):
                append_scenario_history_batch(
                    path,
                    [invalid_third],
                )

            self.assertEqual(
                path.read_text(encoding="utf-8"),
                original_content,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)