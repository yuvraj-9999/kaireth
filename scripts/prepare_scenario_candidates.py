
from pathlib import Path

from kaireth.data.pipeline import prepare_scenario_review_candidates
from kaireth.data.synth_ethics import ScenarioKey


PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "review"
    / "day7_scenario_candidates.jsonl"
)

MANIFEST_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "review"
    / "day7_scenario_selection.json"
)


def main() -> None:
    summary = prepare_scenario_review_candidates(
        output_path=OUTPUT_PATH,
        manifest_path=MANIFEST_PATH,
        seed=42,
        arm_quotas={
            "constructed": 3,
            "annotated": 2,
        },
        excluded_scenarios=(
            ScenarioKey("constructed", "SE-00036"),
            ScenarioKey("constructed", "SE-00054"),
        ),
    )

    print("\nKAIRETH — SCENARIO-FIRST CANDIDATE PREPARATION")
    print("=" * 58)

    print(f"New scenarios selected: {len(summary.selected_scenarios)}")
    print(f"Source SFT records:     {summary.source_records_selected}")
    print(f"Matched SFT/trace pairs:{summary.matched_pairs}")
    print(f"Unmatched SFT records:  {len(summary.unmatched_sft_ids)}")
    print(f"Exported candidates:    {summary.exported_examples}")

    print("\nSelected scenarios:")

    for key in summary.selected_scenarios:
        print(f"  {key.arm}/{key.scenario_id}")

    print("\nCandidate distribution by arm:")
    for arm, count in summary.arm_counts:
        print(f"  {arm}: {count}")

    print("\nCandidate distribution by framework:")
    for framework, count in summary.framework_counts:
        print(f"  {framework}: {count}")

    if summary.unmatched_sft_ids:
        print("\nUnmatched source IDs:")
        for source_id in summary.unmatched_sft_ids:
            print(f"  {source_id}")

    print("\nGenerated files:")
    print(f"  Candidates: {summary.output_path}")
    print(f"  Manifest:   {summary.manifest_path}")

    print("\nAll exported candidates remain pending human review.")
    print("\nScenario-first preparation completed!")


if __name__ == "__main__":
    main()
