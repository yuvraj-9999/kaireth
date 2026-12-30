from pathlib import Path

from kaireth.data.curation import export_curated_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]


CANDIDATES_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "review"
    / "synth_ethics_candidates.jsonl"
)

DAY7_CANDIDATES_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "review"
    / "day7_scenario_candidates.jsonl"
)

DAY13_CANDIDATES_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "review"
    / "kaireth_day13_candidates.jsonl"
)

DAY13_AI_CANDIDATES_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "review"
    / "kaireth_day13_ai_candidates.jsonl"
)

SCENARIO_HISTORY_PATH = (
    PROJECT_ROOT
    / "data"
    / "review"
    / "scenario_history.jsonl"
)

REVIEWS_PATH = (
    PROJECT_ROOT
    / "data"
    / "review"
    / "review_decisions.jsonl"
)

REVISIONS_PATH = (
    PROJECT_ROOT
    / "data"
    / "review"
    / "candidate_revisions.jsonl"
)

# New cumulative export: includes Scenario 1 and Scenario 2.
OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "curated"
    / "kaireth_day13_scenario2_curated.jsonl"
)

MANIFEST_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "curated"
    / "kaireth_day13_scenario2_curation_manifest.json"
)


def main() -> None:
    # Never overwrite an existing export.
    for path in (OUTPUT_PATH, MANIFEST_PATH):
        if path.exists():
            raise FileExistsError(
                f"Output already exists; refusing to overwrite: {path}"
            )

    manifest = export_curated_dataset(
        candidates_path=CANDIDATES_PATH,
        additional_candidates_paths=[
            DAY7_CANDIDATES_PATH,
            DAY13_CANDIDATES_PATH,
            DAY13_AI_CANDIDATES_PATH,
        ],
        scenario_candidates_path=DAY7_CANDIDATES_PATH,
        scenario_history_path=SCENARIO_HISTORY_PATH,
        reviews_path=REVIEWS_PATH,
        revisions_path=REVISIONS_PATH,
        output_path=OUTPUT_PATH,
        manifest_path=MANIFEST_PATH,
    )

    summary = manifest["summary"]

    print("\nKAIRETH — SCENARIO 2 CURATED DATASET EXPORT")
    print("=" * 48)

    print(f"Candidate records:   {summary['candidate_records']}")
    print(f"Confirmed reviews:   {summary['confirmed_reviews']}")
    print(f"Revision records:    {summary['revision_records']}")
    print(f"Included records:    {summary['included_records']}")
    print(f"Excluded records:    {summary['excluded_records']}")
    print(f"Distinct scenarios:  {summary['distinct_scenarios']}")

    print("\nScenario resolution:")
    for status, count in summary["scenario_resolution_counts"].items():
        print(f"  {status}: {count}")

    print("\nFramework coverage:")
    for framework, count in summary["framework_counts"].items():
        print(f"  {framework}: {count}")

    print("\nScenario coverage:")
    for scenario, count in summary["scenario_counts"].items():
        print(f"  {scenario}: {count}")

    print("\nExclusion reasons:")
    for record in manifest["excluded"]:
        print(f"  {record['example_id']}: {record['reason']}")

    print("\nGenerated files:")
    print(f"  Dataset:  {OUTPUT_PATH}")
    print(f"  Manifest: {MANIFEST_PATH}")

    print("\nTraining ready:", manifest["training_ready"])
    print("\nCurated dataset export completed!")


if __name__ == "__main__":
    main()