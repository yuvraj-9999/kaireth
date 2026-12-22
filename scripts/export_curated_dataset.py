
from pathlib import Path

from kaireth.data.curation import export_curated_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]

CANDIDATES_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "review"
    / "synth_ethics_candidates.jsonl"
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

OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "curated"
    / "synth_ethics_curated.jsonl"
)

MANIFEST_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "curated"
    / "curation_manifest.json"
)


def main() -> None:
    manifest = export_curated_dataset(
        candidates_path=CANDIDATES_PATH,
        reviews_path=REVIEWS_PATH,
        revisions_path=REVISIONS_PATH,
        output_path=OUTPUT_PATH,
        manifest_path=MANIFEST_PATH,
    )

    summary = manifest["summary"]

    print("\nKAIRETH — CURATED DATASET EXPORT")
    print("=" * 42)

    print(f"Original candidates: {summary['candidate_records']}")
    print(f"Confirmed reviews:   {summary['confirmed_reviews']}")
    print(f"Revision records:    {summary['revision_records']}")
    print(f"Included records:    {summary['included_records']}")
    print(f"Excluded records:    {summary['excluded_records']}")
    print(f"Distinct scenarios:  {summary['distinct_scenarios']}")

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
