
from pathlib import Path

from kaireth.data.frameworks import get_framework
from kaireth.data.pipeline import prepare_review_candidates


def main():
    summary = prepare_review_candidates(
        output_path=Path(
            "outputs/review/synth_ethics_candidates.jsonl"
        ),
        max_records=20,
        seed=42,
    )

    print("\nKAIRETH — FRAMEWORK-BALANCED DATASET PREPARATION")
    print("=" * 55)

    print(f"Source records selected: {summary.source_records_selected}")
    print(f"Matched SFT/trace pairs: {summary.matched_pairs}")
    print(f"Unmatched SFT records: {len(summary.unmatched_sft_ids)}")
    print(f"Exported candidates: {summary.exported_examples}")

    print("\nFramework distribution:")
    counts = dict(summary.framework_counts)

    for framework_code, quota in summary.framework_quotas:
        framework_name = get_framework(framework_code)["name"]
        actual = counts[framework_code]

        print(
            f"{framework_code} | {framework_name}: "
            f"{actual}/{quota}"
        )

    if summary.unmatched_sft_ids:
        print("\nUnmatched source IDs:")
        for source_id in summary.unmatched_sft_ids:
            print(f" - {source_id}")

    print(f"\nOutput: {summary.output_path}")
    print("\nAll exported candidates remain pending human review.")


if __name__ == "__main__":
    main()
