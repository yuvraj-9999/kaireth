
from kaireth.data.synth_ethics import load_paired_records


def main():

    print("KAIRETH — SYNTH-ETHICS LOADER TEST")

    result = load_paired_records(
        split="train",
        framework_codes={"1A", "2A", "3A", "3C", "4A"},
        arms={"constructed"},
        scenario_ids={"SE-01466"},
    )

    print("\nLOADER RESULTS")
    print(f"SFT records selected: {result.sft_count}")
    print(f"Successfully matched: {result.matched_count}")
    print(f"Unmatched SFT records: {len(result.unmatched_sft_ids)}")

    assert result.sft_count == 5
    assert result.matched_count == 5
    assert len(result.unmatched_sft_ids) == 0

    print("\nMATCHED FRAMEWORK RECORDS")

    for pair in result.pairs:

        sft = pair.sft
        trace = pair.trace

        print("\n" + "-" * 60)

        print(f"Framework: {sft['framework']}")
        print(f"SFT ID: {sft['synth_id']}")
        print(f"Trace ID: {trace['synth_id']}")

        print(
            "Framework consistency:",
            sft["framework"] == trace["framework"],
        )

        verdict_matches = (
            sft["source_resolution"] == trace["resolution"]
        )

        assert verdict_matches, (
            f"Verdict mismatch for {sft['synth_id']}"
        )

        print("Verdict consistency:", verdict_matches)

    # Verify that test split access is protected.
    print("\nTEST SPLIT PROTECTION")

    try:
        load_paired_records(split="test")

    except ValueError:
        print("Test split correctly protected.")

    else:
        raise AssertionError(
            "Test split protection failed."
        )

    print("\nAll loader tests passed.")


if __name__ == "__main__":
    main()
