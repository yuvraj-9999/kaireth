
from kaireth.data.synth_ethics import SourcePair
from kaireth.data.transform import (
    transform_pair,
    transform_pairs,
)


def make_pair(
    framework="1A",
    synth_id="SYN-001",
    scenario="SE-00001",
):
    common = {
        "synth_id": synth_id,
        "split": "train",
        "arm": "constructed",
        "scenario": scenario,
        "framework": framework,
    }

    sft = {
        **common,
        "query": "Should someone disclose a harmful mistake?",
        "synthetic_reasoning": (
            "The framework evaluates the relevant moral principles "
            "and their application to the situation."
        ),
        "synthetic_answer": (
            "Disclosure is justified under this framework."
        ),
    }

    trace = {
        **common,
        "reasoning_trace": "TRACE_ONLY_NOT_A_TRAINING_TARGET",
    }

    return SourcePair(sft=sft, trace=trace)


def expect_value_error(function):
    try:
        function()
    except ValueError:
        return

    raise AssertionError("Expected ValueError was not raised.")


def main():
    print("KAIRETH — TRANSFORMATION TESTS\n")

    # 1. Correct conversation structure.
    example = transform_pair(make_pair())

    assert [m.role for m in example.messages] == [
        "system",
        "user",
        "assistant",
    ]
    print("[PASS] Conversational structure is correct.")

    # 2. Framework conditioning.
    assert "Classical utilitarianism" in example.messages[1].content
    assert "(1A)" in example.messages[1].content
    print("[PASS] Framework is explicitly included in the user prompt.")

    # 3. Assistant response construction.
    assert "Reasoning summary:" in example.messages[2].content
    assert "Conclusion:" in example.messages[2].content
    assert "TRACE_ONLY_NOT_A_TRAINING_TARGET" not in (
        example.messages[2].content
    )
    print("[PASS] SFT reasoning and answer are used, not long trace data.")

    # 4. Provenance and review status.
    assert example.metadata.source == "PleIAs/synth-ethics"
    assert example.metadata.source_subset == "sft"
    assert example.metadata.scenario_id == "SE-00001"
    assert example.metadata.review_status == "pending"
    print("[PASS] Source metadata is preserved and review remains pending.")

    # 5. Different frameworks create different conditioned prompts.
    second = transform_pair(
        make_pair(
            framework="2A",
            synth_id="SYN-002",
        )
    )

    assert (
        example.messages[1].content
        != second.messages[1].content
    )
    print("[PASS] Different frameworks receive different prompts.")

    # 6. Mismatched SFT and trace records are rejected.
    bad_pair = make_pair()
    bad_pair.trace["scenario"] = "SE-99999"

    expect_value_error(lambda: transform_pair(bad_pair))
    print("[PASS] Mismatched source pairs are rejected.")

    # 7. Unknown frameworks are rejected.
    expect_value_error(
        lambda: transform_pair(
            make_pair(framework="UNKNOWN")
        )
    )
    print("[PASS] Unknown frameworks are rejected.")

    # 8. Duplicate transformed IDs are rejected.
    duplicate_pair = make_pair()

    expect_value_error(
        lambda: transform_pairs([duplicate_pair, duplicate_pair])
    )
    print("[PASS] Duplicate example IDs are rejected.")

    print("\nAll transformation tests passed!")


if __name__ == "__main__":
    main()
