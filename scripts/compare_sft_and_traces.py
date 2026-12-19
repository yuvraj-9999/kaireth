
import json
from collections import Counter

from datasets import load_dataset


TARGET_ARM = "constructed"
TARGET_SCENARIO = "SE-01466"

FRAMEWORKS = {
    "1A": "Classical utilitarianism",
    "2A": "Kantian ethics",
    "3A": "Aristotelian virtue ethics",
    "3C": "Care ethics",
    "4A": "Strong particularism",
}

METADATA_FIELDS = [
    "synth_id",
    "split",
    "arm",
    "scenario",
    "framework",
]


def load_scenario_records(subset):
    print(f"\nLoading {subset} subset...")

    dataset = load_dataset(
        "PleIAs/synth-ethics",
        subset,
        split="train",
        streaming=True,
    )

    matches = {}

    for record in dataset:
        if (
            record.get("arm") == TARGET_ARM
            and record.get("scenario") == TARGET_SCENARIO
            and record.get("framework") in FRAMEWORKS
        ):
            matches[record["framework"]] = record

        if len(matches) == len(FRAMEWORKS):
            break

    print(
        f"Found {len(matches)}/{len(FRAMEWORKS)} "
        f"framework records in {subset}."
    )

    return matches


def parse_json_field(value):
    if isinstance(value, str):
        return json.loads(value)

    return value


def clip(text, limit=1200):
    if not isinstance(text, str):
        return str(text)

    if len(text) <= limit:
        return text

    return text[:limit] + "\n... [display truncated]"


def normalize(text):
    return " ".join(str(text).split())


def compare_records(sft_records, trace_records):
    print("\n" + "=" * 80)
    print("RECORD JOIN VALIDATION")
    print("=" * 80)

    sft_ids = {
        record["synth_id"]
        for record in sft_records.values()
    }

    trace_ids = {
        record["synth_id"]
        for record in trace_records.values()
    }

    print(f"SFT records: {len(sft_records)}")
    print(f"Trace records: {len(trace_records)}")
    print(f"Matching synth_id values: {sft_ids == trace_ids}")

    if sft_ids != trace_ids:
        print("ERROR: The two subsets do not contain the same IDs.")
        return False

    valid = True

    for code in FRAMEWORKS:
        sft = sft_records[code]
        trace = trace_records[code]

        metadata_match = all(
            sft.get(field) == trace.get(field)
            for field in METADATA_FIELDS
        )

        verdict_match = (
            normalize(sft.get("source_resolution", ""))
            == normalize(trace.get("resolution", ""))
        )

        print(f"\n{code} — {FRAMEWORKS[code]}")
        print(f"  Metadata match: {metadata_match}")
        print(f"  Verdict match:  {verdict_match}")

        if not metadata_match or not verdict_match:
            valid = False

    return valid


def inspect_sft_queries(sft_records):
    print("\n" + "=" * 80)
    print("USER-FACING SCENARIO")
    print("=" * 80)

    queries = {}

    for code, record in sft_records.items():
        queries[code] = record.get("query", "")

    unique_queries = {
        normalize(query)
        for query in queries.values()
    }

    print(f"Unique user-facing queries: {len(unique_queries)}")

    for code, query in queries.items():
        print(f"\n{code} — {FRAMEWORKS[code]}")
        print(clip(query, 1500))


def inspect_framework_pair(code, sft, trace):
    print("\n" + "#" * 80)
    print(f"{code} — {FRAMEWORKS[code]}")
    print("#" * 80)

    print("\n--- SFT: SHORT REASONING ---")
    print(clip(sft.get("synthetic_reasoning", ""), 1800))

    print("\n--- SFT: ASSISTANT ANSWER ---")
    print(clip(sft.get("synthetic_answer", ""), 1200))

    print("\n--- SOURCE VERDICT ---")
    print(sft.get("source_resolution", ""))

    # Inspect the detailed trace structure without printing
    # the entire generator prompt.
    trace_steps = parse_json_field(
        trace.get("reasoning_trace", [])
    )

    print("\n--- DETAILED TRACE ---")
    print(f"Number of stages: {len(trace_steps)}")

    for step in trace_steps:
        content = step.get("content", "")

        print(
            f"\nStep {step.get('step_number')}: "
            f"{step.get('step_label')}"
        )
        print(f"Content length: {len(content)} characters")
        print(clip(content, 500))

    print("\n--- TRACE VERDICT ---")
    print(trace.get("resolution", ""))

    tags = parse_json_field(
        trace.get("feature_moral_tags", {})
    )

    salience_counts = Counter(
        details.get("salience", "unknown")
        for details in tags.values()
    )

    print("\n--- MORAL SALIENCE SUMMARY ---")
    for category, count in salience_counts.items():
        print(f"{category}: {count}")

    prompt = trace.get("prompt", "")

    print("\n--- GENERATOR PROMPT METADATA ---")
    print(f"Prompt length: {len(prompt)} characters")
    print(clip(prompt, 350))


def main():
    print("KAIRETH — SFT AND TRACE COMPARISON")

    sft_records = load_scenario_records("sft")
    trace_records = load_scenario_records("traces")

    expected = set(FRAMEWORKS)

    if (
        set(sft_records) != expected
        or set(trace_records) != expected
    ):
        print("\nCould not retrieve all five framework records.")
        print("SFT found:", sorted(sft_records))
        print("Traces found:", sorted(trace_records))
        return

    joins_valid = compare_records(
        sft_records,
        trace_records,
    )

    inspect_sft_queries(sft_records)

    for code in FRAMEWORKS:
        inspect_framework_pair(
            code,
            sft_records[code],
            trace_records[code],
        )

    print("\n" + "=" * 80)
    print("FINAL AUDIT SUMMARY")
    print("=" * 80)

    print(f"All five frameworks retrieved: True")
    print(f"All joins and verdicts validated: {joins_valid}")
    print("Comparison completed.")


if __name__ == "__main__":
    main()
