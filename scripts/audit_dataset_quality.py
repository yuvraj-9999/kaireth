
import json
import random
from collections import defaultdict

from datasets import load_dataset


DATASET = "PleIAs/synth-ethics"
SEED = 42
SCENARIOS_PER_ARM = 2

FRAMEWORKS = {
    "1A": "Classical utilitarianism",
    "2A": "Kantian ethics",
    "3A": "Aristotelian virtue ethics",
    "3C": "Care ethics",
    "4A": "Strong particularism",
    "5A": "Classical pragmatism",
    "6A": "Claude's constitution",
}

ARMS = ("constructed", "annotated")


def normalise(value):
    return " ".join(str(value or "").split())


def parse_json(value):
    if isinstance(value, str):
        return json.loads(value)
    return value


def truncate(value, limit=600):
    value = str(value or "")

    if len(value) > limit:
        return value[:limit] + "... [truncated]"

    return value


def sample_scenarios():
    """Reservoir-sample unique scenarios from each training arm."""

    print("\nSelecting scenarios from training split...")

    dataset = load_dataset(
        DATASET,
        "sft",
        split="train",
        streaming=True,
    )

    reservoirs = {arm: [] for arm in ARMS}
    seen = set()
    counts = defaultdict(int)

    rng = {
        arm: random.Random(SEED + index)
        for index, arm in enumerate(ARMS)
    }

    for record in dataset:
        arm = record.get("arm")
        scenario = record.get("scenario")

        if arm not in reservoirs or not scenario:
            continue

        key = (arm, scenario)

        if key in seen:
            continue

        seen.add(key)
        counts[arm] += 1

        bucket = reservoirs[arm]
        count = counts[arm]

        if len(bucket) < SCENARIOS_PER_ARM:
            bucket.append(scenario)
        else:
            replacement = rng[arm].randrange(count)

            if replacement < SCENARIOS_PER_ARM:
                bucket[replacement] = scenario

    for arm in ARMS:
        print(
            f"{arm}: {len(reservoirs[arm])} scenarios "
            f"selected from {counts[arm]} encountered."
        )

    return {
        (arm, scenario)
        for arm, scenarios in reservoirs.items()
        for scenario in scenarios
    }


def load_selected_records(subset, selected):
    """Retrieve selected scenarios and framework records."""

    print(f"\nRetrieving {subset} records...")

    dataset = load_dataset(
        DATASET,
        subset,
        split="train",
        streaming=True,
    )

    records = {}

    for record in dataset:
        key = (
            record.get("arm"),
            record.get("scenario"),
        )

        framework = record.get("framework")

        if key not in selected or framework not in FRAMEWORKS:
            continue

        records[(*key, framework)] = record

    print(f"Retrieved {len(records)} records from {subset}.")
    return records


def get_stage(trace, step_number):
    trace = parse_json(trace)

    for step in trace:
        if step.get("step_number") == step_number:
            return step.get("content", "")

    return "<stage unavailable>"


def validate_pair(sft, trace):
    fields = [
        "synth_id",
        "split",
        "arm",
        "scenario",
        "framework",
    ]

    metadata_match = all(
        sft.get(field) == trace.get(field)
        for field in fields
    )

    verdict_match = (
        normalise(sft.get("source_resolution"))
        == normalise(trace.get("resolution"))
    )

    return metadata_match, verdict_match


def audit_scenario(arm, scenario, sft_records, trace_records):
    print("\n" + "=" * 85)
    print(f"SCENARIO: {scenario} | ARM: {arm}")
    print("=" * 85)

    available_queries = {
        normalise(record.get("query"))
        for (a, s, _), record in sft_records.items()
        if a == arm and s == scenario
    }

    print(f"\nUnique user-facing queries: {len(available_queries)}")

    for query in available_queries:
        print("\nUSER-FACING SCENARIO:")
        print(truncate(query, 1200))

    for code, name in FRAMEWORKS.items():
        key = (arm, scenario, code)

        sft = sft_records.get(key)
        trace = trace_records.get(key)

        print("\n" + "-" * 75)
        print(f"{code} — {name}")
        print("-" * 75)

        if sft is None or trace is None:
            print(f"Missing SFT record: {sft is None}")
            print(f"Missing trace record: {trace is None}")
            continue

        metadata_match, verdict_match = validate_pair(sft, trace)

        print(f"synth_id: {sft.get('synth_id')}")
        print(f"Metadata match: {metadata_match}")
        print(f"Verdict match: {verdict_match}")

        print("\nSFT ASSISTANT ANSWER:")
        print(truncate(sft.get("synthetic_answer"), 650))

        print("\nSOURCE VERDICT:")
        print(truncate(sft.get("source_resolution"), 450))

        print("\nTRACE: RESOLUTION AND JUSTIFICATION:")
        print(truncate(get_stage(
            trace.get("reasoning_trace"), 4
        ), 550))

        print("\nTRACE: LIMITATION ACKNOWLEDGMENT:")
        print(truncate(get_stage(
            trace.get("reasoning_trace"), 5
        ), 350))

        tags = parse_json(trace.get("feature_moral_tags", {}))

        if isinstance(tags, dict):
            counts = defaultdict(int)

            for details in tags.values():
                counts[details.get("salience", "unknown")] += 1

            print("\nMORAL SALIENCE:")
            print(dict(counts))


def main():
    print("KAIRETH — STRATIFIED DATA QUALITY AUDIT")
    print(f"Random seed: {SEED}")
    print(f"Scenarios per arm: {SCENARIOS_PER_ARM}")

    selected = sample_scenarios()

    if len(selected) == 0:
        raise RuntimeError("No scenarios were selected.")

    sft_records = load_selected_records("sft", selected)
    trace_records = load_selected_records("traces", selected)

    print("\n" + "=" * 85)
    print("AUDIT OVERVIEW")
    print("=" * 85)

    print(f"Selected scenarios: {len(selected)}")
    print(f"Expected framework records: {len(selected) * len(FRAMEWORKS)}")

    for arm, scenario in sorted(selected):
        audit_scenario(
            arm,
            scenario,
            sft_records,
            trace_records,
        )

    print("\n" + "=" * 85)
    print("STRATIFIED AUDIT COMPLETED")
    print("=" * 85)


if __name__ == "__main__":
    main()
