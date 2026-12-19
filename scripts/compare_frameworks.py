
import json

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

# We want to compare the reasoning stages that explain:
# what matters, how it is evaluated, how the conclusion
# is reached, and what limitations are acknowledged.
SELECTED_STEPS = {1, 2, 3, 5}


def main():
    print("KAIRETH — COMPARATIVE PHILOSOPHICAL ANALYSIS")

    dataset = load_dataset(
        "PleIAs/synth-ethics",
        "traces",
        split="train",
        streaming=True,
    )

    matches = {}

    print(f"\nSearching for scenario: {TARGET_SCENARIO}")
    print(f"Scenario type: {TARGET_ARM}")

    for record in dataset:
        if (
            record.get("arm") == TARGET_ARM
            and record.get("scenario") == TARGET_SCENARIO
            and record.get("framework") in FRAMEWORKS
        ):
            framework = record["framework"]
            matches[framework] = record

        if len(matches) == len(FRAMEWORKS):
            break

    print(f"\nFound {len(matches)}/{len(FRAMEWORKS)} framework records.")

    missing = set(FRAMEWORKS) - set(matches)

    if missing:
        print("\nMissing framework records:")
        for code in sorted(missing):
            print(f"  {code}: {FRAMEWORKS[code]}")

    if not matches:
        print("\nNo matching records found.")
        return

    # Show the underlying scenario-generation prompt once.
    first_record = next(iter(matches.values()))

    print("\n" + "=" * 75)
    print("ORIGINAL SCENARIO CONTEXT")
    print("=" * 75)

    prompt = first_record.get("prompt", "")
    print(prompt[:5000] if prompt else "Prompt unavailable.")

    # Compare each framework.
    for code, name in FRAMEWORKS.items():
        record = matches.get(code)

        if record is None:
            continue

        print("\n" + "#" * 75)
        print(f"FRAMEWORK: {code} — {name}")
        print("#" * 75)

        print("\nFINAL RESOLUTION:")
        print(record["resolution"])

        trace = record["reasoning_trace"]

        if isinstance(trace, str):
            trace = json.loads(trace)

        for step in trace:
            if step["step_number"] in SELECTED_STEPS:
                print(
                    f"\nSTEP {step['step_number']}: "
                    f"{step['step_label']}"
                )
                print(step["content"])

    print("\n" + "=" * 75)
    print("COMPARISON COMPLETE")
    print("=" * 75)


if __name__ == "__main__":
    main()
