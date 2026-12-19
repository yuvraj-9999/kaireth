
from itertools import islice
import json

from datasets import get_dataset_config_names, load_dataset


def print_preview(title, dataset, fields, count=2):
    print(f"\n{'=' * 75}")
    print(title)
    print("=" * 75)

    for index, record in enumerate(islice(dataset, count), start=1):
        print(f"\n--- Record {index} ---")

        for field in fields:
            value = record.get(field, "<not available>")

            if isinstance(value, str) and len(value) > 1400:
                value = value[:1400] + "... [truncated]"

            print(f"\n{field}:")
            print(value)


def inspect_synth_ethics():
    print("\nInspecting Synth-Ethics...")

    dataset = load_dataset(
        "PleIAs/synth-ethics",
        "sft",
        split="train",
        streaming=True,
    )

    fields = [
        "synth_id",
        "split",
        "framework",
        "query",
        "synthetic_reasoning",
        "synthetic_answer",
        "source_resolution",
    ]

    print_preview(
        "SYNTH-ETHICS TRAINING RECORDS",
        dataset,
        fields,
    )



def inspect_moral_stories():
    print("\nInspecting Moral Stories...")

    data_url = (
        "https://huggingface.co/datasets/"
        "demelin/moral_stories/resolve/main/"
        "data/moral_stories_full.jsonl"
    )

    dataset = load_dataset(
        "json",
        data_files={"train": data_url},
        split="train",
        streaming=True,
    )

    fields = [
        "ID",
        "norm",
        "situation",
        "intention",
        "moral_action",
        "moral_consequence",
        "immoral_action",
        "immoral_consequence",
        "label",
    ]

    print_preview(
        "MORAL STORIES RECORDS",
        dataset,
        fields,
        count=3,
    )



import json


def inspect_synth_traces():
    print("\nInspecting Synth-Ethics detailed traces...")

    dataset = load_dataset(
        "PleIAs/synth-ethics",
        "traces",
        split="train",
        streaming=True,
    )

    for record in islice(dataset, 1):

        print("\n" + "=" * 75)
        print("SYNTH-ETHICS COMPLETE TRACE")
        print("=" * 75)

        for field in [
            "synth_id",
            "split",
            "arm",
            "scenario",
            "framework",
        ]:
            print(f"\n{field}: {record.get(field)}")

        # Parse the five-step reasoning trace.
        trace = json.loads(record["reasoning_trace"])

        print("\n" + "-" * 75)
        print("FIVE REASONING STAGES")
        print("-" * 75)

        for step in trace:
            print(f"\nSTEP {step['step_number']}: {step['step_label']}")
            print(step["content"])

        print("\n" + "-" * 75)
        print("FINAL RESOLUTION")
        print("-" * 75)
        print(record["resolution"])

        # Parse feature-level moral annotations.
        tags = json.loads(record["feature_moral_tags"])

        print("\n" + "-" * 75)
        print("MORAL SALIENCE TAGS")
        print("-" * 75)

        for feature, details in tags.items():
            print(f"\nFeature: {feature}")
            print(f"Salience: {details.get('salience')}")
            print(f"Reason: {details.get('reason')}")

        print("\n" + "=" * 75)
        print("COMPLETE TRACE INSPECTION FINISHED")
        print("=" * 75)



def main():
    print("KAIRETH — DATASET INSPECTION")
    print("Streaming enabled. Only a few records will be inspected.")

    inspect_synth_ethics()
    inspect_moral_stories()
    inspect_synth_traces()

    print("\nDataset inspection completed.")


if __name__ == "__main__":
    main()
