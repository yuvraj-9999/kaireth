
from collections import Counter

from kaireth.data.frameworks import CORE_FRAMEWORK_CODES
from kaireth.data.synth_ethics import load_scenario_catalog


def main() -> None:
    catalog = load_scenario_catalog(
        split="train",
        framework_codes=CORE_FRAMEWORK_CODES,
    )

    arm_counts = Counter(
        entry.key.arm for entry in catalog
    )

    framework_scenario_counts = Counter(
        code
        for entry in catalog
        for code in entry.framework_codes
    )

    coverage_counts = Counter(
        len(entry.framework_codes)
        for entry in catalog
    )

    complete_count = sum(
        len(entry.framework_codes) == len(CORE_FRAMEWORK_CODES)
        for entry in catalog
    )

    print("\nKAIRETH — SYNTH-ETHICS SCENARIO CATALOG")
    print("=" * 55)

    print(f"Distinct training scenarios: {len(catalog)}")

    print("\nScenario distribution by arm:")
    for arm, count in sorted(arm_counts.items()):
        print(f"  {arm}: {count}")

    print("\nFramework availability:")
    for code in CORE_FRAMEWORK_CODES:
        print(
            f"  {code}: "
            f"{framework_scenario_counts[code]} scenarios"
        )

    print("\nFramework coverage per scenario:")
    for available_frameworks, scenario_count in sorted(
        coverage_counts.items()
    ):
        print(
            f"  {available_frameworks}/{len(CORE_FRAMEWORK_CODES)} "
            f"frameworks: {scenario_count} scenarios"
        )

    print(
        "\nScenarios containing every core framework: "
        f"{complete_count}"
    )

    incomplete = sorted(
        (
            entry
            for entry in catalog
            if len(entry.framework_codes) < len(CORE_FRAMEWORK_CODES)
        ),
        key=lambda entry: (
            len(entry.framework_codes),
            entry.key.arm,
            entry.key.scenario_id,
        ),
    )

    if incomplete:
        print("\nExamples of scenarios with incomplete framework coverage:")

        for entry in incomplete[:15]:
            missing = sorted(
                set(CORE_FRAMEWORK_CODES)
                - set(entry.framework_codes)
            )

            print(
                f"  {entry.key.arm}/{entry.key.scenario_id}: "
                f"{len(entry.framework_codes)} available, "
                f"missing {', '.join(missing)}"
            )

    print("\nScenario catalog inspection completed!")


if __name__ == "__main__":
    main()
