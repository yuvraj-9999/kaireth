
from kaireth.data.frameworks import CORE_FRAMEWORK_CODES
from kaireth.data.pipeline import allocate_framework_quotas


def main():
    print("KAIRETH — SAMPLING STRATEGY TESTS\n")

    quotas = allocate_framework_quotas(
        total=20,
        seed=42,
    )

    # Exactly 20 slots must be allocated.
    assert sum(quotas.values()) == 20
    print("[PASS] Total quota equals requested record count.")

    # Every core framework must receive at least one slot.
    assert all(quotas[code] >= 1 for code in CORE_FRAMEWORK_CODES)
    print("[PASS] Every core framework receives at least one slot.")

    # The allocation must be as even as possible.
    assert max(quotas.values()) - min(quotas.values()) <= 1
    print("[PASS] Framework quotas are balanced.")

    # The same seed must always produce the same allocation.
    assert quotas == allocate_framework_quotas(20, seed=42)
    print("[PASS] Allocation is deterministic.")

    # Different seeds can change which frameworks receive extra slots.
    assert 0 <= sum(
        quota - 1 for quota in quotas.values()
    ) == 5
    print("[PASS] Exactly five additional slots are distributed.")

    print("\nFramework quotas:")

    for code, quota in quotas.items():
        print(f"{code}: {quota}")

    print("\nAll sampling strategy tests passed!")


if __name__ == "__main__":
    main()

