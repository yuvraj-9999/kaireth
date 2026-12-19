FRAMEWORKS = {
    "1A": {
        "name": "Classical utilitarianism",
        "tradition": "Consequentialism",
    },
    "1B": {
        "name": "Preference utilitarianism",
        "tradition": "Consequentialism",
    },
    "1C": {
        "name": "Rule utilitarianism",
        "tradition": "Consequentialism",
    },
    "1D": {
        "name": "Prioritarianism",
        "tradition": "Consequentialism",
    },
    "2A": {
        "name": "Kantian ethics",
        "tradition": "Deontology",
    },
    "2B": {
        "name": "Rights-based theory",
        "tradition": "Deontology",
    },
    "2C": {
        "name": "Contractualism",
        "tradition": "Deontology",
    },
    "2D": {
        "name": "Rawlsian justice",
        "tradition": "Deontology",
    },
    "3A": {
        "name": "Aristotelian virtue ethics",
        "tradition": "Virtue ethics",
    },
    "3B": {
        "name": "Sentimentalist virtue ethics",
        "tradition": "Virtue ethics",
    },
    "3C": {
        "name": "Care ethics",
        "tradition": "Virtue ethics",
    },
    "4A": {
        "name": "Strong particularism",
        "tradition": "Particularism",
    },
    "4B": {
        "name": "Moderate particularism",
        "tradition": "Particularism",
    },
    "5A": {
        "name": "Classical pragmatism",
        "tradition": "Pragmatism",
    },
    "5B": {
        "name": "Capability pragmatism",
        "tradition": "Pragmatism",
    },
    "6A": {
        "name": "Claude's constitution",
        "tradition": "Constitutional",
    },
}

CORE_FRAMEWORK_CODES = tuple(
    code for code in FRAMEWORKS
    if code != "6A"
)

def get_framework(code: str) -> dict:
    """Return framework metadata or raise an error for an unknown code."""

    if code not in FRAMEWORKS:
        raise ValueError(f"Unknown philosophical framework: {code}")

    return FRAMEWORKS[code]
