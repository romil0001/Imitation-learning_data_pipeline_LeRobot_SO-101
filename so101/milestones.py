from __future__ import annotations

MILESTONE_VALUES: tuple[float, ...] = (0.0, 0.1, 0.3, 0.5, 0.7, 1.0)

MILESTONE_LABELS: dict[float, str] = {
    0.0: "none",
    0.1: "approach",
    0.3: "grasp+lift",
    0.5: "moved",
    0.7: "at location",
    1.0: "placed",
}

MILESTONE_KEYS: dict[str, float] = {
    "0": 0.0,
    "1": 0.1,
    "3": 0.3,
    "5": 0.5,
    "7": 0.7,
    "9": 1.0,
}


def milestone_from_key(ch: str | None) -> float | None:
    if ch is None:
        return None
    return MILESTONE_KEYS.get(ch.strip().lower() if ch != " " else " ")


def format_milestone_prompt() -> str:
    return (
        "Highest milestone?  0=none  1=approach  3=grasp+lift  "
        "5=moved  7=at location  9=placed"
    )


def mean_milestone(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


def milestone_hist(values: list[float]) -> dict[str, int]:
    hist = {f"{v:.1f}": 0 for v in MILESTONE_VALUES}
    for x in values:
        key = f"{float(x):.1f}"
        if key in hist:
            hist[key] += 1
    return hist
