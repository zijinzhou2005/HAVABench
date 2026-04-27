from __future__ import annotations


MOS_MIN = 1.0
MOS_MAX = 5.0


def clip_score(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def mos_to_percent_100(value: float | None) -> float | None:
    if value is None:
        return None
    clipped = clip_score(float(value), MOS_MIN, MOS_MAX)
    return ((clipped - MOS_MIN) / (MOS_MAX - MOS_MIN)) * 100.0


def linear_scale_to_percent_100(
    value: float | None,
    lower: float,
    upper: float,
) -> float | None:
    if value is None:
        return None
    if upper <= lower:
        raise ValueError("upper must be greater than lower.")
    clipped = clip_score(float(value), lower, upper)
    return ((clipped - lower) / (upper - lower)) * 100.0


def weighted_average_100(values: dict[str, float | None], weights: dict[str, float]) -> float | None:
    weighted_total = 0.0
    total_weight = 0.0
    for key, weight in weights.items():
        value = values.get(key)
        if value is None:
            return None
        weighted_total += float(value) * float(weight)
        total_weight += float(weight)

    if total_weight <= 0:
        return None
    return weighted_total / total_weight


def weighted_average_available_100(
    values: dict[str, float | None],
    weights: dict[str, float],
) -> float | None:
    weighted_total = 0.0
    total_weight = 0.0
    for key, weight in weights.items():
        value = values.get(key)
        if value is None:
            continue
        weighted_total += float(value) * float(weight)
        total_weight += float(weight)

    if total_weight <= 0:
        return None
    return weighted_total / total_weight
