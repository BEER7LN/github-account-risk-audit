from __future__ import annotations
import math
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class PolicyError(ValueError):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)


class ReferenceRecord(BaseModel):
    model_config = ConfigDict(frozen=True)
    stratum: str
    feature: str
    A_n: int
    B_n: int
    A_direction: Literal[-1, 0, 1]
    rank_effect: float | None
    A_p25: float | None
    A_p75: float | None
    A_present_count: int | None = Field(default=None, ge=0)
    A_profile_n: int | None = Field(default=None, ge=0)
    A_true_count: int | None = Field(default=None, ge=0)
    A_false_count: int | None = Field(default=None, ge=0)
    A_null_count: int | None = Field(default=None, ge=0)
    B_profile_n: int | None = Field(default=None, ge=0)
    B_true_count: int | None = Field(default=None, ge=0)
    B_false_count: int | None = Field(default=None, ge=0)
    B_null_count: int | None = Field(default=None, ge=0)


class Reference(BaseModel):
    model_config = ConfigDict(frozen=True)
    scope: str
    label_mapping: dict[str, str | int]
    records: tuple[ReferenceRecord, ...]
    effect_threshold: float
    minimum_nonmissing_per_cohort: int


def empirical_direction(record: ReferenceRecord | None, minimum_n: int) -> int:
    if (
        record is None
        or min(record.A_n, record.B_n) < minimum_n
        or record.rank_effect is None
        or (not math.isfinite(record.rank_effect))
    ):
        return 0
    return (record.rank_effect > 0) - (record.rank_effect < 0)


def hiring_target(
    record: ReferenceRecord, value: bool | None, minimum_n: int
) -> tuple[bool | None, int]:
    a_n, b_n = (record.A_profile_n, record.B_profile_n)
    if a_n is None or b_n is None or min(a_n, b_n) < max(minimum_n, 1):
        return (value, 0)
    a_counts = {
        True: record.A_true_count,
        False: record.A_false_count,
        None: record.A_null_count,
    }
    b_counts = {
        True: record.B_true_count,
        False: record.B_false_count,
        None: record.B_null_count,
    }
    differences: dict[bool | None, int] = {}
    for state, a_count in a_counts.items():
        b_count = b_counts[state]
        if a_count is None or b_count is None:
            return (value, 0)
        differences[state] = a_count * b_n - b_count * a_n
    direction = (differences[value] > 0) - (differences[value] < 0)
    if direction >= 0:
        return (value, direction)
    destinations = [state for state, delta in differences.items() if delta > 0]
    if not destinations:
        return (value, 0)
    target = max(destinations, key=lambda state: (differences[state], state is None))
    return (target, direction)
