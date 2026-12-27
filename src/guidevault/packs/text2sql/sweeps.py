"""Starter Sweep Profiles for the Text2SQL Domain Pack."""

from __future__ import annotations

from collections.abc import Mapping

from guidevault.models import SweepProfile, SweepSlice

COMMERCE_STANDARD = SweepProfile(
    name="commerce_standard",
    description=(
        "Default 5-slice commerce sweep spanning NA/EMEA/APAC, 2025-Q4 through 2026-Q3, "
        "and top_n in {2, 3, 5}."
    ),
    slices=(
        SweepSlice(
            slice_id="na_2025_q4",
            params={
                "region": "NA",
                "quarter": "2025-Q4",
                "start_date": "2025-10-01",
                "end_date": "2026-01-01",
                "top_n": 3,
            },
        ),
        SweepSlice(
            slice_id="emea_2026_q1",
            params={
                "region": "EMEA",
                "quarter": "2026-Q1",
                "start_date": "2026-01-01",
                "end_date": "2026-04-01",
                "top_n": 5,
            },
        ),
        SweepSlice(
            slice_id="apac_2026_q2",
            params={
                "region": "APAC",
                "quarter": "2026-Q2",
                "start_date": "2026-04-01",
                "end_date": "2026-07-01",
                "top_n": 2,
            },
        ),
        SweepSlice(
            slice_id="na_2026_q3",
            params={
                "region": "NA",
                "quarter": "2026-Q3",
                "start_date": "2026-07-01",
                "end_date": "2026-10-01",
                "top_n": 5,
            },
        ),
        SweepSlice(
            slice_id="emea_2026_q2",
            params={
                "region": "EMEA",
                "quarter": "2026-Q2",
                "start_date": "2026-04-01",
                "end_date": "2026-07-01",
                "top_n": 3,
            },
        ),
    ),
)

COMMERCE_EDGE_CASES = SweepProfile(
    name="commerce_edge_cases",
    description=(
        "3 edge-case commerce slices: empty future quarter, exact-cent tie-breaker, and top_n=1."
    ),
    slices=(
        SweepSlice(
            slice_id="empty_future_q",
            params={
                "region": "EMEA",
                "quarter": "2027-Q4",
                "start_date": "2027-10-01",
                "end_date": "2028-01-01",
                "top_n": 3,
            },
        ),
        SweepSlice(
            slice_id="tie_breaker_emea",
            params={
                "region": "EMEA",
                "quarter": "2025-Q4",
                "start_date": "2025-10-01",
                "end_date": "2026-01-01",
                "top_n": 2,
            },
        ),
        SweepSlice(
            slice_id="top_one_apac",
            params={
                "region": "APAC",
                "quarter": "2026-Q1",
                "start_date": "2026-01-01",
                "end_date": "2026-04-01",
                "top_n": 1,
            },
        ),
    ),
)

TEXT2SQL_SWEEP_PROFILES: Mapping[str, SweepProfile] = {
    COMMERCE_STANDARD.name: COMMERCE_STANDARD,
    COMMERCE_EDGE_CASES.name: COMMERCE_EDGE_CASES,
}

__all__ = [
    "COMMERCE_EDGE_CASES",
    "COMMERCE_STANDARD",
    "TEXT2SQL_SWEEP_PROFILES",
]
