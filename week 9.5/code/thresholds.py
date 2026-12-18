"""Source-labeled staffing-threshold configuration for Week 9.5.

Thresholds are analysis inputs, never literals embedded in model code.  The
primary CNA endpoint is a PBJ CNA-only proxy for the Florida staffing benchmark,
not a legal-compliance determination.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class StaffingThreshold:
    threshold_id: str
    outcome: str
    threshold_minutes_per_resident_day: float
    source_hprd: float
    source_staff_category: str
    analysis_staff_category: str
    measurement_alignment: str
    analysis_start: str
    analysis_end: str | None
    status: str
    primary: bool
    source_title: str
    source_url: str
    legal_context_title: str
    legal_context_url: str
    notes: str


def load_thresholds(path: Path) -> list[StaffingThreshold]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("Unsupported staffing-threshold schema version.")
    rows = [StaffingThreshold(**item) for item in payload["thresholds"]]
    ids = [item.threshold_id for item in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Threshold IDs must be unique.")
    return rows


def primary_threshold(path: Path, outcome: str) -> StaffingThreshold:
    matches = [item for item in load_thresholds(path) if item.outcome == outcome and item.primary]
    if len(matches) != 1:
        raise ValueError(f"Expected one primary threshold for {outcome!r}; found {len(matches)}.")
    return matches[0]
