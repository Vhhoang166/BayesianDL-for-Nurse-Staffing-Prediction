#!/usr/bin/env python3
"""Refuse Q3 2025 confirmation until data, config hash, and git state are frozen."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "dataset" / "pbj_data_florida_with_rating_q3_2025.csv"
CONFIG_FILE = ROOT / 'week 9' / 'visualizations' / "statewide_2025" / "confirmation_config_q3_2025.json"
STATUS_FILE = ROOT / 'week 9' / 'visualizations' / "statewide_2025" / "confirmation_preflight_status.json"
EXPECTED_CONFIG_SHA256 = "b1e7d096b22c1507f8ff2fdda8a7dc3c430be7b3cb43d39bd966b40f77f96fc6"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    config_hash = sha256(CONFIG_FILE)
    status_lines = subprocess.run(
        ["git", "status", "--porcelain"], cwd=ROOT, check=True,
        text=True, capture_output=True,
    ).stdout.splitlines()
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, check=True,
        text=True, capture_output=True,
    ).stdout.strip()
    checks = {
        "q3_2025_data_present": DATA_FILE.exists(),
        "confirmation_config_hash_matches": config_hash == EXPECTED_CONFIG_SHA256,
        "git_worktree_clean": len(status_lines) == 0,
    }
    status = {
        "ready_for_one_time_confirmation": all(checks.values()),
        "checks": checks,
        "confirmation_config_sha256": config_hash,
        "expected_confirmation_config_sha256": EXPECTED_CONFIG_SHA256,
        "q3_2025_data_sha256": sha256(DATA_FILE) if DATA_FILE.exists() else None,
        "git_commit": commit,
        "git_changed_path_count": len(status_lines),
        "next_action": (
            "run the frozen confirmation exactly once"
            if all(checks.values())
            else "add the Q3 2025 file and create a clean frozen commit before any outcome inspection"
        ),
    }
    with STATUS_FILE.open("w", encoding="utf-8") as stream:
        json.dump(status, stream, indent=2)
        stream.write("\n")
    print(json.dumps(status, indent=2))
    if not all(checks.values()):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
