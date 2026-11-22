#!/usr/bin/env python3
# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
"""Validate 5-model multi-angle review JSON reports and BUGS.md references per task."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

REQUIRED_ANGLES = ("conformance", "safety", "performance", "coverage", "spec")
VALID_SEVERITIES = {"P0", "P1", "P2", "P3"}
BLOCKING_SEVERITIES = {"P0", "P1", "P2"}
VALID_VERDICTS = {"PASS", "FAIL"}
BUG_TOKEN_RE = re.compile(r"^BUG-(?:LIBTIFF|CODEC|GEOTIFF|SPEC)-[0-9]{3}$")
BUG_HEADING_RE = re.compile(r"^###\s+(BUG-(?:LIBTIFF|CODEC|GEOTIFF|SPEC)-[0-9]{3})\b")
TASK_ID_RE = re.compile(r"^S[0-2]-T[0-9]{2}$")
SKIP_HASH_DIRS = {"target", ".git", "__pycache__", ".agents"}
SKIP_HASH_FILES = {"TASKS.md"}
SKIP_HASH_SUFFIXES = {".profraw", ".profdata", ".pyc"}
REPORT_REQUIRED_KEYS = {
    "task_id",
    "angle",
    "reviewer_model",
    "git_sha",
    "coverage_summary",
    "bugs_logged",
    "verdict",
    "findings",
}
COV_REQUIRED_KEYS = {"lines_pct", "regions_pct", "functions_pct"}
COV_ALLOWED_KEYS = COV_REQUIRED_KEYS | {"branches_pct"}
FINDING_KEYS = {"id", "severity", "file", "line", "summary", "evidence", "remediation"}


def _reject_nonfinite(val: str) -> Any:
    raise ValueError(f"Non-finite JSON constant not allowed: {val}")


def _hash_file_chunks(hasher: Any, path: Path) -> None:
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            hasher.update(chunk)


def _walk_and_hash(root: Path, hasher: Any) -> None:
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_HASH_DIRS)
        rel_dir = Path(dirpath).relative_to(root)
        for fname in sorted(filenames):
            rel = rel_dir / fname if rel_dir != Path(".") else Path(fname)
            rel_str = rel.as_posix()
            if rel_str in SKIP_HASH_FILES or rel.suffix in SKIP_HASH_SUFFIXES:
                continue
            hasher.update(rel_str.encode("utf-8"))
            hasher.update(b"\0")
            _hash_file_chunks(hasher, root / rel)
            hasher.update(b"\0")


def _is_ignored_status_path(path_str: str) -> bool:
    p = path_str.strip()
    if p.startswith('"') and p.endswith('"'):
        p = p[1:-1]
    return (
        p in SKIP_HASH_FILES
        or p.startswith(".agents/")
        or p == ".agents"
        or Path(p).suffix in SKIP_HASH_SUFFIXES
    )


def compute_workspace_digest(root: Path) -> str:
    """Return git HEAD SHA when clean, or deterministic SHA-256 of workspace sources."""
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        head_sha = proc.stdout.strip()
        st = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
        )
        dirty_paths = [
            line[3:].split(" -> ")[-1]
            for line in st.stdout.splitlines()
            if len(line) > 3 and not _is_ignored_status_path(line[3:].split(" -> ")[-1])
        ]
        if not dirty_paths:
            return head_sha
        dirty_hasher = hashlib.sha256()
        dirty_hasher.update(head_sha.encode("utf-8"))
        dirty_hasher.update(b"\0dirty\0")
        _walk_and_hash(root, dirty_hasher)
        return dirty_hasher.hexdigest()[:16]

    hasher = hashlib.sha256()
    _walk_and_hash(root, hasher)
    return hasher.hexdigest()[:16]


def load_bug_ids(bugs_md_path: Path) -> set[str]:
    """Parse all valid `### BUG-*` headings in BUGS.md outside fenced code blocks."""
    if not bugs_md_path.is_file():
        return set()
    ids: set[str] = set()
    in_fence = False
    for raw_line in bugs_md_path.read_text(encoding="utf-8").splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = BUG_HEADING_RE.match(stripped)
        if m:
            ids.add(m.group(1))
    return ids


def load_measured_coverage_tuples(root: Path) -> list[tuple[float, float, float]] | None:
    """Load `(lines_pct, regions_pct, functions_pct)` scopes from `.agents/coverage_latest.json`."""
    cov_file = root / ".agents" / "coverage_latest.json"
    if not cov_file.is_file():
        return None
    data = json.loads(cov_file.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
    tuples: list[tuple[float, float, float]] = []
    for entry in data.values():
        if isinstance(entry, dict) and all(k in entry for k in ("lines", "regions", "functions")):
            tuples.append(
                (
                    float(entry["lines"]["percent"]),
                    float(entry["regions"]["percent"]),
                    float(entry["functions"]["percent"]),
                )
            )
    return tuples


def _valid_pct(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(float(val))
        and 99.0 < float(val) <= 100.0
    )


def validate_report(
    report: Any,
    task_id: str,
    angle: str,
    expected_sha: str | None,
    known_bugs: set[str],
    measured_scopes: list[tuple[float, float, float]] | None = None,
) -> list[str]:
    """Validate one reviewer's JSON report strictly against SCHEMA.json and gate rules."""
    if not isinstance(report, dict):
        return [f"{task_id}/{angle}: root JSON value must be an object"]
    keys = set(report.keys())
    missing = REPORT_REQUIRED_KEYS - keys
    if missing:
        return [f"{task_id}/{angle}: missing required keys: {sorted(missing)}"]
    extra = keys - REPORT_REQUIRED_KEYS
    if extra:
        return [f"{task_id}/{angle}: unexpected extra keys: {sorted(extra)}"]

    errors: list[str] = []
    if report["task_id"] != task_id:
        errors.append(f"{task_id}/{angle}: task_id `{report['task_id']}` != `{task_id}`")
    if report["angle"] != angle:
        errors.append(f"{task_id}/{angle}: angle `{report['angle']}` != `{angle}`")

    model = report["reviewer_model"]
    if not isinstance(model, str) or len(model.strip()) < 3:
        errors.append(f"{task_id}/{angle}: reviewer_model must be string with minLength 3")

    sha = report["git_sha"]
    if not isinstance(sha, str) or len(sha.strip()) < 7:
        errors.append(f"{task_id}/{angle}: git_sha must be string with minLength 7")
    elif expected_sha is not None and sha != expected_sha:
        errors.append(f"{task_id}/{angle}: stale git_sha `{sha}` != `{expected_sha}`")

    cov = report["coverage_summary"]
    if not isinstance(cov, dict):
        errors.append(f"{task_id}/{angle}: coverage_summary must be an object")
    else:
        cov_keys = set(cov.keys())
        if not COV_REQUIRED_KEYS.issubset(cov_keys) or not cov_keys.issubset(COV_ALLOWED_KEYS):
            errors.append(f"{task_id}/{angle}: invalid coverage_summary keys: {sorted(cov_keys)}")
        else:
            for key in ("lines_pct", "regions_pct", "functions_pct"):
                if not _valid_pct(cov.get(key)):
                    errors.append(
                        f"{task_id}/{angle}: {key}={cov.get(key)} must be finite in (99.0, 100.0]"
                    )
            br = cov.get("branches_pct")
            if br is not None and not _valid_pct(br):
                errors.append(
                    f"{task_id}/{angle}: branches_pct={br} must be null or finite in (99.0, 100.0]"
                )
            if not errors and measured_scopes:
                rep_tuple = (
                    float(cov["lines_pct"]),
                    float(cov["regions_pct"]),
                    float(cov["functions_pct"]),
                )
                if not any(
                    all(abs(a - b) <= 0.05 for a, b in zip(rep_tuple, m)) for m in measured_scopes
                ):
                    errors.append(
                        f"{task_id}/{angle}: coverage_summary {rep_tuple} does not match .agents/coverage_latest.json"
                    )

    bugs = report["bugs_logged"]
    if not isinstance(bugs, list):
        errors.append(f"{task_id}/{angle}: bugs_logged must be an array")
    else:
        for bug_id in bugs:
            if not isinstance(bug_id, str) or not BUG_TOKEN_RE.match(bug_id):
                errors.append(f"{task_id}/{angle}: invalid bug ID format `{bug_id}`")
            elif bug_id not in known_bugs:
                errors.append(f"{task_id}/{angle}: unknown bug ID `{bug_id}` not found in BUGS.md")

    findings = report["findings"]
    if not isinstance(findings, list):
        errors.append(f"{task_id}/{angle}: findings must be an array")
    else:
        for idx, f in enumerate(findings):
            if not isinstance(f, dict) or set(f.keys()) != FINDING_KEYS:
                errors.append(f"{task_id}/{angle}: finding[{idx}] violates schema keys")
                continue
            if not isinstance(f["id"], str) or len(f["id"]) < 3:
                errors.append(f"{task_id}/{angle}: finding[{idx}].id invalid")
            sev = f["severity"]
            if sev not in VALID_SEVERITIES:
                errors.append(f"{task_id}/{angle}: finding[{idx}].severity `{sev}` not in P0..P3")
            elif sev in BLOCKING_SEVERITIES:
                errors.append(
                    f"{task_id}/{angle}: blocking {sev} finding `{f['id']}`: {f['summary']}"
                )
            for sfield in ("file", "summary", "evidence", "remediation"):
                if not isinstance(f[sfield], str) or not f[sfield]:
                    errors.append(f"{task_id}/{angle}: finding[{idx}].{sfield} must be non-empty")
            line_no = f["line"]
            if not isinstance(line_no, int) or isinstance(line_no, bool) or line_no < 0:
                errors.append(f"{task_id}/{angle}: finding[{idx}].line must be integer >= 0")

    verdict = report["verdict"]
    if verdict not in VALID_VERDICTS:
        errors.append(f"{task_id}/{angle}: invalid verdict `{verdict}`")
    elif verdict != "PASS":
        errors.append(f"{task_id}/{angle}: verdict is `{verdict}` (expected PASS)")
    return errors


def validate_task(
    root: Path,
    task_id: str,
    expected_sha: str | None,
    known_bugs: set[str],
    measured_scopes: list[tuple[float, float, float]] | None = None,
) -> list[str]:
    """Validate all 5 distinct-model review reports for a single task ID."""
    if not TASK_ID_RE.match(task_id):
        return [f"Invalid task ID format: {task_id}"]

    task_dir = root / ".agents" / "reviews" / task_id
    errors: list[str] = []
    seen_models: dict[str, str] = {}
    seen_shas: set[str] = set()

    for angle in REQUIRED_ANGLES:
        rpath = task_dir / f"{angle}.json"
        if not rpath.is_file():
            errors.append(f"{task_id}/{angle}: missing report {rpath}")
            continue
        try:
            report = json.loads(rpath.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
        except (ValueError, json.JSONDecodeError) as exc:
            errors.append(f"{task_id}/{angle}: invalid JSON ({exc})")
            continue
        errors.extend(
            validate_report(report, task_id, angle, expected_sha, known_bugs, measured_scopes)
        )
        if isinstance(report, dict):
            sha_val = str(report.get("git_sha", "")).strip()
            if sha_val:
                seen_shas.add(sha_val)
            model = str(report.get("reviewer_model", "")).strip()
            if model:
                if model in seen_models:
                    errors.append(
                        f"{task_id}/{angle}: duplicate reviewer_model `{model}` already used by `{seen_models[model]}`"
                    )
                else:
                    seen_models[model] = angle

    if expected_sha is None and len(seen_shas) > 1:
        errors.append(f"{task_id}: inconsistent git_sha values across angles: {sorted(seen_shas)}")

    return errors


def run_gate(root: Path, task_ids: list[str], historical: bool = False) -> int:
    """Check one or more tasks against the 5-model review gate."""
    expected_sha = None if historical else compute_workspace_digest(root)
    known_bugs = load_bug_ids(root / "BUGS.md")
    measured_scopes = None if historical else load_measured_coverage_tuples(root)
    all_errors: list[str] = []
    for tid in task_ids:
        all_errors.extend(validate_task(root, tid, expected_sha, known_bugs, measured_scopes))

    if all_errors:
        print("REVIEW GATE FAILED:", file=sys.stderr)
        for err in all_errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    mode_str = "historical-digest" if historical else f"digest={expected_sha}"
    print(f"OK: {len(task_ids)} task(s) passed 5/5 distinct-model review gate ({mode_str}).")
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    args = sys.argv[1:] if argv is None else argv
    root = Path(__file__).resolve().parent.parent
    if "--root" in args:
        idx = args.index("--root")
        root = Path(args[idx + 1]).resolve()
        args = args[:idx] + args[idx + 2 :]
    historical = False
    if "--historical" in args:
        historical = True
        args = [a for a in args if a != "--historical"]
    if "--all-tasks" in args:
        historical = True
        rev_dir = root / ".agents" / "reviews"
        args = sorted(
            p.name for p in rev_dir.iterdir() if p.is_dir() and TASK_ID_RE.match(p.name)
        )
    if not args:
        print(
            "Usage: review_gate.py [--root PATH] [--historical|--all-tasks] <TASK_ID>...",
            file=sys.stderr,
        )
        return 2
    if args == ["--digest"]:
        print(compute_workspace_digest(root))
        return 0
    return run_gate(root, args, historical=historical)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
