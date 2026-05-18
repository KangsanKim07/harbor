"""Delete errored trial directories from a harbor job dir.

A trial is considered "errored" if its result.json carries an exception_info
field. Removing the trial dir frees harbor to re-run that trial on the next
job invocation (so long as the JobConfig still matches — see notes below).

You can pass either:
- a single job dir  (`.../<bench>/<timestamp>`), or
- a benchmark dir   (`.../<bench>`)            — every job dir inside is cleaned.

Usage:
    python experiments/clean_errored.py <path>
    python experiments/clean_errored.py <path> --dry-run
    python experiments/clean_errored.py <path> --only-types VerifierTimeoutError,AgentTimeoutError
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path


def looks_like_job_dir(d: Path) -> bool:
    """A job dir has a config.json at its top level (a benchmark dir doesn't)."""
    return (d / "config.json").is_file()


def collect_errors(
    job_dir: Path, only: set[str] | None
) -> tuple[list[tuple[Path, str]], Counter]:
    """Return list of (trial_dir, exc_type) and a counter by exc_type."""
    to_remove: list[tuple[Path, str]] = []
    by_type: Counter = Counter()
    for trial_dir in sorted(job_dir.iterdir()):
        if not trial_dir.is_dir():
            continue
        rp = trial_dir / "result.json"
        if not rp.is_file():
            continue
        try:
            result = json.loads(rp.read_text())
        except json.JSONDecodeError:
            continue
        exc = result.get("exception_info")
        if not exc:
            continue
        exc_type = exc.get("exception_type") or exc.get("type") or "Unknown"
        if only is not None and exc_type not in only:
            continue
        to_remove.append((trial_dir, exc_type))
        by_type[exc_type] += 1
    return to_remove, by_type


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "path",
        type=Path,
        help="Path to a benchmark dir or a single job dir.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print what would be removed without deleting.")
    parser.add_argument(
        "--only-types",
        type=str,
        default=None,
        help="Comma-separated exception types to target (default: all errors).",
    )
    args = parser.parse_args()

    if not args.path.is_dir():
        sys.exit(f"Not a directory: {args.path}")

    only = set(t.strip() for t in args.only_types.split(",")) if args.only_types else None

    # Decide whether path is a job dir or a benchmark dir.
    if looks_like_job_dir(args.path):
        job_dirs = [args.path]
    else:
        job_dirs = sorted(
            d for d in args.path.iterdir() if d.is_dir() and looks_like_job_dir(d)
        )
        if not job_dirs:
            sys.exit(
                f"No job dirs found under {args.path}. "
                f"Pass either a benchmark dir or a specific job dir."
            )

    grand_total = 0
    grand_by_type: Counter = Counter()
    removed_paths: list[tuple[Path, str]] = []

    for jd in job_dirs:
        to_remove, by_type = collect_errors(jd, only)
        if not to_remove and len(job_dirs) > 1:
            continue
        print(f"== {jd.relative_to(args.path) if jd != args.path else jd.name} ==")
        print(f"  errored trials: {len(to_remove)}")
        for t, c in by_type.most_common():
            print(f"    {c:3d}  {t}")
        if args.dry_run and to_remove:
            print("  (dry-run) would remove:")
            for d, t in to_remove:
                print(f"    [{t}] {d.name}")
        print()
        grand_total += len(to_remove)
        grand_by_type.update(by_type)
        removed_paths.extend(to_remove)

    if grand_total == 0:
        print("Nothing to remove.")
        return 0

    if len(job_dirs) > 1:
        print(f"=== TOTAL across {len(job_dirs)} jobs: {grand_total} errors ===")
        for t, c in grand_by_type.most_common():
            print(f"  {c:3d}  {t}")
        print()

    if args.dry_run:
        return 0

    for d, _ in removed_paths:
        shutil.rmtree(d)
    print(f"Removed {grand_total} trial dirs.")
    print()
    print("Next: resume with the SAME sh that originally started the job (config must match).")
    if len(job_dirs) == 1:
        print(f"  bash experiments/run_<bench>.sh --job-name {job_dirs[0].name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
