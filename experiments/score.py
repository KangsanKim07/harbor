"""Summarize harbor job results.

Given a directory like `outputs/zeroshot/livecodebench`, iterates over each
depth-1 subdirectory (one per job run / timestamp) and reports per-job stats:
how many trials finished, the average reward, and how many errored out.

Usage:
    python outputs/score.py outputs/zeroshot/livecodebench
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime
from math import comb
from pathlib import Path


def _parse_ts(s: str | None) -> datetime | None:
    if not s:
        return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None


def elapsed_sec(span: dict | None) -> float | None:
    """Return finished_at - started_at in seconds, or None if malformed."""
    if not span:
        return None
    start = _parse_ts(span.get("started_at"))
    end = _parse_ts(span.get("finished_at"))
    if start is None or end is None:
        return None
    return (end - start).total_seconds()


def extract_reward(result: dict) -> float | None:
    """Pull a scalar reward from a trial result.json, or None if missing."""
    vr = result.get("verifier_result")
    if not vr:
        return None
    rewards = vr.get("rewards")
    if rewards is None:
        return None
    values = [v for v in rewards.values() if isinstance(v, (int, float))]
    if not values:
        return None
    return sum(values) / len(values)


def pass_at_k(n: int, c: int, k: int) -> float | None:
    """Unbiased pass@k estimate: probability at least one of k samples passes."""
    if n < k:
        return None
    if n == c:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def compute_pass_at_ks(per_task: dict, ks: list[int]) -> dict[int, tuple[float, int] | None]:
    """Average pass@k over tasks with ≥max(ks) trials for fair comparison. Returns (avg, n_tasks) or None."""
    min_trials = max(ks)
    eligible = {task: rewards for task, rewards in per_task.items() if len(rewards) >= min_trials}
    results: dict[int, list[float]] = {k: [] for k in ks}
    for rewards in eligible.values():
        n = len(rewards)
        c = sum(1 for r in rewards if r > 0)
        for k in ks:
            v = pass_at_k(n, c, k)
            if v is not None:
                results[k].append(v)
    return {
        k: (sum(vs) / len(vs), len(vs)) if vs else None
        for k, vs in results.items()
    }


def scan_job(job_dir: Path) -> dict:
    stats = {
        "n_trial_dirs": 0,
        "n_finished": 0,
        "n_errored": 0,
        "n_no_result": 0,
        "n_no_reward": 0,
        "sum_reward": 0.0,
        "n_turns": 0,
        "sum_turns": 0,
        "n_elapsed": 0,
        "sum_elapsed": 0.0,
        "n_tokens": 0,
        "sum_input_tokens": 0,
        "sum_output_tokens": 0,
        "sum_cache_tokens": 0,
        "n_cost": 0,
        "sum_cost": 0.0,
        "per_task": defaultdict(list),
        "errors_by_type": defaultdict(int),
    }

    for trial_dir in sorted(job_dir.iterdir()):
        if not trial_dir.is_dir():
            continue
        stats["n_trial_dirs"] += 1

        result_path = trial_dir / "result.json"
        if not result_path.exists():
            stats["n_no_result"] += 1
            continue

        try:
            result = json.loads(result_path.read_text())
        except json.JSONDecodeError:
            stats["n_no_result"] += 1
            continue

        exc = result.get("exception_info")
        if exc:
            if isinstance(exc, dict):
                exc_type = exc.get("exception_type") or exc.get("type") or "Unknown"
            else:
                exc_type = type(exc).__name__
            # ValidationError likely means reward.json had non-numeric fields;
            # fall back to reading it directly.
            if exc_type == "ValidationError":
                fallback_path = trial_dir / "verifier" / "reward.json"
                if fallback_path.exists():
                    try:
                        data = json.loads(fallback_path.read_text())
                        numeric = {k: v for k, v in data.items() if isinstance(v, (int, float))}
                        if numeric:
                            result = dict(result)
                            result["verifier_result"] = {"rewards": numeric}
                            exc = None
                    except (ValueError, OSError):
                        pass
            if exc:
                stats["n_errored"] += 1
                stats["errors_by_type"][exc_type] += 1
                continue

        reward = extract_reward(result)
        if reward is None:
            stats["n_no_reward"] += 1
            continue

        stats["n_finished"] += 1
        stats["sum_reward"] += reward

        task = result.get("task_name") or trial_dir.name.split("__", 1)[0]
        stats["per_task"][task].append(reward)

        ar = result.get("agent_result") or {}
        meta = ar.get("metadata") or {}
        n_ep = meta.get("n_episodes")
        if isinstance(n_ep, int):
            stats["n_turns"] += 1
            stats["sum_turns"] += n_ep

        agent_sec = elapsed_sec(result.get("agent_execution"))
        verifier_sec = elapsed_sec(result.get("verifier"))
        if agent_sec is not None or verifier_sec is not None:
            stats["n_elapsed"] += 1
            stats["sum_elapsed"] += (agent_sec or 0.0) + (verifier_sec or 0.0)

        in_tok = ar.get("n_input_tokens")
        out_tok = ar.get("n_output_tokens")
        if isinstance(in_tok, int) or isinstance(out_tok, int):
            stats["n_tokens"] += 1
            stats["sum_input_tokens"] += in_tok or 0
            stats["sum_output_tokens"] += out_tok or 0
            cache_tok = ar.get("n_cache_tokens")
            if isinstance(cache_tok, int):
                stats["sum_cache_tokens"] += cache_tok

        cost = ar.get("cost_usd")
        if isinstance(cost, (int, float)):
            stats["n_cost"] += 1
            stats["sum_cost"] += cost

    return stats


def print_job(job_dir: Path, stats: dict) -> None:
    n_fin = stats["n_finished"]
    avg = stats["sum_reward"] / n_fin if n_fin else 0.0

    avg_turns = stats["sum_turns"] / stats["n_turns"] if stats["n_turns"] else 0.0
    avg_elapsed = stats["sum_elapsed"] / stats["n_elapsed"] if stats["n_elapsed"] else 0.0
    n_tok = stats["n_tokens"]
    avg_in = stats["sum_input_tokens"] / n_tok if n_tok else 0.0
    avg_out = stats["sum_output_tokens"] / n_tok if n_tok else 0.0
    avg_cache = stats["sum_cache_tokens"] / n_tok if n_tok else 0.0
    avg_cost = stats["sum_cost"] / stats["n_cost"] if stats["n_cost"] else 0.0

    print(f"== {job_dir.name} ==")
    print(f"  trial dirs        : {stats['n_trial_dirs']}")
    print(f"  finished          : {n_fin}")
    print(f"  avg reward        : {avg:.4f}")
    print(f"  avg turns         : {avg_turns:.2f}  (over {stats['n_turns']} trials)")
    print(f"  avg agent+verif   : {avg_elapsed:.2f}s  (over {stats['n_elapsed']} trials)")
    print(f"  avg input tokens  : {avg_in:,.0f}  (over {n_tok} trials)")
    print(f"  avg output tokens : {avg_out:,.0f}")
    print(f"  avg cache tokens  : {avg_cache:,.0f}")
    print(f"  avg cost (USD)    : ${avg_cost:.4f}  (over {stats['n_cost']} trials, total ${stats['sum_cost']:.2f})")
    print(f"  errored           : {stats['n_errored']}")
    print(f"  unfinished        : {stats['n_no_result']}")
    if stats["n_no_reward"]:
        print(f"  no reward         : {stats['n_no_reward']}")
    if stats["errors_by_type"]:
        for exc_type, count in sorted(
            stats["errors_by_type"].items(), key=lambda kv: -kv[1]
        ):
            print(f"      {exc_type}: {count}")

    if stats["per_task"]:
        task_means = [sum(rs) / len(rs) for rs in stats["per_task"].values()]
        avg_task_mean = sum(task_means) / len(task_means)
        print(f"  tasks seen        : {len(task_means)}")
        print(f"  avg of per-task   : {avg_task_mean:.4f}")
        pak = compute_pass_at_ks(stats["per_task"], [1, 3, 5])
        for k in (1, 3, 5):
            entry = pak[k]
            if entry is not None:
                avg, nt = entry
                print(f"  pass@{k}            : {avg:.4f}  (over {nt} tasks)")
            else:
                print(f"  pass@{k}            : n/a")
    print()


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "path",
        type=Path,
        help="Directory whose depth=1 subdirs are job runs.",
    )
    parser.add_argument(
        "--no-aggregate",
        action="store_true",
        help="Skip the cross-job aggregate at the end.",
    )
    args = parser.parse_args()

    if not args.path.is_dir():
        sys.exit(f"Not a directory: {args.path}")

    job_dirs = sorted(d for d in args.path.iterdir() if d.is_dir())
    if not job_dirs:
        sys.exit(f"No subdirectories found in {args.path}")

    agg = {
        "n_trial_dirs": 0,
        "n_finished": 0,
        "n_errored": 0,
        "n_no_result": 0,
        "n_no_reward": 0,
        "sum_reward": 0.0,
        "n_turns": 0,
        "sum_turns": 0,
        "n_elapsed": 0,
        "sum_elapsed": 0.0,
        "n_tokens": 0,
        "sum_input_tokens": 0,
        "sum_output_tokens": 0,
        "sum_cache_tokens": 0,
        "n_cost": 0,
        "sum_cost": 0.0,
        "per_task": defaultdict(list),
        "errors_by_type": defaultdict(int),
    }
    for jd in job_dirs:
        stats = scan_job(jd)
        print_job(jd, stats)
        for k in (
            "n_trial_dirs", "n_finished", "n_errored", "n_no_result", "n_no_reward",
            "n_turns", "sum_turns", "n_elapsed",
            "n_tokens", "sum_input_tokens", "sum_output_tokens", "sum_cache_tokens",
            "n_cost",
        ):
            agg[k] += stats[k]
        agg["sum_reward"] += stats["sum_reward"]
        agg["sum_elapsed"] += stats["sum_elapsed"]
        agg["sum_cost"] += stats["sum_cost"]
        for task, rewards in stats["per_task"].items():
            agg["per_task"][task].extend(rewards)
        for et, c in stats["errors_by_type"].items():
            agg["errors_by_type"][et] += c

    if not args.no_aggregate and len(job_dirs) > 1:
        n_fin = agg["n_finished"]
        avg = agg["sum_reward"] / n_fin if n_fin else 0.0
        avg_turns = agg["sum_turns"] / agg["n_turns"] if agg["n_turns"] else 0.0
        avg_elapsed = agg["sum_elapsed"] / agg["n_elapsed"] if agg["n_elapsed"] else 0.0
        n_tok = agg["n_tokens"]
        avg_in = agg["sum_input_tokens"] / n_tok if n_tok else 0.0
        avg_out = agg["sum_output_tokens"] / n_tok if n_tok else 0.0
        avg_cache = agg["sum_cache_tokens"] / n_tok if n_tok else 0.0
        avg_cost = agg["sum_cost"] / agg["n_cost"] if agg["n_cost"] else 0.0
        print(f"== AGGREGATE ({len(job_dirs)} jobs) ==")
        print(f"  trial dirs        : {agg['n_trial_dirs']}")
        print(f"  finished          : {n_fin}")
        print(f"  avg reward        : {avg:.4f}")
        print(f"  avg turns         : {avg_turns:.2f}  (over {agg['n_turns']} trials)")
        print(f"  avg agent+verif   : {avg_elapsed:.2f}s  (over {agg['n_elapsed']} trials)")
        print(f"  avg input tokens  : {avg_in:,.0f}  (over {n_tok} trials)")
        print(f"  avg output tokens : {avg_out:,.0f}")
        print(f"  avg cache tokens  : {avg_cache:,.0f}")
        print(f"  avg cost (USD)    : ${avg_cost:.4f}  (over {agg['n_cost']} trials, total ${agg['sum_cost']:.2f})")
        print(f"  errored           : {agg['n_errored']}")
        print(f"  unfinished        : {agg['n_no_result']}")
        if agg["errors_by_type"]:
            for exc_type, count in sorted(
                agg["errors_by_type"].items(), key=lambda kv: -kv[1]
            ):
                print(f"      {exc_type}: {count}")
        if agg["per_task"]:
            pak = compute_pass_at_ks(agg["per_task"], [1, 3, 5])
            for k in (1, 3, 5):
                v = pak[k]
                print(f"  pass@{k}            : {v:.4f}" if v is not None else f"  pass@{k}            : n/a (need ≥{k} trials per task)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
