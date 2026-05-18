"""
Build LlamaFactory alpaca-format train/val/test splits from zeroshot experiment outputs.

For each task with exactly 5 valid trials (no infra errors; AgentTimeoutError = score 0):
  - instruction: contents of instruction.md
  - output: "reward: {avg_reward:.4f}\nduration: {avg_duration:.1f}"

Split 8:1:1 per benchmark, seed=42.
Outputs saved to experiments/estimate/data/{split}.json
"""

import json
import random
from datetime import datetime, timezone
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm

OUTPUTS_DIR = Path("/c2/kangsan/Scheduling/harbor/outputs/zeroshot")
TASK_CACHE  = Path("~/.cache/harbor/tasks").expanduser()
OUT_DIR     = Path(__file__).parent / "data"
OUT_DIR.mkdir(exist_ok=True)

SEED = 42


def is_agent_timeout(exc):
    return isinstance(exc, dict) and exc.get("exception_type") == "AgentTimeoutError"


def trial_valid(exc):
    return exc is None or is_agent_timeout(exc)


def parse_dt(s):
    if s is None:
        return None
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def trial_duration(result):
    """agent_execution + verifier elapsed seconds."""
    total = 0.0
    for phase in ("agent_execution", "verifier"):
        p = result.get(phase) or {}
        s, f = parse_dt(p.get("started_at")), parse_dt(p.get("finished_at"))
        if s and f:
            total += (f - s).total_seconds()
    return total


def find_instruction(task_name, task_id):
    """Return instruction text or None."""
    # Local dataset: task_id has only 'path'
    if task_id and "git_url" not in task_id:
        p = Path(task_id["path"]) / "instruction.md"
        if p.exists():
            return p.read_text()
        return None

    # Registry dataset: search cache by task_name
    matches = list(TASK_CACHE.glob(f"*/{task_name}/instruction.md"))
    if matches:
        return matches[0].read_text()
    return None


# ── Collect valid 5-trial tasks ───────────────────────────────────────────────

# key = (bench, run_dir, task_name)  ->  list of (reward, duration)
task_data = defaultdict(list)

bench_dirs = sorted([d for d in OUTPUTS_DIR.iterdir() if d.is_dir()])
for bench_dir in tqdm(bench_dirs, desc="Benchmarks"):
    bench_name = bench_dir.name
    trial_dirs = [
        td
        for rd in bench_dir.iterdir() if rd.is_dir()
        for td in rd.iterdir() if td.is_dir()
    ]
    for trial_dir in tqdm(trial_dirs, desc=f"  {bench_name}", leave=False):
        rp = trial_dir / "result.json"
        if not rp.exists():
            continue
        try:
            result = json.loads(rp.read_text())
        except Exception:
            continue

        exc  = result.get("exception_info")
        if not trial_valid(exc):
            continue  # infra error → skip entirely

        task_name = result.get("task_name") or "__".join(trial_dir.name.split("__")[:-1])
        run_dir   = trial_dir.parent.name
        key       = (bench_name, run_dir, task_name)

        # reward
        reward = 0.0
        if exc is None:
            try:
                reward_txt = trial_dir / "verifier" / "reward.txt"
                if reward_txt.exists():
                    reward = float(reward_txt.read_text().strip())
                else:
                    rewards = (result.get("verifier_result") or {}).get("rewards") or {}
                    reward = float(rewards.get("reward") or 0)
            except (TypeError, ValueError):
                reward = 0.0

        duration = trial_duration(result)
        task_data[key].append((reward, duration))

# ── Filter to exactly-5 valid trials ─────────────────────────────────────────

bench_samples = defaultdict(list)  # bench -> list of (instruction, avg_reward, avg_duration)

missing = 0
valid_tasks = [(k, v) for k, v in task_data.items() if len(v) == 5]
for (bench, run_dir, task_name), trials in tqdm(valid_tasks, desc="Looking up instructions"):
    # Need a result.json for task_id — grab the first trial dir for this task
    run_path = OUTPUTS_DIR / bench / run_dir
    candidates = list(run_path.glob(f"{task_name}__*/result.json"))
    if not candidates:
        missing += 1
        continue
    try:
        result = json.loads(candidates[0].read_text())
    except Exception:
        missing += 1
        continue

    instruction = find_instruction(task_name, result.get("task_id"))
    if not instruction:
        missing += 1
        continue

    avg_reward   = sum(r for r, _ in trials) / 5
    avg_duration = sum(d for _, d in trials) / 5
    bench_samples[bench].append({
        "instruction": instruction.strip(),
        "input": "",
        "output": f"reward: {avg_reward:.4f}\nduration: {avg_duration:.1f}",
    })

print(f"Missing instructions: {missing}")

# ── 8:1:1 split per benchmark ─────────────────────────────────────────────────

train_set, val_set, test_set = [], [], []
rng = random.Random(SEED)

print("\n=== Per-benchmark split ===")
print(f"{'Benchmark':<30} {'Total':>6} {'Train':>6} {'Val':>5} {'Test':>5}")
print("-" * 55)

for bench in sorted(bench_samples):
    samples = bench_samples[bench]
    rng.shuffle(samples)
    n = len(samples)
    n_val  = max(1, round(n * 0.1))
    n_test = max(1, round(n * 0.1))
    n_train = n - n_val - n_test

    train_set.extend(samples[:n_train])
    val_set.extend(samples[n_train:n_train + n_val])
    test_set.extend(samples[n_train + n_val:])
    print(f"  {bench:<28} {n:>6} {n_train:>6} {n_val:>5} {n_test:>5}")

print("-" * 55)
print(f"  {'TOTAL':<28} {len(train_set)+len(val_set)+len(test_set):>6} "
      f"{len(train_set):>6} {len(val_set):>5} {len(test_set):>5}")

# ── Save ──────────────────────────────────────────────────────────────────────

for name, split in [("train", train_set), ("val", val_set), ("test", test_set)]:
    out_path = OUT_DIR / f"{name}.json"
    out_path.write_text(json.dumps(split, indent=2, ensure_ascii=False))
    print(f"Saved {len(split):>5} samples → {out_path}")
