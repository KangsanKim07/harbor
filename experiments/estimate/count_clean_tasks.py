import io
import json
import sys
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm

OUTPUTS_DIR = Path("/c2/kangsan/Scheduling/harbor/outputs/zeroshot")

# key -> list of (has_error: bool, reward: float)
task_trials = defaultdict(list)

bench_dirs = sorted([d for d in OUTPUTS_DIR.iterdir() if d.is_dir()])

for bench_dir in tqdm(bench_dirs, desc="Benchmarks"):
    bench_name = bench_dir.name
    trial_dirs = [
        trial_dir
        for run_dir in bench_dir.iterdir() if run_dir.is_dir()
        for trial_dir in run_dir.iterdir() if trial_dir.is_dir()
    ]
    for trial_dir in tqdm(trial_dirs, desc=f"  {bench_name}", leave=False):
        run_dir = trial_dir.parent.name

        result_path = trial_dir / "result.json"
        if not result_path.exists():
            fallback = "__".join(trial_dir.name.split("__")[:-1])
            key = f"{bench_name}/{run_dir}/{fallback}"
            task_trials[key].append((True, 0.0))
            continue
        try:
            with open(result_path) as f:
                result = json.load(f)
        except Exception:
            fallback = "__".join(trial_dir.name.split("__")[:-1])
            key = f"{bench_name}/{run_dir}/{fallback}"
            task_trials[key].append((True, 0.0))
            continue

        task_name = result.get("task_name") or "__".join(trial_dir.name.split("__")[:-1])
        key = f"{bench_name}/{run_dir}/{task_name}"

        exc = result.get("exception_info")
        if exc is None:
            has_error = False
        elif isinstance(exc, dict) and exc.get("exception_type") == "AgentTimeoutError":
            has_error = False  # timeout은 score=0으로 유효 처리
        else:
            has_error = True

        reward = 0.0
        if not has_error:
            try:
                reward_txt = trial_dir / "verifier" / "reward.txt"
                if reward_txt.exists():
                    reward = float(reward_txt.read_text().strip())
                else:
                    rewards = (result.get("verifier_result") or {}).get("rewards") or {}
                    reward = float(rewards.get("reward") or 0)
            except (TypeError, ValueError):
                reward = 0.0
        task_trials[key].append((has_error, reward))

def is_valid(trials):
    return all(not e for e, _ in trials)

from math import comb

# tee stdout to both terminal and string buffer
_buf = io.StringIO()
_orig_stdout = sys.stdout

class _Tee:
    def write(self, s):
        _orig_stdout.write(s)
        _buf.write(s)
    def flush(self):
        _orig_stdout.flush()

sys.stdout = _Tee()

def pass_at_k(rewards, k):
    """Unbiased pass@k estimator. rewards: list of 0/1 per trial."""
    n = len(rewards)
    c = sum(1 for r in rewards if r > 0)
    if n < k:
        return float("nan")
    if n == c:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)

# Per-benchmark accuracy for tasks with exactly 5 valid trials
print("\n=== 벤치마크별 accuracy (5번 모두 유효한 태스크만) ===")
print(f"{'Benchmark':<30} {'Tasks':>6} {'Avg Reward':>11} {'pass@1':>8} {'pass@3':>8} {'pass@5':>8}")
print("-" * 75)

bench_tasks = defaultdict(list)
for key, trials in task_trials.items():
    if len(trials) == 5 and is_valid(trials):
        bench = key.split("/")[0]
        rewards = [r for _, r in trials]
        bench_tasks[bench].append(rewards)

all_avg_rewards, all_p1, all_p3, all_p5 = [], [], [], []
for bench in sorted(bench_tasks):
    task_list = bench_tasks[bench]
    avg_per_task = [sum(r) / len(r) for r in task_list]
    p1 = [pass_at_k(r, 1) for r in task_list]
    p3 = [pass_at_k(r, 3) for r in task_list]
    p5 = [pass_at_k(r, 5) for r in task_list]
    avg_reward = sum(avg_per_task) / len(avg_per_task)
    all_avg_rewards.extend(avg_per_task)
    all_p1.extend(p1); all_p3.extend(p3); all_p5.extend(p5)
    print(f"  {bench:<28} {len(task_list):>6} {avg_reward:>10.3f}"
          f" {sum(p1)/len(p1):>7.1%} {sum(p3)/len(p3):>7.1%} {sum(p5)/len(p5):>7.1%}")

if all_avg_rewards:
    total_tasks = sum(len(v) for v in bench_tasks.values())
    print("-" * 75)
    print(f"  {'TOTAL':<28} {total_tasks:>6} {sum(all_avg_rewards)/len(all_avg_rewards):>10.3f}"
          f" {sum(all_p1)/len(all_p1):>7.1%} {sum(all_p3)/len(all_p3):>7.1%} {sum(all_p5)/len(all_p5):>7.1%}")

# distribution
print("\n=== 태스크별 trial 개수 분포 ===")
from collections import Counter
cnt = Counter(len(v) for v in task_trials.values())
for n in sorted(cnt):
    print(f"  {n}번 실행: {cnt[n]}개 태스크")

# save to file
sys.stdout = _orig_stdout
out_path = Path(__file__).parent / "analysis_report.txt"
out_path.write_text(_buf.getvalue())
print(f"\n결과 저장: {out_path}")
