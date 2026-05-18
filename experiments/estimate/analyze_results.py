import json
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm

OUTPUTS_DIR = Path("/c2/kangsan/Scheduling/harbor/outputs/zeroshot")

def classify_exception(exc_info):
    if exc_info is None:
        return None
    msg = str(exc_info).lower()
    if any(k in msg for k in ["docker", "container", "oomkilled", "build", "image", "dockerfile", "compose"]):
        return "docker"
    if any(k in msg for k in ["rate limit", "ratelimit", "api key", "apikey", "authentication", "unauthorized", "connection refused", "openai", "anthropic", "litellm", "overloaded", "429", "503"]):
        return "api"
    if any(k in msg for k in ["timeout", "timed out", "time out"]):
        return "timeout"
    return "other"

stats = {}
sample_exceptions = defaultdict(list)

bench_dirs = sorted([d for d in OUTPUTS_DIR.iterdir() if d.is_dir()])

for bench_dir in tqdm(bench_dirs, desc="Benchmarks"):
    bench_name = bench_dir.name
    bench_stats = {
        "total": 0,
        "success": 0,
        "model_fail": 0,
        "error_docker": 0,
        "error_api": 0,
        "error_timeout": 0,
        "error_other": 0,
        "missing_result": 0,
    }

    trial_dirs = [
        trial_dir
        for run_dir in bench_dir.iterdir() if run_dir.is_dir()
        for trial_dir in run_dir.iterdir() if trial_dir.is_dir()
    ]

    for trial_dir in tqdm(trial_dirs, desc=f"  {bench_name}", leave=False):
        bench_stats["total"] += 1
        result_path = trial_dir / "result.json"
        if not result_path.exists():
            bench_stats["missing_result"] += 1
            continue
        try:
            with open(result_path) as f:
                result = json.load(f)
        except Exception:
            bench_stats["missing_result"] += 1
            continue

        exc_info = result.get("exception_info")
        if exc_info is not None:
            cat = classify_exception(exc_info)
            bench_stats[f"error_{cat}"] += 1
            key = f"{bench_name}_{cat}"
            if len(sample_exceptions[key]) < 3:
                sample_exceptions[key].append(str(exc_info)[:300])
        else:
            verifier = result.get("verifier_result") or {}
            rewards = verifier.get("rewards") or {}
            reward = rewards.get("reward", 0)
            if reward is None:
                reward = 0
            try:
                reward = float(reward)
            except (TypeError, ValueError):
                reward = 0
            if reward > 0:
                bench_stats["success"] += 1
            else:
                bench_stats["model_fail"] += 1

    stats[bench_name] = bench_stats

lines = []
lines.append("=" * 95)
lines.append(f"{'Benchmark':<28} {'Total':>6} {'Success':>10} {'Mdl Fail':>9} {'Docker':>7} {'API':>6} {'Timeout':>8} {'Other':>6} {'Missing':>8}")
lines.append("=" * 95)

total_agg = defaultdict(int)
for bench_name, s in stats.items():
    total = s["total"]
    succ_rate = f"{s['success']/total*100:.1f}%" if total > 0 else "-"
    lines.append(
        f"{bench_name:<28} {total:>6} "
        f"{s['success']:>5}({succ_rate:>5}) "
        f"{s['model_fail']:>9} "
        f"{s['error_docker']:>7} "
        f"{s['error_api']:>6} "
        f"{s['error_timeout']:>8} "
        f"{s['error_other']:>6} "
        f"{s['missing_result']:>8}"
    )
    for k, v in s.items():
        total_agg[k] += v

lines.append("=" * 95)
t = total_agg["total"]
succ_rate = f"{total_agg['success']/t*100:.1f}%" if t > 0 else "-"
lines.append(
    f"{'TOTAL':<28} {t:>6} "
    f"{total_agg['success']:>5}({succ_rate:>5}) "
    f"{total_agg['model_fail']:>9} "
    f"{total_agg['error_docker']:>7} "
    f"{total_agg['error_api']:>6} "
    f"{total_agg['error_timeout']:>8} "
    f"{total_agg['error_other']:>6} "
    f"{total_agg['missing_result']:>8}"
)

lines.append("\n\n--- Sample Exception Messages by Category ---\n")
for key, samples in sorted(sample_exceptions.items()):
    lines.append(f"[{key}]")
    for i, s in enumerate(samples, 1):
        lines.append(f"  {i}. {s}")
    lines.append("")

output = "\n".join(lines)
print(output)

out_path = Path("/c2/kangsan/Scheduling/harbor/outputs/analysis_report.txt")
out_path.write_text(output)
print(f"\n결과 저장: {out_path}")
