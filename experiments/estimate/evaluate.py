"""
Evaluate the trained Qwen3.5-0.8B LoRA model on the test set.

Metrics:
  - Reward:   MAE, RMSE, Pearson r, Spearman r
  - Duration: MAE, RMSE, Pearson r, Spearman r (log-scale too)

Results saved to experiments/estimate/eval_results/
"""

import argparse
import json
import math
import re
from pathlib import Path

import torch
from peft import PeftModel
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_absolute_error
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# ── Args ──────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--base_model",  default="Qwen/Qwen3.5-0.8B")
parser.add_argument("--lora_path",   default="experiments/estimate/saves/qwen3_5_0_8b")
parser.add_argument("--test_file",   default="experiments/estimate/data/test.json")
parser.add_argument("--output_dir",  default="experiments/estimate/eval_results")
parser.add_argument("--max_new_tokens", type=int, default=32)
parser.add_argument("--batch_size",  type=int, default=8)
args = parser.parse_args()

OUT_DIR = Path(args.output_dir)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Load model ────────────────────────────────────────────────────────────────
print("Loading tokenizer and model...")
tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)

base_model = AutoModelForCausalLM.from_pretrained(
    args.base_model,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
)
model = PeftModel.from_pretrained(base_model, args.lora_path)
model.eval()

# ── Prompt formatting (qwen3 nothink) ────────────────────────────────────────
SYSTEM = "You are a helpful assistant."

def make_prompt(instruction: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user",   "content": instruction},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )

# ── Parse model output ────────────────────────────────────────────────────────
def parse_output(text: str):
    reward = re.search(r"reward\s*:\s*([\d.]+)", text)
    duration = re.search(r"duration\s*:\s*([\d.]+)", text)
    reward   = float(reward.group(1))   if reward   else float("nan")
    duration = float(duration.group(1)) if duration else float("nan")
    return reward, duration

# ── Load test set ─────────────────────────────────────────────────────────────
test_data = json.loads(Path(args.test_file).read_text())
print(f"Test samples: {len(test_data)}")

gt_rewards, gt_durations = [], []
pred_rewards, pred_durations = [], []
raw_outputs = []

# ── Inference (batched) ───────────────────────────────────────────────────────
for i in tqdm(range(0, len(test_data), args.batch_size), desc="Inference"):
    batch = test_data[i : i + args.batch_size]
    prompts = [make_prompt(s["instruction"]) for s in batch]

    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True,
                       max_length=4096).to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    for j, sample in enumerate(batch):
        input_len = inputs["input_ids"][j].shape[0]
        generated = tokenizer.decode(outputs[j][input_len:], skip_special_tokens=True)
        raw_outputs.append(generated)

        p_reward, p_duration = parse_output(generated)
        pred_rewards.append(p_reward)
        pred_durations.append(p_duration)

        gt_reward, gt_duration = parse_output(sample["output"])
        gt_rewards.append(gt_reward)
        gt_durations.append(gt_duration)

# ── Metrics ───────────────────────────────────────────────────────────────────
def safe_corr(a, b, fn):
    pairs = [(x, y) for x, y in zip(a, b) if not (math.isnan(x) or math.isnan(y))]
    if len(pairs) < 2:
        return float("nan")
    xs, ys = zip(*pairs)
    return fn(xs, ys)[0]

def rmse(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if not (math.isnan(x) or math.isnan(y))]
    if not pairs:
        return float("nan")
    return math.sqrt(sum((x - y) ** 2 for x, y in pairs) / len(pairs))

def mae(a, b):
    pairs = [(x, y) for x, y in zip(a, b) if not (math.isnan(x) or math.isnan(y))]
    if not pairs:
        return float("nan")
    return sum(abs(x - y) for x, y in pairs) / len(pairs)

log_gt_dur   = [math.log1p(x) for x in gt_durations]
log_pred_dur = [math.log1p(x) for x in pred_durations]

metrics = {
    "n_samples": len(test_data),
    "n_parse_fail_reward":   sum(math.isnan(x) for x in pred_rewards),
    "n_parse_fail_duration": sum(math.isnan(x) for x in pred_durations),
    "reward": {
        "mae":      mae(gt_rewards, pred_rewards),
        "rmse":     rmse(gt_rewards, pred_rewards),
        "pearson":  safe_corr(gt_rewards, pred_rewards, pearsonr),
        "spearman": safe_corr(gt_rewards, pred_rewards, spearmanr),
    },
    "duration": {
        "mae":          mae(gt_durations, pred_durations),
        "rmse":         rmse(gt_durations, pred_durations),
        "pearson":      safe_corr(gt_durations, pred_durations, pearsonr),
        "spearman":     safe_corr(gt_durations, pred_durations, spearmanr),
        "log_mae":      mae(log_gt_dur, log_pred_dur),
        "log_pearson":  safe_corr(log_gt_dur, log_pred_dur, pearsonr),
        "log_spearman": safe_corr(log_gt_dur, log_pred_dur, spearmanr),
    },
}

# ── Print summary ─────────────────────────────────────────────────────────────
print("\n=== Evaluation Results ===")
print(f"  Samples: {metrics['n_samples']}  "
      f"(parse fail — reward: {metrics['n_parse_fail_reward']}, "
      f"duration: {metrics['n_parse_fail_duration']})")
print(f"\n  Reward:")
for k, v in metrics["reward"].items():
    print(f"    {k:<12} {v:.4f}")
print(f"\n  Duration (seconds):")
for k, v in metrics["duration"].items():
    print(f"    {k:<14} {v:.4f}")

# ── Save detailed results ─────────────────────────────────────────────────────
detail = []
for i, sample in enumerate(test_data):
    detail.append({
        "instruction":    sample["instruction"][:200],
        "gt_output":      sample["output"],
        "pred_output":    raw_outputs[i],
        "gt_reward":      gt_rewards[i],
        "pred_reward":    pred_rewards[i],
        "gt_duration":    gt_durations[i],
        "pred_duration":  pred_durations[i],
    })

(OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
(OUT_DIR / "predictions.json").write_text(json.dumps(detail, indent=2, ensure_ascii=False))
print(f"\nSaved → {OUT_DIR}/metrics.json")
print(f"Saved → {OUT_DIR}/predictions.json")
