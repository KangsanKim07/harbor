"""Zero-shot evaluation runner.

Resolves a benchmark from one of two sources (local takes priority):
  1. `datasets/<benchmark>/` — task dirs materialized by running an adapter.
  2. `registry.json` — published benchmark version pulled by `harbor`.

Selects up to --max-tasks tasks (default min(200, dataset_size), seeded
sampling), then shells out to `harbor run` with --no-delete so downloaded
Docker images can be reused across runs.

Usage:
    python run_zeroshot.py \
        --benchmark livecodebench \
        --model openai/gpt-5-mini \
        --agent terminus-2 \
        --outputs ./outputs/livecodebench \
        --n-concurrent 4 \
        [--agent-timeout-sec 3600]
"""

from __future__ import annotations

import argparse
import json
import random
import shlex
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
REGISTRY_PATH = REPO_ROOT / "registry.json"
ADAPTERS_DIR = REPO_ROOT / "adapters"
DATASETS_DIR = REPO_ROOT / "datasets"

DEFAULT_MAX_TASKS = 200


def load_registry() -> list[dict]:
    if not REGISTRY_PATH.exists():
        sys.exit(f"registry.json not found at {REGISTRY_PATH}")
    return json.loads(REGISTRY_PATH.read_text())


def find_local_dataset(benchmark: str) -> Path | None:
    """Return `datasets/<benchmark>/` if it looks like a generated dataset dir.

    A dataset directory is recognized by containing at least one immediate
    subdirectory that has a `task.toml` file (the harbor task layout).
    """
    name = benchmark.split("@", 1)[0]
    candidate = DATASETS_DIR / name
    if not candidate.is_dir():
        return None
    for child in candidate.iterdir():
        if child.is_dir() and (child / "task.toml").exists():
            return candidate
    return None


def list_local_task_names(dataset_dir: Path) -> list[str]:
    return sorted(
        child.name
        for child in dataset_dir.iterdir()
        if child.is_dir() and (child / "task.toml").exists()
    )


def find_entry(registry: list[dict], benchmark: str) -> dict:
    """Resolve `benchmark` (name or name@version) to a registry entry."""
    if "@" in benchmark:
        name, version = benchmark.split("@", 1)
    else:
        name, version = benchmark, None

    matches = [e for e in registry if e["name"] == name]
    if not matches:
        hint = ""
        if (ADAPTERS_DIR / name).exists():
            hint = (
                f"\nHint: adapters/{name}/ exists — run its adapter to materialize "
                f"datasets/{name}/, which run_zeroshot.py will pick up automatically."
            )
        available = sorted({e["name"] for e in registry})
        sys.exit(
            f"Benchmark {name!r} not in registry.json and no datasets/{name}/ found.\n"
            f"Available registry benchmarks ({len(available)}): {', '.join(available)}"
            f"{hint}"
        )

    if version is None:
        if len(matches) > 1:
            versions = [e["version"] for e in matches]
            sys.exit(
                f"Benchmark {name!r} has multiple versions {versions}. "
                f"Pick one with --benchmark {name}@<version>."
            )
        return matches[0]

    for entry in matches:
        if entry["version"] == version:
            return entry
    sys.exit(
        f"Version {version!r} not found for {name!r}. "
        f"Available: {[e['version'] for e in matches]}"
    )


def write_agent_override_config(args: argparse.Namespace) -> Path:
    """Write a temp JobConfig YAML that pins agents[0].override_timeout_sec.

    `harbor run` clobbers config.agents whenever --agent is passed on the CLI,
    so we put the full agent spec in the YAML and omit --agent / --model below.
    """
    agent_spec: dict = {
        "name": args.agent,
        "model_name": args.model,
        "override_timeout_sec": args.agent_timeout_sec,
    }
    config_dict = {"agents": [agent_spec]}
    if args.verifier_timeout_sec is not None:
        config_dict["verifier"] = {"override_timeout_sec": args.verifier_timeout_sec}

    tmp = tempfile.NamedTemporaryFile(
        prefix="zeroshot-job-",
        suffix=".yaml",
        delete=False,
        mode="w",
    )
    yaml.safe_dump(config_dict, tmp)
    tmp.close()
    return Path(tmp.name)


def build_command(
    args: argparse.Namespace,
    source: dict,
    task_names: list[str],
    config_path: Path | None,
) -> list[str]:
    """Build the `harbor run` command line.

    `source` is either {"kind": "registry", "entry": <registry entry>} or
    {"kind": "local", "path": <Path to dataset dir>}.
    """
    cmd: list[str] = [
        "harbor",
        "run",
        "--n-concurrent",
        str(args.n_concurrent),
        "--jobs-dir",
        str(args.outputs),
        "--no-delete",
        "--yes",
    ]
    if source["kind"] == "registry":
        entry = source["entry"]
        cmd.extend([
            "--dataset",
            f"{entry['name']}@{entry['version']}",
            "--registry-path",
            str(REGISTRY_PATH),
        ])
    else:
        cmd.extend(["--path", str(source["path"])])
    if config_path is not None:
        cmd.extend(["--config", str(config_path)])
    else:
        # No absolute-timeout override: pass agent/model directly on the CLI.
        cmd.extend(["--agent", args.agent, "--model", args.model])
    if args.job_name:
        cmd.extend(["--job-name", args.job_name])
    if args.force_build:
        cmd.append("--force-build")
    if args.env:
        cmd.extend(["--env", args.env])
    if args.agent_timeout_multiplier is not None:
        cmd.extend(["--agent-timeout-multiplier", str(args.agent_timeout_multiplier)])
    if args.timeout_multiplier is not None:
        cmd.extend(["--timeout-multiplier", str(args.timeout_multiplier)])
    if args.env_build_timeout_multiplier is not None:
        cmd.extend([
            "--environment-build-timeout-multiplier",
            str(args.env_build_timeout_multiplier),
        ])
    for name in task_names:
        cmd.extend(["-i", name])
    if args.extra:
        extra = args.extra[1:] if args.extra and args.extra[0] == "--" else args.extra
        cmd.extend(extra)
    return cmd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--outputs",
        "-o",
        required=True,
        type=Path,
        help="Directory to store job results (passed to harbor as --jobs-dir).",
    )
    parser.add_argument(
        "--benchmark",
        "-d",
        required=True,
        help="Benchmark name or name@version (e.g. 'livecodebench' or 'livecodebench@6.0').",
    )
    parser.add_argument(
        "--n-concurrent",
        "-n",
        type=int,
        default=4,
        help="Number of concurrent trials (default: 4).",
    )
    parser.add_argument("--model", "-m", required=True, help="Model name passed to the agent.")
    parser.add_argument("--agent", "-a", required=True, help="Agent name (e.g. terminus-2).")
    parser.add_argument(
        "--max-tasks",
        type=int,
        default=DEFAULT_MAX_TASKS,
        help=f"Cap the number of tasks per benchmark (default: {DEFAULT_MAX_TASKS}).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for task subsampling when len(dataset) > --max-tasks (default: 42).",
    )
    parser.add_argument(
        "--agent-timeout-sec",
        type=float,
        default=None,
        help=(
            "Absolute per-task agent timeout in seconds. Overrides every task's "
            "default [agent].timeout_sec by injecting a temp JobConfig YAML."
        ),
    )
    parser.add_argument(
        "--verifier-timeout-sec",
        type=float,
        default=None,
        help="Absolute per-task verifier timeout (uses the same temp JobConfig).",
    )
    parser.add_argument(
        "--agent-timeout-multiplier",
        type=float,
        default=None,
        help="Multiplier applied to each task's agent timeout (relative override).",
    )
    parser.add_argument(
        "--timeout-multiplier",
        type=float,
        default=None,
        help="Global multiplier applied to all task timeouts.",
    )
    parser.add_argument(
        "--env-build-timeout-multiplier",
        type=float,
        default=None,
        help="Multiplier applied to each task's environment build_timeout_sec "
        "(useful when many concurrent first-time docker pulls race each other).",
    )
    parser.add_argument("--job-name", default=None, help="Optional explicit job name.")
    parser.add_argument(
        "--force-build",
        action="store_true",
        default=False,
        help="Force rebuild of Docker images before running.",
    )
    parser.add_argument(
        "--env",
        default=None,
        help="Environment type (docker, daytona, e2b, modal, runloop). Defaults to harbor's default.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the harbor command without executing it.",
    )
    parser.add_argument(
        "extra",
        nargs=argparse.REMAINDER,
        help="Extra args forwarded to `harbor run` (place after --).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    # Prefer locally-generated datasets/<name>/ over the registry, since the
    # user explicitly ran an adapter to produce them.
    local_dir = find_local_dataset(args.benchmark)
    if local_dir is not None:
        all_names = list_local_task_names(local_dir)
        total = len(all_names)
        source: dict = {"kind": "local", "path": local_dir}
        label = f"local:{local_dir.relative_to(REPO_ROOT)}"
    else:
        registry = load_registry()
        entry = find_entry(registry, args.benchmark)
        all_names = [t["name"] for t in entry["tasks"]]
        total = len(all_names)
        source = {"kind": "registry", "entry": entry}
        label = f"{entry['name']}@{entry['version']}"

    take = min(args.max_tasks, total)
    if take < total:
        rng = random.Random(args.seed)
        task_names = sorted(rng.sample(all_names, take))
        sampling_note = f"sampled with seed={args.seed}"
    else:
        task_names = all_names
        sampling_note = "full dataset"

    print(
        f"Benchmark: {label} "
        f"({take}/{total} tasks, {sampling_note}, agent={args.agent}, "
        f"model={args.model}, n-concurrent={args.n_concurrent})"
    )
    if args.agent_timeout_sec is not None and args.agent_timeout_multiplier is not None:
        sys.exit("Use either --agent-timeout-sec or --agent-timeout-multiplier, not both.")

    needs_config = (
        args.agent_timeout_sec is not None or args.verifier_timeout_sec is not None
    )
    config_path = write_agent_override_config(args) if needs_config else None
    try:
        cmd = build_command(args, source, task_names, config_path)
        print("Command:", " ".join(shlex.quote(c) for c in cmd))
        if config_path is not None:
            print(f"Temp JobConfig: {config_path}")
            print(f"  contents: {config_path.read_text().strip()}")
        if args.dry_run:
            return 0

        args.outputs.mkdir(parents=True, exist_ok=True)
        return subprocess.run(cmd, cwd=REPO_ROOT, check=False).returncode
    finally:
        if config_path is not None and not args.dry_run:
            config_path.unlink(missing_ok=True)


if __name__ == "__main__":
    sys.exit(main())
