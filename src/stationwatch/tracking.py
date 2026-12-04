import json
import subprocess
from pathlib import Path


def log_run(run, runs_dir="runs"):
    directory = Path(runs_dir)
    directory.mkdir(parents=True, exist_ok=True)

    file_path = directory / "runs.jsonl"

    with file_path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(run) + "\n")


def get_git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"

def load_runs(runs_dir="runs"):
    file_path = Path(runs_dir) / "runs.jsonl"

    if not file_path.exists():
        return []

    with file_path.open(encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def get_best_run(runs, metric="f2"):
    if not runs:
        raise ValueError("No experiments found")

    return max(
        runs,
        key=lambda run: run["validation_metrics"][metric],
    )