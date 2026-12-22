import ast
import csv
import hashlib
import json
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import config


SOURCE_URL = (
    "https://raw.githubusercontent.com/nerdskingcom/gguf-humaneval-benchmark/"
    "7e5a3ceb7b8ab4d94714098fad566ef4c487a605/HumanEval.jsonl"
)
SOURCE_SHA256 = "a2891a8b99a91831af37bd5ed618514acc8dfc43dd2347c6e0fa926f18178794"
TASKS_PATH = config.ROOT / "benchmarks/programming/exp001_v1/tasks.jsonl"
HIDDEN_PATH = config.ROOT / "benchmarks/programming/exp001_v1/hidden_tests.jsonl"
CSV_FIELDS = (
    "experiment_id", "condition_id", "question_id", "seed",
    "model_revision", "parameter_count",
    "training_fraction", "inference_fraction", "training_tokens_allocated",
    "training_tokens_used", "inference_tokens_allocated", "inference_tokens_used",
    "inference_input_tokens", "inference_output_tokens", "unused_inference_tokens",
    "training_flops_allocated", "inference_flops_allocated",
    "total_flops_allocated", "training_flops_estimated",
    "inference_flops_estimated", "total_flops_estimated",
    "unused_inference_flops_estimated", "number_of_candidates",
    "correct_candidates", "any_candidate_passed", "runtime_seconds",
)


def split_tests(test_source):
    tree = ast.parse(test_source)
    check = next(
        (node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "check"),
        None,
    )
    assertions = [] if check is None else [node for node in check.body if isinstance(node, ast.Assert)]
    if len(assertions) < 2:
        raise ValueError("HumanEval task needs at least two top-level test assertions")
    visible_count = (len(assertions) + 1) // 2
    lines = test_source.splitlines()
    prefix = "\n".join(lines[: check.lineno - 1])

    def wrap(nodes):
        body = "\n".join(
            "\n".join(lines[node.lineno - 1 : node.end_lineno]) for node in nodes
        )
        return prefix + "\n\ndef check(candidate):\n    " + body.replace("\n", "\n    ")

    return wrap(assertions[:visible_count]), wrap(assertions[visible_count:])


def materialize_benchmark():
    manifest = json.loads(config.EVAL_MANIFEST.read_text())
    if (
        manifest["benchmark_id"] != config.EVAL_DATASET
        or manifest["task_count"] != config.TASK_COUNT
        or manifest["provenance"]["source_commit"] != config.EVAL_SOURCE_COMMIT
        or manifest["evaluation_split_policy"]["type"] != "deterministic_assertion_split"
    ):
        raise ValueError("benchmark manifest differs from the frozen EXP-001 setup")
    raw = urllib.request.urlopen(SOURCE_URL, timeout=60).read()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("pinned HumanEval source hash did not match")
    source = {
        row["task_id"]: row
        for row in (json.loads(line) for line in raw.decode().splitlines() if line.strip())
    }
    model_rows, hidden_rows = [], []
    for item in manifest["tasks"]:
        task = source[item["task_id"]]
        visible, hidden = split_tests(task["test"])
        model_rows.append(
            {
                "task_id": task["task_id"],
                "prompt": task["prompt"],
                "entry_point": task["entry_point"],
                "visible_tests": visible,
                "task_sha256": item["task_sha256"],
                "test_sha256": item["test_sha256"],
            }
        )
        hidden_rows.append(
            {
                "task_id": task["task_id"],
                "hidden_tests": hidden,
                "test_sha256": item["test_sha256"],
            }
        )
    TASKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    TASKS_PATH.write_text(
        "".join(json.dumps(row) + "\n" for row in model_rows), encoding="utf-8"
    )
    HIDDEN_PATH.write_text(
        "".join(json.dumps(row) + "\n" for row in hidden_rows), encoding="utf-8"
    )


def load_tasks():
    if not TASKS_PATH.exists() or not HIDDEN_PATH.exists():
        materialize_benchmark()
    manifest = json.loads(config.EVAL_MANIFEST.read_text())
    if (
        manifest["benchmark_id"] != config.EVAL_DATASET
        or manifest["task_count"] != config.TASK_COUNT
        or manifest["provenance"]["source_commit"] != config.EVAL_SOURCE_COMMIT
    ):
        raise ValueError("benchmark manifest differs from the frozen EXP-001 setup")
    rows = [json.loads(line) for line in TASKS_PATH.read_text().splitlines() if line.strip()]
    if len(rows) != manifest["task_count"]:
        raise ValueError("materialized task count differs from the frozen manifest")
    expected_ids = [item["task_id"] for item in manifest["tasks"]]
    if [row["task_id"] for row in rows] != expected_ids:
        raise ValueError("materialized task order differs from the frozen manifest")
    if any("hidden_tests" in row for row in rows):
        raise ValueError("hidden tests found in model-facing task file")
    for row, item in zip(rows, manifest["tasks"]):
        if row["task_sha256"] != item["task_sha256"] or row["test_sha256"] != item["test_sha256"]:
            raise ValueError(f"{row['task_id']}: task hash mismatch")
    hidden_rows = [
        json.loads(line) for line in HIDDEN_PATH.read_text().splitlines() if line.strip()
    ]
    if [row["task_id"] for row in hidden_rows] != expected_ids:
        raise ValueError("hidden-test store differs from the frozen task order")
    if any(not row.get("hidden_tests", "").strip() for row in hidden_rows):
        raise ValueError("a hidden-test entry is empty")
    if any(
        row["test_sha256"] != item["test_sha256"]
        for row, item in zip(hidden_rows, manifest["tasks"])
    ):
        raise ValueError("hidden-test hashes differ from the frozen manifest")
    return rows


def hidden_tests_for(task):
    for line in HIDDEN_PATH.read_text().splitlines():
        row = json.loads(line)
        if row["task_id"] == task["task_id"]:
            if row["test_sha256"] != task["test_sha256"]:
                raise ValueError(f"{task['task_id']}: hidden-test hash mismatch")
            return row["hidden_tests"]
    raise KeyError(f"No hidden tests for {task['task_id']}")


def require_docker():
    if not shutil.which("docker"):
        raise RuntimeError("real evaluation requires Docker")
    subprocess.run(
        ["docker", "info"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
        timeout=10,
    )


def run_candidate(task, completion, hidden_tests, timeout=30):
    program = task["prompt"] + completion
    script = (
        program
        + "\n"
        + hidden_tests
        + f"\ncheck({task['entry_point']})\n"
    )
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        file_path = root / "evaluate.py"
        file_path.write_text(script, encoding="utf-8")
        file_path.chmod(0o644)
        root.chmod(0o755)
        command = [
            "docker", "run", "--rm", "--network=none", "--cpus=1",
            "--memory=512m", "--pids-limit=64", "--read-only",
            "--tmpfs", "/tmp:rw,noexec,nosuid,size=32m",
            "--cap-drop=ALL", "--security-opt=no-new-privileges",
            "--user=65534:65534", "-v", f"{root}:/work:ro",
            "python:3.12-slim", "python", "/work/evaluate.py",
        ]
        started = time.perf_counter()
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=timeout
            )
            if result.returncode in {125, 126, 127}:
                raise RuntimeError(f"Docker evaluator failed: {result.stderr.strip()}")
            correct = result.returncode == 0
        except subprocess.TimeoutExpired:
            correct = False
        return correct, time.perf_counter() - started


def evaluate_candidates(task, candidates):
    hidden = hidden_tests_for(task)
    outcomes = [
        run_candidate(task, candidate["completion"], hidden)
        for candidate in candidates
    ]
    return {
        "correct_candidates": sum(correct for correct, _ in outcomes),
        "any_candidate_passed": any(correct for correct, _ in outcomes),
        "runtime_seconds": sum(seconds for _, seconds in outcomes),
    }


def save_results(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            if set(row) != set(CSV_FIELDS):
                raise ValueError("result row does not match the CSV schema")
            writer.writerow(row)


def load_results(path):
    with Path(path).open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))
