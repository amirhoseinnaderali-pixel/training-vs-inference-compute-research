import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MODEL_NAME = "Qwen/Qwen2.5-Coder-1.5B"
MODEL_REVISION = os.getenv("MODEL_REVISION", "main")
PARAMETER_COUNT = 1_540_000_000
TRAIN_DATASET = "open-r1/codeforces-cots"
TRAIN_DATASET_CONFIG = "solutions_py_decontaminated"
TRAIN_DATASET_REVISION = "387653d830af3c298723ce21826c39877b50b783"
TRAIN_DATASET_MANIFEST_SHA256 = "8108fd0f14d1d4045fcd85e86053ae78d91fb7ff24a38982f7363101d901f672"
EVAL_DATASET = "humaneval-stratified-100-v1"
EVAL_SOURCE_COMMIT = "6d43fb980f9fee3c892a914eda09951f772ad10d"
EVAL_MANIFEST = ROOT / "benchmarks/manifests/exp001_v1.json"
TRAIN_DATASET_MANIFEST = ROOT / "benchmarks/provenance/dataset_manifest.json"
TOTAL_FLOPS = 1_000_000_000_000_000
MAX_TOKENS = 32_768
MAX_INPUT_TOKENS = 16_000
LEARNING_RATE = 2e-5
LR_SCHEDULER = "cosine"
BATCH_SIZE = 1
GRADIENT_ACCUMULATION = 8
SEQUENCE_LENGTH = 1024
RANDOM_SEED = 42
SEEDS = (RANDOM_SEED, RANDOM_SEED + 1, RANDOM_SEED + 2)
TASK_COUNT = 100
OUTPUT_DIR = ROOT / "results"

# These are the frozen allocations from EXP-001.
CONDITIONS = {
    "A0": {"training_fraction": 0.10, "inference_fraction": 0.90, "model_calls": 16, "max_steps": 3},
    "A1": {"training_fraction": 0.30, "inference_fraction": 0.70, "model_calls": 12, "max_steps": 8},
    "A2": {"training_fraction": 0.50, "inference_fraction": 0.50, "model_calls": 8, "max_steps": 13},
    "A3": {"training_fraction": 0.70, "inference_fraction": 0.30, "model_calls": 4, "max_steps": 18},
    "A4": {"training_fraction": 0.90, "inference_fraction": 0.10, "model_calls": 1, "max_steps": 24},
}
