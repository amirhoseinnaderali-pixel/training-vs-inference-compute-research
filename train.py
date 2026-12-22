import csv
import json
import re
import time
from pathlib import Path

import config
import compute


def training_text(row):
    if "messages" in row:
        return "\n".join(str(message.get("content", "")) for message in row["messages"])
    return str(row.get("prompt", "")) + "\n" + str(row.get("generation", ""))


def overlaps_evaluation(text, evaluation_texts):
    normalized = re.sub(r"\s+", " ", text).casefold()
    return any(
        len(fingerprint) > 40 and fingerprint in normalized
        for fingerprint in (
            re.sub(r"\s+", " ", item).casefold() for item in evaluation_texts
        )
    )


def make_token_chunks(dataset, tokenizer, token_budget, evaluation_texts):
    token_stream = []
    for row in dataset:
        text = training_text(row)
        if not text.strip() or overlaps_evaluation(text, evaluation_texts):
            continue
        remaining = token_budget - len(token_stream)
        ids = tokenizer(
            text,
            add_special_tokens=False,
            truncation=True,
            max_length=remaining,
        )["input_ids"]
        token_stream.extend(ids[:remaining])
        if len(token_stream) == token_budget:
            break
    if len(token_stream) != token_budget:
        raise ValueError("training dataset did not provide the allocated token count")
    return [
        token_stream[start : start + config.SEQUENCE_LENGTH]
        for start in range(0, token_budget, config.SEQUENCE_LENGTH)
    ]


def checkpoint_path(condition_id, task_id, seed):
    safe_task_id = task_id.replace("/", "_")
    return config.OUTPUT_DIR / "checkpoints" / condition_id / f"{safe_task_id}-seed{seed}"


def validate_training_manifest():
    manifest = json.loads(config.TRAIN_DATASET_MANIFEST.read_text())
    if (
        manifest["dataset_id"] != config.TRAIN_DATASET
        or manifest["config"] != config.TRAIN_DATASET_CONFIG
        or manifest["revision"] != config.TRAIN_DATASET_REVISION
        or manifest["sha256"] != config.TRAIN_DATASET_MANIFEST_SHA256
    ):
        raise ValueError("training dataset differs from its pinned provenance manifest")
    return manifest["sha256"]


def resolve_model_revision():
    if config.MODEL_REVISION != "main":
        return config.MODEL_REVISION
    from huggingface_hub import model_info

    return model_info(config.MODEL_NAME, revision="main").sha


def require_cuda():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("real fine-tuning requires a CUDA GPU; use --demo offline")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("the frozen training setup requires a BF16-capable GPU")


def train_model(task, allocation, seed, evaluation_texts, model_revision):
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    require_cuda()
    if config.BATCH_SIZE != 1:
        raise ValueError("the frozen EXP-001 setup uses batch size 1")
    torch.manual_seed(seed)
    dataset_hash = validate_training_manifest()
    tokenizer = AutoTokenizer.from_pretrained(
        config.MODEL_NAME, revision=model_revision
    )
    dataset = load_dataset(
        config.TRAIN_DATASET,
        config.TRAIN_DATASET_CONFIG,
        revision=config.TRAIN_DATASET_REVISION,
        split="train",
        streaming=True,
    ).shuffle(seed=seed, buffer_size=1000)
    chunks = make_token_chunks(
        dataset, tokenizer, allocation["training_tokens"], evaluation_texts
    )
    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_NAME, revision=model_revision, torch_dtype=torch.float32
    ).to("cuda")
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE)
    if config.LR_SCHEDULER != "cosine":
        raise ValueError(f"unsupported learning-rate scheduler: {config.LR_SCHEDULER}")
    total_steps = (
        len(chunks) + config.GRADIENT_ACCUMULATION - 1
    ) // config.GRADIENT_ACCUMULATION
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps
    )
    checkpoint = checkpoint_path(allocation["condition_id"], task["task_id"], seed)
    losses = []
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if compute.estimate_training_flops(
        parameter_count, allocation["training_tokens"]
    ) > allocation["training_flops_allocated"]:
        raise ValueError("model size exceeds the allocated training FLOPs")
    training_started = time.perf_counter()
    step = 0
    tokens_seen = 0
    for start in range(0, len(chunks), config.GRADIENT_ACCUMULATION):
        group = chunks[start : start + config.GRADIENT_ACCUMULATION]
        group_tokens = sum(len(chunk) for chunk in group)
        optimizer.zero_grad(set_to_none=True)
        group_loss = 0.0
        for chunk in group:
            inputs = torch.tensor([chunk], device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(input_ids=inputs, labels=inputs).loss
            (loss * len(chunk) / group_tokens).backward()
            group_loss += float(loss.detach()) * len(chunk)
            tokens_seen += len(chunk)
        step += 1
        if step > allocation["max_steps"]:
            raise ValueError("training exceeded the frozen optimizer-step limit")
        optimizer.step()
        scheduler.step()
        losses.append({"step": step, "tokens_seen": tokens_seen, "loss": group_loss / group_tokens})

    elapsed = time.perf_counter() - training_started
    training_flops = compute.estimate_training_flops(
        parameter_count, tokens_seen
    )
    if tokens_seen != allocation["training_tokens"]:
        raise ValueError("training did not use the allocated token count")
    if training_flops > allocation["training_flops_allocated"]:
        raise ValueError("training exceeded its estimated FLOP allocation")

    checkpoint.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(checkpoint)
    tokenizer.save_pretrained(checkpoint)
    with (checkpoint / "training_log.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=("step", "tokens_seen", "loss"))
        writer.writeheader()
        writer.writerows(losses)
    metadata = {
        "model": config.MODEL_NAME,
        "model_revision": model_revision,
        "dataset_manifest_sha256": dataset_hash,
        "condition_id": allocation["condition_id"],
        "task_id": task["task_id"],
        "seed": seed,
        "training_tokens": tokens_seen,
        "parameter_count": parameter_count,
        "estimated_training_flops": training_flops,
        "training_seconds": elapsed,
        "training_mode": "full_fine_tuning",
        "learning_rate": config.LEARNING_RATE,
        "learning_rate_scheduler": config.LR_SCHEDULER,
    }
    (checkpoint / "training.json").write_text(json.dumps(metadata, indent=2))
    return {
        "checkpoint": str(checkpoint),
        "training_tokens": tokens_seen,
        "parameter_count": parameter_count,
        "training_flops": training_flops,
        "training_seconds": elapsed,
    }
