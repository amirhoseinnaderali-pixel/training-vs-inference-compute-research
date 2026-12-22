import config


def estimate_training_flops(parameters, tokens):
    """Approximate dense full-fine-tuning FLOPs as 6 * parameters * tokens."""
    return 6 * parameters * tokens


def estimate_inference_flops(parameters, input_tokens, output_tokens):
    """Approximate dense forward-pass FLOPs as 2 * parameters * all tokens."""
    return 2 * parameters * (input_tokens + output_tokens)


def calculate_training_tokens(total_flops, training_fraction, parameters):
    return int(total_flops * training_fraction // (6 * parameters))


def calculate_inference_tokens(total_flops, inference_fraction, parameters):
    return int(total_flops * inference_fraction // (2 * parameters))


def allocate_budget(condition_id):
    condition = config.CONDITIONS[condition_id]
    training_tokens = calculate_training_tokens(
        config.TOTAL_FLOPS, condition["training_fraction"], config.PARAMETER_COUNT
    )
    inference_tokens = calculate_inference_tokens(
        config.TOTAL_FLOPS, condition["inference_fraction"], config.PARAMETER_COUNT
    )
    training_flops = estimate_training_flops(config.PARAMETER_COUNT, training_tokens)
    inference_flops = estimate_inference_flops(
        config.PARAMETER_COUNT, inference_tokens, 0
    )
    allocation = {
        "condition_id": condition_id,
        "training_fraction": condition["training_fraction"],
        "inference_fraction": condition["inference_fraction"],
        "training_tokens": training_tokens,
        "inference_tokens": inference_tokens,
        "training_flops_allocated": config.TOTAL_FLOPS * condition["training_fraction"],
        "inference_flops_allocated": config.TOTAL_FLOPS * condition["inference_fraction"],
        "training_flops": training_flops,
        "inference_flops": inference_flops,
        "total_flops": training_flops + inference_flops,
        "total_budget": config.TOTAL_FLOPS,
        "model_calls": condition["model_calls"],
        "max_steps": condition["max_steps"],
    }
    validate_budget(allocation)
    return allocation


def validate_budget(allocation):
    if abs(allocation["training_fraction"] + allocation["inference_fraction"] - 1) > 1e-9:
        raise ValueError("training and inference fractions must sum to one")
    expected_training = estimate_training_flops(
        config.PARAMETER_COUNT, allocation["training_tokens"]
    )
    expected_inference = estimate_inference_flops(
        config.PARAMETER_COUNT, allocation["inference_tokens"], 0
    )
    if expected_training != allocation["training_flops"]:
        raise ValueError("training FLOPs do not match the token budget")
    if expected_inference != allocation["inference_flops"]:
        raise ValueError("inference FLOPs do not match the token budget")
    if allocation["total_flops"] > allocation["total_budget"]:
        raise ValueError("estimated compute exceeds the fixed per-unit budget")
    if allocation["total_flops"] != expected_training + expected_inference:
        raise ValueError("total FLOPs must count training and inference once")
    if expected_training > allocation["training_flops_allocated"]:
        raise ValueError("training token rounding exceeded its FLOP allocation")
    if expected_inference > allocation["inference_flops_allocated"]:
        raise ValueError("inference token rounding exceeded its FLOP allocation")


def calculate_full_matrix_flops(task_count=config.TASK_COUNT, seed_count=None):
    seed_count = len(config.SEEDS) if seed_count is None else seed_count
    per_task_seed = sum(allocate_budget(c)["total_flops"] for c in config.CONDITIONS)
    return per_task_seed * task_count * seed_count


def print_budget_table():
    print("Estimated allocation per task x seed x condition")
    print("ID  Train/Infer  Train tokens  Infer tokens  Calls  Train FLOPs  Infer FLOPs")
    for condition_id in config.CONDITIONS:
        row = allocate_budget(condition_id)
        print(
            f"{condition_id}  {row['training_fraction']:.0%}/{row['inference_fraction']:.0%}"
            f"       {row['training_tokens']:>8,}      {row['inference_tokens']:>8,}"
            f"      {row['model_calls']:>2}    {row['training_flops']:>13,}"
            f"  {row['inference_flops']:>13,}"
        )
    full_total = calculate_full_matrix_flops()
    print(f"Per-unit target: {config.TOTAL_FLOPS:,} estimated FLOPs")
    print(
        f"Full matrix ({config.TASK_COUNT} tasks x {len(config.SEEDS)} seeds"
        f" x {len(config.CONDITIONS)} conditions): {full_total:,} estimated FLOPs"
    )
