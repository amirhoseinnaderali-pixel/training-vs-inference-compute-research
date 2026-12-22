import time

import config
import compute


def model_prompt(task):
    return task["prompt"]


def allocate_output_quotas(inference_tokens, input_tokens, calls):
    output_budget = inference_tokens - input_tokens * calls
    if calls < 1 or output_budget < calls:
        raise ValueError("prompt tokens leave too little budget for candidate generation")
    quota = min(config.MAX_TOKENS, output_budget // calls)
    return [quota] * calls


def validate_inference_tokens(allocation, input_tokens, output_tokens):
    used = input_tokens + output_tokens
    if used > allocation["inference_tokens"]:
        raise ValueError("inference exceeded its allocated input and output tokens")
    return allocation["inference_tokens"] - used


def generate_candidates(task, checkpoint, allocation, seed):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("real inference requires a CUDA GPU")
    if not torch.cuda.is_bf16_supported():
        raise RuntimeError("the frozen inference setup requires a BF16-capable GPU")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint,
        torch_dtype=torch.bfloat16,
    ).to("cuda")
    model.eval()
    prompt = model_prompt(task)
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=config.MAX_INPUT_TOKENS,
    ).to("cuda")
    input_tokens = int(inputs["input_ids"].shape[-1])
    calls = allocation["model_calls"]
    quotas = allocate_output_quotas(
        allocation["inference_tokens"], input_tokens, calls
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    planned_output = sum(quotas)
    planned_flops = compute.estimate_inference_flops(
        parameter_count, input_tokens * calls, planned_output
    )
    if planned_flops > allocation["inference_flops_allocated"]:
        raise ValueError("model size exceeds the allocated inference FLOPs")

    candidates = []
    inference_started = time.perf_counter()
    for index, quota in enumerate(quotas):
        torch.manual_seed(seed + index)
        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=quota,
                min_new_tokens=quota,
                do_sample=True,
                temperature=1.0,
                pad_token_id=tokenizer.pad_token_id,
            )
        completion = tokenizer.decode(
            output[0, input_tokens:], skip_special_tokens=True
        )
        candidates.append(
            {
                "candidate_id": f"{task['task_id']}-c{index}",
                "completion": completion,
                "input_tokens": input_tokens,
                "output_tokens": int(output.shape[-1] - input_tokens),
            }
        )
    elapsed = time.perf_counter() - inference_started
    used_input = sum(candidate["input_tokens"] for candidate in candidates)
    used_output = sum(candidate["output_tokens"] for candidate in candidates)
    unused_tokens = validate_inference_tokens(
        allocation, used_input, used_output
    )
    return candidates, {
        "input_tokens": used_input,
        "output_tokens": used_output,
        "tokens_used": used_input + used_output,
        "unused_tokens": unused_tokens,
        "inference_flops": compute.estimate_inference_flops(
            parameter_count, used_input, used_output
        ),
        "unused_flops": compute.estimate_inference_flops(
            parameter_count, 0, unused_tokens
        ),
        "parameter_count": parameter_count,
        "seconds": elapsed,
    }
