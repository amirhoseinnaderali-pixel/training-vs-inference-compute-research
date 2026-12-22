import argparse
import time

import config
import compute


def demo():
    print("DEMO ONLY: synthetic example; no model, dataset, training, or research results.")
    print("Question: What is two plus two?")
    for candidate in ("Synthetic candidate A: 4", "Synthetic candidate B: 5"):
        print(candidate)
    print("The example candidates are not executed or scored.")
    print_budget_table()


def print_budget_table():
    compute.print_budget_table()


def run_condition(condition_id, model_revision=None):
    import evaluate
    import inference
    import train

    if condition_id not in config.CONDITIONS:
        raise ValueError(f"Unknown condition: {condition_id}")
    train.require_cuda()
    evaluate.require_docker()
    tasks = evaluate.load_tasks()
    revision = model_revision or train.resolve_model_revision()
    allocation = compute.allocate_budget(condition_id)
    evaluation_texts = [
        text
        for task in tasks
        for text in (task["prompt"], task["visible_tests"])
    ]
    rows = []

    for seed in config.SEEDS:
        for task in tasks:
            started = time.perf_counter()
            training = train.train_model(
                task, allocation, seed, evaluation_texts, revision
            )
            candidates, inference_stats = inference.generate_candidates(
                task, training["checkpoint"], allocation, seed
            )
            if training["parameter_count"] != inference_stats["parameter_count"]:
                raise ValueError(f"{task['task_id']} checkpoint parameter count changed")
            total_flops = training["training_flops"] + inference_stats["inference_flops"]
            if inference_stats["inference_flops"] > allocation["inference_flops_allocated"]:
                raise ValueError(f"{task['task_id']} exceeded its inference FLOP allocation")
            if total_flops > config.TOTAL_FLOPS:
                raise ValueError(f"{task['task_id']} exceeded its per-unit compute budget")
            outcome = evaluate.evaluate_candidates(task, candidates)
            rows.append(
                {
                    "experiment_id": "EXP-001",
                    "condition_id": condition_id,
                    "question_id": task["task_id"],
                    "seed": seed,
                    "model_revision": revision,
                    "parameter_count": training["parameter_count"],
                    "training_fraction": allocation["training_fraction"],
                    "inference_fraction": allocation["inference_fraction"],
                    "training_tokens_allocated": allocation["training_tokens"],
                    "training_tokens_used": training["training_tokens"],
                    "inference_tokens_allocated": allocation["inference_tokens"],
                    "inference_tokens_used": inference_stats["tokens_used"],
                    "inference_input_tokens": inference_stats["input_tokens"],
                    "inference_output_tokens": inference_stats["output_tokens"],
                    "unused_inference_tokens": inference_stats["unused_tokens"],
                    "training_flops_allocated": allocation["training_flops_allocated"],
                    "inference_flops_allocated": allocation["inference_flops_allocated"],
                    "total_flops_allocated": config.TOTAL_FLOPS,
                    "training_flops_estimated": training["training_flops"],
                    "inference_flops_estimated": inference_stats["inference_flops"],
                    "total_flops_estimated": total_flops,
                    "unused_inference_flops_estimated": inference_stats["unused_flops"],
                    "number_of_candidates": len(candidates),
                    "correct_candidates": outcome["correct_candidates"],
                    "any_candidate_passed": outcome["any_candidate_passed"],
                    "runtime_seconds": time.perf_counter() - started,
                }
            )
            print(f"{condition_id} seed={seed} {task['task_id']} complete")

    output = config.OUTPUT_DIR / f"results_{condition_id}.csv"
    evaluate.save_results(rows, output)
    accuracy = sum(row["any_candidate_passed"] for row in rows) / len(rows)
    print(f"{condition_id}: {accuracy:.1%} any-candidate pass rate; saved {output}")
    return rows


def main():
    parser = argparse.ArgumentParser(description="Compare training/inference compute allocations.")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--budget-only", action="store_true")
    modes.add_argument("--demo", action="store_true")
    modes.add_argument("--condition", choices=tuple(config.CONDITIONS))
    modes.add_argument("--all", action="store_true")
    arguments = parser.parse_args()

    if arguments.budget_only:
        print_budget_table()
    elif arguments.demo:
        demo()
    elif arguments.condition:
        run_condition(arguments.condition)
    else:
        import evaluate
        import train

        train.require_cuda()
        evaluate.require_docker()
        model_revision = train.resolve_model_revision()
        for condition_id in config.CONDITIONS:
            run_condition(condition_id, model_revision)


if __name__ == "__main__":
    main()
