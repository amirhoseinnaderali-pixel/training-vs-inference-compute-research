import csv
from pathlib import Path

import config
import compute


def load_empirical_rows(results_dir=config.OUTPUT_DIR):
    rows = []
    for path in sorted(Path(results_dir).glob("results_A[0-4].csv")):
        with path.open(newline="", encoding="utf-8") as file:
            rows.extend(csv.DictReader(file))
    return rows


def plot_results(results_dir=config.OUTPUT_DIR):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    results_dir = Path(results_dir)
    figure_dir = results_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    allocations = [compute.allocate_budget(key) for key in config.CONDITIONS]

    figure, axis = plt.subplots(figsize=(7, 4))
    names = [row["condition_id"] for row in allocations]
    training = [row["training_flops"] / config.TOTAL_FLOPS for row in allocations]
    inference = [row["inference_flops"] / config.TOTAL_FLOPS for row in allocations]
    axis.bar(names, training, label="Training", color="#4C78A8")
    axis.bar(names, inference, bottom=training, label="Inference", color="#F2CF5B")
    axis.set(title="Theoretical compute allocation per unit", ylabel="Fraction of budget")
    axis.legend()
    figure.tight_layout()
    figure.savefig(figure_dir / "compute_allocation_theoretical.png", dpi=160)
    plt.close(figure)

    rows = load_empirical_rows(results_dir)
    if not rows:
        print("No empirical CSV found; accuracy figures were not generated.")
        return
    revisions = {row["model_revision"] for row in rows if row.get("model_revision")}
    if len(revisions) > 1:
        raise ValueError("result CSVs use different model revisions; refusing comparison")

    accuracy_by_condition = {}
    candidates_by_condition = {}
    for condition_id in config.CONDITIONS:
        group = [row for row in rows if row["condition_id"] == condition_id]
        if group:
            accuracy_by_condition[condition_id] = sum(
                row["any_candidate_passed"].lower() == "true" for row in group
            ) / len(group)
            candidates_by_condition[condition_id] = sum(
                int(row["number_of_candidates"]) for row in group
            ) / len(group)

    figure, axis = plt.subplots(figsize=(7, 4))
    x = [config.CONDITIONS[key]["training_fraction"] for key in accuracy_by_condition]
    y = [accuracy_by_condition[key] for key in accuracy_by_condition]
    axis.plot(x, y, marker="o", color="#4C78A8")
    axis.set(
        title="Empirical accuracy by training allocation",
        xlabel="Training share of estimated FLOPs",
        ylabel="Tasks with at least one passing candidate",
        ylim=(0, 1),
    )
    figure.tight_layout()
    figure.savefig(figure_dir / "training_allocation_accuracy.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 4))
    for condition_id in accuracy_by_condition:
        axis.scatter(
            candidates_by_condition[condition_id],
            accuracy_by_condition[condition_id],
            label=condition_id,
        )
    axis.set(
        title="Empirical candidate count versus accuracy",
        xlabel="Average generated candidates per task",
        ylabel="Tasks with at least one passing candidate",
        ylim=(0, 1),
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(figure_dir / "candidates_accuracy.png", dpi=160)
    plt.close(figure)
    print(f"Saved theoretical and empirical figures in {figure_dir}")


if __name__ == "__main__":
    plot_results()
