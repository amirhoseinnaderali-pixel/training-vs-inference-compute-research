import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import compute
import config
import evaluate
import inference
import main
import train


class BudgetTests(unittest.TestCase):
    def test_original_tokens_and_budget_for_each_condition(self):
        expected = {
            "A0": (10822, 292207, 16),
            "A1": (32467, 227272, 12),
            "A2": (54112, 162337, 8),
            "A3": (75757, 97402, 4),
            "A4": (97402, 32467, 1),
        }
        for condition_id, values in expected.items():
            allocation = compute.allocate_budget(condition_id)
            self.assertEqual(
                (
                    allocation["training_tokens"],
                    allocation["inference_tokens"],
                    allocation["model_calls"],
                ),
                values,
            )
            self.assertLessEqual(allocation["total_flops"], config.TOTAL_FLOPS)
            self.assertEqual(
                allocation["total_flops"],
                allocation["training_flops"] + allocation["inference_flops"],
            )

    def test_flop_formulas_and_full_matrix_accounting(self):
        self.assertEqual(compute.estimate_training_flops(100, 10), 6000)
        self.assertEqual(compute.estimate_inference_flops(100, 2, 3), 1000)
        per_unit = sum(
            compute.allocate_budget(condition)["total_flops"]
            for condition in config.CONDITIONS
        )
        self.assertEqual(
            compute.calculate_full_matrix_flops(2, 3),
            per_unit * 2 * 3,
        )

    def test_inference_quotas_respect_allocation(self):
        for condition_id in config.CONDITIONS:
            allocation = compute.allocate_budget(condition_id)
            calls = allocation["model_calls"]
            quotas = inference.allocate_output_quotas(
                allocation["inference_tokens"], 100, calls
            )
            self.assertEqual(len(quotas), calls)
            self.assertTrue(all(0 < quota <= config.MAX_TOKENS for quota in quotas))
            self.assertLessEqual(
                sum(quotas) + 100 * calls, allocation["inference_tokens"]
            )
            unused = inference.validate_inference_tokens(
                allocation, 100 * calls, sum(quotas)
            )
            self.assertGreaterEqual(unused, 0)


class DataAndOutputTests(unittest.TestCase):
    def test_visible_and_hidden_assertions_are_separated(self):
        source = (
            "def check(candidate):\n"
            "    assert candidate(1) == 1\n"
            "    assert candidate(2) == 2\n"
            "    assert candidate(3) == 3\n"
        )
        visible, hidden = evaluate.split_tests(source)
        self.assertIn("candidate(1)", visible)
        self.assertIn("candidate(2)", visible)
        self.assertNotIn("candidate(3)", visible)
        self.assertIn("candidate(3)", hidden)

    def test_training_token_limit_and_eval_overlap(self):
        tokenizer = lambda text, **kwargs: {"input_ids": text.split()}
        dataset = [
            {"prompt": "separate codeforces example", "generation": "solution tokens"},
            {
                "prompt": "This complete evaluation prompt must never enter training data.",
                "generation": "answer",
            },
        ]
        chunks = train.make_token_chunks(
            dataset,
            tokenizer,
            5,
            ["This complete evaluation prompt must never enter training data."],
        )
        self.assertEqual(sum(map(len, chunks)), 5)
        self.assertTrue(
            train.overlaps_evaluation(
                dataset[1]["prompt"],
                ["This complete evaluation prompt must never enter training data."],
            )
        )

    def test_hidden_tests_are_not_in_model_prompt(self):
        task = {
            "prompt": "def add(a, b):\n",
            "visible_tests": "visible",
            "hidden_tests": "SECRET HIDDEN ASSERTION",
        }
        self.assertEqual(inference.model_prompt(task), task["prompt"])
        self.assertNotIn("SECRET HIDDEN ASSERTION", inference.model_prompt(task))

    def test_candidate_code_is_only_run_through_limited_docker(self):
        task = {
            "task_id": "HumanEval/0",
            "prompt": "def add(a, b):\n",
            "entry_point": "add",
        }
        with patch("evaluate.subprocess.run") as run:
            run.return_value.returncode = 0
            correct, _ = evaluate.run_candidate(
                task, "    return a + b\n", "def check(candidate):\n    assert candidate(1, 2) == 3"
            )
        command = run.call_args.args[0]
        self.assertTrue(correct)
        self.assertEqual(command[0:2], ["docker", "run"])
        self.assertIn("--network=none", command)
        self.assertIn("--memory=512m", command)
        self.assertIn("--read-only", command)

    def test_checkpoint_path_is_condition_and_task_specific(self):
        first = train.checkpoint_path("A0", "HumanEval/0", 42)
        second = train.checkpoint_path("A2", "HumanEval/0", 42)
        third = train.checkpoint_path("A0", "HumanEval/1", 42)
        self.assertNotEqual(first, second)
        self.assertNotEqual(first, third)
        self.assertEqual(first.name, "HumanEval_0-seed42")

    def test_csv_results(self):
        row = {field: 1 for field in evaluate.CSV_FIELDS}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            evaluate.save_results([row], path)
            with path.open(newline="", encoding="utf-8") as file:
                self.assertEqual(len(list(csv.DictReader(file))), 1)
            with self.assertRaises(ValueError):
                evaluate.save_results([{**row, "unexpected": 1}], path)

    def test_offline_demo_has_no_research_output(self):
        with tempfile.TemporaryDirectory() as directory:
            old_output = config.OUTPUT_DIR
            config.OUTPUT_DIR = Path(directory)
            try:
                main.demo()
                self.assertEqual(list(Path(directory).iterdir()), [])
            finally:
                config.OUTPUT_DIR = old_output


class PlotTests(unittest.TestCase):
    def test_theoretical_plot_works_without_empirical_results(self):
        try:
            import matplotlib  # noqa: F401
        except ImportError:
            self.skipTest("matplotlib is not installed")
        with tempfile.TemporaryDirectory() as directory:
            row = {field: "" for field in evaluate.CSV_FIELDS}
            row.update(
                condition_id="A0",
                model_revision="test-revision",
                number_of_candidates=2,
                any_candidate_passed=True,
            )
            evaluate.save_results([row], Path(directory) / "results_A0.csv")
            from plot import plot_results

            plot_results(directory)
            self.assertTrue((Path(directory) / "figures/compute_allocation_theoretical.png").exists())
            self.assertTrue((Path(directory) / "figures/training_allocation_accuracy.png").exists())
            self.assertTrue((Path(directory) / "figures/candidates_accuracy.png").exists())


if __name__ == "__main__":
    unittest.main()
