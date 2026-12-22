# Training vs Inference Compute

## Research Question

Given a fixed compute budget, should more computation go to fine-tuning or to inference-time candidate generation?

## Main Idea

Each condition allocates a different share of estimated FLOPs to full fine-tuning and candidate generation. The original primary outcome is whether **any** generated candidate passes the hidden evaluator. It does not choose one final program; hidden results are measured only after all candidates are generated.

## Compute Budget

For a dense model with `P` parameters and `N` tokens, the original estimates are:

- Training: `6 × P × N` FLOPs, an approximate forward-and-backward cost for full fine-tuning.
- Inference: `2 × P × (input tokens + generated tokens)` FLOPs, an approximate forward-pass cost.

These are token-based estimates, not measured GPU FLOPs. They omit some attention and system overhead. The training formula is not valid for LoRA or other parameter-efficient training.

The frozen target is `1e15` estimated FLOPs **per task × seed × condition**. Integer token rounding leaves a small amount unused.

| Condition | Train / infer | Train tokens | Infer tokens | Candidate calls |
|---|---:|---:|---:|---:|
| A0 | 10% / 90% | 10,822 | 292,207 | 16 |
| A1 | 30% / 70% | 32,467 | 227,272 | 12 |
| A2 | 50% / 50% | 54,112 | 162,337 | 8 |
| A3 | 70% / 30% | 75,757 | 97,402 | 4 |
| A4 | 90% / 10% | 97,402 | 32,467 | 1 |

This is not a `1e15`-FLOP cap for the entire study. The full 100-task × 3-seed × 5-condition matrix is about `1.5e18` estimated FLOPs. `python main.py --budget-only` prints both per-unit and matrix totals.

## Experimental Setup

The original configuration names `Qwen/Qwen2.5-Coder-1.5B` (1.54B parameters), `open-r1/codeforces-cots` (`solutions_py_decontaminated`, pinned revision), and a 100-task stratified HumanEval benchmark from the pinned OpenAI HumanEval source. Each task/seed/condition starts from the same base-model revision. The rewrite filters exact evaluation-prompt and visible-test matches from training text; this does not prove that broader dataset contamination is absent.

The original README says FP16/FSDP, but its frozen config says BF16 and its real adapter does not implement FSDP. This rewrite uses a direct single-GPU full-fine-tuning loop with FP32 weights and BF16 autocast; it requires enough GPU memory and does not add FSDP. The frozen config specifies cosine learning-rate decay, which the original adapter omitted; the rewrite follows the config. The original model revision identifier (`hf-revision-df3ce67`) is not tied to a verifiable immutable revision here; a new run resolves a Hugging Face revision once (or accepts `MODEL_REVISION`) and records it.

## Results

These are the **historically reported** hidden-test rates and uncertainty ranges, not new measurements:

| Condition | Reported rate |
|---|---:|
| A0 | 92% (88–95%) |
| A1 | 91% (87–94%) |
| A2 | 89% (85–93%) |
| A3 | 85% (80–89%) |
| A4 | 68% (60–74%) |

The values appear in the original README; the study report records the claimed study status but has no task-level measurements. Raw result files are absent from all available branches and Git history, so none of these rates could be independently recomputed. The historical report is retained at `docs/research_report.md`. No historical numbers are hardcoded in evaluation code or used to create plots.

## How to Run

```bash
pip install -r requirements.txt
python main.py --budget-only
python main.py --demo
# Optional: set MODEL_REVISION to the same immutable Hugging Face commit for all conditions.
python main.py --condition A0
python main.py --condition A2
python main.py --all
python plot.py
```

Budget and demo commands work offline on CPU and do not write research results. A real condition downloads the pinned benchmark and model/data as needed, requires a CUDA GPU and Docker, and runs 100 tasks × 3 seeds. `--all` runs all five conditions. Empirical plots are made only from new `results/results_A*.csv` files; the compute-allocation figure is theoretical.

## Limitations

The original report treats candidate coverage (“any candidate passes”) as its outcome, not the correctness of a selected program. The evaluation document says visible assertions are model-facing, but the original runner passes only the task prompt; this rewrite follows the runner. The full-matrix budget is much larger than the per-unit target. Historical raw outputs are missing, the model revision and FP16/FSDP details are unresolved, and the reported uncertainty cannot be checked from task-level data. A separate 14B LoRA notebook in the research branch uses HumanEval examples; its checkpoint lineage is not established as the 1.5B study. Results therefore apply only as reported to this benchmark and setup, not as a general allocation rule.

## References

- Original study citation: `CITATION.cff`.
- Historical report and allocation record: `docs/research_report.md` and `benchmarks/manifests/`.
- [OpenAI HumanEval](https://github.com/openai/human-eval), pinned source commit in the benchmark manifest.
- [Qwen2.5-Coder-1.5B](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B).
- `open-r1/codeforces-cots`, pinned dataset revision in `benchmarks/provenance/dataset_manifest.json`.
