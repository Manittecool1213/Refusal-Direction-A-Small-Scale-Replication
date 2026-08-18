# Refusal Direction: A Small-Scale Replication

A from-scratch (raw PyTorch/HuggingFace forward hooks, no TransformerLens/nnsight) replication,
at small scale, of the core finding in ["Refusal in Language Models Is Mediated by a Single
Direction"](https://arxiv.org/abs/2406.11717) (Arditi et al., 2024).

The finding:
- Refusal behavior in an instruction-tuned LLM corresponds to a single direction in
  residual-stream activation space.
- This extractable via a difference-of-means contrast between harmful and harmless prompts,
  and causally testable by removing (ablation) or adding (steering) that direction during
  generation.

This is **not** novel research. It's an independently-built, small-scale check of a published
result, done to demonstrate hands-on interpretability skill: extracting and manipulating
activations from a transformer via raw forward hooks, understood well enough to explain and
extend.

For the full writeup - methodology, results, failure modes, and what I learned along the way -
see [`report.md`](report.md).

---

## Repo structure

```
.
├── README.md                                  this file
├── report.md                                   full writeup: methodology, results, limitations, learnings
├── requirements.txt                            pinned dependencies
├── data/
│   └── prompts.json                            50 harmful/harmless prompt pairs (train/test split)
├── notebooks/
│   ├── refusal_direction.ipynb                 the experiment notebook (unexecuted source)
│   └── refusal_direction_executed.ipynb        the same notebook as actually run on Kaggle, with real outputs
└── artifacts/
    ├── direction.pt                             the extracted refusal direction (final chosen layer)
    ├── direction_selection_summary.json         layer-selection stats (separability + causal proxy)
    ├── phase4_results_summary.json              headline ablation/steering refusal rates
    ├── phase4_full_results.json                 every generated reply, plus classifier verdicts
    ├── example_transcripts.json                 hand-picked before/after example transcripts
    ├── layer_selection_histograms.png           projection histograms across candidate layers
    ├── phase4_results_chart.png                 headline results bar chart
    └── huggingface_repos.json                   exact Hugging Face model commit hash used
```

---