# Project Notes — Week 2 Summary

> Contributor: **Muhammad Aon Raffay** (F2024CS005)
> Repository: [maisum77/Intent-Detection](https://github.com/maisum77/Intent-Detection)
> Status: Draft report, Chapters 1–3 (Week 2) — AI335L / CS455L Deep Learning Semester Project

This file summarises the state of the project after Week 2: what has been done, what the
baseline numbers are, and what is left for Week 3. It is meant as a quick reference for the
team so that nobody has to re-read the full report to know where we stand.

---

## 1. What the project is about

We are building a lightweight intent classifier with out-of-scope (OOS) rejection for a local
operating-system assistant (PandoraOS). The classifier must either pick one supported intent or
reject the input — it does not extract arguments and never executes a command.

Two failure modes we care about:

1. Confusing two supported intents → the wrong tool is selected.
2. Accepting an unsupported request (e.g. "book me a flight") with high confidence →
   the assistant acts on something it should refuse.

Constraint: everything runs on ordinary CPU hardware, so no LLM is used at inference time.
Encoder-only models (DistilBERT, Week 3) and classical baselines (Week 2) only.

---

## 2. Datasets

| | Model A: CLINC150 | Model B: command dataset |
|---|---|---|
| Source | UCI ML Repository / clinc/oos-eval | `sumit-s-nair/command-dataset` (Hugging Face) |
| Content | 150 in-scope intents, 10 domains, + OOS utterances | NL instructions → Bash/PowerShell commands |
| Size | 23,700 utterances (full version) | 65,848 rows (41,475 distinct instructions) |
| Splits | Official 100/20/30 per intent; OOS 100/100/1,000 | Train 46,909 / val 9,423 / test 9,516 |
| Licence | CC BY 4.0 | MIT |

Key pre-processing decisions:

- **Model A:** official splits untouched; the 100 OOS *training* utterances are ignored, so
  training is in-scope only (15,000 utterances).
- **Model B:** only `Linux` + `Bash` rows kept; intent labels are **derived from the reference
  command** (13 candidate intents such as `fs.search`, `fs.delete`, `proc.kill`), not from the
  dataset's own coarse `intent_type` column. Commands are used only to derive labels and are
  **never executed**.
- OOS pool for Model B comes from commands whose first program is unsupported
  (`ssh`, `curl`, `git`, `docker`, …) and is used in validation/test only — never for training.
- Leakage guard: validation/test instructions with TF-IDF cosine similarity ≥ 0.90 to any
  supported training instruction were removed.
- Intents with fewer than 40 training examples were excluded.

---

## 3. Week 2 baselines (final test-set results)

Source of truth: [`outputs/baseline_results.csv`](outputs/baseline_results.csv).
Single run, seed 42; rejection threshold `tau` chosen on validation by maximising OOS F1.

| Dataset | Model | Accuracy | Macro-F1 | OOS F1 | AUROC | FPR@95TPR | ECE | Train time |
|---|---|---|---|---|---|---|---|---|
| CLINC150 | TF-IDF + LogReg | 0.910 | 0.909 | 0.583 | 0.924 | 0.279 | 0.155 | 22 s |
| CLINC150 | Embedding + BiLSTM | 0.899 | 0.899 | 0.571 | 0.923 | 0.258 | 0.017 | 99 s |
| OS-commands | TF-IDF + LogReg | 0.852 | 0.829 | 0.337 | 0.832 | 0.528 | 0.044 | 7 s |
| OS-commands | Embedding + BiLSTM | 0.837 | 0.820 | 0.259 | 0.826 | 0.511 | 0.060 | 131 s |

### Takeaways

- **LogReg is the baseline to beat on both datasets** — highest accuracy and macro-F1
  everywhere. AUROC on CLINC150 is essentially tied (0.924 vs 0.923).
- **Calibration is mixed.** BiLSTM is far better on CLINC150 (ECE 0.017 vs 0.155) but slightly
  worse on OS-commands (0.060 vs 0.044). No general claim is made.
- **OOS rejection on CLINC150 is moderate** (OOS F1 ≈ 0.57–0.58). Catching 95% of OOS inputs
  wrongly rejects ~26–28% of valid inputs.
- **OS-commands is much harder** (OOS F1 0.26–0.34, FPR@95TPR ≈ 0.51–0.53 — i.e. half of all
  valid requests would be rejected). Likely causes: labels derived from commands while the model
  only sees the English instruction, ambiguous NL2Bash instructions, and a provisional OOS pool.

---

## 4. Week 3 plan (not yet done)

1. Fine-tune **DistilBERT** separately for Model A and Model B, max sequence length 128.
2. Four experiments per dataset:
   - **E1** — raw maximum softmax probability (MSP) + validation-selected threshold.
   - **E2** — temperature scaling, `T` fitted on validation logits, threshold re-selected.
   - **E3** — energy score `E(x) = -T · log Σ_k exp(z_k / T)` with fixed `T = 1`.
   - **E4** — dynamic **INT8 quantization**, with the OOS threshold recalibrated on the
     quantized model's validation outputs.
3. Report FP32 vs INT8: accuracy, OOS F1, ECE, model size, peak RAM, p50/p95 CPU latency
   (batch size 1, max seq len 128).
4. Standalone demo mapping accepted intents to a mock PandoraOS registry returning structured
   JSON — no OS command is ever executed.
5. Average results over multiple seeds (Week 2 was a single seeded run).

---

## 5. Open TODOs before submission

- [ ] Fill every `[TODO]` in `README.md`: Model B final intent count and split sizes, audit
      agreement rates (200 in-scope + 60 OOS rows), hardware and library versions.
- [ ] Insert the TensorBoard screenshot and training-curve figure from `outputs/` as Figure 3.1.
- [ ] Record the command-dataset revision hash and download date.
- [ ] Verify reference metadata ([1]–[16]) against publisher pages; [1]–[8] come from the Week 1
      proposal and were only title-matched.
- [ ] Re-read reference [6]: the Week 1 proposal described it as hard-negative synthesis, but the
      title is about preference-aligned data synthesis — the draft now uses the title-based
      description.
- [ ] Delete the "Notes for the team" section from `README.md` before submission.
- [ ] Note the training nondeterminism: BiLSTM OOS F1 on CLINC150 was 0.474 in an earlier run and
      0.571 in the reported run; LogReg results were identical across runs.

---

## 6. Repository map

```
Intent-Detection/
├── README.md              # Full draft report, Chapters 1–3
├── EDA.ipynb              # EDA + baseline training notebook
├── requirements.txt       # Pinned dependencies (numpy, pandas, scikit-learn, torch, …)
├── NOTES.md               # This file — Week 2 summary
├── outputs/               # Figures, confusion matrices, audit sample, baseline_results.csv
└── runs/                  # TensorBoard event files for the BiLSTM runs
```

Environment: Python packages are pinned in `requirements.txt`
(`torch==2.15.0`, `scikit-learn==1.10.0`, `pandas==3.1.2`, `numpy==2.5.5`,
`matplotlib==3.11.2`, `seaborn==0.13.2`, `tensorboard==2.22.0`).
