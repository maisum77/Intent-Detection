# Project Progress

**Lightweight Intent Classification and Out-of-Scope Detection for Local OS Assistants**
Status as of 17 December 2026

## Done

- Week 1: accepted proposal and team details added.
- Both datasets loaded, explored and pre-processed.
  - Model A (CLINC150): 150 intents; 15,000 training utterances; validation 3,000 in-scope + 100 OOS; test 4,500 in-scope + 1,000 OOS.
  - Model B (Linux Bash commands): 13 intents; 14,096 training examples; validation 2,752 in-scope + 159 OOS; test 2,743 in-scope + 153 OOS.
- Two baselines trained and tested on each dataset.
- Draft report, Chapters 1 to 3, written in `README.md`.
- Week 2 summary written in `NOTES.md`.

## Baseline results (test set, seed 42)

| Dataset | Model | Accuracy | Macro-F1 | OOS F1 | AUROC |
|---|---|---|---|---|---|
| CLINC150 | TF-IDF + LogReg | 0.910 | 0.909 | 0.583 | 0.924 |
| CLINC150 | BiLSTM | 0.899 | 0.899 | 0.571 | 0.923 |
| OS commands | TF-IDF + LogReg | 0.852 | 0.829 | 0.337 | 0.832 |
| OS commands | BiLSTM | 0.837 | 0.820 | 0.259 | 0.826 |

Logistic Regression has the higher accuracy on both datasets. Out-of-scope detection is the main weakness, especially on OS commands.

## Remaining

### Report and data checks

- [ ] Complete the manual audit: 0 of 260 rows are marked in `outputs/audit_sample_modelB.csv`.
- [ ] Fill the `[TODO]` items in `README.md`.
- [ ] Add the TensorBoard screenshot and training curves as Figure 3.1.
- [ ] Record the command dataset revision hash and download date.
- [ ] Verify the reference details.
- [ ] Complete the written observations in `EDA.ipynb`.
- [ ] Delete the team notes section from `README.md` before submission.

### Week 3

- [ ] Fine-tune DistilBERT for each dataset.
- [ ] Compare softmax probability, temperature scaling and energy score for OOS rejection.
- [ ] Apply INT8 quantization and measure accuracy, size, memory and CPU latency.
- [ ] Build the demo with a mock PandoraOS registry.
- [ ] Repeat runs with multiple seeds.
