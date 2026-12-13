# Lightweight Intent Classification and Out-of-Scope Detection for Local Operating-System Assistants

Draft report, Chapters 1 to 3 (Week 2) | AI335L / CS455L Deep Learning Semester Project | NASTP Institute of Information Technology

Team: Maisum Abbas (F2024CS023, leader), Muhammad Umair Nadeem (F2024CS043), Muhammad Aon Raffay (F2024CS005), Qasim Shakeel (F2024CS027) | Instructor: Sir Haseeb

## Chapter 1: Introduction

### 1.1 Background and motivation

Local AI assistants for operating systems, such as the planned PandoraOS assistant, accept natural-language requests like "find all PDF files modified this week" or "show what is using my memory" and map them to a small set of supported system actions exposed through a tool registry. The first step in this pipeline is intent classification: deciding which supported action, if any, the user is asking for.

Two failure modes matter. The first is confusion between supported intents, which causes the wrong tool to be selected. The second is more subtle: a request the assistant does not support, such as "book me a flight", may still be assigned to a supported intent with high confidence. Neural classifiers trained with softmax cross-entropy only ever see in-scope classes, and their softmax outputs are known to be an imperfect and often overconfident indicator of whether an input belongs to the training distribution [12], [13]. An assistant that acts on such predictions can trigger the wrong operation, so it must be able to reject out-of-scope (OOS) inputs.

Deployment adds a third constraint. A local assistant runs on ordinary CPU hardware with limited memory and strict latency expectations, which makes large language models (LLMs) a poor fit for the classification step. Compact encoder-only models such as DistilBERT [15] and post-training quantization [16] are natural candidates for meeting this budget, but their effect on OOS rejection quality and probability calibration is not well characterised for operating-system command intents.

### 1.2 Problem statement

This project investigates the classification, rejection and efficiency trade-off of a compact transformer-based intent recognition system under a fixed local CPU deployment budget. We use both a public intent benchmark (CLINC150) and a separately audited operating-system command dataset. The classifier only predicts a supported intent or rejects the input as OOS. Argument validation and command authorization remain separate downstream checks in the PandoraOS tool registry and are outside the scope of the classifier.

### 1.3 Objectives

1. Train separate DistilBERT models (Model A on CLINC150, Model B on an audited Linux OS-command dataset) alongside lightweight reference baselines, and evaluate in-scope classification and open-set OOS detection on untouched test splits.
2. Compare raw maximum softmax probability (MSP, E1), temperature-scaled softmax (E2) and energy-based scoring with fixed T = 1 (E3) for OOS rejection, reporting Expected Calibration Error (ECE) before and after calibration, OOS F1, AUROC, FPR@95TPR, coverage and selective risk.
3. Apply dynamic INT8 quantization (E4), recalibrate the OOS threshold on the quantized model's validation outputs, and measure the FP32 versus INT8 change in accuracy, OOS F1, ECE, model size, peak RAM and CPU latency (p50, p95).

The objective of Week 2, reported in this draft, is to prepare both datasets and establish two baseline models per dataset that the Week 3 DistilBERT models must beat. Without such baselines, later results would have no reference point.

### 1.4 Scope and constraints

- The classifier predicts one supported intent or rejects. It does not extract arguments and does not authorize or execute commands. Commands in the OS-command dataset are never executed; only the instruction text is used as model input.
- No LLM is called at inference time. The study is restricted to encoder-only models and classical baselines.
- Both datasets are in English. Results for the two datasets are reported separately and are not pooled.
- Efficiency is measured on CPU with batch size 1 and a maximum sequence length of 128.

### 1.5 Summary of Week 2 progress

Both datasets were loaded, explored and pre-processed, and two baselines were trained on each: TF-IDF with Logistic Regression and an Embedding plus BiLSTM network. On the final test evaluation, Logistic Regression was the stronger baseline on both datasets (accuracy 0.910 on CLINC150 and 0.852 on the OS-command data). OOS rejection was only moderate on CLINC150 (OOS F1 about 0.57 to 0.58) and weak on the OS-command data (OOS F1 0.26 to 0.34). These baselines leave clear room for the Week 3 models and make the comparison of MSP, temperature scaling and energy scoring informative. Details are given in Section 3.6.

### 1.6 Organisation of the report

Chapter 2 reviews related work and states the research gap. Chapter 3 describes the datasets, pre-processing, baseline models, evaluation protocol and experimental setup, and reports the Week 2 baseline results. Experiments with DistilBERT, calibration, energy scoring and quantization, the demonstration, and the conclusions will be added in later chapters.

## Chapter 2: Literature Review

### 2.1 Intent detection and out-of-scope rejection

Task-oriented dialogue systems traditionally evaluate intent classifiers on test sets in which every example belongs to a known class. Larson et al. observed that production assistants must also handle queries that fall outside every supported intent, and released CLINC150, a crowdsourced benchmark of 150 in-scope intents over 10 domains together with OOS queries, to evaluate classifiers in that open-set setting [9]. Because OOS examples are by definition diverse and unseen, a practical system either trains on a small set of OOS examples or, as in this project, rejects inputs on the basis of a confidence score computed from an in-scope-only classifier.

### 2.2 Confidence scores, calibration and rejection

The simplest rejection signal is the maximum softmax probability (MSP). Hendrycks and Gimpel showed it is a strong baseline for detecting misclassified and out-of-distribution inputs, while also being imperfect [12]. Guo et al. showed that modern neural networks are often poorly calibrated and that a single scalar temperature fitted on validation data is an effective post-hoc correction [13]. Because dividing logits by a positive temperature changes confidence values far more than it changes their ranking, temperature scaling is expected to improve calibration measures such as ECE while changing ranking-based OOS metrics such as AUROC only slightly. Liu et al. proposed an energy score computed from the logits, E(x) = -T log sum_k exp(z_k / T), as an alternative that does not rely on the softmax normalisation and can separate in-distribution from out-of-distribution inputs better than MSP in some settings [14]. This project compares these three scores (E1 to E3) under a common protocol on intent data.

### 2.3 Compact models and on-device inference

DistilBERT is a distilled version of BERT that was reported to be about 40% smaller and 60% faster while retaining about 97% of BERT's language-understanding performance [15], which makes it a reasonable encoder for CPU deployment. Post-training quantization further reduces model size and can reduce latency by executing linear layers in integer arithmetic [16]. Chen et al. survey model compression and system optimization for on-device LLMs [3]. Their taxonomy motivates our efficiency measurements, although this project deliberately uses a much smaller encoder-only model instead of an LLM.

### 2.4 Recent related work

Table 2.1 summarises the eight 2026 references selected in the Week 1 proposal and how each relates to this project. The descriptions follow the titles and the summaries recorded in the proposal.

| Ref. | Focus | Relation to this project |
|---|---|---|
| [1] Nandi et al., EACL 2026 (Industry) | Intent classification with clarification using lightweight LLMs | Motivates lightweight intent understanding; we avoid LLM calls and clarification dialogue |
| [2] Duan et al., Knowledge-Based Systems 2026 (GLAD) | Prototype-graph OOS intent detection with selective LLM verification, evaluated on CLINC150, BANKING77 and StackOverflow | Closest work on OOS detection on CLINC150; we study score-based rejection with no LLM verification |
| [3] Chen et al., Artif. Intell. Rev. 2026 | Survey of compression and system optimization for on-device LLMs | Context for quantization and efficiency measurement |
| [4] Carreira et al., Prog. Artif. Intell. 2026 | Mobile on-device assistants mapping text to low-level actions with GPT LLMs | Related text-to-action setting; our classifier is the safe front end, not the action generator |
| [5] Mitra et al., Knowledge-Based Systems 2026 | Multi-teacher knowledge distillation with contrastive learning for low-resource multilingual multi-intent NLU | Supporting work on compact intent models via distillation |
| [6] Shen and Zhang, EMNLP 2026 | Preference-aligned data synthesis for fine-grained intent detection | Supporting work on generating training data for hard intents |
| [7] Chen and Wang, EMNLP 2026 | New intent discovery from local relations to global structure | Supporting work on discovering intents outside the known set |
| [8] Chen et al., EMNLP 2026 | Continual learning protocol and method for lifelong intent discovery | Supporting work on extending the intent set over time |

*Table 2.1: Related 2026 work and relation to this project.*

### 2.5 Research gap

Recent work improves intent recognition and OOS detection with LLMs, graph structures, synthetic data and distillation, and separately studies compression for on-device inference [1] to [8]. What is missing is a constrained, reproducible, encoder-only study that jointly measures OOS rejection quality, probability calibration and CPU efficiency after quantization, using both a public benchmark and a separately audited operating-system command dataset. This project addresses that gap. No performance improvement is assumed in advance; conclusions will be based on measured test results.

## Chapter 3: Methodology

### 3.1 Datasets

Two datasets are used. Each is processed and evaluated independently.

| Item | Model A: CLINC150 | Model B: command dataset |
|---|---|---|
| Source | UCI ML Repository and the clinc/oos-eval repository [9] | sumit-s-nair/command-dataset on Hugging Face |
| Content | English utterances for 150 in-scope intents over 10 domains, plus OOS utterances | Natural-language instructions paired with shell commands for Linux (Bash) and Windows (PowerShell) |
| Size | 23,700 utterances (full version) | 65,848 rows (41,475 distinct instructions); 29,720 Linux rows; 29,825 Bash rows |
| Official splits | 100 train / 20 validation / 30 test utterances per in-scope intent; OOS: 100 train, 100 validation, 1,000 test | Train 46,909 / validation 9,423 / test 9,516 rows |
| Origin | Crowdsourced by paraphrasing seed phrases or answering scenarios | NL2Bash [10] and NL2SH-ALFA [11]; PowerShell commands added by the dataset authors |
| Licence | CC BY 4.0 | MIT (source corpora also MIT) |

*Table 3.1: Datasets.*

The CLINC150 "full" version (data_full.json) was used. The Hugging Face copy of CLINC150 does not provide this version, so the UCI and GitHub files were used instead. The command dataset card states that the reference commands were not executed and that some may be wrong or machine-specific. For this reason commands are used only to derive labels and are never executed.

### 3.2 Pre-processing

**Model A (CLINC150).** The official splits were kept unchanged. The 100 OOS training utterances were ignored, so training uses only the 15,000 in-scope utterances (100 per intent). Validation uses 3,000 in-scope plus 100 OOS utterances, and test uses 4,500 in-scope plus 1,000 OOS utterances. A small number of validation and test texts also occur in the training set (3 and 2 respectively); these were reported and retained because the benchmark's official splits are preserved.

**Model B (command dataset).** The following steps were applied in order.

1. Only rows with operating system Linux and shell Bash were kept. The dataset's own intent_type labels are coarse developer-environment categories (mostly "run_project" and "others") and do not correspond to PandoraOS intents, so they were not used.
2. Intent labels were derived from the reference command. The program names in each command (including programs after pipes and after find -exec or xargs) are mapped to 13 candidate intents: fs.search, fs.list, fs.usage, fs.copy_move, fs.delete, fs.create, fs.permissions, archive.compress, text.search, text.transform, text.view, proc.metrics and proc.kill. When a command uses several tools, action intents (for example delete or archive) take priority over selector intents (for example find). Commands that start with find and only post-process its output (sort, head, wc and similar) are labelled fs.search, while find commands that edit text with sed or awk are ambiguous and are excluded.
3. Commands whose first program is an unsupported tool (for example ssh, curl, ping, mount, package managers, git, docker) form a provisional OOS pool. OOS rows are used only in validation and test and are never used for training.
4. Each normalized instruction (lower-cased, whitespace collapsed) was kept once. Instructions whose Linux commands disagree on intent were dropped.
5. To limit leakage that the dataset's exact-match splits do not prevent, validation and test instructions whose TF-IDF cosine similarity to any supported training instruction was at least 0.90 were removed.
6. Intents with fewer than 40 training examples were excluded. The final number of supported intents is [TODO: insert from notebook], with [TODO: train / validation in-scope / validation OOS / test in-scope / test OOS] examples.
7. A manual audit of 200 randomly sampled in-scope rows and 60 OOS rows was carried out by the team. In-scope label agreement was [TODO: xx%] and OOS agreement was [TODO: xx%].

The intent mapping is a documented approximation: a single label for a pipeline of commands cannot capture every case, and the OOS pool is provisional until additional hand-curated OOS utterances are added.

**Text handling.** For TF-IDF, the vectorizer was fitted on training text only. For the neural baseline, the vocabulary was built from training text only, and sequences were padded or truncated to 40 tokens (Model A) or 64 tokens (Model B). No data augmentation was applied.

### 3.3 Baseline models

Two baselines were trained per dataset. DistilBERT is reserved for Week 3 and is not used as a baseline.

| Component | Baseline 1: TF-IDF + Logistic Regression | Baseline 2: Embedding + BiLSTM |
|---|---|---|
| Features / input | Word 1-gram and 2-gram TF-IDF, sublinear term frequency | Word-level tokens, 128-dimensional embedding |
| Model | Multinomial Logistic Regression | Bidirectional LSTM (128 hidden units per direction), masked max-pooling over time, dropout 0.3, linear output layer |
| Loss | Cross-entropy (regularised) | Cross-entropy |
| Class weighting | None for CLINC150; balanced for Model B | None for CLINC150; inverse-frequency weights for Model B |
| Optimisation | L-BFGS, up to 1,000 iterations; C chosen from {1, 10, 100} by validation accuracy | Adam, learning rate 1e-3, batch size 64, up to 20 epochs, early stopping with patience 3 on validation accuracy |
| Logging | Validation accuracy per C | Loss and accuracy per epoch logged to TensorBoard |

*Table 3.2: Baseline configurations.*

[TODO: insert the TensorBoard screenshot and the training-curve figure from outputs/ as Figure 3.1.]

### 3.4 Evaluation metrics

**Known-intent classification** is measured on in-scope test examples without rejection: accuracy, macro precision, macro recall and macro-F1. Macro averaging is used because the OS-command data is class-imbalanced and accuracy alone can hide weak rare classes.

**OOS detection** treats OOS as the positive class. The rejection score is 1 minus the MSP, and an input is rejected when its MSP is below a threshold tau. We report OOS precision, recall and F1, AUROC (threshold independent), and FPR@95TPR, the fraction of in-scope inputs wrongly rejected when 95% of OOS inputs are caught.

**Calibration** is measured by Expected Calibration Error on in-scope test examples, using 15 equal-width confidence bins.

**Selective prediction** is summarised by coverage (the fraction of in-scope test inputs accepted at the chosen threshold) and selective risk (the error rate among the accepted in-scope predictions).

The threshold tau is selected on the validation set (in-scope plus OOS) by maximising OOS F1 and is then applied unchanged to the test set. The test set is evaluated once, after all training and threshold selection are finished.

### 3.5 Experimental setup

All random number generators (Python, NumPy and PyTorch) use seed 42. Experiments were run in a Jupyter notebook (01_eda_baseline.ipynb) in the project repository. Hardware: [TODO: CPU/GPU model, RAM, operating system]. Software: Python [TODO], PyTorch [TODO], scikit-learn [TODO], TensorBoard [TODO]; exact versions are recorded in requirements.txt. Each result is from a single run. The BiLSTM results vary slightly between runs even with a fixed seed: for CLINC150, the BiLSTM OOS F1 was 0.474 in one earlier run and 0.571 in the reported run, and the values reported here are from a single run with seed 42. The Logistic Regression results were identical across runs.

The final efficiency benchmark (Week 3) will record the exact CPU, RAM, operating system and PyTorch / ONNX Runtime versions, use identical inputs, batch size 1, maximum sequence length 128 and fixed warm-up and repetitions for FP32 and INT8, and report disk size, peak RAM, model-load time, and model-only and end-to-end p50 and p95 latency.

### 3.6 Baseline results

| Dataset | Model | Accuracy | Macro-F1 | OOS F1 | AUROC | FPR@95TPR | ECE | Train time |
|---|---|---|---|---|---|---|---|---|
| CLINC150 | TF-IDF + LogReg | 0.910 | 0.909 | 0.583 | 0.924 | 0.279 | 0.155 | 22 s |
| CLINC150 | Embedding + BiLSTM | 0.899 | 0.899 | 0.571 | 0.923 | 0.258 | 0.017 | 99 s |
| OS-commands | TF-IDF + LogReg | 0.852 | 0.829 | 0.337 | 0.832 | 0.528 | 0.044 | 7 s |
| OS-commands | Embedding + BiLSTM | 0.837 | 0.820 | 0.259 | 0.826 | 0.511 | 0.060 | 131 s |

*Table 3.3: Baseline results on the untouched test splits (single run, seed 42; rejection threshold chosen on validation).*

The results support the following observations.

- **Logistic Regression is the baseline to beat on both datasets.** It has higher accuracy and macro-F1 than the BiLSTM on CLINC150 and on the OS-command data. AUROC is essentially tied on CLINC150 (0.924 versus 0.923).
- **Calibration is mixed.** The BiLSTM is much better calibrated on CLINC150 (ECE 0.017 versus 0.155) but slightly worse on the OS-command data (0.060 versus 0.044), so no general claim about calibration is made.
- **OOS rejection on CLINC150 is moderate.** OOS F1 is about 0.57 to 0.58, and catching 95% of OOS inputs wrongly rejects about 26% to 28% of in-scope inputs.
- **The OS-command data is considerably harder.** OOS F1 is 0.26 to 0.34, and FPR@95TPR is about 0.51 to 0.53, meaning that catching 95% of OOS inputs would reject about half of the valid requests. Macro-F1 below accuracy indicates weaker performance on rarer intents. A plausible but untested explanation is that intent labels are derived from commands while the model sees only the English instruction, many NL2Bash instructions are ambiguous, and the OOS pool is provisional.

The OOS threshold on CLINC150 is chosen from only 100 validation OOS utterances, which makes OOS F1 sensitive to small changes. This, together with training nondeterminism, is why results are reported from a single seeded run in Week 2. Averaging over multiple seeds is planned for Week 3.

### 3.7 Planned methods for Week 3

Separate DistilBERT classifiers will be fine-tuned for Model A and Model B with a maximum sequence length of 128. Four experiments will be run for each dataset: E1, raw MSP with a validation-selected threshold; E2, temperature scaling with T fitted on validation logits and the threshold re-selected on validation; E3, the energy score E(x) = -T log sum_k exp(z_k / T) with fixed T = 1, rejecting inputs above a validation-selected threshold; and E4, dynamic INT8 quantization of the trained model (PyTorch or ONNX Runtime) with the OOS threshold recalibrated on the quantized model's validation outputs. A standalone demonstration will map accepted intents to a mock PandoraOS registry (for example app.launch, fs.search and proc.metrics) and return structured JSON, without executing any operating-system command. Input validation and authorization will be handled by the registry layer, not by the classifier.

## References (Chapters 1 to 3)

[1] S. Nandi, T. Agarwal, A. Singh and P. Bhatt, "Scaling Intent Understanding: A Framework for Classification with Clarification using Lightweight LLMs," in Proc. 19th Conf. Eur. Chapter Assoc. Comput. Linguist. (EACL), Industry Track, Rabat, Morocco, Mar. 2026, pp. 181-192.

[2] S.-J. Duan, L. Yu and S.-W. Tian, "GLAD: A Graph-LLM Augmented Framework for Out-of-Scope Intent Detection," Knowledge-Based Systems, vol. 343, art. 115949, Jun. 2026.

[3] W. Chen, J. Wang, Y. Zhang, Y. Shi, T. Jiang, et al., "On-device Large Language Models: A Survey of Model Compression and System Optimization," Artificial Intelligence Review, vol. 59, art. 191, 2026.

[4] S. Carreira, T. Marques, J. Ribeiro, C. Grilo and A. Pereira, "Towards Intelligent Mobile On-Device Assistants: Low-Level Text-to-Actions with GPT LLMs," Progress in Artificial Intelligence, Apr. 2026.

[5] K. Mitra, A. Malapati and M. Lee, "Joint Multilingual Adaptive Attention Fusion Based Multi-Teacher KD with Contrastive Learning for Indic LoRes Cross-Domain, Multi-Intent NLU," Knowledge-Based Systems, art. 115726, May 2026.

[6] S. Shen and X. Zhang, "Preference-Aligned Data Synthesis for Fine-Grained Intent Detection," in Proc. EMNLP, Budapest, Hungary, Oct. 2026, pp. 3742-3758.

[7] P. Chen and B. Wang, "New Intent Discovery: From Local Relations to Global Structure," in Proc. EMNLP, Budapest, Hungary, Oct. 2026, pp. 35282-35298.

[8] P. Chen, Y. Xia and B. Wang, "Lifelong Intent Discovery: A Continual Learning Protocol and Method," in Proc. EMNLP, Budapest, Hungary, Oct. 2026, pp. 16286-16314.

[9] S. Larson et al., "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction," in Proc. EMNLP-IJCNLP, 2019.

[10] X. V. Lin, C. Wang, L. Zettlemoyer and M. D. Ernst, "NL2Bash: A Corpus and Semantic Parser for Natural Language Interface to the Linux Operating System," in Proc. LREC, 2018.

[11] F. Westenfelder, E. Hemberg, S. Moskal, U.-M. O'Reilly and S. Chiricescu, "LLM-Supported Natural Language to Bash Translation," in Proc. NAACL, 2025.

[12] D. Hendrycks and K. Gimpel, "A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks," in Proc. ICLR, 2017.

[13] C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, "On Calibration of Modern Neural Networks," in Proc. ICML, 2017.

[14] W. Liu, X. Wang, J. Owens and Y. Li, "Energy-based Out-of-distribution Detection," in Proc. NeurIPS, 2020.

[15] V. Sanh, L. Debut, J. Chaumond and T. Wolf, "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter," arXiv:1910.01108, 2019.

[16] B. Jacob et al., "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference," in Proc. CVPR, 2018.

## Notes for the team (delete before submission)

- Fill every [TODO]: Model B final intent count and split sizes, audit agreement rates, hardware and library versions, and the TensorBoard and training-curve figures.
- References [9] to [16] were added to the Week 1 list. Check their venues and page numbers before submission. References [1] to [8] come from the Week 1 proposal, which itself notes that their metadata must be verified against the publisher pages. The Table 2.1 descriptions follow titles and the proposal's summaries only, so read each paper and adjust the wording.
- In Week 1, reference [6] was described as hard-negative synthesis, but its title is about preference-aligned data synthesis. This draft uses the title-based description.
- The Section 3.1 figures for the command dataset (row counts, sources, licence) come from its Hugging Face dataset card. Record the dataset revision hash and download date.