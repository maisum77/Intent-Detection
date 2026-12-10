# Lightweight Intent Classification and Out-of-Scope Detection for Local Operating-System Assistants

> **AI335L / CS455L • Deep Learning Semester Project**  
> **Week 1 Accepted Proposal | Intent Detection**  
> **Department of Computing — BS Computer Science**  
> **NASTP Institute of Information Technology**  
> **Submitted To:** Sir Haseeb  
> **Semester:** V (Fall 2024) | **Subject:** Deep Learning Lab  
> **Date of Submission:** 10 December 2026  

---

## 1. Project Team

| Member | Role | University Roll Number | GitHub Profile |
| :--- | :--- | :--- | :--- |
| **Maisum Abbas** | Team Leader | `F2024CS023` | [@maisum77](https://github.com/maisum77) |
| **Muhammad Umair Nadeem** | Contributor | `F2024CS043` | [@umairnadeem18](https://github.com/umairnadeem18) |
| **Muhammad Aon Raffay** | Contributor | `F2024CS005` | [@aonrafey](https://github.com/aonrafey) |
| **Qasim Shakeel** | Contributor | `F2024CS027` | — |

* **GitHub Repository:** [github.com/maisum77/Intent-Detection](https://github.com/maisum77/Intent-Detection)

---

## 2. Problem Statement

Local AI operating-system assistants, such as the planned **PandoraOS** assistant, must map natural-language requests to supported system intents while safely rejecting out-of-scope (OOS) requests. Existing intent classifiers can be overconfident on unfamiliar inputs, while larger language models (LLMs) may exceed the memory and latency limits of local CPU hardware.

This project evaluates compact **DistilBERT-based classifiers**, **confidence-calibration and energy-based rejection methods**, and **dynamic INT8 quantization** under a fixed local CPU deployment budget. The classifier will only identify a supported intent or reject an OOS input; argument validation and command authorization will remain separate downstream checks in the PandoraOS tool registry.

---

## 3. Measurable Objectives

1. **Model Training & Baselines:** Train separate DistilBERT classifiers for the **CLINC150** benchmark and an audited **Linux OS-command dataset**, alongside a TF-IDF + Logistic Regression baseline; report known-intent Accuracy and Macro-F1, as well as OOS detection results on untouched test splits.
2. **OOS Rejection & Calibration Evaluation:** Compare Maximum Softmax Probability (MSP), Temperature-Scaled Softmax, and Energy-Based OOS scoring; measure OOS F1, AUROC, FPR@95TPR, Expected Calibration Error (ECE), Coverage, and Selective Risk.
3. **Quantization & CPU Efficiency:** Apply dynamic INT8 quantization and recalibrate the rejection threshold using validation data; compare FP32 and INT8 accuracy, OOS F1, ECE, model size, peak RAM, and CPU p50/p95 latency.

---

## 4. Literature Summary and Research Gap

Recent literature explores lightweight intent understanding, graph-assisted OOS detection, model compression for on-device inference, text-to-action assistants, multilingual distillation, hard-negative synthesis, and continual intent discovery [1]–[8]. These approaches motivate stronger intent recognition and deployment efficiency, but this project focuses on a **constrained, reproducible encoder-only pipeline with no LLM calls at inference**.

### Research Gap Addressed
The joint evaluation of out-of-scope rejection quality, probability calibration, and CPU efficiency after quantization, evaluated across both a standard public benchmark (CLINC150) and a separately audited operating-system command dataset.

---

## 5. Dataset Description

| Feature / Detail | Model A — CLINC150 | Model B — OS Command Data |
| :--- | :--- | :--- |
| **Name / Source** | CLINC150 (UCI Machine Learning Repository) | `sumit-s-nair/command-dataset` (Hugging Face); audited & mapped by team |
| **Type / Size** | English utterances; 23,700 samples total | Natural-language Linux/Bash instructions; usable count recorded after audit |
| **OOS Protocol** | Train on 150 in-scope classes (exclude OOS training examples). Validation: in-scope + 100 OOS; Test: in-scope + 1,000 OOS. | Train on audited supported intents; treat other intents as OOS. Validation/Test include team-curated, manually labelled OOS examples. |
| **Split / Hygiene** | 100 train / 20 validation / 30 test examples per in-scope class. | Instruction-only input; commands are never executed. Group near-duplicates before splitting. |
| **Licence / Suitability** | CC BY 4.0; public benchmark with defined classes. | Hugging Face dataset card licence/provenance confirmed before use; audit labels and split counts. |

* **Dataset Links:** [CLINC150 (UCI ML Repository)](https://archive.ics.uci.edu/) | [Hugging Face command-dataset](https://huggingface.co/datasets/sumit-s-nair/command-dataset)

---

## 6. Proposed Method & Experiments

Two separate DistilBERT models will be trained: **Model A** on CLINC150 and **Model B** on the audited Linux OS-command dataset. A **TF-IDF + Logistic Regression** classifier will serve as a lightweight reference baseline.

For each dataset, the team will conduct four key experiments:
* **E1 — Raw MSP (Maximum Softmax Probability):** Use maximum softmax probability as the confidence score and select an OOS rejection threshold on the validation set.
* **E2 — Temperature Scaling:** Fit temperature $T$ using validation logits, scale the logits, and select the rejection threshold on validation data.
* **E3 — Energy-Based Scoring:** Calculate $E(x) = -T \log \sum_k \exp(z_k / T)$ using fixed $T = 1$, and reject inputs above the validation-selected threshold.
* **E4 — Dynamic INT8 Quantization:** Quantize the trained model using PyTorch / ONNX Runtime, recalibrate the OOS threshold on quantized validation outputs, and compare with FP32 performance.

### Standalone Assistant Demonstration
A standalone demonstration will map accepted predictions to a mock **PandoraOS tool registry** (e.g., `app.launch`, `fs.search`, `proc.metrics`) and return structured JSON. Commands will **never** be executed directly. Input validation and authorization will be handled safely by the mock registry layer, not by the classifier.

---

## 7. Evaluation Metrics & Benchmark Protocol

### Classification & Calibration Metrics
* **Known-Intent Classification:** Accuracy and Macro-F1.
* **OOS Detection:** Precision, Recall, F1, AUROC, FPR@95TPR, and Confusion Matrix.
* **Calibration:** Expected Calibration Error (ECE) before and after temperature scaling.
* **Selective Prediction:** Coverage (acceptance rate) and Selective Risk (error rate among accepted in-scope predictions).

### CPU Benchmarking Protocol
* Benchmarking will record exact CPU model, RAM, OS, and PyTorch / ONNX Runtime versions.
* FP32 and INT8 will use identical inputs, batch size = 1, max sequence length = 128, fixed warm-up, and repeated runs.
* Metrics reported: Model disk size (MB), peak RAM (MB), model-load time, model-only latency, and end-to-end latency (including tokenization) at p50 and p95.

---

## 8. Expected Outcome

The project will produce a measured comparison of compact intent classification and OOS rejection strategies, illustrating key trade-offs between classification quality, calibration, rejection reliability, model footprint, memory usage, and CPU latency. The final demonstration will showcase safe intent-or-reject behavior through a mock assistant registry.

---

## 9. References

1. S. Nandi, T. Agarwal, A. Singh, and P. Bhatt, “Scaling Intent Understanding: A Framework for Classification with Clarification using Lightweight LLMs,” in *Proc. 19th Conf. Eur. Chapter Assoc. Comput. Linguist. (EACL), Industry Track*, Rabat, Morocco, Mar. 2026, pp. 181–192, doi: 10.18653/v1/2026.eacl-industry.14.
2. S.-J. Duan, L. Yu, and S.-W. Tian, “GLAD: A Graph-LLM Augmented Framework for Out-of-Scope Intent Detection,” *Knowledge-Based Systems*, vol. 343, art. 115949, Jun. 2026, doi: 10.1016/j.knosys.2026.115949.
3. W. Chen, J. Wang, Y. Zhang, Y. Shi, T. Jiang, et al., “On-device Large Language Models: A Survey of Model Compression and System Optimization,” *Artificial Intelligence Review*, vol. 59, art. 191, 2026, doi: 10.1007/s10462-026-11538-1.
4. S. Carreira, T. Marques, J. Ribeiro, C. Grilo, and A. Pereira, “Towards Intelligent Mobile On-Device Assistants: Low-Level Text-to-Actions with GPT LLMs,” *Progress in Artificial Intelligence*, Apr. 2026, doi: 10.1007/s13748-026-00435-x.
5. K. Mitra, A. Malapati, and M. Lee, “Joint Multilingual Adaptive Attention Fusion Based Multi-Teacher KD with Contrastive Learning for Indic LoRes Cross-Domain, Multi-Intent NLU,” *Knowledge-Based Systems*, art. 115726, May 2026, doi: 10.1016/j.knosys.2026.115726.
6. S. Shen and X. Zhang, “Preference-Aligned Data Synthesis for Fine-Grained Intent Detection,” in *Proc. Conf. Empirical Methods Natural Lang. Process. (EMNLP)*, Budapest, Hungary, Oct. 2026, pp. 3742–3758. [Online]. Available: https://aclanthology.org/2026.emnlp-main.163/
7. P. Chen and B. Wang, “New Intent Discovery: From Local Relations to Global Structure,” in *Proc. EMNLP*, Budapest, Hungary, Oct. 2026, pp. 35282–35298. [Online]. Available: https://aclanthology.org/2026.emnlp-main.1547/
8. P. Chen, Y. Xia, and B. Wang, “Lifelong Intent Discovery: A Continual Learning Protocol and Method,” in *Proc. EMNLP*, Budapest, Hungary, Oct. 2026, pp. 16286–16314. [Online]. Available: https://aclanthology.org/2026.emnlp-main.705/
