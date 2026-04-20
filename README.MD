# NLI-Based Faithfulness Scoring for LLM Hallucination Detection

**Author:** Ryan Shelley  
**Course:** AIT-716 — Advanced Artificial Intelligence  
**Instructor:** Dr. Xu  
**Institution:** Capitol Technology University  
**Date:** April 2026

---

## Project Overview

This project builds a hallucination detection system using natural language inference (NLI). A DeBERTa-v3-base cross-encoder is fine-tuned on a combined FEVER + VitaminC dataset (~250K instances) to classify claim-evidence pairs as SUPPORTED, REFUTED, or NOT ENOUGH INFO. The model is evaluated on the FEVER validation set and cross-task generalization is tested using the TRUE benchmark.

---

## Repository Structure

```
├── README.md                          # This file
├── Final_Model_Combined_Training_Shelley.ipynb   # Main notebook (training + evaluation)
```

### Notebook Sections

| Section | Description |
|---------|-------------|
| 1. Environment Setup | Install dependencies and configure GPU runtime |
| 2. Load Datasets | Load FEVER gold evidence and VitaminC from Hugging Face |
| 3. Combine Datasets | Merge all FEVER (228K) + VitaminC sample (22K) into ~250K training set |
| 4. Preprocessing | Tokenize claim-evidence pairs using DeBERTa-v3 tokenizer (max 256 tokens) |
| 5. Model Configuration | Load DeBERTa-v3-base, set up AdamW optimizer, linear scheduler, weighted loss |
| 6. Training Loop | Mixed-precision training with early stopping (patience=3) |
| 7. Training Visualization | Learning curves for loss, macro F1, and accuracy across epochs |
| 8. Model Evaluation | Classification report, confusion matrix comparison with prototype |
| 9. Sample Predictions | Random validation examples with predicted labels and confidence scores |
| 10. TRUE Benchmark | Cross-task factual consistency evaluation across 11 datasets |
| 11. Error Analysis | NEI-as-SUPPORTS misclassification patterns and confidence breakdown |
| 12. Hyperparameter Notes | Tuning grid for future experiments |
| 13. Save Model | Export trained model and tokenizer; final results summary |

---

## Environment Setup

### Platform
- **Google Colab** with T4 GPU runtime (or equivalent)
- Python 3.10+

### Dependencies

All dependencies are installed in the first code cell of the notebook. The key packages are:

```
transformers>=4.30
torch>=2.0
datasets>=3.0
scikit-learn
matplotlib
seaborn
pandas
numpy
accelerate
absl-py
```

To install manually:

```bash
pip install datasets transformers torch scikit-learn matplotlib seaborn pandas numpy accelerate absl-py
```

---

## How to Run

1. Open the notebook in Google Colab: [Open in Colab](https://colab.research.google.com/drive/10OuJBqPC5wuZDqUoNXqtDSJeT8LRQ_0X?usp=sharing)
2. Set the runtime to **GPU** (Runtime → Change runtime type → T4 GPU)
3. Run all cells sequentially (Runtime → Run all)
4. Training takes approximately **9 hours** on a T4 GPU. The model saves automatically to `/content/fever_vitaminc_combined/`

### Important Notes
- The notebook downloads FEVER and VitaminC directly from Hugging Face — no manual data download needed
- The TRUE benchmark section clones the google-research/true repo and runs their download script to fetch evaluation datasets
- Early stopping is set to patience=3, so training may end before the maximum 5 epochs
- All random seeds are fixed at 42 for reproducibility

---

## Model Details

| Parameter | Value |
|-----------|-------|
| Base model | `microsoft/deberta-v3-base` (~184M parameters) |
| Architecture | Cross-encoder (claim + evidence concatenated) |
| Max sequence length | 256 tokens |
| Training instances | ~250,000 (228K FEVER + 22K VitaminC) |
| Batch size | 16 |
| Learning rate | 2e-5 (AdamW, weight decay 0.01) |
| LR schedule | Linear warmup (10%) + decay |
| Loss function | Weighted CrossEntropyLoss (inverse class frequency) |
| Precision | Mixed (float16 forward / float32 updates via GradScaler) |
| Early stopping | Patience=3, monitored on validation macro F1 |

---

## Results Summary

| Metric | Prototype (50K FEVER) | Combined (250K FEVER+VitC) | Change |
|--------|----------------------|---------------------------|--------|
| Accuracy | 0.7794 | 0.8460 | +0.0666 |
| Macro F1 | 0.7792 | 0.8473 | +0.0681 (+8.7%) |
| SUPPORTS F1 | 0.8329 | 0.8720 | +0.0391 |
| REFUTES F1 | 0.7740 | 0.8383 | +0.0643 |
| NEI F1 | 0.7307 | 0.8317 | +0.1010 |

### TRUE Benchmark (Cross-Task Generalization)

| Metric | Score |
|--------|-------|
| Mean Accuracy | 0.680 |
| Mean F1 | 0.456 |
| Mean AUC | 0.714 |
| Datasets evaluated | 8 / 11 |

---

## Data Sources

- **FEVER gold evidence:** [copenlu/fever_gold_evidence](https://huggingface.co/datasets/copenlu/fever_gold_evidence) — 228,277 claim-evidence pairs with three-class labels
- **VitaminC:** [tals/vitaminc](https://huggingface.co/datasets/tals/vitaminc) — 370,653 contrastive evidence pairs (22K sampled)
- **TRUE benchmark:** [google-research/true](https://github.com/google-research/true) — 11 factual consistency datasets

---

## Output Files

The notebook generates the following files during execution:

| File | Description |
|------|-------------|
| `learning_curves_combined.png` | Loss, F1, and accuracy plots across training epochs |
| `confusion_matrix_comparison.png` | Side-by-side confusion matrices (prototype vs. combined) |
| `confidence_analysis_combined.png` | Confidence distribution and per-class box plots |
| `true_benchmark_results.png` | Accuracy and F1 bar chart across TRUE sub-datasets |
| `fever_vitaminc_combined/` | Saved model weights and tokenizer |
