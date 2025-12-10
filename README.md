# Week 7 — Ensemble Learning for Breast Cancer Diagnosis

## Project Overview

This project explores **ensemble modeling** techniques (Bagging and Boosting) to improve the **accuracy and stability** of breast cancer diagnosis models.  
The goal is to reduce variance and increase reliability compared to a single Decision Tree, which may be unstable.

**Healthcare Context:**  
High-stakes decisions in oncology require models that **minimize false negatives** (missed cancer cases) while maintaining high overall accuracy. Ensemble methods help achieve this.

---

## Dataset

**Source:** Scikit-learn `load_breast_cancer` dataset  

- Samples: 569  
- Features: 30 numeric attributes (tumor characteristics)  
- Target: Binary classification (`0 = malignant`, `1 = benign`)  
- Class distribution: 212 malignant, 357 benign  

**Reference:**  
- scikit-learn documentation: [https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_breast_cancer.html)

---

## Environment Setup

1. Clone repository:  
```bash
git clone <repo-url>
cd cst600-week07-ensembles-kademd

2. Create and activate virtual environment:
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

3. Install dependencies:
pip install -r requirements.txt

Project Structure
cst600-week07-ensembles-kademd/
├── README.md
├── requirements.txt
├── src/
│   ├── data_load.py          # Load dataset
│   ├── preprocess.py         # Preprocessing pipeline
│   ├── base_tree.py          # Decision Tree baseline
│   ├── bagging.py            # Bagging implementation
│   ├── boosting.py           # Gradient Boosting implementation
│   ├── evaluate.py           # Evaluation and plotting functions
│   └── main.py               # Run pipeline
├── figures/                  # Saved plots (confusion matrices, feature importances, staged metrics)

How to Run

From project root:

python src/main.py


Outputs:

Console metrics for each model:

Accuracy, Precision, Recall, F1 Score, Confusion Matrix

Stability CV (mean ± std of F1)

Bagging OOB score

Saved plots in figures/ folder:

Confusion matrices (*_confusion.png)

Feature importances (*_features.png)

Gradient Boosting staged accuracy (gb_staged.png)

Key Findings
Model	Accuracy	Precision	Recall	F1 Score	Notes
Decision Tree	0.921	0.957	0.917	0.936	Baseline, higher variance
Bagging	0.939	0.945	0.958	0.952	Reduced variance, OOB 0.952
Gradient Boosting	0.956	0.947	0.986	0.966	Highest recall → fewer missed positives


Clinical Implications:

Boosting increases recall → fewer false negatives, critical in cancer detection.

Bagging reduces variance → more stable predictions for repeated testing.

Trade-off: Boosting slightly more complex and harder to interpret, but improves reliability.
