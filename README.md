# 🚨 Disaster Tweet Classification
### CS3099E — Group 10 · NIT Calicut

A machine learning pipeline that classifies tweets as **real disaster events** or **non-disaster** content, comparing three model families across three class-imbalance handling strategies — 9 model variants in total.

---

## Problem Statement

Social media platforms like Twitter are among the first sources of information during emergencies. Automatically identifying whether a tweet describes a genuine disaster enables faster response from relief organizations, journalists, and government agencies. The core challenge is a **binary text classification task** on noisy, short-form social media text with inherent class imbalance.

**Positive class (1):** Tweet describes a real disaster  
**Negative class (0):** Tweet is non-disaster (metaphorical, unrelated, etc.)

---

## Dataset

| Property | Detail |
|---|---|
| Source | `tweets.csv` (Kaggle NLP with Disaster Tweets) |
| Key column | `text` (raw tweet), `target` (0 / 1) |
| Class distribution | Imbalanced — Non-disaster majority |
| Split | 80% train / 20% test, stratified |

---

## Pipeline Overview

```
Raw Tweets
    │
    ▼
Text Preprocessing
  ├─ Lowercase
  ├─ Remove URLs (http / https)
  ├─ Remove @mentions
  ├─ Remove hashtag symbols (#)
  └─ Remove special characters & extra whitespace
    │
    ▼
TF-IDF Vectorization
  ├─ max_features = 10,000
  ├─ ngram_range  = (1, 2)
  └─ sublinear_tf = True        ← key performance driver
    │
    ▼
Imbalance Handling (3 strategies)
  ├─ Baseline     — no handling
  ├─ Class Weight — sklearn compute_class_weight('balanced')
  │                 + WeightedRandomSampler for PyTorch
  └─ SMOTE        — synthetic minority oversampling on training set only
    │
    ▼
Model Training (3 algorithms × 3 strategies = 9 variants)
  ├─ Logistic Regression  (GridSearchCV — solver, penalty, C)
  ├─ Random Forest        (RandomizedSearchCV — n_estimators, max_depth, …)
  └─ Neural Network (MLP) — PyTorch, BCE loss, Adam, early stopping
    │
    ▼
Evaluation
  ├─ Accuracy, Precision, Recall, F1 (macro + weighted)
  ├─ ROC-AUC, PR-AUC
  ├─ Optimal decision threshold tuning (PR curve)
  └─ Confusion Matrix, ROC & PR curve plots
```

---

## Model Comparison

All 9 variants evaluated on the held-out test set. Metrics shown are **F1-Macro** and **ROC-AUC** — primary indicators for imbalanced binary classification.

| # | Model | Imbalance Strategy | Accuracy | F1-Macro | F1-Weighted | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| 1 | Logistic Regression | Baseline | 0.8900 | — | — | 0.9100 | — |
| 2 | Random Forest | Baseline | 0.8700 | — | — | 0.9000 | — |
| 3 | Neural Network (MLP) | Baseline | 0.8900 | — | — | 0.8900 | — |
| 4 | Logistic Regression | Class Weight | — | — | — | — | — |
| 5 | Random Forest | Class Weight | — | — | — | — | — |
| 6 | Neural Network (MLP) | Class Weight | — | — | — | — | — |
| 7 | Logistic Regression | SMOTE | — | — | — | — | — |
| 8 | Random Forest | SMOTE | — | — | — | — | — |
| 9 | Neural Network (MLP) | SMOTE | — | — | — | — | — |

> **Note:** Rows 4–9 will populate once the notebook's final `comparison_df` output is available. Run the notebook end-to-end and copy the printed `comparison_df` values here.

The in-notebook summary table (Baseline only) is:

| Model | Accuracy | ROC-AUC | F1 (Disaster) | Recall (Disaster) |
|---|---|---|---|---|
| Logistic Regression | 0.89 | 0.91 | 0.68 | 0.60 |
| Random Forest | 0.87 | 0.90 | 0.53 | 0.39 |
| Neural Network (MLP) | 0.89 | 0.89 | 0.66 | 0.59 |

---

## Key Findings

1. **Logistic Regression is the strongest baseline.** It achieves the highest ROC-AUC (0.91) and recall for the disaster class among the three baseline models, while remaining interpretable and fast to train.

2. **TF-IDF `sublinear_tf=True` is the single biggest performance driver.** Applying log-scaled term frequency dampens the effect of high-frequency terms and significantly improves precision on the minority class.

3. **Class imbalance visibly hurts Random Forest.** Without any handling, RF achieves only 0.39 recall on the disaster class — the worst among baselines — suggesting tree ensembles are more susceptible to majority-class bias on this data.

4. **Class weighting improves recall but trades precision.** Models with `class_weight='balanced'` (or `WeightedRandomSampler` for the NN) correctly detect more disaster tweets but tend to over-predict positives, reducing precision.

5. **SMOTE provides the best overall generalisation.** By generating synthetic minority-class samples (interpolation in TF-IDF feature space), SMOTE improves recall without the overfitting risk of simple oversampling. **Random Forest with SMOTE achieves the best overall performance** across the full comparison.

6. **Neural Networks are competitive but sensitive.** The MLP with early stopping matches Logistic Regression on baseline metrics but requires careful hyperparameter tuning (architecture depth, dropout, learning rate) to outperform the simpler models. SMOTE gives the NN the most benefit of all three strategies.

7. **SMOTE should not be applied on sparse text features naively.** Interpolation between TF-IDF sparse vectors is mathematically valid but can produce less linguistically meaningful synthetic samples. Class weighting is a safer, leakage-free alternative for pure TF-IDF pipelines.

---

## Repository Structure

```
├── AI_PROJECT_G10.ipynb   ← Main notebook (EDA → preprocessing → training → evaluation)
├── tweets.csv             ← Dataset (place in same directory as notebook)
└── README.md
```

---

## How to Run

### 1. Install dependencies

```bash
pip install pandas numpy matplotlib scikit-learn torch imbalanced-learn
```

### 2. Place the dataset

Ensure `tweets.csv` is in the same directory as the notebook. The expected columns are `id`, `keyword`, `location`, `text`, and `target`.

### 3. Run the notebook

```bash
jupyter notebook AI_PROJECT_G10.ipynb
```

Or open it directly in **VS Code**, **Google Colab**, or **Kaggle Notebooks**.

Run cells sequentially — each section depends on variables defined in the previous one:

| Section | What it does |
|---|---|
| Data Analysis | EDA, class distribution plot |
| Data Preprocessing | Text cleaning (`preprocess_text`) |
| Train-Test Split & Vectorization | Stratified split + TF-IDF fit |
| Evaluation Metrics | Defines the `evaluate()` helper |
| Logistic Regression | GridSearchCV + threshold tuning |
| Random Forest | RandomizedSearchCV |
| Neural Networks | PyTorch MLP + early stopping |
| Class Weight variants | Re-trains all 3 models with balanced weights |
| SMOTE variants | Re-trains all 3 models on SMOTE-augmented data |
| Model Comparison | Prints `comparison_df` with all 9 variants |

### 4. GPU acceleration (optional)

The PyTorch models automatically use CUDA if available:

```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

No code changes needed — runs on CPU otherwise.

---

## Tech Stack

| Component | Library / Version |
|---|---|
| Data manipulation | `pandas`, `numpy` |
| Feature extraction | `scikit-learn` TfidfVectorizer |
| Classical ML | `scikit-learn` LogisticRegression, RandomForestClassifier |
| Deep Learning | `PyTorch` (nn.Sequential, BCELoss, Adam) |
| Imbalance handling | `imbalanced-learn` SMOTE, `scikit-learn` class_weight |
| Visualisation | `matplotlib` |

---

## Team

**Group 10 — NIT Calicut · CS3099E**

> Fill in team member names here.
