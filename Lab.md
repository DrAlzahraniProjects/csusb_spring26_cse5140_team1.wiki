# 🧠 Phase 1 — Neural Networks Implementation

---

# 🔄 Phase 1 Flowchart

<table>
  <tr>
    <td width="45%" valign="top">

## Table of Contents

1. 🧠 [Phase 1 Overview](#-phase-1-overview)  
2. 📊 [Dataset & Splitting Strategy](#-dataset--splitting-strategy)  
3. 🧱 [Classical Baseline](#-classical-baseline)  
4. 🧠 [Neural Network Architecture](#-neural-network-architecture)  
5. 🔍 [Hyperparameter Tuning](#-hyperparameter-tuning)  
6. 📈 [Final Evaluation](#-final-evaluation)  
7. 🧭 [Feature Importance](#-feature-importance)  
8. 🧪 [Hypothesis H1 Test](#-hypothesis-h1-test)  
9. 🔁 [Reproducibility Notes](#-reproducibility-notes)  
10. ✅ [Phase 1 Completion Checklist](#-phase-1-completion-checklist)

    </td>
    <td width="55%" valign="top" align="center">

### Phase 1 Flowchart

<img width="290" height="818" alt="Problem diagram (2)" src="https://github.com/user-attachments/assets/036a3aa1-0f26-4ed9-938e-3e9b5bf0453a" />

    </td>
  </tr>
</table>

---

## 🗺️ How This Flowchart Maps to Our Implementation

| Flowchart Block | Lab Section |
|----------------|-------------|
| Data Load | Dataset & Splitting Strategy |
| Baseline Model | Classical Baseline |
| NN Design | Neural Network Architecture |
| Tuning | Hyperparameter Tuning |
| Final Test | Final Evaluation |
| Interpretation | Feature Importance + H1 Test |

The flowchart visually represents the controlled workflow required for Phase 1.  
Each block corresponds exactly to one section below, ensuring our implementation follows a clean, reproducible, and logically ordered pipeline.

---

## 🧠 Phase 1 Overview

### 🎯 Objective

In Phase 1, we implemented and evaluated a **Neural Network (NN)** model for tabular regression on the NYC Taxi Trip Duration dataset.

This phase answers:

- **RQ1:** How well can a neural network predict trip duration?
- **RQ2:** Which features contribute most to predictive performance?
- **H1:** A properly tuned neural network will outperform a classical baseline model.

---

### 🧩 What We Implemented

1. Controlled dataset slicing (first 1M rows)
2. Fixed-seed shuffle
3. Strict 50% holdout split
4. Classical baseline (Linear/Ridge Regression)
5. PyTorch tabular neural network
6. Hyperparameter tuning (validation-only)
7. Single final evaluation on holdout
8. Feature importance analysis
9. Hypothesis H1 test

---

# 📊 Dataset & Splitting Strategy

---

## Why Only 1 Million Rows?

Both teams are required to limit analysis to the first 1M rows to ensure fairness and consistent compute constraints.

This prevents:
- Dataset size advantage
- Compute imbalance
- Unfair optimization differences

---

## Why Shuffle After Slicing?

Ordering bias may exist (for example, time-sorted data).

If we used the first 1M rows without shuffling:
- Early time periods might dominate training
- Model may not generalize well

So we:
1. Slice first 1M rows (rule requirement)
2. Shuffle using fixed seed (bias prevention)
3. Then split

---

## Why 50% Holdout?

We set aside 50% of the dataset as a final holdout set and never touch it during tuning.

This prevents:
- Tuning leakage
- Inflated performance
- Overfitting to evaluation data

The holdout set is evaluated exactly once.

---

## 🔢 Code: Data Splitting

```python
X_dev, X_holdout, y_dev, y_holdout = train_test_split(
    X, y,
    test_size=0.5,
    random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev,
    test_size=1/3,
    random_state=42
)
```

### What This Does

- 50% → final holdout
- Remaining 50% → development
- Dev split → 2/3 train, 1/3 validation

This ensures:
- Validation is used only for model selection
- Holdout is untouched until final evaluation

---

# 🧱 Classical Baseline

---

## Why We Need a Baseline

A classical regression model provides a fair reference point.

Without a baseline:
- We cannot measure improvement
- H1 cannot be tested meaningfully

---

## What We Implemented

- Linear Regression
- Ridge Regression (regularized)
- Tuned regularization using validation set

---

## 🔢 Code: Baseline Model

```python
model = Ridge(alpha=best_alpha)
model.fit(X_train, y_train)

val_preds = model.predict(X_val)
```

---

## Why Baseline Must Be Tuned

If we:
- Do not tune alpha
- Use default parameters

Then:
- Comparison becomes unfair
- The NN advantage may be artificial

Baseline and NN must both use validation-based tuning.

---

# 🧠 Neural Network Architecture

---

## Architecture Design

We implemented a fully connected feedforward network with:

- ReLU activations
- Dropout
- Weight decay
- Early stopping

These mechanisms help reduce overfitting and improve generalization.

---

## 🔢 Code: PyTorch Model Definition

```python
class TabularNN(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.model(x)
```

---

## Why Regularization Matters

Without regularization:
- Neural networks can memorize training data
- Validation performance degrades
- H1 becomes invalid due to overfitting

Dropout and weight decay improve generalization performance.

---

# 🔍 Hyperparameter Tuning

---

## What Makes an NN “Properly Tuned”?

A properly tuned NN includes:

- A defined hyperparameter search space
- A finite search budget
- Selection based only on validation performance
- A single final evaluation on holdout

---

## Parameters Tuned

- Learning rate
- Hidden layer size
- Batch size
- Dropout rate
- Weight decay

---

## 🔢 Code: Tuning Loop (Simplified)

```python
for config in search_space:
    model = TabularNN(...)
    train_model(...)
    val_score = evaluate(model, X_val)
```

---

## Why Validation Is Used for Selection

Validation allows fair model comparison and hyperparameter optimization.

If holdout were used:
- We would contaminate final evaluation
- Reported performance would be biased

---

# 📈 Final Evaluation

---

## 🔒 One-Time Holdout Evaluation

After selecting the best configuration:

```python
best_model.fit(X_train_full)
holdout_preds = best_model.predict(X_holdout)
```

We evaluate using:

- RMSE
- MAE
- R²

---

## Why Holdout Is Evaluated Once

Because:

- It simulates unseen real-world data
- Prevents metric overfitting
- Preserves statistical integrity

---

# 🧭 Feature Importance

---

## Why Feature Importance?

We analyze which input features contribute most to predictions.

This helps answer:
- Which variables drive trip duration?
- Are temporal or spatial features more influential?

---

## 🔢 Code: Permutation Importance

```python
result = permutation_importance(
    best_model, X_val, y_val,
    n_repeats=5,
    random_state=42
)
```

---

## Interpretation

We analyze importance at the feature-family level:

- Temporal features
- Distance features
- Context features

This avoids misleading conclusions from correlated variables.

---

# 🧪 Hypothesis H1 Test

---

## H1 Definition

A properly tuned neural network will outperform a classical baseline model.

---

## What “Properly Tuned” Means

- Defined tuning space
- Fixed search budget
- Validation-based selection
- One-time holdout evaluation

---

## Decision Rule

We compare:

- Baseline R²
- NN R²

If:

NN R² > Baseline R² (with meaningful gap)

→ H1 Supported

Otherwise:

→ H1 Not Supported

---

# 🔁 Reproducibility Notes

---

## Environment Requirements

All final experiments are executed on:

- NRP JupyterHub
- PyTorch2 environment
- Fixed random seeds

---

## Reproducibility Measures

- Fixed random seeds
- End-to-end notebook execution
- No manual intervention
- Documented environment summary
- Holdout untouched until final step

---

# ✅ Phase 1 Completion Checklist

- [x] 1M row limit enforced  
- [x] Fixed-seed shuffle  
- [x] 50% holdout reserved  
- [x] Baseline implemented & tuned  
- [x] NN implemented with regularization  
- [x] Validation-only model selection  
- [x] One-time holdout evaluation  
- [x] Feature importance analyzed  
- [x] H1 evaluated  
- [x] Notebook runs end-to-end on NRP  

---