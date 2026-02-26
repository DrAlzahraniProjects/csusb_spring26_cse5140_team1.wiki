# 🧠 Phase 1 — Neural Networks Implementation

---

<table>
<tr>
<td width="30%" valign="top">
<p></p><br />
<p></p><br />
<p></p><br />
<p></p><br />
<p></p><br />
<p></p><br />
<p></p><br />
<p></p><br />
<p></p><br />
<p></p><br />
<p></p><br />
<p></p><br />
<h3>Table of Contents</h3>
<ol>
<li>🧠 <a href="#-phase-1-overview">Phase 1 Overview</a></li>
<li>📊 <a href="#-dataset--splitting-strategy">Dataset &amp; Splitting Strategy</a></li>
<li>🧱 <a href="#-classical-baseline">Classical Baseline</a></li>
<li>🧠 <a href="#-neural-network-architecture">Neural Network Architecture</a></li>
<li>🔍 <a href="#-hyperparameter-tuning">Hyperparameter Tuning</a></li>
<li>📈 <a href="#-final-evaluation">Final Evaluation</a></li>
<li>🧭 <a href="#-feature-importance">Feature Importance</a></li>
<li>🧪 <a href="#-hypothesis-h1-test">Hypothesis H1 Test</a></li>
<li>🔁 <a href="#-reproducibility-notes">Reproducibility Notes</a></li>
</ol>
</td>
<td width="70%" valign="top" align="center">

<h3>Phase 1 Flowchart</h3>

<img alt="Solution diagram" src="https://github.com/user-attachments/assets/b97bc78a-a9f1-4654-96a1-127f9789702b" style="width:100%; max-width:450px; height:auto; display:block; margin:0 auto;"/>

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
# Split once to create a strict final holdout set.
# Why: the holdout must never be used during tuning/selection to prevent leakage.
X_dev, X_holdout, y_dev, y_holdout = train_test_split(
    X, y,
    test_size=0.5,      # 50% final holdout
    random_state=42     # fixed seed for reproducibility
)

# Split the remaining development set into train/validation.
# Why: validation is used for model selection and tuning; training is used to fit parameters.
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev,
    test_size=1/3,      # dev = 2/3 train, 1/3 validation
    random_state=42     # fixed seed for reproducibility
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
# Ridge is a regularized linear baseline.
# Why: provides a strong, fair reference point and reduces overfitting vs plain linear regression.
model = Ridge(alpha=best_alpha)

# Fit baseline only on the training split.
# Why: keep validation reserved for selection/evaluation.
model.fit(X_train, y_train)

# Predict on validation for comparison/tuning.
# Why: all model selection should be based on validation, not holdout.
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
    # Simple MLP for tabular regression.
    # Why: MLPs are a standard NN baseline for tabular data; nonlinear layers can capture interactions
    # that linear models cannot.
    def __init__(self, input_dim):
        super().__init__()

        # Sequential stack of layers:
        # - Linear -> ReLU for nonlinearity
        # - Dropout for regularization (reduces overfitting)
        # - Final Linear outputs a single regression value
        self.model = nn.Sequential(
            nn.Linear(input_dim, 128),  # first hidden layer
            nn.ReLU(),                  # nonlinearity
            nn.Dropout(0.3),            # regularization
            nn.Linear(128, 64),         # second hidden layer
            nn.ReLU(),                  # nonlinearity
            nn.Linear(64, 1)            # output layer (regression)
        )

    def forward(self, x):
        # Forward pass: returns model prediction for inputs x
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
# Iterate over candidate hyperparameter configurations.
# Why: controlled tuning improves performance while respecting a fixed trial budget.
for config in search_space:
    # Create a fresh model per config to avoid cross-trial contamination.
    model = TabularNN(...)

    # Train model parameters on training split only.
    # Why: training should never look at validation/holdout labels for updates.
    train_model(...)

    # Evaluate on validation to choose the best config.
    # Why: selection must be strictly validation-based; holdout is reserved for the one-time final test.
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
# Fit the selected best model on the full training data (train + possibly dev, depending on your pipeline).
# Why: once hyperparameters are chosen, we use as much non-holdout data as allowed to fit the final model.
best_model.fit(X_train_full)

# Predict once on the untouched holdout.
# Why: holdout is evaluated exactly once to preserve an unbiased estimate of generalization.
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
# Permutation importance estimates how much each feature matters by shuffling it
# and measuring the drop in performance.
# Why: provides a model-agnostic interpretability method for both baselines and NNs.
result = permutation_importance(
    best_model, X_val, y_val,
    n_repeats=5,        # repeats improve stability of the estimate
    random_state=42     # fixed seed for reproducibility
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