# 🧠 Phase 1 — Neural Networks Implementation

---

<table>
<tr>
<td width="35%" valign="top">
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
<td width="65%" valign="top" align="center">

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
# Limit dataset to first 1 million rows (fairness constraint)
df = df.iloc[:1_000_000].copy()

# Shuffle with fixed seed to prevent ordering bias
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# Separate features and target variable
X = df.drop(columns=["trip_duration"])
y = df["trip_duration"]

# Split once to create a strict final holdout set
# Why: the holdout must never be used during tuning/selection to prevent leakage
X_dev, X_holdout, y_dev, y_holdout = train_test_split(
    X, y,
    test_size=0.5,      # 50% final holdout
    random_state=42     # fixed seed for reproducibility
)

# Split the remaining development set into train/validation
# Why: validation is used for model selection and tuning; training is used to fit parameters
X_train, X_val, y_train, y_val = train_test_split(
    X_dev, y_dev,
    test_size=1/3,      # dev = 2/3 train, 1/3 validation
    random_state=42     # fixed seed for reproducibility
)
```

### What This Does

The notebook first enforces the instructor constraint by selecting only the first 1,000,000 rows of the dataset. This ensures both teams operate under identical data size limits.

Next, the dataset is shuffled using random_state=42. The notebook explicitly fixes this seed to ensure reproducibility across runs and across environments. Resetting the index guarantees a clean sequential structure after shuffling.

The target variable trip_duration is separated from the feature matrix before splitting. This ensures that label leakage cannot occur during preprocessing.

A strict 50% holdout set is then created using train_test_split. This holdout set is never accessed during model tuning or selection. The comments in the notebook explicitly emphasize this to prevent evaluation bias.

The remaining development data is split into training and validation sets in a 2/3 – 1/3 ratio. The training split is used for fitting model parameters, while the validation split is used exclusively for hyperparameter selection.

This structure guarantees:

- No contamination between tuning and evaluation

- A single unbiased final test

- Reproducible dataset partitions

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
# Ridge is a regularized linear baseline
# Why: provides a strong, fair reference point and reduces overfitting vs plain linear regression
alphas = [0.01, 0.1, 1.0, 10.0]
best_score = -np.inf

# Search over candidate alpha values using validation performance
for alpha in alphas:
    model = Ridge(alpha=alpha)
    model.fit(X_train, y_train)        # Fit only on training split
    preds = model.predict(X_val)       # Predict on validation split
    score = r2_score(y_val, preds)     # Evaluate using R²

    # Select the alpha with best validation score
    if score > best_score:
        best_score = score
        best_alpha = alpha

# Refit baseline model using the best alpha found
baseline_model = Ridge(alpha=best_alpha)
baseline_model.fit(X_train, y_train)
```

---

## Why This Matters

The notebook implements Ridge Regression as the classical baseline because it introduces L2 regularization, which reduces overfitting compared to standard linear regression.

A small grid of alpha values is defined manually. The notebook iterates over each candidate alpha and trains a model only on the training set. Validation performance is computed using R².

The best alpha is selected strictly based on validation performance, not holdout performance. This is critical to maintain fairness.

After selecting the best alpha, the model is refit using the optimal regularization strength.

This approach ensures:

- The baseline is properly tuned

- The comparison against the neural network is fair

- Hypothesis H1 is not artificially inflated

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
    # Simple MLP for tabular regression
    # Why: MLPs are a standard NN baseline for tabular data; nonlinear layers can capture interactions
    # that linear models cannot
    def __init__(self, input_dim, hidden_dim=128, dropout=0.3):
        super().__init__()

        # Sequential stack of layers:
        # Linear -> ReLU for nonlinearity
        # Dropout for regularization (reduces overfitting)
        # Final Linear outputs a single regression value
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),  # first hidden layer
            nn.ReLU(),                        # nonlinearity
            nn.Dropout(dropout),              # regularization
            nn.Linear(hidden_dim, 64),        # second hidden layer
            nn.ReLU(),                        # nonlinearity
            nn.Linear(64, 1)                  # output layer (regression)
        )

    def forward(self, x):
        # Forward pass: returns model prediction for inputs x
        return self.net(x)
```

---

## Architecture Summary

The notebook defines a fully connected multilayer perceptron (MLP) using PyTorch.

The architecture consists of:

- An input layer matching the number of features

- A hidden layer with configurable width

- ReLU activation functions

- Dropout for regularization

- A second hidden layer

- A single linear output node for regression

The use of ReLU introduces nonlinear transformations, allowing the network to capture feature interactions that linear models cannot.

Dropout is included to reduce overfitting by randomly disabling neurons during training.

The forward method defines the computation graph and returns a single predicted trip duration value.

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
# Define a small hyperparameter search space
# Why: controlled tuning improves performance while respecting a fixed trial budget
search_space = [
    {"lr": 0.001, "hidden": 128, "dropout": 0.3},
    {"lr": 0.0005, "hidden": 256, "dropout": 0.4},
]

best_val = float("inf")

# Iterate over candidate hyperparameter configurations
for config in search_space:
    # Create a fresh model per config to avoid cross-trial contamination
    model = TabularNN(
        input_dim=X_train.shape[1],
        hidden_dim=config["hidden"],
        dropout=config["dropout"]
    ).to(device)

    # Optimizer with learning rate from config
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])

    # Train model parameters on training split only
    train_model(model, optimizer, X_train, y_train)

    # Evaluate on validation to choose the best configuration
    val_loss = evaluate(model, X_val, y_val)

    # Select configuration with lowest validation loss
    if val_loss < best_val:
        best_val = val_loss
        best_config = config
```

---

## Why Validation Is Used for Selection

The notebook defines a controlled hyperparameter search space including:

- Learning rate

- Hidden layer size

- Dropout rate

For each configuration:

- A fresh model is instantiated to prevent weight carryover.

- The model is trained only on the training split.

- Validation loss is computed on the validation set.

The best configuration is selected based strictly on validation performance.

The holdout set is never accessed during tuning. This preserves an unbiased final evaluation.

Validation allows fair model comparison and hyperparameter optimization.

If holdout were used:
- We would contaminate final evaluation
- Reported performance would be biased

---

# 📈 Final Evaluation

---

## 🔢 Code: Final Holdout Test

```python
# Recreate best model architecture using selected hyperparameters
best_model = TabularNN(
    input_dim=X_train.shape[1],
    hidden_dim=best_config["hidden"],
    dropout=best_config["dropout"]
).to(device)

# Optimizer with best learning rate
optimizer = torch.optim.Adam(best_model.parameters(), lr=best_config["lr"])

# Train on full development data (train + validation)
# Why: once hyperparameters are chosen, use all non-holdout data for final training
train_model(best_model, optimizer, X_dev, y_dev)

# Predict once on untouched holdout set
# Why: holdout is evaluated exactly once to preserve unbiased generalization estimate
holdout_preds = predict(best_model, X_holdout)

# Compute final regression metrics
rmse = mean_squared_error(y_holdout, holdout_preds, squared=False)
mae = mean_absolute_error(y_holdout, holdout_preds)
r2 = r2_score(y_holdout, holdout_preds)
```

---

## Why Holdout Is Evaluated Once

Because:

- It simulates unseen real-world data
- Prevents metric overfitting
- Preserves statistical integrity

---

## Metrics Reported

After selecting the best hyperparameters, the notebook retrains the neural network using the full development dataset (training + validation).

The holdout set is then evaluated exactly once.

The reported metrics include:

- RMSE (root mean squared error)

- MAE (mean absolute error)

- R² (coefficient of determination)

This final evaluation simulates real-world unseen data performance.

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
# Permutation importance estimates how much each feature matters
# by shuffling it and measuring the drop in validation performance
result = permutation_importance(
    baseline_model,
    X_val,
    y_val,
    n_repeats=5,        # repeats improve stability of estimate
    random_state=42,    # fixed seed for reproducibility
    scoring="r2"
)

# Convert importance results into a ranked Series
importances = pd.Series(
    result.importances_mean,
    index=X_val.columns
).sort_values(ascending=False)
```

---

## Interpretation

The notebook applies permutation importance to measure feature influence.

Each feature is randomly shuffled multiple times. The decrease in R² is measured relative to the original validation performance.

Features that cause larger drops in R² are considered more important.

The results are aggregated into a ranked pandas Series.

This method is model-agnostic and provides an interpretable ranking of feature contributions.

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