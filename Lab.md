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
<li>🛠️ <a href="#%EF%B8%8F-feature-engineering--preprocessing">Feature Engineering &amp; Preprocessing</a></li>
<li>🧱 <a href="#-classical-baseline">Classical Baseline</a></li>
<li>🧠 <a href="#-neural-network-architecture">Neural Network Architecture</a></li>
<li>🏋️ <a href="#%EF%B8%8F-neural-network-training-procedure">Neural Network Training Procedure</a></li>
<li>🔍 <a href="#-hyperparameter-tuning">Hyperparameter Tuning</a></li>
<li>📈 <a href="#-final-evaluation">Final Evaluation</a></li>
<li>🧭 <a href="#-feature-importance">Feature Importance</a></li>
<li>🧪 <a href="#-hypothesis-h1-test">Hypothesis H1 Test</a></li>
</ol>
</td>
<td width="65%" valign="top" align="center">

<h3>Phase 1 Flowchart</h3>

<img width="669" height="881" alt="flwochat" src="https://github.com/user-attachments/assets/9d123311-035f-4c5c-bca9-154a140940e6" />

<img alt="Solution diagram" src="https://github.com/user-attachments/assets/9d123311-035f-4c5c-bca9-154a140940e6" style="width:100%; max-width:450px; height:auto; display:block; margin:0 auto;"/>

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

Sometimes the data is organized in a certain order (for example, by date and time).

If we just take the first 1 million rows without mixing them:

- The model might mostly learn from earlier time periods

- It might not work well on new or different data later

So we:

1. Take the first 1M rows (because that’s the rule)

2. Shuffle them using a fixed random seed (so results are repeatable)

3. Then split the data into training and testing parts

Shuffling helps make the data more balanced and fair.

---

## Why 50% Holdout?

We save 50% of the data as a final test set and do not use it while building or tuning the model.

This helps prevent:

- Accidentally learning from the test answers

- Making the model look better than it really is

- Overfitting (memorizing instead of truly learning)

We only test on this holdout set one time at the very end.

This gives us a fair and honest measure of how well the model performs on new data.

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

First, the notebook keeps only the first 1,000,000 rows of the dataset. This follows the instructor’s rule and makes sure both teams use the same amount of data.

Next, the data is shuffled using random_state=42. This just means we mix the data in the same way every time, so anyone running the notebook will get the same results. Resetting the index simply cleans up the row numbers after shuffling.

Then, we separate the target value (trip_duration) from the input features. This prevents the model from accidentally seeing the answers while preparing the data.

After that, we create a strict 50% holdout set. This part of the data is saved for the very end and is never used while training or tuning the model. This keeps our final test fair.

The remaining 50% of the data is split again into:

- Training data (used to teach the model)

- Validation data (used to choose the best settings)

This setup makes sure:

- The model does not accidentally learn from the test data

- We only test once at the end for a fair result

- Anyone running the notebook will get the same data splits

## 🔒 Reproducibility Controls

* **Fixed random seed (42)**

* **Deterministic shuffle**

* **Strict 50% holdout never reused**

* **First 1M rows rule enforced**


---

# 🛠️ Feature Engineering & Preprocessing

---

## Why Feature Engineering Matters

Our dataset is tabular, so we need to convert raw columns into model-friendly numeric features that capture:

- **Time patterns** (rush hour, weekday vs weekend)

- **Spatial movement** (how far the taxi traveled)

- **Trip context** (passengers, flags, vendor)

This also makes RQ2 (feature influence) possible later.

## Feature Families Implemented (from our notebook)
### 🕒 Temporal Features

We parse `pickup_datetime` and generate:

- `pickup_hour`, `pickup_dow`, `pickup_month`

- **cyclical encodings:** `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`

### 📍 Spatial / Distance Features

From pickup/dropoff lat/lon we generate:

- `delta_lat`, `delta_lon`

- `haversine_km` **distance**

### 👥 Trip Context + Simple Flags

- `passenger_count`

- `store_and_fwd_Y`

- **one-hot encoding for** `vendor_id`

## 🔢 Code: Feature Builder

```python
def haversine_km(lat1, lon1, lat2, lon2):
    """Vectorized Haversine distance in km."""
    R = 6371.0
    lat1 = np.radians(lat1); lon1 = np.radians(lon1)
    lat2 = np.radians(lat2); lon2 = np.radians(lon2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2.0)**2
    return 2 * R * np.arcsin(np.sqrt(a))

def build_features(dfin: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=dfin.index)

    # Temporal
    dt = pd.to_datetime(dfin["pickup_datetime"], errors="coerce")
    X["pickup_hour"]  = dt.dt.hour.fillna(0).astype(int)
    X["pickup_dow"]   = dt.dt.dayofweek.fillna(0).astype(int)
    X["pickup_month"] = dt.dt.month.fillna(0).astype(int)

    X["hour_sin"] = np.sin(2*np.pi*X["pickup_hour"]/24)
    X["hour_cos"] = np.cos(2*np.pi*X["pickup_hour"]/24)
    X["dow_sin"]  = np.sin(2*np.pi*X["pickup_dow"]/7)
    X["dow_cos"]  = np.cos(2*np.pi*X["pickup_dow"]/7)

    # Spatial
    X["delta_lat"] = (dfin["dropoff_latitude"] - dfin["pickup_latitude"]).astype(float)
    X["delta_lon"] = (dfin["dropoff_longitude"] - dfin["pickup_longitude"]).astype(float)
    X["haversine_km"] = haversine_km(
        dfin["pickup_latitude"].astype(float),
        dfin["pickup_longitude"].astype(float),
        dfin["dropoff_latitude"].astype(float),
        dfin["dropoff_longitude"].astype(float),
    )

    # Proxies
    X["passenger_count"] = pd.to_numeric(dfin["passenger_count"], errors="coerce").fillna(0.0)
    X["store_and_fwd_Y"] = (dfin["store_and_fwd_flag"].astype(str).str.upper() == "Y").astype(int)

    vendor_oh = pd.get_dummies(dfin["vendor_id"].astype(str), prefix="vendor", drop_first=False)
    X = pd.concat([X, vendor_oh], axis=1)

    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return X
```

## Column Alignment (Prevents One-Hot Mismatch)

Because `get_dummies()` can create different columns per split, we lock the training columns and reindex validation/holdout to match:

```python
X_train = build_features(train_df)
feature_cols = X_train.columns

X_val = build_features(val_df).reindex(columns=feature_cols, fill_value=0.0)
```

## Standardization (Train Stats Only)

We standardize using training mean/std only (prevents leakage and stabilizes optimization):

```python
mu = X_train.mean()
sigma = X_train.std().replace(0, 1)
X_train_s = (X_train - mu) / sigma
X_val_s   = (X_val   - mu) / sigma
```

Target Transform + Safety Clipping

We train in log-space (`log1p`) for stability, and we clip predictions to avoid absurd values:

```python
CLIP_MIN = -2.0
CLIP_MAX = 13.0  # tighter cap; prevents absurd durations

def safe_expm1(yhat_log, clip_min=CLIP_MIN, clip_max=CLIP_MAX):
    yhat_log = np.asarray(yhat_log).reshape(-1)
    yhat_log = np.clip(yhat_log, clip_min, clip_max)
    return np.expm1(yhat_log)

y_train_log = np.log1p(y_train)
y_val_log   = np.log1p(y_val)
```

## ⚙️ Deterministic Training Setup

* **Fixed torch seed**

* **Standardization using train-only statistics**

* **Gradient clipping**

* **Controlled batch size**




---





# 🧱 Classical Baseline

---

## Why We Need a Baseline

A baseline is a simple model that we use for comparison.

It gives us a starting point so we can see if our neural network is actually better.

Without a baseline:

- We would not know if our model improved anything

- We could not properly test Hypothesis H1

The baseline helps us measure real improvement.

---

## What We Implemented

- Linear Regression (a simple, basic prediction model)

- Ridge Regression (a slightly improved version that helps prevent overfitting)

- We adjusted the regularization setting using the validation data to find the best version

This makes sure our baseline is fair and not weak on purpose.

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

We use Ridge Regression as our baseline because it adds something called regularization. This helps prevent the model from memorizing the training data (overfitting), which can happen with basic linear regression.

We test a few different values of a setting called alpha. For each value:

- We train the model on the training data

- We check how well it performs on the validation data using R²

We choose the alpha that works best on the validation data — not the holdout data. This keeps the final test fair.

After picking the best alpha, we train the model again using that best setting.

This makes sure:

- The baseline is carefully adjusted and not weak

- The comparison with the neural network is fair

- Hypothesis H1 is tested honestly and not made to look better than it really is

---

# 🧠 Neural Network Architecture

---

## Architecture Design

We built a neural network where every layer is connected to the next one. This type of network is common for working with table-style data.

We included:

- ReLU activations – These help the network learn more complex patterns.

- Dropout – This randomly turns off some neurons during training so the model doesn’t rely too much on any one part.

- Weight decay – This keeps the model’s numbers from getting too large, which helps prevent overfitting.

- Early stopping – This stops training when the model stops improving, so it doesn’t start memorizing the data.

All of these help the model learn better patterns instead of just memorizing the training data.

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

The notebook builds a fully connected neural network (also called an MLP) using PyTorch.

The network has:

- An input layer that matches the number of features in the data

- A hidden layer whose size we can adjust

- ReLU activation functions to help the model learn complex patterns

- Dropout to help prevent overfitting

- A second hidden layer

- One final output number that predicts trip duration

ReLU helps the network learn patterns that simple linear models cannot.

Dropout helps prevent the model from memorizing the training data by randomly turning off some neurons during training.

The forward method simply explains how the data moves through the network to produce a prediction.

---

## Why Regularization Matters

Without regularization:

- The neural network might memorize the training data

- It may perform worse on new data

- Our test of Hypothesis H1 would not be fair

Dropout and weight decay help the model learn patterns that work well on new, unseen data.

---

## 🏋️ Neural Network Training Procedure

## Data Loaders (Mini-Batch Training)

We wrap our standardized feature matrices into a PyTorch Dataset:

```python
class TabularDataset(Dataset):
    def __init__(self, X, y_log):
        self.X = torch.tensor(np.asarray(X), dtype=torch.float32)
        self.y = torch.tensor(np.asarray(y_log), dtype=torch.float32).view(-1, 1)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, i):
        return self.X[i], self.y[i]
```

And we train using mini-batches:

```python
train_ds = TabularDataset(X_train_s.values, y_train_log)
val_ds   = TabularDataset(X_val_s.values,   y_val_log)

train_loader = DataLoader(train_ds, batch_size=2048, shuffle=True, num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=4096, shuffle=False, num_workers=0)
```

## Model + Loss + Optimizer

Per trial, we create a fresh model and use:

- **SmoothL1Loss**(beta=0.5) (robust to outliers vs pure MSE)

- **Adam optimizer**

- **weight_decay for L2-style regularization**

```python
model = build_mlp(in_dim=X_train_s.shape[1], layers=cfg["layers"], dropout=cfg["dropout"])
loss_fn = nn.SmoothL1Loss(beta=0.5)
optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
```

## Training Loop + Gradient Clipping

Inside each epoch, for each batch:

* **forward pass**

* **clamp predictions to safe range**

* **compute loss**

* **backprop**

* **clip gradients**

* **optimizer step**

'''python
for xb, yb in train_loader:
    xb = xb.to(device)
    yb = yb.to(device).view(-1)

    optimizer.zero_grad()
    pred_log = model(xb).view(-1)
    pred_log = torch.clamp(pred_log, CLIP_MIN, CLIP_MAX)

    loss = loss_fn(pred_log, yb)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
'''

## Early Stopping (Validation RMSE in Log-Space)

We early stop based on validation RMSE_log, tracking the best model weights:

```python
best_state = None
best_val_rmse_log = float("inf")
patience = cfg["patience"]
pat = 0

val_pred_log = evaluate_nn_log(model, X_val_s.values.astype(np.float32))
val_rmse_log = mean_squared_error(y_val_log, val_pred_log, squared=False)

if val_rmse_log < best_val_rmse_log - 1e-4:
    best_val_rmse_log = val_rmse_log
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    pat = 0
else:
    pat += 1
    if pat >= patience:
        break

if best_state is not None:
    model.load_state_dict(best_state)
```
## Final Validation Metrics (Original Scale)

Even though training is log-space, we still report metrics on the original target scale:

```python
val_pred_log = evaluate_nn_log(model, X_val_s.values.astype(np.float32))
val_pred     = safe_expm1(val_pred_log)

val_rmse = mean_squared_error(y_val, val_pred, squared=False)
val_mae  = mean_absolute_error(y_val, val_pred)
val_r2   = r2_score(y_val, val_pred)
```

# 🔍 Hyperparameter Tuning

---

## What Makes an NN “Properly Tuned”?

A properly tuned neural network means we carefully test different settings before choosing the best one.

This includes:

- Clearly defining which settings we will test

- Limiting how many trials we run

- Choosing the best model based only on validation results

- Testing once at the end on the holdout set

This keeps the process fair and organized.

---

## Parameters Tuned

We tested different values for:

- Learning rate (how fast the model learns)
- Hidden layer size (how many neurons are in the hidden layer)
- Batch size (how many samples are used before updating the model)
- Dropout rate (how much regularization we apply)
- Weight decay (how strongly we limit large weights)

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

We test different model settings, such as:

- Learning rate
- Hidden layer size
- Dropout rate

For each set of settings:

- We create a brand new model so it starts fresh each time.
- We train it only on the training data.
- We check how well it performs using the validation data.

We choose the best settings based only on the validation results.

We do not use the holdout set during tuning. The holdout set is saved for the very end so our final test stays fair and honest.

Using validation helps us:

- Compare models fairly
- Pick the best settings carefully

If we used the holdout data during tuning:

- The final test would no longer be truly independent
- The results could look better than they really are

## 🧪 Controlled Tuning Budget

* **Explicit search space**

* **Finite trial count**

* **Validation-only model selection**

* **Fresh model per trial**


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

We only test on the holdout set one time because:

- It acts like brand-new, real-world data
- It prevents the model from being adjusted to improve test scores
- It keeps our results fair and honest

If we tested on it multiple times, the results would not be trustworthy.

---

## Metrics Reported

After choosing the best model settings, we train the neural network again using all the development data (training + validation).

Then we test it one time on the holdout set.

We report these metrics:

- RMSE – Shows how far predictions are from the true values (larger errors are punished more).
- MAE – Shows the average size of prediction errors.
- R² – Shows how well the model explains the data (closer to 1 is better).

This final test shows how the model would likely perform on new, unseen data.

## 🖥️ NRP Execution & Environment Consistency

* **All final runs executed on NRP**

* **PyTorch2 environment**

* **Fixed hardware configuration**

* **Single holdout evaluation**

* **environment_summary.md documented**




---

# 🧭 Feature Importance

---

## Why Feature Importance?

We study which input features have the biggest effect on predictions.

This helps us understand:

- Which factors most affect trip duration
- Whether time-related features or distance/location features matter more

It helps make the model easier to understand, not just accurate.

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

The notebook uses a method called permutation importance to see which features matter most.

For each feature:

- We randomly mix up (shuffle) its values.
- Then we check how much the model’s R² score drops.

If shuffling a feature causes a big drop in R², that feature is very important.
If the score barely changes, the feature is less important.

The features are then sorted from most important to least important.

This method works with many types of models and gives us a clear ranking of which inputs matter most.

---

# 🧪 Hypothesis H1 Test

---

## H1 Definition

A properly tuned neural network will outperform a classical baseline model.

---

## What “Properly Tuned” Means

- We clearly decide which settings to test
- We limit how many tests we run
- We choose the best model using validation data only
- We test once at the end using the holdout set

This keeps everything fair.

---

## Decision Rule

We compare:

- The baseline model’s R²
- The neural network’s R²

If:

The neural network’s R² is higher (by a meaningful amount)

→ H1 is supported

If not:

→ H1 is not supported


## 📏 Valid Comparison Criteria

* **Same feature set for baseline + NN**

* **Same train/val/holdout splits**

* **Same evaluation metrics**

* **No test leakage during tuning**

---

