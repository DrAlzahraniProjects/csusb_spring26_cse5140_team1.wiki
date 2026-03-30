# 🧠 Lab Phases:

---

<table>
<tr>
<td width="35%" valign="top">
<ol>
<li>🧠 <a href="#-phase-1--neural-networks-implementation">Phase 1 &mdash; Neural Networks Implementation</a></li>
<li>📊 <a href="#-phase-2--evolutionary-algorithms-implementation">Phase 2 &mdash; Evolutionary Algorithms Implementation</a></li>
<li>🛠️ <a href="#-phase-3--fuzzy-systems-implementation">Phase 3 &mdash; Fuzzy Systems Implementation</a></li>
</ol>
</td>
</tr>
</table>

---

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

In Phase 1, we implement and evaluate a **tabular neural network regressor** for the NYC Taxi Trip Duration dataset using a **reproducible, leakage-safe pipeline**.

This phase answers:

- **RQ1:** How well can a neural network predict taxi trip duration from engineered tabular features?
- **RQ2:** Which engineered features contribute the most to predictive performance?
- **H1:** A properly tuned neural network will outperform a tuned classical baseline (Ridge Regression).

### 🧩 What This Lab Implements (Notebook-Aligned)

The lab page is intentionally written to mirror the notebook execution order while keeping the same 10 section headers from the Table of Contents.

### 🔎 Why Trip Duration Is a “Hard” Regression Target (and Why Our Design Choices Matter)

NYC taxi trip duration is **not** a nice, symmetric target. In practice it is:

- **Right-skewed / heavy‑tailed:** many short trips, but a non-trivial number of extremely long trips (traffic, detours, stops, incidents).
- **Noisy:** two trips with similar pickup/dropoff coordinates can have very different durations because of congestion, lights, weather, and driver behavior.
- **Heteroscedastic:** the error variance grows with the size of the trip (longer trips have larger absolute uncertainty).

These properties influence almost every modeling choice below:
- we emphasize **log-space learning** (`log1p`) to reduce the dominance of extreme trips,
- we use **robust loss** (`SmoothL1Loss`) in the NN,
- and we evaluate using both **log metrics** and **original-scale metrics** (so we can talk about “fit quality” and “real-world error size”).

### 🧪 What “Leakage-Safe” Means Here

Data leakage happens when information from validation/test influences training (even indirectly).
For tabular pipelines, the most common leakage sources are:

- computing normalization statistics on the full dataset (train + val + test),
- fitting encoders (like one-hot) on the full dataset, then splitting,
- iterating on hyperparameters while repeatedly checking the holdout performance.

This lab avoids leakage by design:

- **Splits happen before** any train-only statistics are computed.
- **Train-only standardization**: `mu` and `sigma` come only from `X_train`.
- **Validation-only selection**: all hyperparameter choices (Ridge α and NN configs) are chosen using the **validation** set only.
- **Single holdout use**: the holdout set is only evaluated in the final section.

### ♻️ What “Reproducible” Means Here

When we say “reproducible,” we mean another person can rerun the notebook and get:

- the **same split** (because `random_state=SEED`),
- the **same shuffle** (because `df.sample(..., random_state=SEED)`),
- and as much as PyTorch allows, the **same training behavior** (seeded RNGs + deterministic cuDNN settings).

We also persist key artifacts (`mu`, `sigma`, `feature_cols`, tuning CSVs) so results can be audited and reused later.

Notebook-aligned pipeline:

1. Reproducible setup (constants + device)
2. Deterministic seeding across RNGs
3. Dataset download (if missing), **load first 1,000,000 rows**, deterministic shuffle
4. Strict three-way split: **70% train / 15% validation / 15% test (holdout)**
5. Feature engineering (temporal + spatial + categorical proxies)
6. Column alignment for one-hot features across splits
7. Standardization using **train-only** statistics + artifact persistence
8. Log-space safety utilities + shared evaluation metrics
9. Tuned Ridge baseline (validation-selected α)
10. MLP neural net training + validation-only hyperparameter tuning + single final holdout evaluation
11. Feature importance (permutation importance in log-space)
12. H1 test support via bootstrap confidence intervals

---

### 🧰 Code: Reproducible Setup (Notebook)

```python
from pathlib import Path
import numpy as np
import pandas as pd

# Imports for this section (torch, torch.utils.data).
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

# Imports for this section (sklearn.model_selection, sklearn.linear_model, sklearn.metrics).
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# Set global configuration/constants used throughout the notebook.
SEED = 42
NROWS = 1_000_000
TARGET = "trip_duration"

# Set global configuration/constants used throughout the notebook.
DATA_PATH = Path("../data/train.csv")

# Kaggle NYC Taxi Trip Duration schema (train.csv)
DATA_URL = "https://github.com/DrAlzahraniProjects/csusb_spring26_cse5140_team1/releases/download/v1.0/train.csv"

# Set global configuration/constants used throughout the notebook.
ARTIFACTS_DIR = Path("../artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# Print key configuration so runs are easy to reproduce/debug.
print("Config:")
print("  DATA_PATH:", DATA_PATH)
print("  NROWS:", NROWS)
print("  SEED:", SEED)

# Select computation device (GPU if available, otherwise CPU).
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)
```


### 🧾 Code: Environment Snapshot + Dependency Freeze (Notebook)

This notebook includes an **environment snapshot cell** that writes two files one directory above the notebook:

- `environment_summary.md`: a human-readable record of platform + key library versions + device (CPU/GPU)
- `pip_freeze.txt`: a full dependency freeze (optional but helpful for debugging)

This is useful for **reproducibility** and for meeting the course expectation that final results can be regenerated
in a consistent NRP/JupyterHub environment.

```python
import sys, platform, subprocess, datetime, os
from pathlib import Path

# Optional imports (should already exist in this notebook)
import numpy as np
import pandas as pd
import torch

def _safe_cmd(cmd):
    """Run a command and return stdout; never crash the notebook."""
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
    except Exception as e:
        return f"(command failed: {cmd} -> {e})\n"

# --- Device snapshot ---
if torch.cuda.is_available():
    try:
        gpu_name = torch.cuda.get_device_name(0)
    except Exception:
        gpu_name = "(unknown GPU)"
    device_str = f"cuda (GPU: {gpu_name})"
else:
    device_str = "cpu"

# --- Attempt to detect an NRP/Jupyter image string (may be empty depending on platform config) ---
image_hint = (
    os.environ.get("JUPYTER_IMAGE_SPEC")
    or os.environ.get("CONTAINER_IMAGE")
    or os.environ.get("JUPYTERHUB_IMAGE")
    or os.environ.get("IMAGE_NAME")
    or ""
)

# --- Paths (repo root is assumed to be one level above the notebook directory) ---
repo_root = Path("..")
env_path = repo_root / "environment_summary.md"
freeze_path = repo_root / "pip_freeze.txt"

# --- Build environment_summary.md content ---
try:
    import sklearn
    sklearn_ver = sklearn.__version__
except Exception:
    sklearn_ver = "(unavailable)"

try:
    import matplotlib
    mpl_ver = matplotlib.__version__
except Exception:
    mpl_ver = "(unavailable)"

env_md = f"""# environment_summary.md

This file documents the execution environment required for reproducibility.

## Required execution environment (course rule)
Final results **must** be generated by running the notebooks end-to-end on **NRP JupyterHub** using the course-provided **PyTorch2** stack image.

## Runtime snapshot
- Generated: `{datetime.datetime.now().isoformat()}`
- NRP image hint (auto-detected if available): `{image_hint if image_hint else "UNKNOWN (fill in if your NRP image name is shown in JupyterHub)"}`

## System
- Platform: `{platform.platform()}`
- Python: `{sys.version.replace(chr(10), " ")}`
- Executable: `{sys.executable}`
- Device: `{device_str}`
- CUDA available: `{torch.cuda.is_available()}`
- CUDA version (torch): `{torch.version.cuda}`

## Key libraries
- torch: `{torch.__version__}`
- numpy: `{np.__version__}`
- pandas: `{pd.__version__}`
- scikit-learn: `{sklearn_ver}`
- matplotlib: `{mpl_ver}`

## Full dependency list (optional)
See `pip_freeze.txt` (generated alongside this file).
"""

# --- Write files ---
env_path.write_text(env_md, encoding="utf-8")
freeze_path.write_text(_safe_cmd([sys.executable, "-m", "pip", "freeze"]), encoding="utf-8")

print("✅ Wrote:", env_path.resolve())
print("✅ Wrote:", freeze_path.resolve())
print("Device:", device_str)
print("NRP image hint:", image_hint if image_hint else "(not detected)")
```

### 🧬 Code: Deterministic Seeding (Notebook)

```python
def seed_everything(seed=SEED):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# Next section: compute the step below.
seed_everything(SEED)
```

---

# 📊 Dataset & Splitting Strategy

## Why Only 1 Million Rows?

We enforce the course fairness constraint by loading only the first **NROWS = 1,000,000** rows.

This prevents:
- compute imbalance between teams
- “winning” purely via more data/longer runs
- uncontrolled runtime differences

## Why Shuffle After Loading?

Even when loading the first 1M rows, the original file can still be ordered (e.g., by time).  
We shuffle with a **fixed seed** so the split is more representative and still reproducible.

## Why a 70/15/15 Split?

The notebook uses:

- **70% Train** — fit model parameters  
- **15% Validation** — select/tune hyperparameters (baseline + NN)  
- **15% Test (Holdout)** — used once at the end for the final comparison

This keeps model selection separate from final generalization testing.

### 🔢 Split Math (So the Percentages Are Exactly What We Claim)

Because we split in two stages (dev vs holdout, then train vs val), it helps to show the math.

With **NROWS = 1,000,000**:

- Holdout/Test = 15% → **150,000 rows**
- Development (Train+Val) = 85% → **850,000 rows**

We want validation to be **15% of the full dataset**, not 15% of the dev set.
So we set:

- `val_size_within_dev = 0.15 / 0.85 ≈ 0.17647`

That produces:
- Validation ≈ 0.17647 × 850,000 ≈ **150,000 rows**
- Train ≈ 850,000 − 150,000 ≈ **700,000 rows**

This way the final split is truly **70/15/15**.

### 🧠 Why We Shuffle *and* Use `random_state`

You’ll notice we do *both*:

1. `df.sample(frac=1.0, random_state=SEED)` — a deterministic shuffle of row order  
2. `train_test_split(..., random_state=SEED)` — a deterministic split into sets

Either approach alone would typically be fine, but doing both is harmless and clarifies intent:

- the shuffle makes it obvious we are not depending on any original file ordering,
- the split ensures we can reproduce the exact train/val/test partitions.

---

## 🔢 Code: Load, Shuffle, and Slice (Notebook)

```python
import urllib.request

# Make sure the directory exists
DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

#If it does not exist then it will request to download from GitHub
if not DATA_PATH.exists():
    print("Downloading dataset...")
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    print("Download complete.")
else:
    print("Dataset already exists. Skipping download.")

print("Loading dataset into memory...")
# Load 1,000,000 rows
df = pd.read_csv(DATA_PATH, nrows=NROWS)
print("Loaded df:", df.shape)
df.head()

# Next section: compute the step below.
df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
print("Shuffled with seed:", SEED)

```

## 🔢 Code: Train/Validation/Test Partition (Notebook)

```python
# Splits (overall):
# - 70% Train
# - 15% Validation
# - 15% Test (stored in `holdout_df` and only used in the final comparison)

# Split the dataset into development (train+val) and separate test set.
dev_df, holdout_df = train_test_split(df, test_size=0.15, random_state=SEED)

# Split dev into train/val so the overall proportions are 70/15 (i.e., val is 0.15/0.85 of dev).
train_df, val_df = train_test_split(dev_df, test_size=(0.15/0.85), random_state=SEED)

# Optional clarity alias (so later text can say "test" while keeping existing variables).
test_df = holdout_df

# Print key configuration so runs are easy to reproduce/debug.
print("train_df:", train_df.shape)
print("val_df:", val_df.shape)
print("holdout_df (test):", holdout_df.shape)

```

---

# 🛠️ Feature Engineering & Preprocessing

## Feature Families Implemented (Notebook-Aligned)

### 🕒 Temporal Features
From `pickup_datetime`:

- `pickup_hour`, `pickup_dow`, `pickup_month`
- cyclical encodings: `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`

### 📍 Spatial Features
From pickup/dropoff lat/lon:

- `delta_lat`, `delta_lon`
- `haversine_km` (great-circle distance proxy)

### 👥 Context + Simple Flags

- `passenger_count`
- `store_and_fwd_Y`
- one-hot encoding for `vendor_id`

### 🧠 Why These Features Make Sense for Taxi Duration

This feature set is intentionally simple, but each component targets a real source of duration variance:

- **Temporal signals:** traffic has strong daily/weekly cycles (rush hour, weekends).  
  Raw “hour” is discontinuous (23 → 0), so we add **sin/cos encodings** so the model can learn “nearby” hours as nearby points on a circle.


  We use:
  - `hour_sin = sin(2π·hour/24)`, `hour_cos = cos(2π·hour/24)`
  - `dow_sin  = sin(2π·dow/7)`,  `dow_cos  = cos(2π·dow/7)`

- **Spatial signals:** duration is highly correlated with how far you travel.  
  `haversine_km` approximates straight-line distance (“as the crow flies”). It does *not* capture road topology, but it is a strong, low-cost proxy.
  `delta_lat`/`delta_lon` provide directionality (e.g., east-west vs north-south travel may experience different congestion patterns).

- **Context / categorical proxies:** different vendors/drivers and store-and-forward behavior can correlate with routing, reporting latency, or dispatch differences.
  One-hot encoding lets linear models and MLPs treat each vendor as a distinct offset/interaction factor.

### ⚠️ Practical Data Issues We Guard Against

Real CSV data often includes:
- invalid timestamps,
- non-numeric strings in numeric columns,
- infinite values from division-like operations (not present here, but common in general),
- missing values.

So `build_features()` coerces types, replaces infinities, and fills NaNs with 0.0 to keep both Ridge and PyTorch training stable.

---

## 🔢 Code: Feature Builder (Notebook)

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

# Define helper function `build_features` used in later cells.
def build_features(dfin: pd.DataFrame) -> pd.DataFrame:
    X = pd.DataFrame(index=dfin.index)

    # Temporal
    dt = pd.to_datetime(dfin["pickup_datetime"], errors="coerce")
    X["pickup_hour"]  = dt.dt.hour.fillna(0).astype(int)
    X["pickup_dow"]   = dt.dt.dayofweek.fillna(0).astype(int)
    X["pickup_month"] = dt.dt.month.fillna(0).astype(int)

    # Next section: compute the step below.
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

    # Next section: compute the step below.
    vendor_oh = pd.get_dummies(dfin["vendor_id"].astype(str), prefix="vendor", drop_first=False)
    X = pd.concat([X, vendor_oh], axis=1)

    # Set global configuration/constants used throughout the notebook.
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return X
```

## 🧩 Column Alignment + Target Extraction (Notebook)

The notebook locks the **training** feature columns, then reindexes validation/test to match.

### ✅ Why Column Alignment Matters (One-Hot “Shape Drift”)

`pd.get_dummies()` creates columns based on categories *present in the input frame*.
That means different splits can accidentally produce different feature sets.

Example:
- Training split contains vendors `{1, 2}`
- Validation split contains only vendor `{2}`

Then:
- train has columns `vendor_1`, `vendor_2`
- val has column `vendor_2` only

If we fed these directly into a model, we would either:
- crash due to mismatched shapes, or
- silently misalign features (worst case).

The fix is what the notebook does:
- take **training columns as the canonical schema**
- `reindex(..., fill_value=0.0)` on val/test so missing categories become all-zeros (meaning “not present”).
This prevents one-hot mismatch when a category appears in one split but not another.

```python
# Build train/val features and ALIGN columns (critical for get_dummies)
X_train = build_features(train_df)
feature_cols = X_train.columns

# Build engineered features and ensure train/val/holdout columns align.
X_val = build_features(val_df).reindex(columns=feature_cols, fill_value=0.0)

# Next section: compute the step below.
y_train = train_df[TARGET].to_numpy().astype(np.float64)
y_val   = val_df[TARGET].to_numpy().astype(np.float64)

# Print key configuration so runs are easy to reproduce/debug.
print("X_train:", X_train.shape, "X_val:", X_val.shape)
print("y_train:", y_train.shape, "y_val:", y_val.shape)
```

## 📏 Standardization + Artifact Saving (Notebook)

We standardize with **train-only** mean/std and persist artifacts for reproducibility.

### 📏 Why Standardization Helps Both Ridge *and* Neural Nets

Standardization converts each feature column to roughly:

a z-score: `z = (x − μ_train) / σ_train`

This matters because:

- **Ridge regression’s penalty is scale-sensitive.**  
  If one feature has a much larger numeric scale than another, the L2 penalty shrinks weights unevenly.
  Standardization makes α (“how strong regularization is”) comparable across features.

- **Neural nets optimize faster and more stably** when inputs are roughly centered and similarly scaled.
  Otherwise, gradients can be poorly conditioned and learning rate choices become more fragile.

### 🔒 Why `μ` and `σ` Must Come From Training Only

If we used validation/test data when computing `μ` and `σ`, we would leak distribution information from those sets into training.
Even though it sounds “minor,” it can measurably inflate performance estimates.

So we compute:
- `mu = X_train.mean()`
- `sigma = X_train.std()`

…and then apply that same transform to val/test.
Saving these artifacts also lets us reproduce predictions later without recomputing anything.

```python
# Scale using TRAIN stats only
mu = X_train.mean()
sigma = X_train.std().replace(0, 1)

# Apply standardization using training mean/std so models train stably.
X_train_s = (X_train - mu) / sigma
X_val_s   = (X_val   - mu) / sigma

# Save artifacts (optional)
mu.to_csv(ARTIFACTS_DIR / "mu.csv")
sigma.to_csv(ARTIFACTS_DIR / "sigma.csv")
pd.Series(feature_cols, name="feature").to_csv(ARTIFACTS_DIR / "feature_cols.csv", index=False)

# Print key configuration so runs are easy to reproduce/debug.
print("Saved artifacts to:", ARTIFACTS_DIR.resolve())
```

## 🧾 Target Transform + Shared Metrics Utilities (Notebook)

We train and evaluate primarily in **log-space** (`log1p`) to stabilize heavy-tailed durations, and use:

### 🌲 Why `log1p` Is a Big Deal for Trip Duration

Using `y_log = log1p(y)` changes the learning problem in a useful way:

- It **compresses the long tail**: extremely long trips still matter, but they do not dominate the loss as aggressively.
- It turns many multiplicative effects into additive ones.  
  For example, “traffic doubled the time” becomes roughly “+ constant in log space.”
- It improves numerical stability and makes the regression target closer to “bell-shaped,” which many models handle better.

We use `log1p` instead of `log` so:
- `y = 0` is valid (since `log1p(0) = 0`).

### 🧯 Why We Clip Log-Predictions

Both Ridge and the NN can occasionally produce extreme predictions.
Because we later apply `expm1`, a large positive log value can explode into an absurd number of seconds.

Clipping log predictions:
- prevents **numerical overflow** and extreme outliers in evaluation,
- makes training more stable when a batch contains a rare abnormal sample,
- and acts as a simple “safety rail.”

(Clipping is not a substitute for good modeling—it is just a pragmatic guardrail.)

- `safe_expm1` for a numerically safe inverse transform (with clipping)
- `mape` for relative error
- `eval_regression` for consistent metric reporting (log + original scale)

```python
CLIP_MIN = -2.0
CLIP_MAX = 13.0  # tighter cap; prevents absurd durations

# Define helper function `safe_expm1` used in later cells.
def safe_expm1(yhat_log, clip_min=CLIP_MIN, clip_max=CLIP_MAX):
    yhat_log = np.asarray(yhat_log).reshape(-1)
    yhat_log = np.clip(yhat_log, clip_min, clip_max)
    return np.expm1(yhat_log)

# Define helper function `mape` used in later cells.
def mape(y_true, y_pred, eps=1.0):
    y_true = np.asarray(y_true).reshape(-1).astype(np.float64)
    y_pred = np.asarray(y_pred).reshape(-1).astype(np.float64)
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)

# Define helper function `eval_regression` used in later cells.
def eval_regression(y_true_log, y_pred_log, y_true_orig=None, label=""):
    """Shared evaluation: log-space + optional original-scale metrics. Prints and returns dict."""
    y_pred_log = np.asarray(y_pred_log).reshape(-1)
    y_true_log = np.asarray(y_true_log).reshape(-1)
    metrics = {
        "R2_log": r2_score(y_true_log, y_pred_log),
        "RMSE_log": mean_squared_error(y_true_log, y_pred_log, squared=False),
    }
    if y_true_orig is not None:
        y_pred_orig = safe_expm1(y_pred_log)
        y_true_orig = np.asarray(y_true_orig).reshape(-1)
        metrics["R2"] = r2_score(y_true_orig, y_pred_orig)
        metrics["RMSE"] = mean_squared_error(y_true_orig, y_pred_orig, squared=False)
        metrics["MAE"] = mean_absolute_error(y_true_orig, y_pred_orig)
        metrics["MAPE(%)"] = mape(y_true_orig, y_pred_orig)
    if label:
        print(label)
        for k, v in metrics.items():
            print(f"  {k}: {v}")
    return metrics
```

---

# 🧱 Classical Baseline

## Baseline Definition (Notebook-Aligned)

The baseline is **Ridge Regression** trained to predict **log1p(trip_duration)** using standardized features.

### 🧱 What Ridge Regression Is Doing (Conceptually)

Ridge regression is linear regression with an L2 penalty:


aObjective:  
`min_w  ||y − Xw||²  +  α ||w||²`

Intuition:
- the first term tries to fit the data,
- the second term discourages large weights (which often correspond to overfitting/noise chasing).

In our case:
- `X` is standardized engineered features,
- `y` is `log1p(trip_duration)`.

This is a strong baseline because it is:
- fast,
- hard to overfit (when α > 0),
- and a fair reference for H1 because it already includes tuning.

### 🎛️ Why Tune α on the Validation Set

α controls bias vs variance:
- small α → model behaves like plain linear regression (more flexible, more variance)
- large α → weights shrink toward 0 (more bias, less variance)

We select α by **validation performance**, not test performance, to keep the holdout set unbiased.

We tune `alpha` via a small validation grid search, then keep the best α (chosen by validation R² on original scale).

---

## 🔢 Code: Tuned Ridge (Notebook)

```python
y_train_log = np.log1p(y_train)
y_val_log   = np.log1p(y_val)

# --- Ridge alpha grid search ---
alphas = [0.01, 0.1, 1.0, 10.0, 100.0]
ridge_results = []

# Iterate through this section's loop to compute/update results.
for a in alphas:
    mdl = Ridge(alpha=a, random_state=SEED)
    mdl.fit(X_train_s, y_train_log)
    pred_log = np.clip(mdl.predict(X_val_s), CLIP_MIN, CLIP_MAX)
    pred_orig = safe_expm1(pred_log)

    # Next section: compute the step below.
    row = {
        "alpha": a,
        "R2": r2_score(y_val, pred_orig),
        "RMSE": mean_squared_error(y_val, pred_orig, squared=False),
        "MAE": mean_absolute_error(y_val, pred_orig),
        "R2_log": r2_score(y_val_log, pred_log),
        "RMSE_log": mean_squared_error(y_val_log, pred_log, squared=False),
    }
    ridge_results.append((mdl, row))

# Next section: compute the step below.
ridge_grid_df = pd.DataFrame([r for _, r in ridge_results])
print("Ridge alpha grid search (validation):")
display(ridge_grid_df)

# Select best alpha by validation R²
best_idx = ridge_grid_df["R2"].idxmax()
ridge, best_ridge_row = ridge_results[best_idx]
print(f"\nBest alpha = {best_ridge_row['alpha']}  (val R2 = {best_ridge_row['R2']:.6f})")

# Recompute full validation metrics for best Ridge
val_pred_log_ridge = np.clip(ridge.predict(X_val_s), CLIP_MIN, CLIP_MAX)
baseline_val_metrics = eval_regression(y_val_log, val_pred_log_ridge, y_true_orig=y_val, label="\nVALIDATION — Tuned Ridge:")
```

---

# 🧠 Neural Network Architecture

## Architecture Design (Notebook-Aligned)

The notebook uses a **fully-connected MLP** (ReLU + Dropout) for tabular regression, created by a helper function that accepts:

### 🧠 How to Read This MLP Builder

`build_mlp()` constructs a stack like:

`[Linear → ReLU → Dropout] × (#hidden layers) → Linear(output)`

Key details:

- **ReLU** introduces nonlinearity, allowing the model to learn interactions such as  
  “distance matters more during rush hour” (distance × hour effects).
- **Dropout** randomly zeroes activations during training, which:
  - reduces co-adaptation of hidden units,
  - behaves like a lightweight ensemble,
  - and improves generalization for moderately-sized feature sets.
- The final layer outputs **one scalar** because this is single-target regression.

Because the model predicts **log-duration**, we can clamp outputs in a safe range without distorting relative errors too harshly.

- `layers`: tuple of hidden widths (e.g., `(256, 128)`)
- `dropout`: dropout probability
- input dimension determined by engineered feature count

### 🔢 Code: MLP Builder (Excerpt from Notebook)

```python
def build_mlp(in_dim: int, layers=(256, 128), dropout=0.10):
    net = []
    prev = in_dim
    for h in layers:
        net.append(nn.Linear(prev, h))
        net.append(nn.ReLU())
        net.append(nn.Dropout(dropout))
        prev = h
    net.append(nn.Linear(prev, 1))
    return nn.Sequential(*net).to(device)
```

(Full tuning + training logic that calls this builder is included verbatim in the **Hyperparameter Tuning** section.)

---

## Why This Architecture?

MLPs are a standard first-choice neural baseline for tabular regression because they can learn:

- nonlinear feature interactions
- threshold-like behaviors (via ReLU)
- robust generalization with dropout + weight decay + early stopping

---

## 🏋️ Neural Network Training Procedure

## Data Interface (Mini-batches)

The notebook wraps arrays into a `Dataset` and uses `DataLoader` for mini-batch SGD-style training.

### 🧺 Why Mini-Batches (Instead of Full-Batch Training)

With ~700k training examples, full-batch gradient descent would be slow and memory-heavy.
Mini-batches provide:

- faster iterations (compute on a subset),
- implicit regularization (stochastic gradients add a bit of noise),
- the ability to scale to GPU/accelerators efficiently.

Batch size is itself a tuning knob because it affects:
- gradient noise,
- effective learning rate,
- and throughput.

### 🧷 Why `SmoothL1Loss` (Huber-Style) Helps Here

`SmoothL1Loss` behaves like:
- MSE for small errors (encourages precision),
- MAE for large errors (reduces sensitivity to outliers).

That is a good match for heavy-tailed trip duration, where occasional extreme durations can otherwise dominate the gradient signal.

### 🧯 Why Gradient Clipping + Early Stopping

- **Gradient clipping** prevents a single bad batch from producing a huge parameter update that destabilizes training.
- **Early stopping** is a validation-based regularizer: once validation error stops improving, continuing to train usually starts fitting noise.

Together, they make training more stable and reduce overfitting without needing a huge tuning budget.

### 🔢 Code: Dataset + Loaders (Notebook)

```python
class TabularDataset(Dataset):
    def __init__(self, X, y_log):
        self.X = torch.tensor(np.asarray(X), dtype=torch.float32)
        self.y = torch.tensor(np.asarray(y_log), dtype=torch.float32).view(-1, 1)

    # Define helper function `__len__` used in later cells.
    def __len__(self):
        return self.X.shape[0]

    # Define helper function `__getitem__` used in later cells.
    def __getitem__(self, i):
        return self.X[i], self.y[i]

# Next section: compute the step below.
train_ds = TabularDataset(X_train_s.values, y_train_log)
val_ds   = TabularDataset(X_val_s.values,   y_val_log)

# Wrap arrays as PyTorch Datasets/DataLoaders for efficient mini-batch training.
train_loader = DataLoader(train_ds, batch_size=2048, shuffle=True, num_workers=0)
val_loader   = DataLoader(val_ds,   batch_size=4096, shuffle=False, num_workers=0)
```

## Training Loop Mechanics (Notebook-Aligned)

Inside each hyperparameter trial, training uses:

- **SmoothL1Loss(beta=0.5)** (robust to outliers vs MSE)
- **Adam** optimizer
- **weight_decay** (L2-style regularization)
- **gradient clipping** (`max_norm=1.0`)
- **early stopping** based on validation RMSE in log-space (`val_rmse_log`)
- per-epoch logging to CSV so learning curves can be plotted

(These mechanics appear in full in Notebook below.)

---

# 🔍 Hyperparameter Tuning

## Tuning Protocol (Notebook-Aligned)

- Fixed trial budget: `TRIALS = 20`
- Discrete search space of safe configs
- Each trial trains a **fresh** model (no cross-trial contamination)
- Selection criterion: **highest validation R²** on original target scale

### 🎯 Why We Select by Validation R² on the Original Scale

Even though training is done in log-space, the project goal is still “predict trip duration.”
Original-scale R² answers: *how much variance in seconds does the model explain?*

We still report log-space metrics because they are often more informative for heavy-tailed targets,
but selecting by original-scale validation R² matches the notebook’s decision rule and keeps baseline vs NN comparable.

### 🧩 How Each Tuned Hyperparameter Affects Behavior

- **layers**: capacity (wider/deeper networks can model more complex interactions but may overfit)
- **dropout**: regularization strength (higher dropout → more noise/robustness, but potentially underfitting)
- **lr (learning rate)**: optimization speed/stability (too high diverges; too low learns too slowly)
- **weight_decay**: L2 regularization on weights (discourages overly large weights)
- **batch_size**: gradient noise + throughput (small batches → noisier but sometimes generalize better)
- **epochs_cap / patience**: training time budget and early stopping aggressiveness

The search space is intentionally “safe” (reasonable defaults) so that with ~20 trials we can still find a solid configuration without extreme compute.
- Best model retained as `best_model`
- Results persisted to `phase2_validation_results.csv` (artifact name retained to match notebook)

---

## 🔢 Code: Full Tuning + Trial Training (Notebook)

```python
import os
from pathlib import Path
import random

# -----------------------------
# 2.2 Hyperparameter Tuning Loop
# -----------------------------
TRIALS = 20  # set to 20–50

# Set global configuration/constants used throughout the notebook.
PLOTS_DIR = ARTIFACTS_DIR / "plots"
LOG_DIR   = ARTIFACTS_DIR / "trial_logs"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Define helper function `build_mlp` used in later cells.
def build_mlp(in_dim: int, layers=(256, 128), dropout=0.10):
    net = []
    prev = in_dim
    for h in layers:
        net.append(nn.Linear(prev, h))
        net.append(nn.ReLU())
        net.append(nn.Dropout(dropout))
        prev = h
    net.append(nn.Linear(prev, 1))
    return nn.Sequential(*net).to(device)

# Define helper function `evaluate_nn_log` used in later cells.
def evaluate_nn_log(model, Xs_np):
    model.eval()
    with torch.no_grad():
        pred_log = model(torch.tensor(Xs_np, dtype=torch.float32).to(device)).cpu().numpy().reshape(-1)
    pred_log = np.clip(pred_log, CLIP_MIN, CLIP_MAX)
    return pred_log

# Define helper function `train_one_trial` used in later cells.
def train_one_trial(trial_id: int, cfg: dict):
    # Reset seeds per trial (prevents cross-trial contamination + improves reproducibility)
    seed_everything(SEED + trial_id)

    # Fresh model + optimizer per trial
    model = build_mlp(in_dim=X_train_s.shape[1], layers=cfg["layers"], dropout=cfg["dropout"])
    loss_fn = nn.SmoothL1Loss(beta=0.5)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])

    # Per-trial loaders (batch size can be tuned too)
    train_ds = TabularDataset(X_train_s.values, y_train_log)
    val_ds   = TabularDataset(X_val_s.values,   y_val_log)

    # Wrap arrays as PyTorch Datasets/DataLoaders for efficient mini-batch training.
    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=0)
    val_loader   = DataLoader(val_ds,   batch_size=4096, shuffle=False, num_workers=0)

    # Early stopping on validation RMSE in log-space
    best_state = None
    best_val_rmse_log = float("inf")
    patience = cfg["patience"]
    pat = 0

    # Next section: compute the step below.
    history = []
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total = 0.0
        n = 0

        # Iterate through this section's loop to compute/update results.
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device).view(-1)

            # Reset gradients before the forward/backward pass for this batch.
            optimizer.zero_grad()
            pred_log = model(xb).view(-1)
            pred_log = torch.clamp(pred_log, CLIP_MIN, CLIP_MAX)

            # Compute the training loss for this batch.
            loss = loss_fn(pred_log, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            # Next section: compute the step below.
            total += float(loss.item()) * xb.size(0)
            n += xb.size(0)

        # Next section: compute the step below.
        train_loss = total / n

        # Validate
        val_pred_log = evaluate_nn_log(model, X_val_s.values.astype(np.float32))
        val_rmse_log = mean_squared_error(y_val_log, val_pred_log, squared=False)

        # Log per-epoch metrics so training curves can be plotted later.
        history.append({
            "trial_id": trial_id,
            "epoch": epoch,
            "train_loss": train_loss,
            "val_rmse_log": val_rmse_log,
        })

        # Early stopping check
        if val_rmse_log < best_val_rmse_log - 1e-4:
            best_val_rmse_log = val_rmse_log
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            pat = 0
        else:
            pat += 1
            if pat >= patience:
                break

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)

    # Final validation metrics (log + original scale)
    val_pred_log = evaluate_nn_log(model, X_val_s.values.astype(np.float32))
    val_pred     = safe_expm1(val_pred_log)

    # Next section: compute the step below.
    val_rmse = mean_squared_error(y_val, val_pred, squared=False)
    val_mae  = mean_absolute_error(y_val, val_pred)
    val_r2   = r2_score(y_val, val_pred)

    # Save per-epoch history for Brandon plots
    hist_path = LOG_DIR / f"trial_{trial_id}_history.csv"
    pd.DataFrame(history).to_csv(hist_path, index=False)

    # Next section: compute the step below.
    result = {
        "trial_id": trial_id,
        "layers": str(cfg["layers"]),
        "dropout": cfg["dropout"],
        "lr": cfg["lr"],
        "weight_decay": cfg["weight_decay"],
        "batch_size": cfg["batch_size"],
        "epochs_cap": cfg["epochs"],
        "patience": cfg["patience"],
        "best_val_rmse_log": best_val_rmse_log,
        "val_rmse": val_rmse,
        "val_mae": val_mae,
        "val_r2": val_r2,
        "history_csv": str(hist_path),
    }
    return model, result

# -----------------------------
# Search space (simple + safe)
# -----------------------------
search_space = [
    {"layers": (256,128), "dropout": 0.05, "lr": 1e-3, "weight_decay": 1e-6, "batch_size": 2048, "epochs": 20, "patience": 3},
    {"layers": (256,128), "dropout": 0.10, "lr": 5e-4, "weight_decay": 1e-5, "batch_size": 2048, "epochs": 20, "patience": 3},
    {"layers": (512,256), "dropout": 0.10, "lr": 5e-4, "weight_decay": 1e-5, "batch_size": 2048, "epochs": 25, "patience": 4},
    {"layers": (512,256), "dropout": 0.20, "lr": 3e-4, "weight_decay": 1e-4, "batch_size": 2048, "epochs": 25, "patience": 4},
    {"layers": (128,64),  "dropout": 0.05, "lr": 1e-3, "weight_decay": 1e-6, "batch_size": 1024, "epochs": 20, "patience": 3},
    {"layers": (128,64),  "dropout": 0.10, "lr": 5e-4, "weight_decay": 1e-5, "batch_size": 1024, "epochs": 20, "patience": 3},
]
## This is to print safe space necessary for budget transparency accocrding to chatGPT
print("Search space size:", len(search_space))
print("Example configs:", search_space[:3])

# If TRIALS > len(search_space), we'll sample with replacement
seed_everything(SEED)

# Next section: compute the step below.
all_results = []
best_model = None
best_row = None

# Print key configuration so runs are easy to reproduce/debug.
print(f"Running {TRIALS} hyperparameter trials (validation-only selection)...")

#Start TIMER
import time
tuning_start = time.time()

# Run multiple randomized trials and keep the best model by validation R².
for t in range(1, TRIALS + 1):
    cfg = random.choice(search_space)

    # Next section: compute the step below.
    model, row = train_one_trial(t, cfg)
    all_results.append(row)

    # Print key configuration so runs are easy to reproduce/debug.
    print(f"Trial {t:02d} | val_R2={row['val_r2']:.4f} | val_RMSE={row['val_rmse']:.2f} | best_val_RMSE_log={row['best_val_rmse_log']:.4f} | cfg={cfg}")

    # Selection criterion: validation R² (strictly validation-based)
    if best_row is None or row["val_r2"] > best_row["val_r2"]:
        best_row = row
        best_model = model

# Persist preprocessing artifacts to disk for reuse and reproducibility.
results_df = pd.DataFrame(all_results).sort_values("val_r2", ascending=False)
results_path = ARTIFACTS_DIR / "phase2_validation_results.csv"
results_df.to_csv(results_path, index=False)

# Print key configuration so runs are easy to reproduce/debug.
print("\nSaved tuning results to:", results_path.resolve())
print("\nBest trial selected by validation R²:")
display(results_df.head(5))
print("\nBEST TRIAL:", best_row)

# END TIMER
tuning_end = time.time()
total_time = tuning_end - tuning_start

print("\n=== COMPUTE SUMMARY ===")
print("Trials run:", TRIALS)
print("Search space size:", len(search_space))
print("Total tuning time (seconds):", round(total_time, 2))
print("Total tuning time (minutes):", round(total_time/60, 2))
print("Device used:", device)
```

---


---

## 💾 Persisting the Best NN Artifact (Notebook)

After selecting the best NN **using validation only**, the notebook saves a reloadable checkpoint.
This matters for two practical reasons:

1. **Grading / auditability:** the exact model used for the final test comparison exists as a file (`best_mlp_model.pt`).
2. **Strict one-time test discipline:** the later test-evaluation cell reloads this checkpoint so the reported test metrics
   correspond to the persisted artifact (and not a model that could have been accidentally changed in-memory).

The checkpoint also stores the preprocessing needed for consistent inference:
`feature_cols` ordering + `mu`/`sigma` (train-only standardization stats) + log-clip limits.

```python
import ast, json, datetime
from pathlib import Path

# --- Where to save the model artifact (commit this file to the repo for grading) ---
BEST_MODEL_PATH = ARTIFACTS_DIR / "best_mlp_model.pt"
BEST_META_PATH  = ARTIFACTS_DIR / "best_mlp_metadata.json"

# --- Build a clean, reloadable model configuration ---
layers_raw = best_row.get("layers", None)

if isinstance(layers_raw, str):
    try:
        layers_tuple = tuple(ast.literal_eval(layers_raw))
    except Exception:
        # Fallback: extract integers from string like "(256, 128)"
        import re
        layers_tuple = tuple(int(x) for x in re.findall(r"\d+", layers_raw))
else:
    layers_tuple = tuple(layers_raw) if layers_raw is not None else (256, 128)

model_cfg = {
    "in_dim": int(X_train_s.shape[1]),
    "layers": tuple(int(x) for x in layers_tuple),
    "dropout": float(best_row.get("dropout", 0.10)),
}

# --- Save a portable checkpoint (CPU tensors) ---
ckpt = {
    "model_cfg": model_cfg,
    "state_dict": {k: v.detach().cpu() for k, v in best_model.state_dict().items()},
    "feature_cols": list(feature_cols),
    "mu": mu.reindex(feature_cols).to_numpy().astype(np.float32),
    "sigma": sigma.reindex(feature_cols).to_numpy().astype(np.float32),
    "clip_min": float(CLIP_MIN),
    "clip_max": float(CLIP_MAX),
    "seed": int(SEED),
    "timestamp": datetime.datetime.now().isoformat(),
    "selection_note": "Best NN selected using validation only (no test leakage).",
}

torch.save(ckpt, BEST_MODEL_PATH)

# --- Also write a human-readable metadata JSON (useful for the report + grading) ---
meta = {
    "saved_path": str(BEST_MODEL_PATH),
    "timestamp": ckpt["timestamp"],
    "model_cfg": ckpt["model_cfg"],
    "n_features": len(ckpt["feature_cols"]),
    "clip_min": ckpt["clip_min"],
    "clip_max": ckpt["clip_max"],
    "seed": ckpt["seed"],
    "best_row_from_search": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in best_row.items()},
}
BEST_META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

print("✅ Saved model checkpoint:", BEST_MODEL_PATH.resolve())
print("✅ Saved metadata JSON:   ", BEST_META_PATH.resolve())
print("Reload config:", model_cfg)

# ------------------------------------------------------------
# Reload sanity check on VALIDATION (allowed; avoids test reuse)
# ------------------------------------------------------------
loaded = torch.load(BEST_MODEL_PATH, map_location=device)

reload_model = build_mlp(
    in_dim=loaded["model_cfg"]["in_dim"],
    layers=tuple(loaded["model_cfg"]["layers"]),
    dropout=float(loaded["model_cfg"]["dropout"]),
)
reload_model.load_state_dict(loaded["state_dict"])
reload_model.to(device).eval()

val_pred_log_reload = evaluate_nn_log(reload_model, X_val_s.to_numpy().astype(np.float32))
val_metrics_reload = eval_regression(
    y_val_log,
    val_pred_log_reload,
    y_true_orig=y_val,
    label="\nRELOADED MODEL — Neural Net (VALIDATION sanity check):"
)

# Compare predictions to in-memory model on validation (should be identical or extremely close)
val_pred_log_inmem = evaluate_nn_log(best_model, X_val_s.to_numpy().astype(np.float32))
max_abs_diff = float(np.max(np.abs(val_pred_log_reload - val_pred_log_inmem)))
print("\nReload consistency check (validation predictions):")
print("  max |Δ pred_log| =", max_abs_diff)
```

## 📈 Diagnostics & Plots (Notebook)

These cells read the saved tuning artifacts and visualize:

- validation R² over trials
- training vs validation curves for top trials
- a quick “generalization gap” table for top trials

### 🔢 Code: Validation R² Across Trials (Notebook)

```python
import pandas as pd
import matplotlib.pyplot as plt

# Load data from CSV into a DataFrame for preprocessing and modeling.
df = pd.read_csv(ARTIFACTS_DIR / "phase2_validation_results.csv").sort_values("trial_id")

# Visualize results to compare trials and diagnose training dynamics.
plt.figure()
plt.plot(df["trial_id"], df["val_r2"], marker="o")
plt.xlabel("Trial ID")
plt.ylabel("Validation R² (original scale)")
plt.title("Validation R² Across Trials")
plt.grid(True)
plt.show()
```

### 🔢 Code: Training Curves for Top Trials (Notebook)

```python
import pandas as pd
import matplotlib.pyplot as plt

# Load data from CSV into a DataFrame for preprocessing and modeling.
df = pd.read_csv(ARTIFACTS_DIR / "phase2_validation_results.csv")
top = df.sort_values("val_r2", ascending=False).head(3)

# Visualize results to compare trials and diagnose training dynamics.
plt.figure()
for _, row in top.iterrows():
    hist = pd.read_csv(row["history_csv"])
    plt.plot(hist["epoch"], hist["train_loss"], label=f"Trial {int(row['trial_id'])} train")
    plt.plot(hist["epoch"], hist["val_rmse_log"], linestyle="--", label=f"Trial {int(row['trial_id'])} val_rmse_log")

# Visualize results to compare trials and diagnose training dynamics.
plt.xlabel("Epoch")
plt.ylabel("Loss / RMSE_log")
plt.title("Training Loss vs Validation RMSE_log (Top Trials)")
plt.grid(True)
plt.legend()
plt.show()
```

### 🔢 Code: Generalization Gap Table (Notebook)

```python
import pandas as pd

# Load data from CSV into a DataFrame for preprocessing and modeling.
df = pd.read_csv(ARTIFACTS_DIR / "phase2_validation_results.csv")
top = df.sort_values("val_r2", ascending=False).head(5)

# Display: sets a table with coparing the top trials.
rows = []
for _, r in top.iterrows():
    hist = pd.read_csv(r["history_csv"])
    final = hist.iloc[-1]
    rows.append({
        "trial_id": int(r["trial_id"]),
        "val_r2": r["val_r2"],
        "final_train_loss": final["train_loss"],
        "final_val_rmse_log": final["val_rmse_log"],
    })

# Output: displays the table.
gap_df = pd.DataFrame(rows).sort_values("val_r2", ascending=False)
gap_df
```

---

## ✅ Best NN Validation Metrics (Notebook)

After selecting the best NN from tuning, we evaluate it on validation:

```python
# NN validation metrics (log space + original scale)
val_pred_log_nn = evaluate_nn_log(best_model, X_val_s.values.astype(np.float32))

# Print key configuration so runs are easy to reproduce/debug.
print("Max log prediction:", float(np.max(val_pred_log_nn)))
print("Min log prediction:", float(np.min(val_pred_log_nn)))

# Next section: compute the step below.
nn_val_metrics = eval_regression(y_val_log, val_pred_log_nn, y_true_orig=y_val, label="VALIDATION — Neural Net:")
```

---

# 📈 Final Evaluation

## One-Time Holdout Test (Notebook-Aligned)

The **test/holdout set (15%)** is only used at the end to compare:

### 🧾 Why a “One-Time” Holdout Is Important

If we repeatedly evaluate on the holdout while iterating (even mentally), we effectively tune on it.
That makes the holdout estimate optimistic—similar to peeking at test answers.

So our rule is:
- **all decisions** (features, α, NN hyperparameters) happen using train+val,
- **one final evaluation** happens on holdout, producing the performance we report.

### 📌 Interpreting the Metrics You’ll See

- **R²_log / RMSE_log:** evaluates how well we fit `log1p(duration)` (often more stable for heavy tails).
- **R² / RMSE / MAE:** evaluates in seconds (original units).
- **MAPE(%):** relative error; easier to interpret (“average percent error”), but sensitive to very small true durations, so we use an `eps` floor.

It is common for original-scale R² to be low (or even negative) with heavy-tailed trip duration, even when the model is meaningfully useful.
That’s why we look at multiple metrics rather than relying on one number.

- tuned Ridge baseline
- best NN (selected via validation-only tuning)

**Alignment note (important):** the notebook evaluates the NN on the test set by **reloading the saved checkpoint**
(`../artifacts/best_mlp_model.pt`) and by restoring the saved preprocessing (`feature_cols`, `mu`, `sigma`).
This makes the final test comparison both **reproducible** and **artifact-consistent**.

### 🔢 Code: Final Holdout Evaluation + Summary Table (Notebook)

```python
# Build test features ONLY here (one-time test evaluation)

# Load the saved NN checkpoint so the test results correspond to the persisted artifact
BEST_MODEL_PATH = ARTIFACTS_DIR / "best_mlp_model.pt"
assert BEST_MODEL_PATH.exists(), f"Missing model file: {BEST_MODEL_PATH}. Run the save-model cell first."

ckpt = torch.load(BEST_MODEL_PATH, map_location=device)
saved_feature_cols = ckpt["feature_cols"]

# Restore scaling from the checkpoint (ensures inference matches training exactly)
mu_saved = pd.Series(ckpt["mu"], index=saved_feature_cols)
sigma_saved = pd.Series(ckpt["sigma"], index=saved_feature_cols)

# Build test features using the saved feature ordering
X_holdout = build_features(holdout_df).reindex(columns=saved_feature_cols, fill_value=0.0)
y_holdout = holdout_df[TARGET].to_numpy().astype(np.float64)
y_holdout_log = np.log1p(y_holdout)

# Apply standardization using TRAIN stats only (from checkpoint)
X_holdout_s = (X_holdout - mu_saved) / sigma_saved

# -------------------------
# Baseline test (Tuned Ridge)
# -------------------------
hold_pred_log_ridge = ridge.predict(X_holdout_s)
hold_pred_log_ridge = np.clip(hold_pred_log_ridge, CLIP_MIN, CLIP_MAX)
hold_ridge_metrics = eval_regression(
    y_holdout_log,
    hold_pred_log_ridge,
    y_true_orig=y_holdout,
    label="TEST — Tuned Ridge:"
)

# -------------------------
# NN test (Reloaded Best NN)
# -------------------------
best_nn_loaded = build_mlp(
    in_dim=ckpt["model_cfg"]["in_dim"],
    layers=tuple(ckpt["model_cfg"]["layers"]),
    dropout=float(ckpt["model_cfg"]["dropout"]),
)
best_nn_loaded.load_state_dict(ckpt["state_dict"])
best_nn_loaded.to(device).eval()

hold_pred_log_nn = evaluate_nn_log(best_nn_loaded, X_holdout_s.to_numpy().astype(np.float32))
hold_nn_metrics = eval_regression(
    y_holdout_log,
    hold_pred_log_nn,
    y_true_orig=y_holdout,
    label="\nTEST — Neural Net (reloaded checkpoint):"
)

# --- Summary table ---
summary = pd.DataFrame([
    {"Model": "Tuned Ridge", **hold_ridge_metrics},
    {"Model": "Best NN", **hold_nn_metrics},
])

print("\n=== Test Summary (Final Comparison) ===")
display(summary)
```

---

# 🧭 Feature Importance

## Why Log-Space Permutation Importance?

Trip duration is heavy-tailed. The notebook measures feature importance in **log-space**, and does so for:

- tuned Ridge (log prediction function)
- best NN (log prediction function)

Importance is the mean drop in **R²_log** when a feature column is permuted.

### 🧭 How to Interpret Permutation Importance (and Its Caveats)

Permutation importance answers:  
> “If I destroy the information in this feature, how much worse does the model get?”

So a bigger **mean R²_log drop** means the feature is more important.

However, there are important caveats:

- **Correlated features share credit.**  
  If two columns contain overlapping information (e.g., `haversine_km` and `delta_lat/delta_lon`),
  permuting one may not hurt much because the other still carries similar signal.

- **One-hot features are split across columns.**  
  A vendor category can appear as multiple columns (`vendor_1`, `vendor_2`, ...).  
  Looking at them individually may understate the “vendor effect” as a whole.

- **Permutation importance is model- and dataset-dependent.**  
  We compute it on the validation set to reflect the model selection regime, not the test set.

That said, it’s a strong, easy-to-explain method for RQ2 in a tabular setting.

### 🔢 Code: Permutation Importance (Notebook)

```python
import pandas as pd

# Define helper function `permutation_importance_r2log` used in later cells.
def permutation_importance_r2log(predict_log_fn, X_df, y_true_log, n_repeats=5, seed=SEED):
    rng = np.random.default_rng(seed)

    # Next section: compute the step below.
    base_pred_log = predict_log_fn(X_df)
    base_r2 = r2_score(y_true_log, base_pred_log)

    # Next section: compute the step below.
    importances = []
    X_work = X_df.copy()

    # Iterate through this section's loop to compute/update results.
    for col in X_df.columns:
        drops = []
        for _ in range(n_repeats):
            saved = X_work[col].to_numpy().copy()
            X_work[col] = rng.permutation(X_work[col].to_numpy())
            pred_log = predict_log_fn(X_work)
            drops.append(base_r2 - r2_score(y_true_log, pred_log))
            X_work[col] = saved
        importances.append((col, float(np.mean(drops)), float(np.std(drops))))

    # Next section: compute the step below.
    imp = (pd.DataFrame(importances, columns=["feature", "mean_r2log_drop", "std_r2log_drop"])
           .sort_values("mean_r2log_drop", ascending=False)
           .reset_index(drop=True))
    return imp, base_r2

# Ridge predict (log space) — keep DataFrame to preserve feature names
def ridge_predict_log_fn(Xdf_raw):
    Xs_df = (Xdf_raw - mu) / sigma
    pred_log = ridge.predict(Xs_df)
    return np.clip(pred_log, CLIP_MIN, CLIP_MAX)

# NN predict (log space)
def nn_predict_log_fn(Xdf_raw):
    Xs = ((Xdf_raw - mu) / sigma).to_numpy().astype(np.float32)
    return evaluate_nn_log(best_model, Xs)

# Next section: compute the step below.
imp_ridge, ridge_r2log = permutation_importance_r2log(ridge_predict_log_fn, X_val, y_val_log, n_repeats=5, seed=SEED)
print("Permutation importance — Tuned Ridge on VAL (log space)")
print("Baseline VAL R2_log:", ridge_r2log)
display(imp_ridge.head(15))

# Next section: compute the step below.
imp_nn, nn_r2log = permutation_importance_r2log(nn_predict_log_fn, X_val, y_val_log, n_repeats=5, seed=SEED)
print("\nPermutation importance — Neural Net on VAL (log space)")
print("NN VAL R2_log:", nn_r2log)
display(imp_nn.head(15))

# ------------------------------------------------------------
# Step 9 (Submission requirement): Grouped feature-importance table
# ------------------------------------------------------------
# We add a human-readable "group" label (Temporal / Spatial / Context) and
# present a combined table + a grouped summary. This improves interpretability.

def feature_group(name: str) -> str:
    # Temporal
    if name.startswith("pickup_") or name in {"hour_sin","hour_cos","dow_sin","dow_cos"}:
        return "Temporal"
    # Spatial / geometry
    if name in {"delta_lat","delta_lon","haversine_km"}:
        return "Spatial"
    # Context / categorical proxies
    if name in {"passenger_count","store_and_fwd_Y"}:
        return "Context"
    if name.startswith("vendor_"):
        return "Context"
    return "Other"

def add_group_cols(imp_df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    df = imp_df.copy()
    df["group"] = df["feature"].map(feature_group)
    df["model"] = model_name
    return df

imp_ridge_g = add_group_cols(imp_ridge, "Tuned Ridge")
imp_nn_g    = add_group_cols(imp_nn,    "Best NN")

TOPK = 15
grouped_top = pd.concat([imp_ridge_g.head(TOPK), imp_nn_g.head(TOPK)], ignore_index=True)

print("\n=== Step 9 — Grouped Feature Importance (Top 15 features for each model) ===")
display(grouped_top[["model","group","feature","mean_r2log_drop","std_r2log_drop"]])

# Group-level summary (heuristic): sums of mean drops within each group.
# IMPORTANT: permutation drops are not strictly additive under collinearity;
# this summary is mainly for readability.
group_summary = (
    pd.concat([imp_ridge_g, imp_nn_g], ignore_index=True)
      .groupby(["model","group"])
      .agg(
          n_features=("feature","count"),
          total_mean_r2log_drop=("mean_r2log_drop","sum"),
          mean_std_r2log_drop=("std_r2log_drop","mean"),
      )
      .reset_index()
      .sort_values(["model","total_mean_r2log_drop"], ascending=[True, False])
)

print("\nGrouped summary (heuristic readability aid):")
display(group_summary)

print("Note: Permutation-importance drops are not strictly additive when features are correlated; group totals are for interpretability, not a conserved quantity.")
```

---

### 🧩 Grouped Feature-Importance View (Notebook)

In addition to listing the top individual features, the updated notebook generates a **grouped table** (Temporal / Spatial / Context)
and a group-level summary by summing mean permutation drops inside each group.

Two important interpretation notes:

- The grouped totals are a **readability aid**, not a strict decomposition of model performance.
  With correlated features, permutation drops are **not additive**.
- Still, the grouping makes it easy to answer RQ2 at a higher level: *does time, geometry, or context matter most?*



# 🧪 Hypothesis H1 Test

## H1 Definition

**H1:** A properly tuned neural network will outperform a tuned classical baseline model.

## Statistical Support via Bootstrap (Notebook)

Beyond a single-point metric comparison, the notebook uses bootstrap resampling (1,000 resamples) on the test set to estimate confidence intervals for:

### 📦 Why Bootstrap Confidence Intervals Are Useful Here

A single test-set score is a **point estimate**. It does not tell us how stable the improvement is.
Bootstrap helps by simulating “what if we drew a slightly different test set from the same population?”

Procedure summary:
1. Sample test rows **with replacement** to make a bootstrap dataset of the same size.
2. Recompute the metric for Ridge and NN on that resample.
3. Record the difference (Δ) between models.
4. Repeat 1,000 times to get a distribution of Δ.

Interpretation:
- If the **95% CI for ΔR²_log** is entirely above 0 → NN is reliably better in log-fit.
- If the **95% CI for ΔMAPE** is entirely below 0 → NN has reliably lower percent error.

This doesn’t “prove” causality, but it provides a clear statistical stability check supporting (or not supporting) H1.

- ΔR²_log (NN − Ridge)
- ΔMAPE (NN − Ridge)

```python


from sklearn.metrics import r2_score

N_BOOTSTRAP = 1_000
rng = np.random.RandomState(SEED)

n = len(y_holdout_log)

delta_r2_log_samples = []
delta_mape_samples = []

for i in range(N_BOOTSTRAP):
    idx = rng.randint(0, n, size=n)  # bootstrap resample indices

    # Resample true values
    y_true_log_b = y_holdout_log[idx]
    y_true_orig_b = y_holdout[idx]

    # Resample predictions
    nn_pred_log_b = hold_pred_log_nn[idx]
    ridge_pred_log_b = hold_pred_log_ridge[idx]

    # R²_log for both models
    r2_nn = r2_score(y_true_log_b, nn_pred_log_b)
    r2_ridge = r2_score(y_true_log_b, ridge_pred_log_b)
    delta_r2_log_samples.append(r2_nn - r2_ridge)

    # MAPE for both models (original scale)
    mape_nn = mape(y_true_orig_b, safe_expm1(nn_pred_log_b))
    mape_ridge = mape(y_true_orig_b, safe_expm1(ridge_pred_log_b))
    delta_mape_samples.append(mape_nn - mape_ridge)

delta_r2_log_samples = np.array(delta_r2_log_samples)
delta_mape_samples = np.array(delta_mape_samples)

# 95% Confidence Intervals
ci_r2 = np.percentile(delta_r2_log_samples, [2.5, 97.5])
ci_mape = np.percentile(delta_mape_samples, [2.5, 97.5])

# --- Print Results ---
print("=" * 60)
print("📊 Bootstrap Statistical Validation on TEST (1,000 resamples)")
print("=" * 60)

print(f"\nΔR²_log (NN − Ridge):")
print(f"  Mean:   {delta_r2_log_samples.mean():.6f}")
print(f"  95% CI: [{ci_r2[0]:.6f}, {ci_r2[1]:.6f}]")
if ci_r2[0] > 0:
    print("  ✅ 0 is NOT in the interval → NN improvement is statistically significant")
else:
    print("  ⚠️ 0 is inside the interval → NN improvement is NOT statistically significant")

print(f"\nΔMAPE (NN − Ridge):")
print(f"  Mean:   {delta_mape_samples.mean():.4f}%")
print(f"  95% CI: [{ci_mape[0]:.4f}%, {ci_mape[1]:.4f}%]")
if ci_mape[1] < 0:
    print("  ✅ 0 is NOT in the interval → NN has significantly lower MAPE (better)")
else:
    print("  ⚠️ 0 is inside the interval → MAPE difference is NOT statistically significant")

print("=" * 60)
```

## Conclusion
### 📝 Results Interpretation & Conclusion

The final holdout evaluation directly answers our research questions:

* **RQ1: How well can a neural network predict trip duration?**

* **RQ2: Which features contribute most to predictive performance?**

* **H1: A properly tuned neural network will outperform a classical baseline model.**

Because the holdout set was never used during training or tuning, the reported metrics reflect true generalization performance.

For RQ1, the neural network’s R², RMSE, and MAE on the holdout set quantify how accurately it predicts unseen trip durations.

For RQ2, the feature importance analysis identifies which temporal, spatial, and contextual variables most influence predictions, helping interpret model behavior beyond raw accuracy.

For H1, we compare the neural network’s performance directly against the Ridge baseline using identical features, splits, and evaluation metrics. If the neural network achieves higher R² and lower error metrics, H1 is supported, indicating that nonlinear modeling provides measurable benefit. If improvements are minimal, this suggests that most predictive power was already captured by engineered linear relationships.

Overall, the conclusion is based strictly on controlled, fair evaluation procedures, ensuring the results are methodologically sound and unbiased.


### The notebook also ends with an auto-formatted conclusion block:

```python
from IPython.display import display, Markdown

# Derived test-set improvements (NN - Ridge)
delta_r2_log_test = hold_nn_metrics["R2_log"] - hold_ridge_metrics["R2_log"]
delta_mape_test   = hold_nn_metrics["MAPE(%)"] - hold_ridge_metrics["MAPE(%)"]  # negative = better

# Helpful boolean flags (from bootstrap CIs computed above)
r2_improvement_supported   = (ci_r2[0] > 0)
mape_improvement_supported = (ci_mape[1] < 0)

# Optional: summarize feature-importance groups if available
try:
    nn_group_ranking = (group_summary[group_summary["model"] == "Best NN"]
                        .sort_values("total_mean_r2log_drop", ascending=False)
                        .reset_index(drop=True))
    top_group_line = f"{nn_group_ranking.loc[0, 'group']} (total mean drop ≈ {nn_group_ranking.loc[0, 'total_mean_r2log_drop']:.4f})"
except Exception:
    top_group_line = "(group summary not available)"

display(Markdown(f"""
---
# Conclusion (Phase 1 — Neural Networks)

## 1) Protocol summary (fair split + no leakage)

- **Data used:** first **{NROWS:,} rows** from `train.csv`, deterministically **shuffled with seed {SEED}**.
- **Split rule (fairness requirement):**  
  - Train: **{len(train_df):,}** rows (≈70%)  
  - Validation: **{len(val_df):,}** rows (≈15%)  
  - Test: **{len(holdout_df):,}** rows (≈15%)  
- **Leakage discipline:**  
  - Validation is used for **tuning** (Ridge α + NN hyperparameters / early stopping).  
  - The **test set is evaluated exactly once** to produce final numbers.

## 2) Final test-set results (Ridge vs Neural Network)

On the **test set**, the tuned neural network outperforms the tuned Ridge baseline:

- **Tuned Ridge (test):**
  - **R²_log = {hold_ridge_metrics['R2_log']:.4f}**
  - **MAPE = {hold_ridge_metrics['MAPE(%)']:.2f}%**

- **Best NN (test):**
  - **R²_log = {hold_nn_metrics['R2_log']:.4f}**
  - **MAPE = {hold_nn_metrics['MAPE(%)']:.2f}%**

**Observed improvement (NN − Ridge):**
- **ΔR²_log = {delta_r2_log_test:.4f}**
- **ΔMAPE = {delta_mape_test:.2f}%** *(negative means the NN has lower error → better)*

## 3) Statistical validation (showing the gain is not “luck”)

We used **bootstrap resampling (N = {N_BOOTSTRAP:,}) on the test set** to estimate the uncertainty of the improvement:

- **95% CI for ΔR²_log:** **[{ci_r2[0]:.6f}, {ci_r2[1]:.6f}]**  
  - Interpretation: **{"0 is excluded → improvement is supported" if r2_improvement_supported else "0 is included → improvement is not statistically supported"}**
- **95% CI for ΔMAPE:** **[{ci_mape[0]:.4f}%, {ci_mape[1]:.4f}%]**  
  - Interpretation: **{"0 is excluded → NN MAPE is significantly lower" if mape_improvement_supported else "0 is included → MAPE difference is not statistically supported"}**

This addresses the key concern that a single test score could be unusually high (or low) by chance.

## 4) Why **log-space R² (R²_log)** is the primary metric (and why original-scale R² can be negative)

NYC trip duration is **heavy-tailed and right-skewed**: most rides are short, but a small fraction are extremely long due to traffic, detours, incidents, or recording noise.  

- On the **original scale (seconds)**, squared-error-based metrics (like RMSE and R²) can be dominated by a few extreme trips.  
- That dominance can make **original-scale R² negative**, even when the model is meaningfully accurate on the vast majority of typical trips.

By evaluating in **log space** using `log1p(trip_duration)`:

- We **compress the long tail**, so the model is judged on overall behavior rather than a few extreme outliers.
- Errors are treated more **proportionally** (a 2-minute miss on a 10-minute trip matters more than a 2-minute miss on a 2-hour trip).
- The resulting **R²_log is more stable and more interpretable** for this skewed regression target.

For transparency (and to support later cross-dataset comparison rules), we still report original-scale metrics and **MAPE**, but **R²_log** is the most faithful “primary” indicator of general predictive performance for this dataset.

## 5) Interpretation: what the model learned (feature importance)

Permutation importance on the **validation set** shows that spatial geometry dominates:

- **Top driver (both models):** `haversine_km`  
- The NN also benefits from temporal encodings (hour/day cycles) and contextual proxies (e.g., vendor), suggesting it captures **nonlinear interactions** beyond a linear ridge model.
- In the grouped view, the NN’s strongest feature group is: **{top_group_line}**

## 6) Reproducibility + compute cost artifacts (submission readiness)

- **Compute budget used:** {TRIALS} NN trials, total tuning time ≈ **{total_time/60:.2f} minutes** on **{device}**.
- **Environment snapshot written:** `../environment_summary.md` and `../pip_freeze.txt`.
- **Model saved and reloadable:** `../artifacts/best_mlp_model.pt` + reload demo cell.

## 7) Final takeaway (Phase 1)

A carefully tuned MLP on engineered tabular features produces a **measurable and (via bootstrap) test-validated** improvement over a tuned linear baseline, while log-space evaluation provides a fair and stable view of performance under heavy-tailed trip durations. Phase 2 will expand the comparison by adding **EA optimization cost** and a more **interpretable fuzzy-system alternative**, enabling a principled trade-off analysis across accuracy, compute, and interpretability.
"""))
```
---
# 🧠 Phase 2 — Evolutionary Algorithms Implementation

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
<li>🧠 <a href="#-phase-2-overview">Phase 2 Overview</a></li>
<li>📊 <a href="#-dataset--reproducibility-protocol">Dataset &amp; Reproducibility Protocol</a></li>
<li>🎯 <a href="#-optimization-objective--fitness-function">Optimization Objective &amp; Fitness Function</a></li>
<li>🧬 <a href="#-search-space--individual-encoding">Search Space &amp; Individual Encoding</a></li>
<li>⚙️ <a href="#-evolutionary-algorithm-design">Evolutionary Algorithm Design</a></li>
<li>🔁 <a href="#-evolutionary-optimization-loop">Evolutionary Optimization Loop</a></li>
<li>📈 <a href="#-convergence-tracking--compute-budget">Convergence Tracking &amp; Compute Budget</a></li>
<li>📊 <a href="#-evaluation">Evaluation</a></li>
<li>🧭 <a href="#-importance">Importance</a></li>
<li>🧪 <a href="#-hypothesis-h2-test--conclusion">Hypothesis H2 Test &amp; Conclusion</a></li>
</ol>
</td>
<td width="65%" valign="top" align="center">

<h3>Phase 2 Flowchart</h3>

<img alt="Solution diagram" src="https://github.com/user-attachments/assets/e2c7ed29-608e-4b6e-8739-6efd754eddd4" style="width:100%; max-width:450px; height:auto; display:block; margin:0 auto;"/>

</td>
</tr>
</table>

---

## 🗺️ How This Flowchart Maps to Our Implementation

| Flowchart Block | Lab Section |
|----------------|-------------|
| Define Dataset & Reproducibility Rules | Dataset & Reproducibility Protocol |
| Define Objective & Fitness Function (R²) | Optimization Objective & Fitness Function |
| Initialize Population (Search Space & Individuals) | Search Space & Individual Encoding |
| Evolutionary Algorithm Components (Selection, Crossover, Mutation) | Evolutionary Algorithm Design |
| Run Evolution Loop (Generations & Optimization Process) | Evolutionary Optimization Loop |
| Track Convergence & Evaluate Final Model | Convergence Tracking & Compute Budget / Evaluation |

The flowchart visually represents the controlled workflow required for Phase 2.  
Each block corresponds exactly to one section below, ensuring our implementation follows a clean, reproducible, and logically ordered pipeline.

---

## 🧠 Phase 2 Overview

### 🎯 Objective

In Phase 2, we use an **Evolutionary Algorithm (EA)** to improve the neural network from Phase 1.

Instead of manually choosing settings (like learning rate or layers), the EA **automatically searches for better combinations** by mimicking natural selection.

This phase answers:

- **RQ3:** Can an evolutionary algorithm improve neural network performance?
- **H2:** An EA-optimized neural network will perform better than the Phase 1 neural network.

---

### 🧩 What This Lab Implements (Notebook-Aligned)

This lab follows the same structure as Phase 1 but adds an **optimization layer on top of the neural network**.

Instead of training one model, we now:

- Create many different model configurations (called *individuals*)
- Evaluate how good each one is
- Keep the best ones
- Combine and modify them to create new candidates
- Repeat this process over multiple generations

This creates a **search process that gradually improves performance over time**.

---

### 🧠 What Is an Evolutionary Algorithm (Simple Explanation)

An Evolutionary Algorithm works like natural evolution:

1. Start with a **population** of random solutions  
2. Measure how good each solution is (**fitness**)  
3. Keep the best ones (**selection**)  
4. Combine them (**crossover**)  
5. Randomly tweak them (**mutation**)  
6. Repeat for many generations  

Over time, the population **“evolves” toward better solutions**.

---

### ⚙️ What the EA Is Optimizing

In this project, the EA improves the **Phase 1 neural network** by tuning:

- Learning rate  
- Dropout  
- Layer sizes  
- Weight decay  
- (Optionally) feature selection  

Each set of choices is one **individual** in the population.

---

### 🧪 What “Fitness” Means (Very Important)

Fitness tells us how good a model is.

In this phase:

- **Fitness = Validation R² (primary metric)**  
- MAPE is also tracked as a secondary metric  

⚠️ **Critical Rule (No Data Leakage):**

- Training data → used to train models  
- Validation data → used to measure fitness  
- Test data → **NOT used during EA at all**  

This ensures fair and unbiased results

---

### 🔒 What “Leakage-Safe” Means in Phase 2

We follow strict rules to avoid cheating (even accidentally):

- The **same data split from Phase 1 is reused**
- The EA **never sees the test set**
- All decisions (selection, mutation, best model) are based only on **validation performance**

If the test set is used early, the results become invalid.

---

### ♻️ What “Reproducible” Means Here

To make sure results can be repeated exactly:

- Random seeds are fixed  
- Population size and number of generations are fixed  
- The same dataset split is reused  
- The entire notebook runs from start to finish without manual changes  
- All experiments are run on **NRP JupyterHub (PyTorch2 stack)**  

This is required for fairness and grading

---

### ⏱️ Why We Use a Fixed Compute Budget

The EA must run under a **strict compute limit**:

- Fixed population size  
- Fixed number of generations  
- No unlimited searching  

This ensures:

- Fair comparison between teams  
- Controlled runtime  
- Meaningful trade-off between accuracy and cost  

---

### 📈 What We Measure in Phase 2

We track two main things:

#### 1. Performance Improvement
- R²  
- RMSE  
- MAE  
- MAPE  

We compare:
- Phase 1 NN  
- EA-optimized NN  

#### 2. Optimization Behavior
- Best fitness per generation  
- Average fitness per generation  
- Total runtime  
- Number of model evaluations  

This helps us understand:
- Did the EA actually improve the model?
- How much did it cost (time and compute)?

---

### 🧪 How We Test H2 (Fair Comparison)

To test our hypothesis:

1. Select the **best EA model using validation only**
2. Evaluate it **once on the test set**
3. Compare it to the Phase 1 NN

We report:

- **ΔR² (change in performance)**
- **ΔMAPE (change in error)**

We may also use:
- Mean ± standard deviation  
- Bootstrap confidence intervals  

This ensures the improvement is real and not just random noise

---

### 🧠 Key Idea of Phase 2

Phase 1 asked:
> “Can a neural network learn this problem?”

Phase 2 asks:
> “Can we make that neural network better using intelligent search?”

---

### 🏁 What Success Looks Like

Phase 2 is successful if:

- The EA improves validation and test performance  
- The improvement is consistent (not random)  
- The process is reproducible  
- The compute cost is clearly reported

---

# 📊 Dataset & Reproducibility Protocol

### 🎯 Why This Section Matters

This section ensures that our Evolutionary Algorithm (EA) experiments are:

- **Fair** (no cheating or hidden advantages)  
- **Consistent** (same setup every time)  
- **Reproducible** (anyone can rerun and get the same results)  

If these rules are not followed, the results are **not valid for grading or comparison**.

---

## 📦 Dataset Rule (Same as Phase 1)

We use the **exact same dataset setup from Phase 1**.

- Only the first **1,000,000 rows** are used  
- The dataset is **shuffled using a fixed random seed**  
- No additional data is added  

⚠️ This is required for fairness across both teams and all phases.

---

## 🔀 Data Splitting Rule (Critical)

We reuse the **exact same split from Phase 1**:

- **70% Training** → used to train models  
- **15% Validation** → used for EA fitness (very important)  
- **15% Test (Holdout)** → used once at the very end  

### ❗ Important Rule

- The **test set is NEVER used during EA optimization**  
- It is only used once for final evaluation  

If the test set is used early → **this is data leakage and invalidates results**

---

## 🧪 How Data Is Used in Phase 2

Each part of the data has a specific job:

### 🟦 Training Set
- Used to train each neural network  
- The EA does NOT evaluate fitness here  

### 🟨 Validation Set
- Used to measure **fitness (R²)**  
- The EA uses this to decide which models are better  

### 🟥 Test Set (Holdout)
- Used **only once after EA finishes**  
- Used to compare:
  - Phase 1 Neural Network  
  - EA-Optimized Neural Network  

---

## 🔒 No Data Leakage (Strict Enforcement)

To keep results honest:

- No test data is used during:
  - Training  
  - EA fitness evaluation  
  - Hyperparameter selection  

- All decisions are based ONLY on:
  - Training + Validation  

This follows the project rules and ensures fair comparison.

---

## ♻️ Reproducibility Rules

To make sure results can be repeated exactly:

### 🔢 Fixed Random Seeds
- Same seed is used for:
  - Data shuffling  
  - EA population initialization  
  - Mutation randomness  

This ensures the **same results every time**.

---

### ⚙️ Fixed EA Settings (Compute Budget)

The EA must use:

- Fixed **population size**  
- Fixed **number of generations**  
- Fixed **mutation and crossover rules**  

⚠️ No changing settings mid-run  
⚠️ No unlimited searching  

This keeps experiments fair and controlled.

---

### 💻 Required Execution Environment

All final results must be run on:

- **NRP JupyterHub**
- **PyTorch2 stack**

This ensures:

- Same hardware  
- Same software  
- Fair comparison across teams  

---

## 🔁 End-to-End Reproducibility

The notebook must:

- Run from top to bottom with **no manual edits**
- Use fixed seeds
- Produce the **same outputs every time**

Anyone (including the instructor) should be able to:

1. Click **Run All**
2. Get the same results

---

## 📌 Key Takeaway

This protocol ensures:

- No unfair advantage  
- No hidden mistakes  
- No accidental data leakage  

So when we say the EA improved the model, we know:

> The improvement is real, fair, and reproducible.

---

# 🎯 Optimization Objective & Fitness Function

### 🎯 What This Section Does

In Phase 2, the Evolutionary Algorithm (EA) needs a clear goal.

This section defines:

- **What we are trying to improve (objective)**
- **How we measure success (fitness function)**

Without this, the EA would not know what “better” means.

---

## 🧠 Optimization Objective (Simple Explanation)

The goal of the EA is:

> **Find the best neural network settings that improve prediction performance**

Instead of manually tuning the model, the EA automatically searches for:

- Better hyperparameters  
- Better model configurations  

---

## ⚙️ What the EA Is Optimizing

Each EA “individual” represents a **complete neural network setup**, including:

- Learning rate  
- Dropout  
- Layer sizes  
- Weight decay  
- (Optional) feature subset  

The EA tests many of these combinations and keeps improving them over time.

---

## 🧪 What Is the Fitness Function?

The **fitness function** tells the EA how good each model is.

In this project:

> **Fitness = Validation R² (primary metric)**

This means:

- Higher R² → better model  
- Lower R² → worse model  

---

## 📊 Why We Use R² for Fitness

R² measures how well the model explains the data.

- R² = 1 → perfect predictions  
- R² = 0 → no better than guessing  
- R² < 0 → worse than guessing  

We use R² because:

- It is **unitless (fair across datasets)**  
- It matches project evaluation rules  
- It clearly shows improvement  

---

## 📉 Secondary Metric: MAPE

We also track:

- **MAPE (Mean Absolute Percentage Error)**  

MAPE helps us understand:

- How far predictions are from true values (in %)

⚠️ Important:
- MAPE is **NOT used for fitness selection**
- It is used only for **analysis and final comparison**

---

## 🔒 Critical Rule: Validation-Only Fitness

The fitness function must follow this rule:

- Train model → **training set only**  
- Evaluate fitness → **validation set only**  

❗ The test set is NEVER used here

This prevents data leakage and keeps results fair.

---

## 🚫 What Happens If We Break This Rule?

If the EA uses the test set during optimization:

- The model “learns” the test answers  
- Final results become artificially high  
- The experiment becomes **invalid**

---

## 🔁 How Fitness Is Used in the EA

For each generation:

1. Create a population of models  
2. Train each model on training data  
3. Compute **fitness (validation R²)**  
4. Select the best models  
5. Generate new models using:
   - Crossover  
   - Mutation  

This process repeats and improves performance over time.

---

## 📈 What We Track During Optimization

To understand how well the EA is working, we log:

- Best validation R² per generation  
- Average validation R² per generation  

This helps us see:

- If the EA is improving  
- If it has stopped improving (converged)

---

## ⚖️ Fair Comparison Requirement

The EA must be compared fairly to Phase 1:

- Same dataset  
- Same feature set  
- Same data splits  
- Same evaluation metrics  

The only difference is:

> **EA automatically finds better model settings**

---

## 📌 Key Takeaway

The fitness function is the **core of the EA**.

It ensures:

- The algorithm improves the right thing  
- Results are fair and comparable  
- No data leakage occurs  

> If the fitness function is wrong, the entire EA optimization becomes meaningless.

---

# 🧬 Search Space & Individual Encoding

### 🎯 What This Section Does

In Phase 2, the Evolutionary Algorithm (EA) needs to know:

- **What options it is allowed to try (search space)**
- **How each solution is represented (individual encoding)**

This defines **what the EA can explore** and **how it builds new models**.

---

## 🧠 What Is a Search Space? (Simple Explanation)

The **search space** is the list of all possible model settings the EA can try.

Think of it like:

> “All the possible combinations of settings the EA is allowed to explore”

If the search space is too small → the EA can’t improve much  
If it’s too large → the EA becomes slow and inefficient  

---

## ⚙️ Our Defined Search Space

Each individual (solution) includes:

- **Learning rate** → how fast the model learns  
- **Dropout** → helps prevent overfitting  
- **Layer sizes** → controls model complexity  
- **Weight decay** → regularization strength  

Example structure:

```python
SEARCH_SPACE = {
   "learning_rate": (1e-4, 1e-2),
   "dropout": (0.05, 0.30),
   "layers": [(128,64), (256,128), (512,256)],
   "weight_decay": (1e-6, 1e-3),
}
```

## 📊 Types of Search Variables

We use two types of variables:

### 🔢 Continuous Variables
- Learning rate  
- Dropout  
- Weight decay  

These can take **any value within a range**.

---

### 🔘 Discrete Variables
- Layer sizes  

These must be chosen from a **fixed list of options**.

---

## 🧬 What Is an “Individual”?

An **individual** is one complete set of model settings.

Example:

```python
individual = {
   "learning_rate": 0.001,
   "dropout": 0.10,
   "layers": (256,128),
   "weight_decay": 1e-5
}
```

This represents one neural network configuration.

---

## 🧩 How Individuals Are Used

Each individual is:

- Converted into a neural network  
- Trained on the training data  
- Evaluated using validation R² (fitness)  

The EA compares individuals and keeps the best ones.

---

## 🔁 How New Individuals Are Created

The EA generates new individuals using:

### 🧬 Crossover
- Combines parts of two parent individuals  
- Example: take learning rate from one, layers from another  

### 🎲 Mutation
- Randomly changes part of an individual  
- Example: slightly increase dropout  

---

## ⚠️ Important Constraints

To keep the EA valid and stable:

- All values must stay within defined ranges  
- Mutations must not break the model structure  
- Layer choices must remain valid configurations  

---

## ⚖️ Fairness Requirement

The search space must be:

- Clearly defined and documented  
- Same across all EA runs  
- Not changed during optimization  

This ensures:

- Fair comparison  
- Reproducibility  
- Controlled experiments  

---

## 🧠 Why Search Space Design Matters

A good search space:

- Allows meaningful improvements  
- Avoids unrealistic model settings  
- Keeps compute cost reasonable  

A bad search space can:

- Waste time  
- Produce unstable models  
- Lead to misleading results  

---

## 📌 Key Takeaway

The search space defines what the EA is allowed to learn.

The individual encoding defines how each solution is built and tested.

> If these are poorly designed, the EA cannot find good solutions—even if the algorithm itself is correct.

---

# ⚙️ Evolutionary Algorithm Design

### 🎯 Objective

In this section, we design the **Evolutionary Algorithm (EA)** that will optimize our neural network from Phase 1.

The goal is to:

> Automatically search for better model settings using a structured, repeatable process.

This replaces manual trial-and-error with a **systematic optimization strategy**.

---

### 🧠 What This Section Builds

This section implements the **core EA pipeline**, including:

- Population initialization  
- Fitness evaluation  
- Selection of best individuals  
- Crossover (combining solutions)  
- Mutation (random changes)  
- Evolution across generations  

Each part works together to gradually improve model performance.

---

## 🧩 Key Components of the EA

### 🧬 1. Population

The **population** is a group of individuals (models).

- Each individual = one neural network configuration  
- The population contains many different configurations  

Example:
- 50 or 100 individuals per generation  

---

### 🎲 2. Initialization

We start by creating a **random population**:

- Each individual is randomly generated from the search space  
- This ensures diversity (different starting points)  

This is important because:

> More diversity → better chance of finding good solutions

---

### 🧪 3. Fitness Evaluation

Each individual is evaluated using:

- **Training set → train model**  
- **Validation set → compute R² (fitness)**  

⚠️ Test set is NOT used here  

This step answers:

> “How good is this model?”

---

### 🏆 4. Selection

We choose the **best individuals** based on fitness.

- Higher R² = better chance of being selected  
- Poor-performing individuals are removed  

This step ensures:

> Good solutions are more likely to survive

---

### 🧬 5. Crossover (Recombination)

Crossover combines two good individuals to create a new one.

Example:
- Parent A → learning rate  
- Parent B → layer structure  

New child = mix of both

This allows:

> Good traits to combine and improve further

---

### 🎲 6. Mutation

Mutation randomly changes part of an individual.

Examples:
- Slightly change learning rate  
- Increase or decrease dropout  

This helps:

- Explore new possibilities  
- Avoid getting stuck in local optima  

---

### 🏅 7. Elitism (Important)

Elitism means:

- The **best individuals are always kept** for the next generation  

This ensures:

> We never lose the best solution found so far

---

### 🔁 8. Generations (Evolution Loop)

The EA runs for multiple generations:

1. Evaluate population  
2. Select best individuals  
3. Apply crossover and mutation  
4. Create new population  

Repeat for a fixed number of generations  

Over time:

> The population improves step by step

---

## ⏱️ Fixed Compute Budget (Required)

The EA must follow strict limits:

- Fixed population size  
- Fixed number of generations  
- No early stopping  

This ensures:

- Fair comparison across teams  
- Controlled runtime  
- Reproducibility  

---

## 📊 What We Track During Evolution

To understand EA behavior, we log:

- Best fitness (R²) per generation  
- Average fitness per generation  

This helps us see:

- If the EA is improving  
- When it starts to level off (convergence)

---

## 🔒 Methodology Rules (Must Follow)

To keep results valid:

- Train only on **training set**  
- Evaluate fitness only on **validation set**  
- Test set is used **only once at the end**  
- Same data split from Phase 1 is reused  

Breaking these rules causes **data leakage**.

---

## ♻️ Reproducibility Requirements

The EA must be fully reproducible:

- Fixed random seeds  
- Same search space  
- Same population size and generations  
- Notebook runs end-to-end without changes  
- Executed on NRP JupyterHub  

---

## 🧠 Why EA Design Matters

A well-designed EA:

- Improves model performance  
- Uses compute efficiently  
- Produces stable, repeatable results  

A poorly designed EA can:

- Fail to improve performance  
- Overfit validation data  
- Waste compute resources  

---

## 📌 Key Takeaway

The Evolutionary Algorithm is the **engine of optimization** in Phase 2.

It works by:

- Testing many solutions  
- Keeping the best ones  
- Improving them over time  

> If designed correctly, the EA can find better models than manual tuning while staying fair, controlled, and reproducible.

---

# 🔁 Evolutionary Optimization Loop

### 🎯 Objective

In this section, we implement the **core loop of the Evolutionary Algorithm (EA)**.

This loop is where the actual learning happens.

The goal is:

> Repeatedly improve the population of models over multiple generations.

---

### 🧠 What Is the Optimization Loop? (Simple Explanation)

The optimization loop is a cycle that runs again and again.

Each cycle is called a **generation**.

In every generation, the EA:

1. Tests all models  
2. Picks the best ones  
3. Creates new models  
4. Replaces the old population  

Over time:

> The models get better and better

---

## 🔄 Step-by-Step Loop Process

Each generation follows the same steps:

---

### 🧪 Step 1: Evaluate Fitness

For every individual in the population:

- Train the model using the **training set**  
- Compute **validation R² (fitness)**  

This tells us:

> “How good is this model?”

---

### 🏆 Step 2: Select the Best Individuals

- Rank individuals based on fitness  
- Keep the top-performing ones  
- Remove weaker models  

This ensures:

> Only strong models move forward

---

### 🧬 Step 3: Generate New Individuals

Create new individuals using:

#### Crossover
- Combine two good individuals  
- Mix their parameters  

#### Mutation
- Randomly adjust parameters  
- Introduce new variations  

This helps:

- Explore new solutions  
- Improve performance  

---

### 🏅 Step 4: Apply Elitism

- Keep the **best individuals unchanged**  
- Carry them directly to the next generation  

This guarantees:

> The best solution is never lost

---

### 🔁 Step 5: Form the Next Generation

- Combine:
  - Elite individuals  
  - New offspring  

- Replace the old population  

Now the next generation is ready.

---

## 🔢 Loop Structure (Conceptual Code)

```python
for generation in range(GENERATIONS):

    # Step 1: Evaluate fitness
    evaluate_population()

    # Step 2: Select best individuals
    selected = selection(population)

    # Step 3: Create new individuals
    offspring = crossover_and_mutate(selected)

    # Step 4: Apply elitism
    next_population = keep_best(selected) + offspring

    population = next_population
```

---

## ⏱️ Fixed Number of Generations (Required)

The loop runs for a fixed number of generations.

Example:
- 20 generations  
- 50 generations  

⚠️ Important rules:
- No early stopping  
- No changing the number during execution  

This ensures fairness and reproducibility.

---

## 📊 What We Track During the Loop

For each generation, we record:

- Best validation R²  
- Average validation R²  

This allows us to:

- Plot performance over time  
- See if the EA is improving  
- Detect when improvement slows down  

---

## 📈 What “Good” Behavior Looks Like

A well-functioning EA should show:

- Increasing best fitness over generations  
- Improving average fitness  
- Stable convergence at the end  

---

## ⚠️ Common Mistakes to Avoid

### ❌ Using the Test Set in the Loop
- This causes data leakage  
- Results become invalid  

### ❌ Changing Settings Mid-Run
- Breaks reproducibility  
- Makes results unfair  

### ❌ Not Tracking Fitness
- No way to prove improvement  

---

## 🔒 Methodology Rules (Strict)

During the loop:

- Train → training set only  
- Evaluate → validation set only  
- Test set → never used here  

These rules must always be followed.

---

## ♻️ Reproducibility Requirements

To ensure consistent results:

- Use fixed random seeds  
- Keep population size constant  
- Keep generation count constant  
- Run entire loop without manual changes  

---

## 🧠 Why This Loop Matters

This loop is the heart of the EA.

It is where:

- Models compete  
- Weak solutions are removed  
- Strong solutions evolve  

---

## 📌 Key Takeaway

The evolutionary optimization loop is a repeating improvement process.

Each generation builds on the previous one.

> If implemented correctly, the loop will steadily produce better models while staying fair, controlled, and reproducible.

---

# 📈 Convergence Tracking & Compute Budget

### 🎯 Objective

In this section, we track how the Evolutionary Algorithm (EA) improves over time and measure how much compute it uses.

The goals are:

- Show that the EA is actually learning (convergence)  
- Track how expensive the optimization is (compute cost)  

---

## 🧠 What Is “Convergence”? (Simple Explanation)

Convergence means:

> The EA is no longer improving much and has reached its best solution.

At the beginning:
- Models improve quickly  

Later:
- Improvements become smaller  

Eventually:
- Performance stabilizes  

This is called **convergence**.

---

## 📊 What We Track for Convergence

For each generation, we record:

- **Best Validation R²** → the best model in that generation  
- **Average Validation R²** → the average performance of all models  

---

## 📈 Why These Metrics Matter

These two values help us understand:

- Is the EA improving over time?  
- Is the population getting better overall?  
- Has the EA stopped improving?  

---

## 📉 Convergence Plot (Key Output)

We create a plot showing:

- X-axis → Generation number  
- Y-axis → Validation R²  

Lines:
- Best fitness per generation  
- Average fitness per generation  

---

## 🧠 How to Read the Plot

A good convergence plot shows:

- Best fitness increasing over time  
- Average fitness also improving  
- Curves flattening near the end  

This means:

> The EA successfully found a strong solution

---

## ⚠️ Warning Signs in the Plot

Bad behavior includes:

- Flat lines → no learning  
- Random jumps → unstable optimization  
- Decreasing performance → broken implementation  

These indicate problems in the EA.

---

## ⏱️ What Is Compute Budget?

Compute budget means:

> How much time and resources the EA is allowed to use

This includes:

- Number of generations  
- Population size  
- Total number of model evaluations  
- Total runtime  

---

## 🔢 Total Model Evaluations

Each individual requires training a neural network.

So total evaluations =

> population size × number of generations

Example:
- 50 individuals × 20 generations = **1000 model trainings**

---

## ⏲️ Runtime Tracking

We record:

- Total execution time  
- Time per generation (optional)  

This helps us answer:

> How expensive is the EA compared to Phase 1?

---

## ⚖️ Why Compute Budget Matters

The EA usually gives better performance, but:

- It costs more time  
- It requires more computation  

This is important for final comparison:

> Is the improvement worth the cost?

---

## 🔒 Fairness Requirement

To ensure fair experiments:

- Population size must be fixed  
- Number of generations must be fixed  
- No early stopping  
- Same budget must be used for all runs  

This prevents unfair advantages.

---

## ♻️ Reproducibility Requirements

To ensure results can be repeated:

- Same compute budget every run  
- Same random seeds  
- Same dataset and splits  
- Same EA settings  

---

## 📊 What We Report

At the end of this section, we must report:

- Convergence plot  
- Best validation R² achieved  
- Total runtime  
- Total number of evaluations  

---

## 🧠 Why This Section Matters

Without convergence tracking:

- We cannot prove the EA worked  

Without compute tracking:

- We cannot compare cost vs performance  

---

## 📌 Key Takeaway

This section shows:

- **How the EA improves over time**  
- **How much it costs to run**  

> A good EA not only improves performance, but does so in a controlled and measurable way.

---

# 📊 Evaluation

### 🎯 Objective

In this section, we evaluate how well the **Evolutionary Algorithm (EA)** improved our neural network.

The goals are:

- Compare the **Phase 1 Neural Network** vs the **EA-optimized Neural Network**  
- Measure how much performance improved  
- Ensure results are fair and unbiased  

---

## 🧠 What Are We Evaluating?

We are comparing two models:

- **Baseline Model (Phase 1 NN)**  
- **Optimized Model (EA + NN)**  

Both models use:

- The same dataset  
- The same features  
- The same train/validation/test split  

The only difference is:

> The EA automatically tuned the neural network

---

## 🔒 One-Time Test Evaluation (Critical Rule)

The **test set is used only once** in this section.

Steps:

1. Select the best EA model using **validation only**  
2. Evaluate that model on the **test set**  
3. Compare results to Phase 1  

⚠️ The test set must NOT be used earlier  
This prevents data leakage and ensures fair results.

---

## 📊 Evaluation Metrics

We use the following metrics:

### 📈 R² (Primary Metric)
- Measures how well predictions match real values  
- Higher is better  

---

### 📉 RMSE (Root Mean Squared Error)
- Measures average prediction error  
- Penalizes large errors more  

---

### 📉 MAE (Mean Absolute Error)
- Measures average absolute error  
- Easier to interpret than RMSE  

---

### 📊 MAPE (Important for Final Comparison)
- Measures percentage error  
- Used for cross-dataset comparison  

---

## ⚠️ Important Note About Metrics

- RMSE and MAE depend on units (seconds)  
- R² and MAPE are better for comparison  

> Final conclusions should focus on **R² and MAPE**

---

## 📊 Comparing Results

We compare:

- Phase 1 Neural Network  
- EA-Optimized Neural Network  

We calculate:

- **ΔR² (change in R²)**  
- **ΔMAPE (change in percentage error)**  

---

## 📈 What Improvement Means

Good improvement looks like:

- Higher R²  
- Lower RMSE and MAE  
- Lower MAPE  

Example:

- R² increases → model explains more variance  
- MAPE decreases → predictions are closer to real values  

---

## 🧪 Statistical Validation (Optional but Recommended)

To ensure results are not random, we can use:

- Mean and standard deviation  
- Bootstrap confidence intervals  

This helps answer:

> Is the improvement real or just luck?

---

## ⚖️ Fair Comparison Rules

To ensure a valid comparison:

- Same data split must be used  
- Same features must be used  
- Same evaluation metrics must be used  
- Test set must only be used once  

---

## ⏱️ Including Compute Cost

Evaluation is not just about accuracy.

We must also consider:

- Total runtime  
- Number of model evaluations  

This helps answer:

> Did the EA improve performance enough to justify the extra cost?

---

## 🧠 What This Section Proves

This section shows:

- Whether the EA actually improved the model  
- How much improvement was achieved  
- Whether the improvement is meaningful  

---

## 📌 Key Takeaway

Evaluation is the final check of Phase 2.

It answers:

> Did the Evolutionary Algorithm make the neural network better?

A strong result shows:

- Clear improvement in R² and MAPE  
- Fair and unbiased testing  
- Transparent reporting of compute cost  

> If all rules are followed, the results can be trusted and used in the final comparison.

---

# 🧭 Importance

### 🎯 Objective

In this section, we explain **why the Evolutionary Algorithm (EA) is important** and what it adds to the project.

The goal is to understand:

- What new value EA brings  
- Why optimization matters  
- How this helps answer the project’s research questions  

---

## 🧠 What Makes Phase 2 Different?

In Phase 1, we:

- Built a neural network  
- Tuned it manually  
- Measured its performance  

In Phase 2, we:

> Let the algorithm automatically search for better solutions

This is a major shift from:

- Human decision-making → **Automated optimization**

---

## ⚙️ Why Optimization Is Important

Even a good model can be improved.

Small changes in settings like:

- Learning rate  
- Layer sizes  
- Dropout  

can make a big difference in performance.

The problem is:

> There are too many combinations to test manually

---

## 🧬 How EA Solves This Problem

The Evolutionary Algorithm:

- Tries many combinations automatically  
- Learns which ones work best  
- Improves them over time  

This allows us to:

- Explore more possibilities  
- Find better models  
- Avoid guesswork  

---

## 📈 What We Learn from EA

Phase 2 helps us answer:

- Can optimization improve performance?  
- How much improvement is possible?  
- Is the improvement consistent?  

This directly supports:

- **RQ3** (optimization effectiveness)  
- **H2** (EA improves NN performance)

---

## ⚖️ Trade-Off: Accuracy vs Cost

EA often improves performance, but:

- It takes more time  
- It uses more compute  

So we must ask:

> Is the improvement worth the cost?

This is a key idea for the final phase of the project.

---

## 🔍 Why This Matters in Real Life

In real-world systems:

- Models are rarely perfect at first  
- Optimization is required for better performance  

EA is useful because:

- It works on complex problems  
- It handles many parameters at once  
- It does not require exact mathematical solutions  

---

## 🧠 Key Insight

Phase 2 shows that:

> Building a model is not enough — optimizing it is just as important

---

## 📊 Connection to Final Project Goals

This phase prepares us for:

- Comparing **NN vs EA vs Fuzzy Systems**  
- Understanding trade-offs between:
  - Accuracy  
  - Compute cost  
  - Interpretability  

---

## ⚠️ Important Reminder

Improvement must be:

- Measured fairly  
- Statistically supported  
- Reproducible  

Otherwise:

> The results cannot be trusted

---

## 📌 Key Takeaway

The Evolutionary Algorithm adds **intelligent optimization** to our project.

It helps us:

- Improve model performance  
- Understand trade-offs  
- Move from simple modeling → advanced optimization  

> Phase 2 is not just about better results — it is about learning how optimization works and why it matters.

---

# 🧪 Hypothesis H2 Test & Conclusion

### 🎯 Objective

In this section, we test our main hypothesis for Phase 2:

> **H2:** An EA-optimized neural network will perform better than the Phase 1 neural network.

We use controlled, fair evaluation to determine if this statement is true.

---

## 🧠 What We Are Testing

We compare two models:

- **Phase 1 Neural Network (baseline)**  
- **EA-Optimized Neural Network (Phase 2)**  

Both models are evaluated using:

- The same dataset  
- The same features  
- The same train/validation/test split  

The only difference is:

> The Phase 2 model was optimized using an Evolutionary Algorithm

---

## 🔒 Fair Testing Procedure (Very Important)

To keep results valid:

1. The EA selects the best model using **validation data only**  
2. The final model is evaluated **once on the test set**  
3. No further tuning is allowed after seeing test results  

⚠️ This prevents data leakage and ensures honest results.

---

## 📊 What We Compare

We compare the models using:

- **R² (higher is better)**  
- **MAPE (lower is better)**  

We also calculate:

- **ΔR² = EA Model − Phase 1 Model**  
- **ΔMAPE = EA Model − Phase 1 Model**  

---

## 📈 Interpreting the Results

### ✅ H2 is Supported if:

- R² increases (positive ΔR²)  
- MAPE decreases (negative ΔMAPE)  
- Improvement is consistent and not random  

---

### ⚠️ H2 is NOT Supported if:

- R² does not improve  
- MAPE does not improve  
- Improvements are very small or inconsistent  

---

## 🧪 Statistical Validation (Recommended)

To make sure results are not due to randomness, we can use:

- Multiple runs of the EA  
- Mean and standard deviation  
- Bootstrap confidence intervals  

This helps confirm:

> The improvement is real and reliable

---

## ⚖️ Considering Compute Cost

Even if the EA improves performance, we must also consider:

- How long it took to run  
- How many models were trained  

This helps answer:

> Was the improvement worth the extra cost?

---

## 🧠 What We Learned

From this phase, we learn:

- Whether optimization improves neural networks  
- How much improvement is possible  
- The trade-off between accuracy and compute cost  

---

## 📝 Final Conclusion

Based on the evaluation:

- If the EA model shows clear improvement → **H2 is supported**  
- If not → **H2 is not supported**  

The conclusion must be based on:

- Test set results  
- Fair comparison  
- Proper methodology  

---

## 📌 Key Takeaway

This section answers the main question of Phase 2:

> Did the Evolutionary Algorithm make the neural network better?

A strong conclusion shows:

- Clear improvement in R² and MAPE  
- No data leakage  
- Reproducible results  

> This provides evidence for whether EA optimization is truly effective for this problem.

---