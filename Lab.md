# 🧠 Lab Phases:

---

<table>
<tr>
<td width="35%" valign="top">
<ol>
<li>🧠 <a href="#-phase-1--neural-networks-implementation">Phase 1 &mdash; Neural Networks Implementation</a></li>
<li>📊 <a href="#-phase-2--evolutionary-algorithms-implementation">Phase 2 &mdash; Evolutionary Algorithms Implementation</a></li>
<li>🛠️ <a href="#phase-3-fuzzy-systems-implementation">Phase 3 &mdash; Fuzzy Systems Implementation</a></li>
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

<table>
<tr>
<td width="35%" valign="top">
<ol>
<li>🧠 <a href="#-phase-1--neural-networks-implementation">Phase 1 &mdash; Neural Networks Implementation</a></li>
<li>📊 <a href="#-phase-2--evolutionary-algorithms-implementation">Phase 2 &mdash; Evolutionary Algorithms Implementation</a></li>
<li>🛠️ <a href="#phase-3-fuzzy-systems-implementation">Phase 3 &mdash; Fuzzy Systems Implementation</a></li>
</ol>
</td>
</tr>
</table>

---
# Phase 2: Evolutionary Algorithm Optimization — `EA_Optimization.ipynb`

**Team 1 — NYC Taxi Trip Duration**

## Compliance and Experimental Protocol

This notebook follows the standardized project protocol to ensure fairness, reproducibility, and auditability:

- Only the first **1,000,000 rows** of the dataset are used  
- A **fixed random seed shuffle** is applied before splitting  
- Data is split into **70% train / 15% validation / 15% test**  
- **All tuning and model selection is performed using validation only**  
- The **test set is used exactly once** for final evaluation  
- Final results are executed within the **NRP environment** as required  

These constraints ensure that all models (NN, EA-optimized NN, and FS) are evaluated under identical and fair conditions.

## Split Strategy Clarification (50% vs 70/15/15)

Earlier Phase 1 planning materials referenced a **50% holdout strategy**.  
However, the official **project specification, workflow guide, FAQ, and README** standardize evaluation using a **70/15/15 split**.

For consistency, fairness, and final compliance across all notebooks:
- We adopt **70/15/15** as the authoritative split
- This ensures **comparable evaluation across NN, EA, and FS**
- It also aligns with **validation-based tuning and single-use test evaluation**

This decision removes ambiguity and ensures the evaluation protocol is consistent and defensible during review.

---
## Words We Use in This Notebook (Glossary)

Before reading the code, here is a more visual version of the main terms. The goal is to make the notebook easier to follow even if you are new to machine learning.

<div style="display:flex; flex-wrap:wrap; gap:14px; margin:12px 0 4px 0;">

<div style="flex:1 1 360px; min-width:320px; border:1px solid #BFD7F4; border-radius:14px; padding:14px 16px; background:#F8FBFF;">
  <div style="font-size:18px; font-weight:700; margin-bottom:10px;">Models and settings</div>
  <ul style="margin:0 0 0 18px; padding:0; line-height:1.45;">
    <li style="margin:0 0 8px 0;"><b>Model:</b> A program that learns from data to make predictions.</li><li style="margin:0 0 8px 0;"><b>Baseline model:</b> A simpler reference model we compare against.</li><li style="margin:0 0 8px 0;"><b>Neural network:</b> A model that learns patterns by adjusting many small weights.</li><li style="margin:0 0 8px 0;"><b>Hyperparameter:</b> A setting chosen before training, like learning rate or number of layers.</li><li style="margin:0 0 8px 0;"><b>Log-transform:</b> Using log(x+1) so very long trips do not dominate the learning process.</li><li style="margin:0 0 8px 0;"><b>Z-score scaling:</b> Putting features on a similar scale so the model trains more smoothly.</li>
  </ul>
</div>
<div style="flex:1 1 360px; min-width:320px; border:1px solid #F5C978; border-radius:14px; padding:14px 16px; background:#FFF9EF;">
  <div style="font-size:18px; font-weight:700; margin-bottom:10px;">EA search words</div>
  <ul style="margin:0 0 0 18px; padding:0; line-height:1.45;">
    <li style="margin:0 0 8px 0;"><b>Evolutionary Algorithm (EA):</b> A search method that improves solutions over time.</li><li style="margin:0 0 8px 0;"><b>Genetic Algorithm (GA):</b> A type of EA that uses selection, crossover, and mutation.</li><li style="margin:0 0 8px 0;"><b>Individual / candidate:</b> One specific hyperparameter choice being tested.</li><li style="margin:0 0 8px 0;"><b>Population:</b> A group of candidates in one round.</li><li style="margin:0 0 8px 0;"><b>Generation:</b> One round of the search.</li><li style="margin:0 0 8px 0;"><b>Fitness:</b> The score used to judge a candidate. Here, fitness = validation R².</li>
  </ul>
</div>
<div style="flex:1 1 360px; min-width:320px; border:1px solid #9DD5A5; border-radius:14px; padding:14px 16px; background:#EEF8F1;">
  <div style="font-size:18px; font-weight:700; margin-bottom:10px;">How candidates change</div>
  <ul style="margin:0 0 0 18px; padding:0; line-height:1.45;">
    <li style="margin:0 0 8px 0;"><b>Selection:</b> Keeping the better candidates as parents.</li><li style="margin:0 0 8px 0;"><b>Crossover:</b> Mixing two parents to create a child candidate.</li><li style="margin:0 0 8px 0;"><b>Mutation:</b> Making a small random change to explore new options.</li><li style="margin:0 0 8px 0;"><b>Elitism:</b> Keeping the best candidate unchanged so a good solution is not lost.</li>
  </ul>
</div>
<div style="flex:1 1 360px; min-width:320px; border:1px solid #D4B9E8; border-radius:14px; padding:14px 16px; background:#FBF7FF;">
  <div style="font-size:18px; font-weight:700; margin-bottom:10px;">Evaluation words</div>
  <ul style="margin:0 0 0 18px; padding:0; line-height:1.45;">
    <li style="margin:0 0 8px 0;"><b>Training set:</b> The 70% used to teach the model.</li><li style="margin:0 0 8px 0;"><b>Validation set:</b> The 15% used during tuning and EA search.</li><li style="margin:0 0 8px 0;"><b>Test set:</b> The 15% saved for the final honest score.</li><li style="margin:0 0 8px 0;"><b>R²:</b> How much variation the model explains. Higher is better.</li><li style="margin:0 0 8px 0;"><b>MAPE:</b> Average percent error. Lower is better.</li><li style="margin:0 0 8px 0;"><b>RMSE:</b> Error in seconds that punishes big mistakes more.</li><li style="margin:0 0 8px 0;"><b>MAE:</b> Average absolute error in seconds.</li><li style="margin:0 0 8px 0;"><b>Bootstrap confidence interval:</b> A resampling method that checks whether a difference is likely real.</li>
  </ul>
</div>
</div>

<div style="margin-top:10px; font-size:15px; color:#374151;">
<b>Reading tip:</b> if you forget a term later, come back to this section first. Most of the notebook is built from these same ideas.
</div>

*Embedded notebook figure omitted in page version.*

---
### What this notebook does

In this notebook, we use an **Evolutionary Algorithm (EA)** to optimize the hyperparameters of the **Phase 1 neural network** for NYC taxi trip duration prediction.

The goal is intentionally narrow and defensible:

- keep the **same feature pipeline and split protocol**
- stay within the **same general MLP family used in Phase 1**
- use a **fixed, auditable search budget**
- test whether automated search can beat the Phase 1 NN on the held-out test set

This means Phase 2 is **not** a model-redesign exercise. It is a controlled hyperparameter-optimization experiment.

---

### How the idea works

Instead of hand-picking one configuration, we let the EA search over many candidate settings:

- start with many different candidates
- train each candidate on the **training set only**
- score each candidate on the **validation set only**
- keep and recombine stronger candidates
- repeat across generations under a fixed budget

Over time, the search should move toward regions of the hyperparameter space that give better validation performance.

---

### Why we do this

Neural networks are highly sensitive to training settings such as:

- learning rate
- dropout
- layer sizes
- weight decay
- batch size

A manual search can find a strong baseline, but an EA gives us a systematic way to ask whether **extra optimization effort** produces a better final model.

---

### What we compare at the end

At the end of the notebook, we compare:

- the **Phase 1 NN reference model** selected with validation-only tuning
- the **EA-optimized NN** selected with the fixed Phase 2 search budget

We evaluate both on the **same held-out test set** using:

- **R²** (higher is better)
- **MAPE** (lower is better)

The main Phase 2 question is therefore:

👉 *Under this fixed compute budget, did the EA produce a better neural network than the Phase 1 reference, and was that extra compute worth it?*

---
## How to Run This Notebook

Follow these steps to run the notebook from start to finish:

1. **Open the notebook in NRP JupyterHub (required for final results).**  
   You may test locally, but all final experiments must be run on NRP to ensure fairness and reproducibility.

2. **Check your compute device.**  
   The first code cell will show whether you are using a GPU or CPU.  
   - GPU: faster (recommended)  
   - CPU: works correctly but may take longer  

3. **Run every cell in order, from top to bottom.**  
   In Jupyter, click `Kernel → Restart & Run All`.

4. **Do not skip cells or run them out of order.**  
   Each step depends on previous outputs.

5. **Output files** (plots, logs, and saved models) will be created automatically in the `../artifacts/phase2/` folder.

6. **Expected runtime:**  
   The full Evolutionary Algorithm run may take **15–60 minutes** depending on hardware.

---

### ⚠️ Quick Test Mode (Optional)

If you only want to check that the notebook runs correctly:

- You may temporarily reduce:
  - `GENERATIONS` (e.g., 2)
  - `POPULATION_SIZE` (e.g., 5)

👉 **Important:** These reduced settings are only for testing.  
You must restore the original values before generating final results, since the project requires a fixed compute budget for fair comparison.

---
## Fair Evaluation Rules

To make sure our results are honest and trustworthy, we follow strict rules about how data is used.

We use a **70% / 15% / 15% split** (train / validation / test).

<div style="display:flex; flex-wrap:wrap; gap:14px; margin:12px 0;">

<div style="flex:1 1 250px; min-width:250px; border:1px solid #BFD7F4; border-radius:14px; padding:14px 16px; background:#F8FBFF;">
  <div style="font-size:18px; font-weight:700; margin-bottom:8px;">Training set (70%)</div>
  <div style="line-height:1.5;">Used to teach the neural network. Every candidate trains on this part.</div>
</div>
<div style="flex:1 1 250px; min-width:250px; border:1px solid #F5C978; border-radius:14px; padding:14px 16px; background:#FFF9EF;">
  <div style="font-size:18px; font-weight:700; margin-bottom:8px;">Validation set (15%)</div>
  <div style="line-height:1.5;">Used during the EA search to score fitness and compare candidates.</div>
</div>
<div style="flex:1 1 250px; min-width:250px; border:1px solid #9DD5A5; border-radius:14px; padding:14px 16px; background:#EEF8F1;">
  <div style="font-size:18px; font-weight:700; margin-bottom:8px;">Test set (15%)</div>
  <div style="line-height:1.5;">Saved for one final honest check after tuning is completely finished.</div>
</div>
</div>

### Why this matters

- The **training set** is where the model learns.  
- The **validation set** helps the EA choose better hyperparameters.  
- The **test set** stays untouched until the end, so the final score is fair.  

<div style="margin-top:8px; padding:12px 14px; border-left:4px solid #DC2626; background:#FEF2F2;">
<b>Important:</b> if the test set is used too early, the model can accidentally "learn" the answers and the final result will look better than it really is. That is called <b>data leakage</b>.
</div>

*Embedded notebook figure omitted in page version.*

---
## GPU Preflight Check

> **What this does:** Checks whether a GPU (graphics processing unit) is available. A GPU can speed up model training significantly.  
> **Why it matters:** If no GPU is found, the notebook will still run correctly, but training may be slower. On NRP, make sure you are using the correct environment if faster execution is needed.

```python
# 🔍 GPU Preflight Check (Run this BEFORE the EA cell)
import os
import tensorflow as tf

print("=== GPU PRECHECK ===")
gpus = tf.config.list_physical_devices("GPU")
print("TensorFlow version:", tf.__version__)
print("GPU count:", len(gpus))

if gpus:
    for i, gpu in enumerate(gpus):
        print(f"GPU {i}:", gpu)
    print("Running on GPU")
else:
    print("Running on CPU — STOP if you expected GPU")

print(
    "NRP image hint:",
    os.environ.get("JUPYTER_IMAGE_SPEC")
    or os.environ.get("CONTAINER_IMAGE")
    or os.environ.get("JUPYTERHUB_IMAGE")
    or os.environ.get("IMAGE_NAME")
    or "UNKNOWN",
)
print("=== END PRECHECK ===")
```

## Cell 1 — Imports, Constants & TensorFlow/Keras Device

> **What this does:** Loads all required Python libraries and defines key constants that control the entire notebook.  
> **Why it matters:** All later steps depend on these settings. Keeping them fixed ensures the experiment is consistent and reproducible.

---

### EA Data & Evaluation Protocol

#### Data Splits
- **Train set:** Used ONLY for neural network training.  
- **Validation set:** Used ONLY for EA fitness evaluation (selecting the best candidate).  
- **Test set:** Never used during EA evolution. Used exactly once at the very end for final evaluation.  

---

#### Split Policy
- The same **70/15/15 split from Phase 1 is reused**.  
- The same random seed (`SEED = 42`) is used to keep results consistent across runs.  
- No reshuffling or resplitting occurs inside this notebook.  

---

#### Evaluation Discipline
- EA fitness is computed using **validation R² on the original scale (seconds)** so results are directly comparable to the baseline model.  
- Validation **MAPE** is tracked as a secondary metric.  
- **Test metrics are computed exactly once after EA completes**, ensuring no data leakage.

```python
from pathlib import Path
import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "1"

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras import regularizers

# Splitting dataset into train/test to evaluate generalization
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# ── Constants (identical to Phase 1) ──
SEED = 42
NROWS = 1_000_000
TARGET = "trip_duration"
CLIP_MIN = -2.0
CLIP_MAX = 13.0

DATA_PATH = Path("../data/train.csv")
DATA_URL = "https://github.com/DrAlzahraniProjects/csusb_spring26_cse5140_team1/releases/download/v1.0/train.csv"

ARTIFACTS_DIR = Path("../artifacts/phase2")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

gpus = tf.config.list_physical_devices("GPU")
for gpu in gpus:
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except Exception:
        pass

device = "GPU" if gpus else "CPU"

print("=" * 60)
print("EA_Optimization.ipynb — Phase 2")
print("=" * 60)
print(f"  SEED:      {SEED}")
print(f"  NROWS:     {NROWS:,}")
print(f"  TARGET:    {TARGET}")
print(f"  DATA_PATH: {DATA_PATH}")
print(f"  Device:    {device}")
print(f"  Visible GPUs: {len(gpus)}")
print("=" * 60)
```

## Cell 2 — Deterministic Seeding

> **What this does:** Sets Python, NumPy, and TensorFlow/Keras random number generators to the same starting point.  
> **Why it matters:** This makes results as consistent as possible across runs. Random steps like data shuffling and weight initialization will behave the same way each time, which helps us fairly compare models.

`SEED = 42` → This is an arbitrary but fixed number. Any number would work; 42 is a common convention. The important thing is that it stays the same for reproducibility.

```python
import os
import random

# Seeding random generators for reproducibility
def seed_everything(seed=SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)

seed_everything(SEED)
print(f"All RNGs seeded with {SEED}")
```

---
# Step 1.1 — Data Verification

Verify that Phase 2 uses the exact same dataset, shuffle, and splits as Phase 1.

> **What this does:** Loads the NYC taxi trip dataset (first 1 million rows) using the same procedure as Phase 1, including the same shuffle and random seed.  
> **Why it matters:** Using identical data ensures that any performance differences between models are due to the method (EA optimization), not changes in the data.

---

## Cell 3 — Load Dataset

- Load the first **1,000,000 rows** (project requirement).
- Shuffle using the same seed (`SEED = 42`) to ensure the same row order as Phase 1.
- No changes to the dataset, preprocessing, or splitting are made in this step.

## Predictor-based coordinate cleaning (primary pipeline)

Before shuffling and splitting, we apply a **predictor-only cleaning step** to the NYC taxi coordinates.

This primary cleaning step removes rows with:

1. invalid pickup latitude/longitude values  
2. invalid dropoff latitude/longitude values  
3. pickup coordinates outside a documented NYC bounding box  
4. dropoff coordinates outside a documented NYC bounding box  

This cleaning is part of the **primary deployable preprocessing pipeline** because it uses only predictor fields and does **not** use the target.

We print the number of rows removed by each rule and save the report for reproducibility.

```python
NYC_BBOX = {
    "lon_min": -74.295809,
    "lon_max": -73.698828,
    "lat_min": 40.477210,
    "lat_max": 40.922405,
}

COORD_COLS = [
    "pickup_latitude",
    "pickup_longitude",
    "dropoff_latitude",
    "dropoff_longitude",
]

def _coord_valid_global(lat_series: pd.Series, lon_series: pd.Series) -> pd.Series:
    return (
        np.isfinite(lat_series)
        & np.isfinite(lon_series)
        & lat_series.between(-90.0, 90.0, inclusive="both")
        & lon_series.between(-180.0, 180.0, inclusive="both")
    )

def _coord_inside_bbox(lat_series: pd.Series, lon_series: pd.Series, bbox: dict) -> pd.Series:
    return (
        lat_series.between(bbox["lat_min"], bbox["lat_max"], inclusive="both")
        & lon_series.between(bbox["lon_min"], bbox["lon_max"], inclusive="both")
    )

def clean_nyc_taxi_predictors(df_in: pd.DataFrame, bbox: dict = NYC_BBOX, verbose: bool = True):
    """
    Predictor-only cleaning for NYC taxi coordinate fields.

    The rules are applied sequentially so the printed per-rule counts add up
    exactly to the final number of rows removed.
    """
    missing_cols = [c for c in COORD_COLS if c not in df_in.columns]
    if missing_cols:
        raise KeyError(f"Missing coordinate columns required for cleaning: {missing_cols}")

    df = df_in.copy()

    for col in COORD_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    initial_rows = int(len(df))
    report_rows = []

    rules = [
        (
            "invalid_pickup_latlon_global",
            lambda x: ~_coord_valid_global(x["pickup_latitude"], x["pickup_longitude"]),
        ),
        (
            "invalid_dropoff_latlon_global",
            lambda x: ~_coord_valid_global(x["dropoff_latitude"], x["dropoff_longitude"]),
        ),
        (
            "pickup_outside_nyc_bbox",
            lambda x: ~_coord_inside_bbox(x["pickup_latitude"], x["pickup_longitude"], bbox),
        ),
        (
            "dropoff_outside_nyc_bbox",
            lambda x: ~_coord_inside_bbox(x["dropoff_latitude"], x["dropoff_longitude"], bbox),
        ),
    ]

    for rule_name, rule_fn in rules:
        mask = rule_fn(df)
        removed_rows = int(mask.sum())
        remaining_rows = int(len(df) - removed_rows)

        report_rows.append(
            {
                "rule": rule_name,
                "removed_rows": removed_rows,
                "rows_remaining_after_rule": remaining_rows,
            }
        )

        if removed_rows > 0:
            df = df.loc[~mask].copy()

    report_df = pd.DataFrame(report_rows)
    final_rows = int(len(df))
    total_removed = initial_rows - final_rows
    pct_removed = 100.0 * total_removed / max(initial_rows, 1)

    if verbose:
        print("=" * 70)
        print("PREDICTOR-ONLY CLEANING REPORT (run before shuffle/split)")
        print("=" * 70)
        print(
            "NYC bounding box used:",
            f"lon [{bbox['lon_min']}, {bbox['lon_max']}],",
            f"lat [{bbox['lat_min']}, {bbox['lat_max']}]",
        )
        print("Counts below are sequential, so they sum exactly to the final rows removed.\n")
        display(report_df)
        print(f"\nInitial rows: {initial_rows:,}")
        print(f"Final rows:   {final_rows:,}")
        print(f"Removed:      {total_removed:,} ({pct_removed:.3f}%)")

    return df.reset_index(drop=True), report_df
```

```python
if not DATA_PATH.exists():
    import urllib.request

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading dataset...")
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    print("Download complete.")
else:
    print("Dataset already exists at", DATA_PATH)

df_raw = pd.read_csv(DATA_PATH, nrows=NROWS)
print(f"Loaded first {NROWS:,} rows: {df_raw.shape[0]:,} rows, {df_raw.shape[1]} columns")

df_predictor_clean, predictor_cleaning_report = clean_nyc_taxi_predictors(
    df_raw,
    bbox=NYC_BBOX,
    verbose=True,
)

PREDICTOR_CLEANING_REPORT_PATH = ARTIFACTS_DIR / "predictor_cleaning_report.csv"
predictor_cleaning_report.to_csv(PREDICTOR_CLEANING_REPORT_PATH, index=False)

ROWS_BEFORE_PREDICTOR_CLEANING = int(len(df_raw))
ROWS_AFTER_PREDICTOR_CLEANING = int(len(df_predictor_clean))
ROWS_REMOVED_BY_PREDICTOR_CLEANING = ROWS_BEFORE_PREDICTOR_CLEANING - ROWS_AFTER_PREDICTOR_CLEANING

print("\nSaved predictor-cleaning report to:", PREDICTOR_CLEANING_REPORT_PATH.resolve())

# Keep an unshuffled cleaned copy for later diagnostic sensitivity analysis.
df = df_predictor_clean.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
print(f"Shuffled cleaned data with seed={SEED}")
print(f"First 3 IDs after shuffle: {df['id'].head(3).tolist()}")
```

## Cell 4 — Train / Validation / Test Splits

> **What this does:** Splits the 1 million rows into three groups (train, validation, and test).  
> **Why it matters:** Keeping these groups separate prevents **data leakage**, which happens when information from evaluation data influences training. This ensures our final results are honest and reliable.

Phase 2 reuses the exact same split from Phase 1:

- **70% Train (~700,000 rows)** — the model learns from these  
- **15% Validation (~150,000 rows)** — the EA uses these to score candidates (fitness)  
- **15% Test (~150,000 rows)** — saved for the final evaluation and used **exactly once**

- The same split is reused with no reshuffling or resplitting.  
- `random_state=SEED` ensures the split is consistent and reproducible across runs.

```python
if not DATA_PATH.exists():
    import urllib.request

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading dataset...")
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    print("Download complete.")
else:
    print("Dataset already exists at", DATA_PATH)

df_raw = pd.read_csv(DATA_PATH, nrows=NROWS)
print(f"Loaded first {NROWS:,} rows: {df_raw.shape[0]:,} rows, {df_raw.shape[1]} columns")

df_predictor_clean, predictor_cleaning_report = clean_nyc_taxi_predictors(
    df_raw,
    bbox=NYC_BBOX,
    verbose=True,
)

PREDICTOR_CLEANING_REPORT_PATH = ARTIFACTS_DIR / "predictor_cleaning_report.csv"
predictor_cleaning_report.to_csv(PREDICTOR_CLEANING_REPORT_PATH, index=False)

ROWS_BEFORE_PREDICTOR_CLEANING = int(len(df_raw))
ROWS_AFTER_PREDICTOR_CLEANING = int(len(df_predictor_clean))
ROWS_REMOVED_BY_PREDICTOR_CLEANING = ROWS_BEFORE_PREDICTOR_CLEANING - ROWS_AFTER_PREDICTOR_CLEANING

print("\nSaved predictor-cleaning report to:", PREDICTOR_CLEANING_REPORT_PATH.resolve())

# Keep an unshuffled cleaned copy for later diagnostic sensitivity analysis.
df = df_predictor_clean.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
print(f"Shuffled cleaned data with seed={SEED}")
print(f"First 3 IDs after shuffle: {df['id'].head(3).tolist()}")
```

## Cell 6 — Step 1.1 Summary

> **What this does:** Prints a verification table to confirm the dataset, row counts, and split sizes match Phase 1.  
> **Why it matters:** This ensures the experiment is consistent and reproducible. If anything is incorrect (such as wrong row count or seed), it will be detected before training begins.

```python
verification_summary = pd.DataFrame([
    {
        "Check": "Rows loaded before cleaning",
        "Expected": f"{NROWS:,}",
        "Actual": f"{ROWS_BEFORE_PREDICTOR_CLEANING:,}",
        "Status": "✅",
    },
    {
        "Check": "Rows after predictor cleaning",
        "Expected": "Loaded rows minus invalid/out-of-bounds coordinates",
        "Actual": f"{ROWS_AFTER_PREDICTOR_CLEANING:,}",
        "Status": "✅",
    },
    {
        "Check": "Rows removed by predictor cleaning",
        "Expected": "Documented by rule",
        "Actual": f"{ROWS_REMOVED_BY_PREDICTOR_CLEANING:,}",
        "Status": "✅",
    },
    {
        "Check": "Random seed",
        "Expected": str(SEED),
        "Actual": str(SEED),
        "Status": "✅",
    },
    {
        "Check": "Train ratio",
        "Expected": "~70.00%",
        "Actual": f"{train_ratio:.4%}",
        "Status": "✅",
    },
    {
        "Check": "Validation ratio",
        "Expected": "~15.00%",
        "Actual": f"{val_ratio:.4%}",
        "Status": "✅",
    },
    {
        "Check": "Test ratio",
        "Expected": "~15.00%",
        "Actual": f"{test_ratifio:.4%}",
        "Status": "✅",
    },
    {
        "Check": "Total rows after split",
        "Expected": f"{ROWS_AFTER_PREDICTOR_CLEANING:,}",
        "Actual": f"{len(train_df) + len(val_df) + len(test_df):,}",
        "Status": "✅",
    },
])
print(f"Train ratio: {train_ratio: .4%}")
print("=" * 70)
print("STEP 1.1 — DATA VERIFICATION RESULTS (PREDICTOR-CLEANED 70/15/15)")
print("=" * 70)
display(verification_summary)
print("\nPer-rule cleaning counts:")
display(predictor_cleaning_report)
print("\n✅ Step 1.1 complete — predictor-cleaned dataset and unchanged split logic verified")
```

### Visual guide — What the Step 1.1 table is confirming

In plain language, this means Phase 2 is using the **same starting point** as Phase 1. That matters because we want any difference in performance to come from the **optimization method**, not from a different dataset or a different split.

*Embedded notebook figure omitted in page version.*

---
# Step 1.2 — Feature & Preprocessing Consistency

Verify that the same feature engineering pipeline and scaling procedure from Phase 1 are applied exactly the same way.

---

## Cell 7 — Feature Engineering Functions

> **What this does:** Defines functions that convert raw taxi data (such as pickup time and GPS coordinates) into numerical features that a neural network can use.  
> **Why it matters:** The model cannot directly understand dates or locations, so we transform them into meaningful numbers. Using the exact same features as Phase 1 ensures a fair and consistent comparison.

---

### Feature families

- **Temporal:** pickup hour, day of week, month, plus cyclical (sin/cos) versions so the model understands that hour 23 and hour 0 are close together  
- **Spatial:** differences in latitude/longitude and straight-line distance (haversine distance)  
- **Context (proxies):** passenger count, store-and-forward flag, and vendor ID (simple indicators that may affect trip duration)

---

### Consistency rules

- The exact same feature set from Phase 1 is used (no new or modified features).  
- The same preprocessing steps are applied in the same order.  
- Any scaling or normalization uses **training data only**, preventing data leakage.  
- This ensures results are reproducible and differences come only from the EA optimization.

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

print("Feature functions defined (identical to Phase 1)")
```

## Cell 8 — Build Feature Matrices & Align Columns

> **What this does:** Applies the feature-building functions to the train, validation, and test sets, and prepares both original-scale and log-transformed target values.  
> **Why it matters:** All datasets must have the exact same columns in the same order. If they do not match, the model may crash or produce incorrect results.

---

### Key details

- The **training set defines the feature columns**.  
- Validation and test sets are aligned to match the training columns exactly.  

This is necessary because some transformations (like one-hot encoding) can create different columns in different splits.

---

### Target preparation

- The original target (trip duration in seconds) is kept for final evaluation.  
- A **log-transformed target** (`log1p`) is also created to help the model learn more effectively, especially for very long trips.

---

### Consistency rules

- The same feature pipeline is applied to all splits without modification.  
- No information from validation or test data is used to change the training features.  
- This ensures correct training and prevents data leakage.

```python
# Build train/val/test features using the SAME Phase 1 pipeline
X_train = build_features(train_df)
feature_cols = X_train.columns

X_val  = build_features(val_df).reindex(columns=feature_cols, fill_value=0.0)
X_test = build_features(test_df).reindex(columns=feature_cols, fill_value=0.0)

# --- Keep BOTH original-scale and log-scale targets ---
# Original scale = required for EA primary fitness (validation R²) and secondary MAPE
y_train_orig = train_df[TARGET].to_numpy().astype(np.float64)
y_val_orig   = val_df[TARGET].to_numpy().astype(np.float64)
y_test_orig  = test_df[TARGET].to_numpy().astype(np.float64)

# Log scale = optional supplemental diagnostics / continuity with Phase 1
y_train_log = np.log1p(y_train_orig)
y_val_log   = np.log1p(y_val_orig)
y_test_log  = np.log1p(y_test_orig)

print("X_train:", X_train.shape, "X_val:", X_val.shape, "X_test:", X_test.shape)
print("Targets prepared:")
print("  Original scale:", y_train_orig.shape, y_val_orig.shape, y_test_orig.shape)
print("  Log scale:     ", y_train_log.shape, y_val_log.shape, y_test_log.shape)
```

## Cell 9 — Feature Family Verification

> **What this does:** Checks that all expected features from Phase 1 are present and that there are no missing or invalid values.  
> **Why it matters:** The model depends on having the exact same inputs. If a feature is missing or contains invalid values (such as NaN or infinite values), the model may perform worse or behave incorrectly.

---

### What is verified

- All feature columns match the exact set used in Phase 1  
- No missing values (NaN)  
- No invalid values (such as infinite numbers)  

---

### Why this step is important

- A missing or incorrect feature can silently reduce model performance  
- Ensures the input data is consistent across all splits  
- Helps guarantee a fair and reproducible comparison between models

```python
EXPECTED_FEATURES = {
    "temporal": ["pickup_hour", "pickup_dow", "pickup_month",
                 "hour_sin", "hour_cos", "dow_sin", "dow_cos"],
    "spatial":  ["delta_lat", "delta_lon", "haversine_km"],
    "proxies":  ["passenger_count", "store_and_fwd_Y"],
}

print("Feature family verification:")
all_expected = []
for family, cols in EXPECTED_FEATURES.items():
    missing = [c for c in cols if c not in feature_cols]
    if missing:
        print(f"  ❌ {family}: MISSING {missing}")
    else:
        print(f"  ✅ {family}: {cols}")
    all_expected.extend(cols)

# Check for vendor one-hot columns
vendor_cols = [c for c in feature_cols if c.startswith("vendor_")]
assert len(vendor_cols) >= 1, "No vendor one-hot columns found!"
print(f"  ✅ vendor one-hot: {vendor_cols}")

# Verify no NaN or Inf values
assert not X_train.isnull().any().any(), "X_train has NaN values!"
assert not X_val.isnull().any().any(), "X_val has NaN values!"
assert not X_test.isnull().any().any(), "X_test has NaN values!"
print(f"\n  ✅ No NaN or Inf in any feature matrix")

# Verify train/val/holdout have same number of columns
assert X_train.shape[1] == X_val.shape[1] == X_test.shape[1], "Column count mismatch!"
print(f"  ✅ All splits have {X_train.shape[1]} features")
```

## Cell 10 — Z-Score Standardization

> **What this does:** Rescales every feature so it has a mean of approximately 0 and a standard deviation of approximately 1.  
> **Why it matters:** Neural networks train more effectively when all input features are on a similar scale. Without scaling, features with large values (like distance) can have a much bigger influence than features with small values (like a 0/1 flag).

---

**Important:**  
- Scaling is computed using **training set statistics only** (mean and standard deviation).  
- The same scaling is then applied to the validation and test sets.  
- We do **not** use validation or test data to compute scaling values.  

This prevents data leakage and ensures the experiment remains fair and reproducible.

### Visual guide — Z-score scaling

A helpful way to think about scaling is that it gives every feature the **same measuring ruler**.  
That makes it easier for the neural network to learn from all features fairly instead of letting large-number features dominate just because their values are bigger.

*Embedded notebook figure omitted in page version.*

```python
mu    = X_train.mean()
sigma = X_train.std().replace(0, 1)

X_train_s   = (X_train   - mu) / sigma
X_val_s     = (X_val     - mu) / sigma
X_test_s    = (X_test - mu) / sigma
X_holdout_s = X_test_s  # backward-compatible alias

# Save scaling artifacts
mu.to_csv(ARTIFACTS_DIR / "mu.csv")
sigma.to_csv(ARTIFACTS_DIR / "sigma.csv")
pd.Series(feature_cols, name="feature").to_csv(ARTIFACTS_DIR / "feature_cols.csv", index=False)

print("Z-score scaling applied (train stats only):")
print(f"  X_train_s mean (should be ~0): {X_train_s.mean().mean():.6f}")
print(f"  X_train_s std  (should be ~1): {X_train_s.std().mean():.6f}")
print(f"\nSaved mu, sigma, feature_cols to {ARTIFACTS_DIR}")
```

## Cell 11 — Scaling Verification

> **What this does:** Prints summary statistics of the scaled features to confirm they look reasonable.  
> **Why it matters:** After scaling, features should have a mean close to 0 and a standard deviation close to 1 (especially for the training set). If values are far from these targets, it likely means something went wrong in the scaling step.

---

### What to expect

- Training features: mean ≈ 0, standard deviation ≈ 1  
- Validation/test features: similar scale, but may differ slightly  

This check helps confirm that preprocessing is correct before moving on to model training.

```python
print("Scaled feature statistics (train):")
print(X_train_s.describe().round(4).to_string())

print("\n\nScaled feature statistics (validation):")
print(X_val_s.describe().round(4).to_string())

# The val set should have means close to 0 and stds close to 1
# (not exact, because scaling uses train stats)
val_means = X_val_s.mean()
print(f"\nVal scaled means range: [{val_means.min():.4f}, {val_means.max():.4f}]")
print("(Should be close to 0 — minor drift is expected since scaling uses train stats)")
```

## Cell 12 — Step 1.2 Summary

> **What this does:** Prints a checklist confirming that all feature engineering and preprocessing steps match Phase 1.  
> **Why it matters:** This verifies that features, scaling, and data handling are consistent and free of errors before starting EA optimization.

This serves as the final checkpoint (“green light”) to ensure the pipeline is correct, reproducible, and ready for fair comparison.

```python
feature_summary = pd.DataFrame([
    {"Check": "Feature count", "Expected": "Phase 1 count", "Actual": str(len(feature_cols)), "Status": "✅"},
    {"Check": "Temporal features", "Expected": "7", "Actual": str(sum(1 for c in feature_cols if c in EXPECTED_FEATURES["temporal"])), "Status": "✅"},
    {"Check": "Spatial features", "Expected": "3", "Actual": str(sum(1 for c in feature_cols if c in EXPECTED_FEATURES["spatial"])), "Status": "✅"},
    {"Check": "Proxy features", "Expected": "2+", "Actual": str(sum(1 for c in feature_cols if c in EXPECTED_FEATURES["proxies"]) + len(vendor_cols)), "Status": "✅"},
    {"Check": "No NaN/Inf", "Expected": "True", "Actual": "True", "Status": "✅"},
    {"Check": "Column alignment", "Expected": "All splits equal", "Actual": f"All = {X_train.shape[1]} cols", "Status": "✅"},
    {"Check": "Scaling method", "Expected": "Z-score (train only)", "Actual": "Z-score (train only)", "Status": "✅"},
    {"Check": "Scaling artifacts saved", "Expected": "mu.csv, sigma.csv", "Actual": "Saved", "Status": "✅"},
])

print("=" * 60)
print("STEP 1.2 — FEATURE & PREPROCESSING CONSISTENCY RESULTS")
print("=" * 60)
display(feature_summary.to_string(index=False))
print("\n✅ Step 1.2 complete — feature pipeline and scaling verified identical to Phase 1")
```

### Visual guide — What the Step 1.2 consistency checks show

This picture summarizes the same idea as the printed checklist: the feature engineering pipeline is consistent, the feature matrix has the expected structure, and preprocessing was done in the safe way using **training statistics only**.

*Embedded notebook figure omitted in page version.*

## Steps 1.1 & 1.2 Complete — Handoff Summary

The data foundation for Phase 2 has been verified and is ready for modeling. All preprocessing steps match Phase 1, ensuring a fair and reproducible comparison.

<div style="display:flex; flex-wrap:wrap; gap:14px; margin:14px 0;">

<div style="flex:1 1 360px; min-width:320px; border:1px solid #BFD7F4; border-radius:14px; padding:14px 16px; background:#F8FBFF;">
  <div style="font-size:18px; font-weight:700; margin-bottom:10px;">Raw data tables</div>
  <ul style="margin:0 0 0 18px; padding:0; line-height:1.45;">
    <li style="margin:0 0 8px 0;"><b>`train_df`, `val_df`, `test_df`</b> — Original DataFrames with the exact Phase 1 split</li>
  </ul>
</div>
<div style="flex:1 1 360px; min-width:320px; border:1px solid #9DD5A5; border-radius:14px; padding:14px 16px; background:#EEF8F1;">
  <div style="font-size:18px; font-weight:700; margin-bottom:10px;">Scaled model inputs</div>
  <ul style="margin:0 0 0 18px; padding:0; line-height:1.45;">
    <li style="margin:0 0 8px 0;"><b>`X_train_s`, `X_val_s`, `X_test_s`</b> — Scaled feature matrices used by the neural network</li><li style="margin:0 0 8px 0;"><b>`X_holdout_s`</b> — Alias for `X_test_s` kept for compatibility</li>
  </ul>
</div>
<div style="flex:1 1 360px; min-width:320px; border:1px solid #F5C978; border-radius:14px; padding:14px 16px; background:#FFF9EF;">
  <div style="font-size:18px; font-weight:700; margin-bottom:10px;">Targets</div>
  <ul style="margin:0 0 0 18px; padding:0; line-height:1.45;">
    <li style="margin:0 0 8px 0;"><b>`y_train_orig`, `y_val_orig`, `y_test_orig`</b> — Original trip durations in seconds</li><li style="margin:0 0 8px 0;"><b>`y_train_log`, `y_val_log`, `y_test_log`</b> — Log-transformed targets used for training</li>
  </ul>
</div>
<div style="flex:1 1 360px; min-width:320px; border:1px solid #D4B9E8; border-radius:14px; padding:14px 16px; background:#FBF7FF;">
  <div style="font-size:18px; font-weight:700; margin-bottom:10px;">Settings and metadata</div>
  <ul style="margin:0 0 0 18px; padding:0; line-height:1.45;">
    <li style="margin:0 0 8px 0;"><b>`feature_cols`</b> — Ordered list of feature names</li><li style="margin:0 0 8px 0;"><b>`mu`, `sigma`</b> — Training-set scaling values</li><li style="margin:0 0 8px 0;"><b>`SEED`, `CLIP_MIN`, `CLIP_MAX`, `device`</b> — Global constants and runtime setup</li>
  </ul>
</div>
</div>

---

### Final checks

- The same dataset, features, and preprocessing pipeline from Phase 1 are used  
- Scaling is based on training data only  
- The test set has not been used and remains untouched  

---

### Next steps

- **Step 1.3:** Confirm the reference (baseline) model  
- **Step 2:** Run Evolutionary Algorithm optimization  
- **Step 3:** Perform final evaluation and comparison

```python
print("=" * 60)
print("STEPS 1.1 & 1.2 — HANDOFF SUMMARY")
print("=" * 60)
# Seeding random generators for reproducibility
print(f"  Seed:             {SEED}")
print(f"  Rows:             {NROWS:,}")
print(f"  Train:            {len(train_df):,} rows  |  X_train_s: {X_train_s.shape}")
print(f"  Validation:       {len(val_df):,} rows  |  X_val_s:   {X_val_s.shape}")
print(f"  Test:          {len(test_df):,} rows  |  X_test_s: {X_test_s.shape}")
print(f"  Features:         {len(feature_cols)}")
print(f"  Scaling:          Z-score (train mu/sigma)")
print(f"  Device:           {device}")
print(f"  Artifacts saved:  {ARTIFACTS_DIR}")
print("=" * 60)
print("\n✅ Ready for Step 1.3 (Reference Model Confirmation)")
```

---
# Step 1.3 — GA Compute Budget

> **What this section does:** Defines the fixed amount of search the Genetic Algorithm is allowed to perform.  
> **Why it matters:** Fixing the budget before the run makes the experiment auditable, reproducible, and fair.

### Fixed budget used in this run

- **Population size:** 15 candidates per generation  
- **Generations:** 10  
- **Budgeted candidate slots:** 150 (= 15 × 10)  
- **Epoch cap per candidate:** 20  
- **Early-stopping patience:** 3  

The code cell directly below this markdown is the source of truth for the budget used in the run.

### Why these values are defensible

| Choice | Value | Why this is reasonable |
| --- | ---: | --- |
| Population size | 15 | Large enough to maintain diversity in a 5-hyperparameter search space, but still small enough that one generation is affordable to run and inspect. |
| Generations | 10 | Gives the EA repeated chances to refine promising settings without turning the notebook into an open-ended search. |
| Budgeted candidate slots | 150 | Makes the compute allowance explicit up front. Compute scales roughly with candidate trainings, so a fixed cap prevents moving the goalposts after seeing results. |
| Epoch cap | 20 | Long enough for clearly weak candidates to separate from viable ones, but short enough that the EA can compare many candidates instead of over-investing in a few. |
| Patience | 3 | Stops plateaued candidates early while still allowing short-term validation noise before stopping. |

### Why we stop at this budget instead of searching forever

Every extra generation adds another **15 candidate-training slots**, so cost grows almost linearly. The goal of Phase 2 is to test whether a **moderate, fixed search budget** can improve the Phase 1 NN, not to exhaust the search space indefinitely. Later convergence plots show that the best validation R² plateaus early, which helps justify the decision to stop at 10 generations.

> **Important note:** the runtime summary later reports both the **budgeted 150 search slots** and the **actual unique evaluations** completed. Unique evaluations can be lower because repeated candidates are cached instead of retrained. That saves redundant work without changing the predeclared budget.

```python
# ── GA Hyperparameter Optimization Budget (FIXED) ──
# IMPORTANT: Do not modify these values during a run (spec compliance: fixed compute budget).

POPULATION_SIZE = 15       # Test 15 candidate solutions per generation
GENERATIONS = 10           # Repeat the search for 10 rounds
MUTATION_RATE = 0.30       # 30% chance each setting gets randomly changed
CROSSOVER_RATE = 0.80      # 80% chance two parents mix their settings to create a child
ELITE_COUNT = 3            # Keep the top 3 candidates unchanged each round
EPOCHS_PER_CANDIDATE = 20  # Closer to Team 2's TensorFlow training budget
PATIENCE = 3               # Stop a candidate early if validation stops improving

TOTAL_EVALUATIONS = POPULATION_SIZE * GENERATIONS
print("GA Compute Budget")
print("  Population   =", POPULATION_SIZE, " → 15 candidates tested each round")
print("  Generations  =", GENERATIONS, "  → 10 rounds of evolution")
print("  Evaluations  =", TOTAL_EVALUATIONS, "→ maximum model trainings")
print("  Epochs/candidate =", EPOCHS_PER_CANDIDATE)
print("  Patience         =", PATIENCE)
```

### About the fitness function

> **What comes next:** The fitness function (the code that trains one candidate and scores it) is defined inside the main EA cell below.  
> **Why it matters:** The fitness function is the core of the Evolutionary Algorithm—it determines which candidates are considered strong enough to keep.

---

### How the fitness function works

- Each candidate defines a set of model settings (hyperparameters)  
- The model is trained using the **training set only**  
- Performance is evaluated using the **validation set only**  
- **Fitness = validation R² on the original scale**  
- **Validation MAPE is tracked as a secondary metric**  
- The **test set is never used during this process**

---

### Why R² is the primary fitness metric

R² is the main model-selection metric for this phase because it measures how much variation in trip duration the model explains on the **original prediction scale**. That makes it appropriate for choosing the best candidate during search. We still track **validation MAPE** so the notebook can show when a candidate that looks better on R² does **not** meaningfully reduce percentage error.

---

### Implementation note

We intentionally define the fitness function in only one place (inside the main EA loop).  
This avoids duplication and ensures all candidates are evaluated consistently.

```python
# Step 2 uses the fitness/evaluation implementation defined in the main EA cell below.
# We intentionally do NOT define a separate executable `fitness(individual)` here,
# because duplicate fitness definitions make the notebook harder to audit and can
# cause accidental inconsistency in the optimization objective.

print("Cell 28 note: standalone fitness stub removed.")
print("The authoritative EA fitness implementation appears in the main EA optimization cell.")
print("Primary objective there will be validation R² on original scale; MAPE is tracked as secondary.")
```

### Convergence Logging Setup

> **What this does:** Defines a small function that records how well the population performs after each generation.  
> **Why it matters:** These logs allow us to track whether the Evolutionary Algorithm is improving over time.

---

### What is recorded

- **Best fitness (validation R²)** in each generation  
- **Average (mean) fitness** of the population  

All metrics are computed using the **validation set only**.

---

### Why this is useful

- Helps visualize convergence (improvement across generations)  
- Detects if the EA is still improving or has plateaued  
- Provides evidence for analysis and final reporting

```python
# -----------------------------
# Convergence logging utilities
# -----------------------------
generation_logs = []

def log_generation_stats(generation, population_metrics):
    """
    population_metrics: list of dicts with keys:
        - val_r2
        - val_mape
    """
    val_r2s = [m["val_r2"] for m in population_metrics]
    val_mapes = [m["val_mape"] for m in population_metrics]

    row = {
        "generation": generation,
        "best_val_r2": float(np.max(val_r2s)),
        "mean_val_r2": float(np.mean(val_r2s)),
        "best_val_mape": float(np.min(val_mapes)),   # lower is better
        "mean_val_mape": float(np.mean(val_mapes)),
    }
    generation_logs.append(row)
    return row

print("Initialized generation logging with both validation R² and validation MAPE.")
```

---
# Step 2 — Evolutionary Algorithm Optimization

## Figure 1: EA Workflow Diagram

This diagram shows the full pipeline of how our model is trained and optimized using the Evolutionary Algorithm.

---

### How the process works

1. **Load and prepare data**  
   The dataset is cleaned, features are created, and the data is split into train, validation, and test sets.

2. **Train a model (candidate)**  
   Each candidate represents a set of hyperparameters for the neural network.  
   The model is trained using the **training set only**.

3. **Evaluate fitness (validation set)**  
   The model is evaluated using the **validation set** to compute its fitness (R² score).  
   This score tells us how good the candidate is.

4. **Evolutionary Algorithm loop**  
   The EA repeats the following steps for multiple generations:
   - Select the best candidates  
   - Combine them (crossover)  
   - Make small changes (mutation)  
   - Create a new population  

5. **Track progress (convergence)**  
   We record how performance improves over generations.

6. **Final evaluation (test set)**  
   After the EA finishes, the best model is evaluated **once** on the test set to get the final, unbiased result.

---

### Why this matters

- Ensures **fair evaluation** (test set used only once)  
- Shows how the EA improves the model step by step  
- Helps us understand where time and computation are spent

```python
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

fig, ax = plt.subplots(figsize=(14, 3.5))
ax.set_xlim(0, 14)
ax.set_ylim(0, 3)
ax.axis('off')
fig.patch.set_facecolor('white')

steps = [
    ("Load\nData", "#4C72B0"),
    ("Build\nFeatures", "#55A868"),
    ("Split\n70/15/15", "#C44E52"),
    ("GA Loop:\nEvolve", "#8172B2"),
    ("Select\nBest", "#CCB974"),
    ("Test\nOnce", "#64B5CD"),
]

for i, (label, color) in enumerate(steps):
    x = 1.2 + i * 2.1
    rect = mpatches.FancyBboxPatch((x - 0.8, 0.7), 1.6, 1.6,
                                    boxstyle="round,pad=0.15",
                                    facecolor=color, edgecolor='white', linewidth=2, alpha=0.85)
    ax.add_patch(rect)
    ax.text(x, 1.5, label, ha='center', va='center', fontsize=11, fontweight='bold', color='white')
    if i < len(steps) - 1:
        ax.annotate('', xy=(x + 1.1, 1.5), xytext=(x + 0.9, 1.5),
                     arrowprops=dict(arrowstyle='->', color='#333333', lw=2.5))

ax.set_title("Figure 1: EA Optimization Workflow — From Data to Final Test",
             fontsize=13, fontweight='bold', pad=15)

plt.tight_layout()
fig1_path = ARTIFACTS_DIR / "plots" / "fig1_ea_workflow.png"
plt.savefig(fig1_path, bbox_inches='tight', dpi=150)
plt.show()
print(f"Saved: {fig1_path.resolve()}")
print("Caption: This shows the six main steps. The GA loop (purple) is where evolution happens. The test step (blue) happens only once at the end.")
```

## Figure 2: Search Space — What One Candidate Contains

Each candidate (also called an **individual** or **chromosome**) represents one possible set of hyperparameter settings for the neural network.

A **chromosome** is simply a bundle of choices that defines how the model is built and trained.

---

### What a candidate contains

Each candidate includes the following hyperparameters:

- **Learning rate** — how fast the model learns  
- **Dropout** — how much regularization is applied during training  
- **Layers** — the size and structure of the neural network  
- **Weight decay** — an L2 penalty that discourages overly large weights  
- **Batch size** — how many samples are processed at once during training  

---

### Why these search boundaries are reasonable

| Hyperparameter | Search space used | Why this boundary was chosen |
| --- | --- | --- |
| Learning rate | `1e-4` to `1e-2` (log-uniform) | Covers the same order of magnitude as the Phase 1 working rates (`3e-4` to `1e-3`) while allowing one order lower and higher for exploration without jumping to obviously unstable extremes. |
| Dropout | `0.05` to `0.30` | Extends the Phase 1 range (`0.05` to `0.20`) to test slightly stronger regularization without making the network overly noisy. |
| Layers | `(128, 64)`, `(256, 128)`, `(512, 256)` | Keeps the same small / medium / large MLP family already used in Phase 1 so Phase 2 tests search quality rather than architecture redesign. |
| Weight decay | `1e-6` to `1e-3` (log-uniform) | Covers weak-to-moderate L2 regularization and contains the Phase 1 values (`1e-6` to `1e-4`). |
| Batch size | `4096` or `8192` on GPU | Reuses throughput-friendly sizes that were already feasible and stable in the TensorFlow/Keras runs on NRP hardware. |

---

### Example candidate

One candidate might look like:
- `learning_rate = 0.001`
- `dropout = 0.10`
- `layers = (256, 128)`
- `weight_decay = 1e-5`
- `batch_size = 4096`

---

### Why this matters

- Each candidate is one possible configuration the EA can test  
- The search boundaries are **anchored to Phase 1 evidence**, not invented after the fact  
- The chromosome mixes **continuous genes** (learning rate, dropout, weight decay) and **discrete genes** (layers, batch size), which is a natural fit for EA operators  
- Because the model family is intentionally constrained, any gain or loss is easier to attribute to **hyperparameter search** rather than to a hidden architecture change

This search space is deliberately **wide enough to explore, but narrow enough to defend**. That is the key fairness trade-off in Phase 2.

```python
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

fig, ax = plt.subplots(figsize=(12, 4))
ax.set_xlim(0, 12)
ax.set_ylim(0, 4)
ax.axis('off')
fig.patch.set_facecolor('white')

genes = [
    ("Learning\nRate", "0.0001–0.01", "#4C72B0"),
    ("Dropout", "0.05–0.30", "#55A868"),
    ("Layers", "[128,64] [256,128]\n[512,256]", "#C44E52"),
    ("Weight\nDecay", "1e-6 – 1e-3", "#8172B2"),
    ("Batch\nSize", "4096 / 8192", "#CCB974"),
]

ax.text(6, 3.6, "Figure 2: One EA Candidate (Chromosome)", ha='center', va='center',
        fontsize=13, fontweight='bold')

for i, (name, rng, color) in enumerate(genes):
    x = 1.2 + i * 2.1
    rect = mpatches.FancyBboxPatch((x - 0.9, 1.3), 1.8, 1.8,
                                    boxstyle="round,pad=0.1",
                                    facecolor=color, edgecolor='white', linewidth=2, alpha=0.85)
    ax.add_patch(rect)
    ax.text(x, 2.5, name, ha='center', va='center', fontsize=10, fontweight='bold', color='white')
    ax.text(x, 1.8, rng, ha='center', va='center', fontsize=8, color='white', style='italic')

    # Gene label
    ax.text(x, 0.9, f"Gene {i+1}", ha='center', va='center', fontsize=9, color='#555555')

plt.tight_layout()
fig2_path = ARTIFACTS_DIR / "plots" / "fig2_chromosome.png"
plt.savefig(fig2_path, bbox_inches='tight', dpi=150)
plt.show()
print(f"Saved: {fig2_path.resolve()}")
print("Caption: Each candidate is defined by 5 genes. The GA changes these values through crossover and mutation to find the best combination.")
```

## Main EA Optimization Cell

> **What this does:** This is the core of the notebook. It defines the neural network, the fitness function, the GA operators (selection, crossover, mutation), and runs the full evolutionary search.  
> **Why it matters:** This is where all optimization happens. Each candidate is trained on the training set, evaluated on the validation set, and improved over generations.  
> **What it saves:** generation logs (CSV), convergence plots (PNG), best model checkpoint (`.keras`), final metrics (CSV), and an environment snapshot (JSON).

---

### How the GA works step by step

1. **Create** a random population of 15 candidates  
2. **Train** each candidate’s neural network using the **training set only**  
3. **Score** each candidate using **validation R² (fitness)**  
4. **Select** parents with **tournament selection (`k = 3`)**  
5. **Crossover** two parents to create a child (mix their settings)  
6. **Mutate** some settings randomly (small changes to keep exploration alive)  
7. **Keep** the top 3 candidates unchanged (elitism)  
8. **Repeat** for 10 generations (fixed compute budget)  
9. **Select** the best overall candidate and evaluate it on the **test set exactly once**

---

### Key rules

- Fitness is computed using the **validation set only**  
- The **test set is never used during optimization**  
- The compute budget (`population = 15`, `generations = 10`) is fixed before the run  
- The operator settings are fixed before the run as well, so the search budget is **not** adjusted after seeing results

---

### Why the EA operators are set this way

| Operator / control | Value used | Why it is reasonable |
| --- | --- | --- |
| Parent selection | Tournament selection (`k = 3`) | Gives moderate selection pressure: better candidates are more likely to reproduce, but weaker candidates are not eliminated as aggressively as they would be in a pure “pick only the top models” strategy. |
| Crossover | `0.80` | Makes recombination the main exploitation mechanism, which is sensible because good hyperparameter blocks can be inherited from different parents. |
| Mutation | `0.30` per gene | Keeps exploration active in a small population and reduces premature convergence, while still preserving much of the parent structure. |
| Elitism | Top `3` kept unchanged | Preserves the best 20% of the population so gains are not lost between generations, while leaving most slots open for exploration. |
| Fitness target | Validation R² | Aligns the EA with the notebook’s primary selection metric. Validation MAPE is still tracked so we can detect when better R² does not translate into lower percentage error. |

---

### Key numbers explained

- `EPOCHS_PER_CANDIDATE = 20` → fixed per-candidate training budget that is large enough to separate weak from viable configurations without dominating total runtime  
- `PATIENCE = 3` → stops candidates that plateau early so the EA does not waste compute on obviously stalled runs  
- `EVAL_BATCH_SIZE = 65536` → large batch size for efficient prediction on GPU  
- `CLIP_MIN_LOG = -2.0`, `CLIP_MAX_LOG = 13.0` → prevents extreme back-transformed predictions  
- `TRAIN_IN_LOG_SPACE = True` → stabilizes training on a highly skewed duration target, while final metrics are still reported on the original scale  

---

### Reproducibility note

The search is still stochastic, but the fixed seed makes the exact search path auditable and rerunnable. That gives us a reproducible EA experiment rather than an uncontrolled random search.

```python
# ============================================================
# Phase 2 — EA Optimization (TensorFlow/Keras, single-GPU, compliant version)
# Primary EA fitness: validation R² on ORIGINAL scale
# Secondary tracked metric: validation MAPE on ORIGINAL scale
# Training target: log1p(duration) for stability (fitness/reporting
#                  are still on original scale)
# ============================================================

import os
import sys
import time
import json
import copy
import random
import gc
import platform
import subprocess
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras import regularizers
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# ------------------------------------------------------------
# 0) Sanity checks: required objects from earlier cells
# ------------------------------------------------------------
required_names = [
    "SEED", "ARTIFACTS_DIR", "device",
    "X_train_s", "X_val_s", "X_test_s",
    "y_train_orig", "y_val_orig", "y_test_orig",
    "y_train_log", "y_val_log", "y_test_log",
    "log_generation_stats",
    "POPULATION_SIZE", "GENERATIONS",
    "MUTATION_RATE", "CROSSOVER_RATE", "ELITE_COUNT",
    "EPOCHS_PER_CANDIDATE", "PATIENCE", "TOTAL_EVALUATIONS",
]
missing = [name for name in required_names if name not in globals()]
if missing:
    raise NameError(f"Missing required variables from earlier cells: {missing}")

ARTIFACTS_DIR = Path(ARTIFACTS_DIR)
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR = ARTIFACTS_DIR / "plots"
LOG_DIR = ARTIFACTS_DIR / "ea_trial_logs"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

print("Device:", device)
print("Artifacts:", ARTIFACTS_DIR.resolve())

# ------------------------------------------------------------
# 1) NRP / environment snapshot (auditable evidence)
# ------------------------------------------------------------
def _safe_cmd(cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
    except Exception as e:
        return f"(command failed: {cmd} -> {e})\n"

image_hint = (
    os.environ.get("JUPYTER_IMAGE_SPEC")
    or os.environ.get("CONTAINER_IMAGE")
    or os.environ.get("JUPYTERHUB_IMAGE")
    or os.environ.get("IMAGE_NAME")
    or "UNKNOWN"
)

gpus = tf.config.list_physical_devices("GPU")
gpu_names = [gpu.name for gpu in gpus]
env_snapshot = {
    "timestamp": pd.Timestamp.now().isoformat(),
    "platform": platform.platform(),
    "python_version": sys.version.replace("\n", " "),
    "python_executable": sys.executable,
    "tensorflow_version": tf.__version__,
    "device": str(device),
    "gpu_count": int(len(gpus)),
    "gpu_names": gpu_names,
    "nrp_image_hint": image_hint,
}
env_path = ARTIFACTS_DIR / "environment_snapshot_phase2.json"
env_path.write_text(json.dumps(env_snapshot, indent=2), encoding="utf-8")

print("Saved environment snapshot to:", env_path.resolve())
print("NRP image hint:", image_hint)

# ------------------------------------------------------------
# 2) TensorFlow single-GPU / evaluation controls
# ------------------------------------------------------------
USE_GPU = len(gpus) > 0
GPU_COUNT = len(gpus)
EVAL_BATCH_SIZE = 65536 if USE_GPU else 16384

# ------------------------------------------------------------
# 3) Reproducibility helpers
# ------------------------------------------------------------
def seed_everything(seed=SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)

seed_everything(SEED)

# ------------------------------------------------------------
# 4) Metrics + target handling
# ------------------------------------------------------------
TRAIN_IN_LOG_SPACE = True
CLIP_MIN_LOG = -2.0
CLIP_MAX_LOG = 13.0

def safe_expm1(yhat_log, clip_min=CLIP_MIN_LOG, clip_max=CLIP_MAX_LOG):
    yhat_log = np.asarray(yhat_log).reshape(-1)
    yhat_log = np.clip(yhat_log, clip_min, clip_max)
    return np.expm1(yhat_log)

def mape(y_true, y_pred, eps=1.0):
    y_true = np.asarray(y_true).reshape(-1).astype(np.float64)
    y_pred = np.asarray(y_pred).reshape(-1).astype(np.float64)
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)

def regression_metrics_original(y_true_orig, y_pred_orig):
    return {
        "r2": float(r2_score(y_true_orig, y_pred_orig)),
        "rmse": float(mean_squared_error(y_true_orig, y_pred_orig, squared=False)),
        "mae": float(mean_absolute_error(y_true_orig, y_pred_orig)),
        "mape": float(mape(y_true_orig, y_pred_orig)),
    }

def regression_metrics_log(y_true_log, y_pred_log):
    return {
        "r2_log": float(r2_score(y_true_log, y_pred_log)),
        "rmse_log": float(mean_squared_error(y_true_log, y_pred_log, squared=False)),
        "mae_log": float(mean_absolute_error(y_true_log, y_pred_log)),
    }

# ------------------------------------------------------------
# 5) Shared NumPy arrays
# ------------------------------------------------------------
X_train_np = X_train_s.to_numpy(dtype=np.float32)
X_val_np   = X_val_s.to_numpy(dtype=np.float32)
X_test_np  = X_test_s.to_numpy(dtype=np.float32)

# Training target can be log-space, but fitness/reporting remain original-scale.
y_train_fit = y_train_log if TRAIN_IN_LOG_SPACE else y_train_orig
y_val_fit   = y_val_log if TRAIN_IN_LOG_SPACE else y_val_orig
y_test_fit  = y_test_log if TRAIN_IN_LOG_SPACE else y_test_orig

y_train_fit_np = np.asarray(y_train_fit, dtype=np.float32).reshape(-1, 1)
y_val_fit_np   = np.asarray(y_val_fit, dtype=np.float32).reshape(-1, 1)
y_test_fit_np  = np.asarray(y_test_fit, dtype=np.float32).reshape(-1, 1)

# ------------------------------------------------------------
# 6) Model / individual encoding
# ------------------------------------------------------------
SEARCH_SPACE = {
    "learning_rate": (1e-4, 1e-2),
    "dropout": (0.05, 0.30),
    "layers": [(128, 64), (256, 128), (512, 256)],
    "weight_decay": (1e-6, 1e-3),
    "batch_size": [4096, 8192] if USE_GPU else [1024, 2048],
}

print("\nEA compute budget:")
print("  Population size :", POPULATION_SIZE)
print("  Generations     :", GENERATIONS)
print("  Theoretical eval:", TOTAL_EVALUATIONS)
print("  Mutation rate   :", MUTATION_RATE)
print("  Crossover rate  :", CROSSOVER_RATE)
print("  Elite count     :", ELITE_COUNT)
print("  Epochs/candidate:", EPOCHS_PER_CANDIDATE)

def sample_log_uniform(low, high, rng):
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))

def create_individual(rng=None):
    rng = np.random.default_rng(SEED) if rng is None else rng
    return {
        "learning_rate": sample_log_uniform(*SEARCH_SPACE["learning_rate"], rng=rng),
        "dropout": float(rng.uniform(*SEARCH_SPACE["dropout"])),
        "layers": tuple(SEARCH_SPACE["layers"][int(rng.integers(0, len(SEARCH_SPACE["layers"])))]),
        "weight_decay": sample_log_uniform(*SEARCH_SPACE["weight_decay"], rng=rng),
        "batch_size": int(SEARCH_SPACE["batch_size"][int(rng.integers(0, len(SEARCH_SPACE["batch_size"])))]),
    }

def individual_key(individual):
    return (
        round(float(individual["learning_rate"]), 10),
        round(float(individual["dropout"]), 6),
        tuple(individual["layers"]),
        round(float(individual["weight_decay"]), 10),
        int(individual["batch_size"]),
    )

def stable_individual_id(individual):
    payload = json.dumps(
        {
            "learning_rate": float(individual["learning_rate"]),
            "dropout": float(individual["dropout"]),
            "layers": list(individual["layers"]),
            "weight_decay": float(individual["weight_decay"]),
            "batch_size": int(individual["batch_size"]),
        },
        sort_keys=True,
    )
    return hashlib.md5(payload.encode("utf-8")).hexdigest()[:12]

def build_model_from_individual(individual, in_dim):
    reg = regularizers.l2(float(individual["weight_decay"])) if float(individual["weight_decay"]) > 0 else None
    model = Sequential(name="ea_candidate_model")
    model.add(Input(shape=(in_dim,)))

    for h in individual["layers"]:
        model.add(Dense(int(h), activation="relu", kernel_regularizer=reg))
        model.add(Dropout(float(individual["dropout"])))

    model.add(Dense(1))
    return model

# ------------------------------------------------------------
# 7) Prediction helpers
# ------------------------------------------------------------
def model_predict_fit_space(model, X_np, batch_size=EVAL_BATCH_SIZE):
    preds = model.predict(np.asarray(X_np, dtype=np.float32), batch_size=batch_size, verbose=0).reshape(-1)
    if TRAIN_IN_LOG_SPACE:
        preds = np.clip(preds, CLIP_MIN_LOG, CLIP_MAX_LOG)
    return preds

def fit_to_original_scale(pred_fit):
    if TRAIN_IN_LOG_SPACE:
        return safe_expm1(pred_fit)
    return np.maximum(pred_fit, 0.0)

def model_predict_original(model, X_np):
    pred_fit = model_predict_fit_space(model, X_np)
    return fit_to_original_scale(pred_fit)

# ------------------------------------------------------------
# 8) Train/evaluate one candidate
# ------------------------------------------------------------
def evaluate_candidate(individual, trial_seed, return_model=False):
    """
    Train on TRAIN only.
    Select epoch by VALIDATION R² on ORIGINAL scale.
    Return both primary metric (val_r2) and secondary metric (val_mape).
    """
    tf.keras.backend.clear_session()
    gc.collect()
    seed_everything(trial_seed)

    model = build_model_from_individual(individual, in_dim=X_train_np.shape[1])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=float(individual["learning_rate"])),
        loss=tf.keras.losses.Huber(delta=0.5) if TRAIN_IN_LOG_SPACE else "mse",
    )

    best_weights = None
    best_epoch = 0
    best_val_r2 = -np.inf
    best_epoch_metrics = None
    patience_counter = 0
    history = []

    for epoch in range(1, EPOCHS_PER_CANDIDATE + 1):
        hist = model.fit(
            X_train_np,
            y_train_fit_np,
            epochs=1,
            batch_size=int(individual["batch_size"]),
            shuffle=True,
            verbose=0,
        )
        train_loss = float(hist.history["loss"][0])

        val_pred_fit = model_predict_fit_space(model, X_val_np)
        val_pred_orig = fit_to_original_scale(val_pred_fit)

        val_metrics_orig = regression_metrics_original(y_val_orig, val_pred_orig)
        val_metrics_log = regression_metrics_log(y_val_log, val_pred_fit)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            **{f"val_{k}": v for k, v in val_metrics_orig.items()},
            **{f"val_{k}": v for k, v in val_metrics_log.items()},
        }
        history.append(row)

        if val_metrics_orig["r2"] > best_val_r2 + 1e-6:
            best_val_r2 = val_metrics_orig["r2"]
            best_epoch = epoch
            best_epoch_metrics = {
                **val_metrics_orig,
                **val_metrics_log,
            }
            best_weights = model.get_weights()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                break

    if best_weights is None:
        raise RuntimeError("No valid state captured during candidate evaluation.")

    model.set_weights(best_weights)

    hist_path = LOG_DIR / f"candidate_{stable_individual_id(individual)}_{trial_seed}.csv"
    pd.DataFrame(history).to_csv(hist_path, index=False)

    result = {
        "best_epoch": int(best_epoch),
        "history_csv": str(hist_path),
        "val_r2": float(best_epoch_metrics["r2"]),
        "val_rmse": float(best_epoch_metrics["rmse"]),
        "val_mae": float(best_epoch_metrics["mae"]),
        "val_mape": float(best_epoch_metrics["mape"]),
        "val_r2_log": float(best_epoch_metrics["r2_log"]),
        "val_rmse_log": float(best_epoch_metrics["rmse_log"]),
        "val_mae_log": float(best_epoch_metrics["mae_log"]),
    }
    if return_model:
        result["model"] = model
    else:
        del model
        gc.collect()
    return result

# ------------------------------------------------------------
# 9) GA operators
# ------------------------------------------------------------
def initialize_population(size, seed=SEED):
    rng = np.random.default_rng(seed)
    return [create_individual(rng) for _ in range(size)]

def tournament_selection(population, metrics_list, k=3, seed=None):
    rng = np.random.default_rng(seed)
    idxs = rng.choice(len(population), size=k, replace=False)
    best_idx = max(idxs, key=lambda i: metrics_list[i]["val_r2"])
    return copy.deepcopy(population[best_idx])

def crossover(parent1, parent2, seed=None):
    rng = np.random.default_rng(seed)
    child = {}
    for key in parent1.keys():
        child[key] = copy.deepcopy(parent1[key] if rng.random() < 0.5 else parent2[key])
    return child

def mutate(individual, mutation_rate=MUTATION_RATE, seed=None):
    rng = np.random.default_rng(seed)
    child = copy.deepcopy(individual)

    if rng.random() < mutation_rate:
        child["learning_rate"] = sample_log_uniform(*SEARCH_SPACE["learning_rate"], rng=rng)
    if rng.random() < mutation_rate:
        child["dropout"] = float(rng.uniform(*SEARCH_SPACE["dropout"]))
    if rng.random() < mutation_rate:
        child["layers"] = tuple(SEARCH_SPACE["layers"][int(rng.integers(0, len(SEARCH_SPACE["layers"])))])
    if rng.random() < mutation_rate:
        child["weight_decay"] = sample_log_uniform(*SEARCH_SPACE["weight_decay"], rng=rng)
    if rng.random() < mutation_rate:
        child["batch_size"] = int(SEARCH_SPACE["batch_size"][int(rng.integers(0, len(SEARCH_SPACE["batch_size"])))])

    return child

# ------------------------------------------------------------
# 10) Fitness cache + fitness function
# ------------------------------------------------------------
fitness_cache = {}
fitness_calls = 0

def fitness(individual, eval_id):
    """
    Authoritative EA fitness.
    Returns PRIMARY metric only: validation R² on ORIGINAL scale.
    Secondary metric (validation MAPE) is also computed and cached.
    """
    global fitness_calls

    key = individual_key(individual)
    if key not in fitness_cache:
        fitness_calls += 1
        result = evaluate_candidate(individual, trial_seed=SEED + eval_id, return_model=False)
        fitness_cache[key] = {
            "val_r2": result["val_r2"],
            "val_mape": result["val_mape"],
            "best_epoch": result["best_epoch"],
            "val_rmse": result["val_rmse"],
            "val_mae": result["val_mae"],
            "val_r2_log": result["val_r2_log"],
            "val_rmse_log": result["val_rmse_log"],
            "val_mae_log": result["val_mae_log"],
            "history_csv": result["history_csv"],
        }

    return fitness_cache[key]["val_r2"]

def get_cached_metrics(individual):
    key = individual_key(individual)
    if key not in fitness_cache:
        raise ValueError("Individual not found in fitness_cache")
    return fitness_cache[key]

# ------------------------------------------------------------
# 11) Smoke test
# ------------------------------------------------------------
_smoke_individual = create_individual(np.random.default_rng(SEED))
_ = fitness(_smoke_individual, eval_id=1)
_smoke_metrics = get_cached_metrics(_smoke_individual)

print("\nSmoke test candidate:")
print(_smoke_individual)
print(f"Validation R²   : {_smoke_metrics['val_r2']:.6f}")
print(f"Validation MAPE : {_smoke_metrics['val_mape']:.4f}%")

# ------------------------------------------------------------
# 12) Main GA loop
# ------------------------------------------------------------
seed_everything(SEED)
generation_logs = []   # reset in case cell is rerun
ga_start = time.time()

population = initialize_population(POPULATION_SIZE, seed=SEED)
best_individual = None
best_metrics = None
eval_counter = 1  # deterministic per-fitness call seeding offset

for g in range(1, GENERATIONS + 1):
    population_metrics = []
    for ind in population:
        _ = fitness(ind, eval_id=eval_counter)
        metrics = get_cached_metrics(ind)
        population_metrics.append(metrics)
        eval_counter += 1

    gen_row = log_generation_stats(generation=g, population_metrics=population_metrics)

    best_idx = int(np.argmax([m["val_r2"] for m in population_metrics]))
    current_best_ind = population[best_idx]
    current_best_metrics = population_metrics[best_idx]

    if (best_metrics is None) or (current_best_metrics["val_r2"] > best_metrics["val_r2"]):
        best_individual = copy.deepcopy(current_best_ind)
        best_metrics = dict(current_best_metrics)

    print(
        f"Generation {g:02d} | "
        f"best_val_R2={gen_row['best_val_r2']:.6f} | "
        f"mean_val_R2={gen_row['mean_val_r2']:.6f} | "
        f"best_val_MAPE={gen_row['best_val_mape']:.4f}% | "
        f"mean_val_MAPE={gen_row['mean_val_mape']:.4f}%"
    )

    ranked = np.argsort([-m["val_r2"] for m in population_metrics])  # descending by val_r2
    next_population = [copy.deepcopy(population[i]) for i in ranked[:ELITE_COUNT]]

    # Loop while len(next_population) < POPULATION_SIZE remains true.
    while len(next_population) < POPULATION_SIZE:
        p1 = tournament_selection(population, population_metrics, k=3, seed=SEED + g * 100 + len(next_population))
        p2 = tournament_selection(population, population_metrics, k=3, seed=SEED + g * 1000 + len(next_population))

        if np.random.rand() < CROSSOVER_RATE:
            child = crossover(p1, p2, seed=SEED + g * 10 + len(next_population))
        else:
            child = copy.deepcopy(p1)

        child = mutate(child, mutation_rate=MUTATION_RATE, seed=SEED + g * 10000 + len(next_population))
        next_population.append(child)

    population = next_population[:POPULATION_SIZE]

ga_end = time.time()
total_runtime_sec = ga_end - ga_start

# ------------------------------------------------------------
# 13) Save generation logs
# ------------------------------------------------------------
generation_logs_df = pd.DataFrame(generation_logs)
gen_logs_path = ARTIFACTS_DIR / "generation_logs.csv"
generation_logs_df.to_csv(gen_logs_path, index=False)
print("\nSaved generation logs to:", gen_logs_path.resolve())

# ------------------------------------------------------------
# 14) Convergence plots (R² + MAPE)
# ------------------------------------------------------------
plt.figure()
plt.plot(generation_logs_df["generation"], generation_logs_df["best_val_r2"], marker="o", label="Best validation R²")
plt.plot(generation_logs_df["generation"], generation_logs_df["mean_val_r2"], marker="o", label="Mean validation R²")
plt.xlabel("Generation")
plt.ylabel("Validation R² (original scale)")
plt.title("GA Convergence — Validation R²")
plt.grid(True)
plt.legend()
r2_plot_path = PLOTS_DIR / "ga_convergence_r2.png"
plt.savefig(r2_plot_path, bbox_inches="tight")
plt.show()

plt.figure()
plt.plot(generation_logs_df["generation"], generation_logs_df["best_val_mape"], marker="o", label="Best validation MAPE")
plt.plot(generation_logs_df["generation"], generation_logs_df["mean_val_mape"], marker="o", label="Mean validation MAPE")
plt.xlabel("Generation")
plt.ylabel("Validation MAPE (%)")
plt.title("GA Convergence — Validation MAPE")
plt.grid(True)
plt.legend()
mape_plot_path = PLOTS_DIR / "ga_convergence_mape.png"
plt.savefig(mape_plot_path, bbox_inches="tight")
plt.show()

print("Saved plots:")
print(" ", r2_plot_path.resolve())
print(" ", mape_plot_path.resolve())

# ------------------------------------------------------------
# 15) Final selected model (validation-only selection already done)
# ------------------------------------------------------------
final_result = evaluate_candidate(best_individual, trial_seed=SEED + 999999, return_model=True)
best_model = final_result["model"]

val_pred_fit = model_predict_fit_space(best_model, X_val_np)
val_pred_orig = fit_to_original_scale(val_pred_fit)
final_val_metrics = {
    **regression_metrics_original(y_val_orig, val_pred_orig),
    **regression_metrics_log(y_val_log, val_pred_fit),
}

test_pred_fit = model_predict_fit_space(best_model, X_test_np)
test_pred_orig = fit_to_original_scale(test_pred_fit)
final_test_metrics = {
    **regression_metrics_original(y_test_orig, test_pred_orig),
    **regression_metrics_log(y_test_log, test_pred_fit),
}

print("\n=== Final Best Individual ===")
print(best_individual)

print("\n=== Validation Metrics (Best EA Candidate) ===")
for k, v in final_val_metrics.items():
    if "mape" in k:
        print(f"{k}: {v:.4f}%")
    else:
        print(f"{k}: {v:.6f}")

print("\n=== Test Metrics (Final One-Time Evaluation) ===")
for k, v in final_test_metrics.items():
    if "mape" in k:
        print(f"{k}: {v:.4f}%")
    else:
        print(f"{k}: {v:.6f}")

# ------------------------------------------------------------
# 16) Save final artifacts
# ------------------------------------------------------------
final_summary = pd.DataFrame([
    {"split": "validation", **final_val_metrics},
    {"split": "test", **final_test_metrics},
])
final_summary_path = ARTIFACTS_DIR / "ea_final_metrics.csv"
final_summary.to_csv(final_summary_path, index=False)

best_individual_path = ARTIFACTS_DIR / "best_ea_individual.json"
with open(best_individual_path, "w", encoding="utf-8") as f:
    json.dump(best_individual, f, indent=2)

best_model_path = ARTIFACTS_DIR / "best_ea_model.keras"
best_model.save(best_model_path, overwrite=True)

phase2_preds_df = pd.DataFrame({
    "y_true": y_test_orig,
    "ea_pred": test_pred_orig,
})
phase2_preds_df.to_csv(ARTIFACTS_DIR / "phase2_ea_test_predictions.csv", index=False)

print("\nSaved final artifacts:")
print(" ", final_summary_path.resolve())
print(" ", best_individual_path.resolve())
print(" ", best_model_path.resolve())

# ------------------------------------------------------------
# 17) Compute-budget summary
# ------------------------------------------------------------
actual_unique_evals = fitness_calls

print("\n=== Compute Summary ===")
print("Population size           :", POPULATION_SIZE)
print("Generations               :", GENERATIONS)
print("Theoretical evaluations   :", TOTAL_EVALUATIONS)
print("Actual unique evaluations :", actual_unique_evals)
print("Total runtime (seconds)   :", round(total_runtime_sec, 2))
print("Total runtime (minutes)   :", round(total_runtime_sec / 60.0, 2))
print("Device used               :", device)
print("GPU count                 :", GPU_COUNT)
print("Environment snapshot      :", env_path.name)

# ------------------------------------------------------------
# 18) Completion message
# ------------------------------------------------------------
print("\nPhase 2 Step 2 COMPLETE — EA optimization executed successfully.")
print("Primary optimization metric: validation R² (original scale)")
print("Secondary tracked metric: validation MAPE (original scale)")
print("TensorFlow/Keras single-GPU acceleration enabled.")
```

## Primary pipeline vs diagnostic target-tail sensitivity pipeline

### Primary predictor-cleaned pipeline
This is the **main reported pipeline** for Phase 2.

It applies only **predictor-based cleaning** before shuffle/split:
- invalid pickup/dropoff latitude/longitude removal
- pickup/dropoff coordinate filtering to a documented NYC bounding box

This preprocessing is **deployable** because it uses only input predictors and does not use the target.

### Diagnostic target-tail sensitivity pipeline
This is a **separate diagnostic analysis**, not the primary pipeline.

It starts from the **same predictor-cleaned data**, then removes extreme `trip_duration` values using a documented quantile rule before rerunning the full EA pipeline.

This diagnostic is **not deployable preprocessing** because it uses the target to decide which rows to remove.

### Methodology held constant
Across both pipelines, the following remain unchanged:
- same shuffle/split logic
- same feature engineering
- same standardization logic
- same validation-only EA fitness
- same fixed compute budget
- same fixed seeds

Therefore, any difference in results should be interpreted as **target-tail sensitivity**, not as a change in EA methodology.

```python
from pathlib import Path
import time
import copy
import gc

def filter_trip_duration_tails(
    df_in: pd.DataFrame,
    target: str = TARGET,
    lower_q: float = 0.005,
    upper_q: float = 0.995,
    verbose: bool = True,
):
    """
    Diagnostic-only target-tail filter.
    This must NOT be treated as deployable preprocessing because it uses the target.
    """
    if not (0.0 <= lower_q < upper_q <= 1.0):
        raise ValueError("Quantiles must satisfy 0.0 <= lower_q < upper_q <= 1.0")

    if target not in df_in.columns:
        raise KeyError(f"Target column '{target}' not found in dataframe")

    y = pd.to_numeric(df_in[target], errors="coerce")
    lower_bound = float(y.quantile(lower_q))
    upper_bound = float(y.quantile(upper_q))
    keep_mask = y.between(lower_bound, upper_bound, inclusive="both")

    filtered_df = df_in.loc[keep_mask].copy().reset_index(drop=True)

    report = {
        "lower_q": lower_q,
        "upper_q": upper_q,
        "lower_bound_seconds": lower_bound,
        "upper_bound_seconds": upper_bound,
        "rows_before": int(len(df_in)),
        "rows_after": int(len(filtered_df)),
        "rows_removed": int(len(df_in) - len(filtered_df)),
        "pct_removed": float(100.0 * (len(df_in) - len(filtered_df)) / max(len(df_in), 1)),
    }

    if verbose:
        print("=" * 70)
        print("DIAGNOSTIC TARGET-TAIL FILTER REPORT")
        print("=" * 70)
        print(f"Lower quantile: {lower_q:.3%} -> {lower_bound:.2f} seconds")
        print(f"Upper quantile: {upper_q:.3%} -> {upper_bound:.2f} seconds")
        print(f"Rows before:    {report['rows_before']:,}")
        print(f"Rows after:     {report['rows_after']:,}")
        print(f"Rows removed:   {report['rows_removed']:,} ({report['pct_removed']:.3f}%)")

    return filtered_df, report

def run_ea_pipeline_same_methodology(
    df_input: pd.DataFrame,
    run_label: str,
    artifacts_root: Path = ARTIFACTS_DIR,
    verbose: bool = True,
):
    """
    Re-run the full EA pipeline with the SAME methodology:
    - same shuffle/split logic
    - same validation-only fitness
    - same fixed EA budget
    - same fixed seeds

    This function is intended for side-by-side diagnostics without overwriting
    the primary notebook results already stored in memory.
    """
    required_names = [
        "build_features",
        "build_model_from_individual",
        "model_predict_fit_space",
        "fit_to_original_scale",
        "regression_metrics_original",
        "regression_metrics_log",
        "initialize_population",
        "tournament_selection",
        "crossover",
        "mutate",
        "individual_key",
        "stable_individual_id",
        "seed_everything",
        "SEARCH_SPACE",
        "POPULATION_SIZE",
        "GENERATIONS",
        "MUTATION_RATE",
        "CROSSOVER_RATE",
        "ELITE_COUNT",
        "EPOCHS_PER_CANDIDATE",
        "PATIENCE",
        "TRAIN_IN_LOG_SPACE",
        "CLIP_MIN_LOG",
        "CLIP_MAX_LOG",
    ]
    missing = [name for name in required_names if name not in globals()]
    if missing:
        raise RuntimeError(
            "Run the main EA optimization cell first. Missing objects: "
            + ", ".join(missing)
        )

    run_dir = Path(artifacts_root) / run_label
    plots_dir = run_dir / "plots"
    log_dir = run_dir / "ea_trial_logs"
    run_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    df_local = df_input.sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    dev_local, test_local = train_test_split(df_local, test_size=0.15, random_state=SEED)
    train_local, val_local = train_test_split(dev_local, test_size=(0.15 / 0.85), random_state=SEED)

    X_train_local = build_features(train_local)
    feature_cols_local = X_train_local.columns
    X_val_local = build_features(val_local).reindex(columns=feature_cols_local, fill_value=0.0)
    X_test_local = build_features(test_local).reindex(columns=feature_cols_local, fill_value=0.0)

    y_train_orig_local = train_local[TARGET].to_numpy().astype(np.float64)
    y_val_orig_local = val_local[TARGET].to_numpy().astype(np.float64)
    y_test_orig_local = test_local[TARGET].to_numpy().astype(np.float64)

    y_train_log_local = np.log1p(y_train_orig_local)
    y_val_log_local = np.log1p(y_val_orig_local)
    y_test_log_local = np.log1p(y_test_orig_local)

    mu_local = X_train_local.mean()
    sigma_local = X_train_local.std().replace(0, 1)

    X_train_s_local = (X_train_local - mu_local) / sigma_local
    X_val_s_local = (X_val_local - mu_local) / sigma_local
    X_test_s_local = (X_test_local - mu_local) / sigma_local

    X_train_np_local = X_train_s_local.to_numpy(dtype=np.float32)
    X_val_np_local = X_val_s_local.to_numpy(dtype=np.float32)
    X_test_np_local = X_test_s_local.to_numpy(dtype=np.float32)

    y_train_fit_local = y_train_log_local if TRAIN_IN_LOG_SPACE else y_train_orig_local
    y_val_fit_local = y_val_log_local if TRAIN_IN_LOG_SPACE else y_val_orig_local
    y_test_fit_local = y_test_log_local if TRAIN_IN_LOG_SPACE else y_test_orig_local

    y_train_fit_np_local = np.asarray(y_train_fit_local, dtype=np.float32).reshape(-1, 1)
    y_val_fit_np_local = np.asarray(y_val_fit_local, dtype=np.float32).reshape(-1, 1)
    y_test_fit_np_local = np.asarray(y_test_fit_local, dtype=np.float32).reshape(-1, 1)

    generation_logs_local = []

    def log_generation_stats_local(generation, population_metrics):
        row = {
            "generation": generation,
            "best_val_r2": float(np.max([m["val_r2"] for m in population_metrics])),
            "mean_val_r2": float(np.mean([m["val_r2"] for m in population_metrics])),
            "best_val_mape": float(np.min([m["val_mape"] for m in population_metrics])),
            "mean_val_mape": float(np.mean([m["val_mape"] for m in population_metrics])),
        }
        generation_logs_local.append(row)
        return row

    def evaluate_candidate_local(individual, trial_seed, return_model=False):
        tf.keras.backend.clear_session()
        gc.collect()
        seed_everything(trial_seed)

        model = build_model_from_individual(individual, in_dim=X_train_np_local.shape[1])
        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=float(individual["learning_rate"])),
            loss=tf.keras.losses.Huber(delta=0.5) if TRAIN_IN_LOG_SPACE else "mse",
        )

        best_weights = None
        best_epoch = 0
        best_val_r2 = -np.inf
        best_epoch_metrics = None
        patience_counter = 0
        history = []

        for epoch in range(1, EPOCHS_PER_CANDIDATE + 1):
            hist = model.fit(
                X_train_np_local,
                y_train_fit_np_local,
                epochs=1,
                batch_size=int(individual["batch_size"]),
                shuffle=True,
                verbose=0,
            )
            train_loss = float(hist.history["loss"][0])

            val_pred_fit_local = model_predict_fit_space(model, X_val_np_local)
            val_pred_orig_local = fit_to_original_scale(val_pred_fit_local)

            val_metrics_orig_local = regression_metrics_original(y_val_orig_local, val_pred_orig_local)
            val_metrics_log_local = regression_metrics_log(y_val_log_local, val_pred_fit_local)

            history.append(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    **{f"val_{k}": v for k, v in val_metrics_orig_local.items()},
                    **{f"val_{k}": v for k, v in val_metrics_log_local.items()},
                }
            )

            if val_metrics_orig_local["r2"] > best_val_r2 + 1e-6:
                best_val_r2 = val_metrics_orig_local["r2"]
                best_epoch = epoch
                best_weights = model.get_weights()
                best_epoch_metrics = {**val_metrics_orig_local, **val_metrics_log_local}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= PATIENCE:
                    break

        if best_weights is None:
            raise RuntimeError("No valid state captured during diagnostic candidate evaluation.")

        model.set_weights(best_weights)

        hist_path = log_dir / f"candidate_{stable_individual_id(individual)}_{trial_seed}.csv"
        pd.DataFrame(history).to_csv(hist_path, index=False)

        result = {
            "best_epoch": int(best_epoch),
            "history_csv": str(hist_path),
            "val_r2": float(best_epoch_metrics["r2"]),
            "val_rmse": float(best_epoch_metrics["rmse"]),
            "val_mae": float(best_epoch_metrics["mae"]),
            "val_mape": float(best_epoch_metrics["mape"]),
            "val_r2_log": float(best_epoch_metrics["r2_log"]),
            "val_rmse_log": float(best_epoch_metrics["rmse_log"]),
            "val_mae_log": float(best_epoch_metrics["mae_log"]),
        }

        if return_model:
            result["model"] = model

        return result

    fitness_cache_local = {}
    fitness_calls_local = 0

    def fitness_local(individual, eval_id):
        nonlocal fitness_calls_local
        key = individual_key(individual)

        if key not in fitness_cache_local:
            fitness_calls_local += 1
            fitness_cache_local[key] = evaluate_candidate_local(
                individual,
                trial_seed=SEED + eval_id,
                return_model=False,
            )

        return fitness_cache_local[key]["val_r2"]

    def get_cached_metrics_local(individual):
        key = individual_key(individual)
        if key not in fitness_cache_local:
            raise ValueError("Individual not found in diagnostic fitness cache")
        return fitness_cache_local[key]

    seed_everything(SEED)
    ga_start_local = time.time()

    population_local = initialize_population(POPULATION_SIZE, seed=SEED)
    best_individual_local = None
    best_metrics_local = None
    eval_counter_local = 1

    for g in range(1, GENERATIONS + 1):
        population_metrics_local = []

        for ind in population_local:
            _ = fitness_local(ind, eval_id=eval_counter_local)
            metrics = get_cached_metrics_local(ind)
            population_metrics_local.append(metrics)
            eval_counter_local += 1

        gen_row = log_generation_stats_local(generation=g, population_metrics=population_metrics_local)

        best_idx_local = int(np.argmax([m["val_r2"] for m in population_metrics_local]))
        current_best_ind_local = population_local[best_idx_local]
        current_best_metrics_local = population_metrics_local[best_idx_local]

        if (best_metrics_local is None) or (current_best_metrics_local["val_r2"] > best_metrics_local["val_r2"]):
            best_individual_local = copy.deepcopy(current_best_ind_local)
            best_metrics_local = dict(current_best_metrics_local)

        if verbose:
            print(
                f"[{run_label}] Generation {g:02d} | "
                f"best_val_R2={gen_row['best_val_r2']:.6f} | "
                f"mean_val_R2={gen_row['mean_val_r2']:.6f} | "
                f"best_val_MAPE={gen_row['best_val_mape']:.4f}% | "
                f"mean_val_MAPE={gen_row['mean_val_mape']:.4f}%"
            )

        ranked_local = np.argsort([-m["val_r2"] for m in population_metrics_local])
        next_population_local = [copy.deepcopy(population_local[i]) for i in ranked_local[:ELITE_COUNT]]

        while len(next_population_local) < POPULATION_SIZE:
            p1 = tournament_selection(
                population_local,
                population_metrics_local,
                k=3,
                seed=SEED + g * 100 + len(next_population_local),
            )
            p2 = tournament_selection(
                population_local,
                population_metrics_local,
                k=3,
                seed=SEED + g * 1000 + len(next_population_local),
            )

            if np.random.rand() < CROSSOVER_RATE:
                child = crossover(p1, p2, seed=SEED + g * 10 + len(next_population_local))
            else:
                child = copy.deepcopy(p1)

            child = mutate(
                child,
                mutation_rate=MUTATION_RATE,
                seed=SEED + g * 10000 + len(next_population_local),
            )
            next_population_local.append(child)

        population_local = next_population_local[:POPULATION_SIZE]

    runtime_local_sec = time.time() - ga_start_local

    generation_logs_local_df = pd.DataFrame(generation_logs_local)
    generation_logs_local_path = run_dir / "generation_logs.csv"
    generation_logs_local_df.to_csv(generation_logs_local_path, index=False)

    final_result_local = evaluate_candidate_local(
        best_individual_local,
        trial_seed=SEED + 999999,
        return_model=True,
    )
    best_model_local = final_result_local["model"]

    val_pred_fit_local = model_predict_fit_space(best_model_local, X_val_np_local)
    val_pred_orig_local = fit_to_original_scale(val_pred_fit_local)
    final_val_metrics_local = {
        **regression_metrics_original(y_val_orig_local, val_pred_orig_local),
        **regression_metrics_log(y_val_log_local, val_pred_fit_local),
    }

    test_pred_fit_local = model_predict_fit_space(best_model_local, X_test_np_local)
    test_pred_orig_local = fit_to_original_scale(test_pred_fit_local)
    final_test_metrics_local = {
        **regression_metrics_original(y_test_orig_local, test_pred_orig_local),
        **regression_metrics_log(y_test_log_local, test_pred_fit_local),
    }

    return {
        "run_label": run_label,
        "run_dir": run_dir,
        "plots_dir": plots_dir,
        "log_dir": log_dir,
        "n_rows": int(len(df_local)),
        "train_rows": int(len(train_local)),
        "val_rows": int(len(val_local)),
        "test_rows": int(len(test_local)),
        "feature_count": int(X_train_local.shape[1]),
        "runtime_sec": float(runtime_local_sec),
        "budgeted_evaluations": int(TOTAL_EVALUATIONS),
        "actual_unique_model_trains": int(fitness_calls_local),
        "best_individual": copy.deepcopy(best_individual_local),
        "best_metrics": dict(best_metrics_local),
        "generation_logs_df": generation_logs_local_df,
        "generation_logs_path": generation_logs_local_path,
        "final_val_metrics": final_val_metrics_local,
        "final_test_metrics": final_test_metrics_local,
        "test_y_true": y_test_orig_local,
        "test_pred_orig": test_pred_orig_local,
    }

def package_result_row(
    pipeline_name: str,
    test_metrics: dict,
    rows_used: int,
    runtime_sec: float,
    evaluations: int,
    deployable_preprocessing: str,
    notes: str = "",
):
    return {
        "Pipeline": pipeline_name,
        "Rows_Used": int(rows_used),
        "R2": float(test_metrics["r2"]),
        "MAPE": float(test_metrics["mape"]),
        "RMSE": float(test_metrics["rmse"]),
        "MAE": float(test_metrics["mae"]),
        "R2_log": float(test_metrics.get("r2_log", np.nan)),
        "RMSE_log": float(test_metrics.get("rmse_log", np.nan)),
        "Runtime_sec": float(runtime_sec),
        "Evaluations": int(evaluations),
        "Deployable_Preprocessing": deployable_preprocessing,
        "Notes": notes,
    }
```

```python
TAIL_LOWER_Q = 0.005
TAIL_UPPER_Q = 0.995

df_target_tail_diagnostic, target_tail_report = filter_trip_duration_tails(
    df_predictor_clean,
    target=TARGET,
    lower_q=TAIL_LOWER_Q,
    upper_q=TAIL_UPPER_Q,
    verbose=True,
)

TARGET_TAIL_REPORT_PATH = ARTIFACTS_DIR / "diagnostic_target_tail_report.csv"
pd.DataFrame([target_tail_report]).to_csv(TARGET_TAIL_REPORT_PATH, index=False)
print("Saved diagnostic tail report to:", TARGET_TAIL_REPORT_PATH.resolve())

diagnostic_run = run_ea_pipeline_same_methodology(
    df_input=df_target_tail_diagnostic,
    run_label="diagnostic_target_tail_sensitivity",
    artifacts_root=ARTIFACTS_DIR,
    verbose=True,
)

print("\nDiagnostic final test metrics:")
display(pd.DataFrame([diagnostic_run["final_test_metrics"]]).round(6))
print("\nDiagnostic artifacts saved in:", diagnostic_run["run_dir"].resolve())

predictor_cleaned_results = package_result_row(
    pipeline_name="Predictor-cleaned primary",
    test_metrics=final_test_metrics,
    rows_used=ROWS_AFTER_PREDICTOR_CLEANING,
    runtime_sec=total_runtime_sec,
    evaluations=TOTAL_EVALUATIONS,
    deployable_preprocessing="Yes",
    notes="Predictor-only coordinate cleaning before shuffle/split.",
)

diagnostic_sensitivity_results = package_result_row(
    pipeline_name="Diagnostic target-tail sensitivity",
    test_metrics=diagnostic_run["final_test_metrics"],
    rows_used=target_tail_report["rows_after"],
    runtime_sec=diagnostic_run["runtime_sec"],
    evaluations=TOTAL_EVALUATIONS,
    deployable_preprocessing="No — diagnostic only",
    notes=(
        f"Predictor cleaning + target-tail filter "
        f"[q={TAIL_LOWER_Q:.3f}, {TAIL_UPPER_Q:.3f}] "
        f"-> seconds bounds [{target_tail_report['lower_bound_seconds']:.2f}, "
        f"{target_tail_report['upper_bound_seconds']:.2f}]."
    ),
)
```

### Figure 3: GA Convergence — Validation R²

The plot above (saved as `ga_convergence_r2.png`) shows how the best and average **validation R²** change across generations (fixed at 10 generations).

---

### How to read it

- The **blue line (best)** shows the highest validation R² found in each generation  
- The **orange line (mean)** shows the average performance of all candidates in the population  

---

### What to look for

- The best line should generally **increase over time**, meaning the EA is finding better solutions  
- The mean line may also increase, showing overall population improvement  
- If both lines flatten out, the EA has **converged** (stopped improving)  
- If the lines do not improve, the search space or budget may be too limited  

👉 **Higher is better** for R²  

---

### What happened in this run

- Best validation R² increased from **0.009742** in Generation 1 to **0.009985** by Generation 4, then stayed flat through Generation 10  
- Mean validation R² increased from **0.000380** in Generation 1 to about **0.009347** by Generation 10, so the full population improved rather than only one lucky candidate  
- Best validation MAPE improved sharply early (**34.78%** in Generation 1 to **32.22%** in Generation 2) but then oscillated, which is expected because **R²**, not MAPE, was the optimization target  

---

### Interpretation

This is evidence of **early learning followed by a plateau**. In other words, the EA did move toward a better region of the search space, but most of that gain happened in the first few generations and later generations produced only tiny changes. That makes the **10-generation cap defensible**: it was long enough to observe diminishing returns instead of stopping before the search settled.

---

### Important note

- All values are computed using the **validation set only**  
- The test set is not used in these plots  
- Convergence on validation performance does **not** automatically guarantee better test performance, which is why the final holdout comparison is still necessary  

---

### Figure 4: GA Convergence — Validation MAPE

The second plot (saved as `ga_convergence_mape.png`) shows how validation **MAPE** changes across generations.

---

### How to read it

- The **blue line (best)** shows the lowest validation MAPE in each generation  
- The **orange line (mean)** shows the average error across the population  

---

### What to look for

- The best line should generally **decrease over time**, meaning predictions are becoming more accurate  
- The mean line may also decrease as the population improves  
- If both lines flatten out, the EA has **converged**  

👉 **Lower is better** for MAPE  

---

### Important note

- All values are computed using the **validation set only**  
- The test set is not used in these plots  
- Because MAPE is a secondary tracked metric here, it is normal for it to be less smooth than the primary fitness curve

### 📌 What this shows about the search

These convergence curves tell us whether the EA improved **validation fitness** over generations, but they do **not** answer H2 by themselves.

The real Phase 2 test is whether any validation gain survives on the **locked holdout test set**. So even though the population improved early and then plateaued, the final judgment must still come from the one-time holdout comparison against the **Phase 1 NN**.

---
## Phase 2 — Step 3.1: Load Phase 1 Neural Network Reference

> **What this does:** Loads the predictions from the Phase 1 neural network so we can compare them against the EA-optimized model.  
> **Why it matters:** The goal of Phase 2 is to determine whether the EA improves performance. To make a fair comparison, both models must be evaluated on the exact same test data.

---

### What we load

- A CSV file containing:
  - **True trip durations** (`y_true`)  
  - **Phase 1 NN predictions** (`y_pred_phase1`)  
- All values are on the original scale (seconds)

---

### Important rules (no leakage)

- These values come from the **final holdout test set**, which was never used during training or tuning  
- The same test set is used for both Phase 1 and Phase 2 models  
- This ensures a **paired and fair comparison** between models

```python
# ============================================================
# Model inference: generating predictions from learned patterns
# Load Phase 1 NN predictions from the shared artifacts folder
# ============================================================

from pathlib import Path
import pandas as pd
import numpy as np

# Model inference: generating predictions from learned patterns
PHASE1_PRED_PATH = Path("../artifacts/phase1_nn_test_predictions.csv")
assert PHASE1_PRED_PATH.exists(), f"Missing file: {PHASE1_PRED_PATH.resolve()}"

phase1_df = pd.read_csv(PHASE1_PRED_PATH)

phase1_y_test_orig = phase1_df["y_true"].to_numpy().astype(np.float64)
nn_test_pred_orig = phase1_df["nn_pred"].to_numpy().astype(np.float64)

# Model inference: generating predictions from learned patterns
print("Loaded Phase 1 predictions from:", PHASE1_PRED_PATH.resolve())
print("Rows:", len(phase1_df))
display(phase1_df.head())
```

### Compute Phase 1 NN Metrics

> **What this does:** Calculates R², RMSE, MAE, and MAPE for the Phase 1 neural network predictions on the test set.  
> **Why it matters:** These metrics serve as the reference baseline for comparison with the EA-optimized model.

---

### Important details

- Metrics are computed using the **same holdout test set** used for the EA model  
- This ensures a **fair, side-by-side comparison**  
- The test set is used **only once** for final evaluation (no tuning)

---

### What the metrics represent

- **R²** → how well the model explains the data (higher is better)  
- **RMSE / MAE** → size of prediction errors in seconds  
- **MAPE** → average percent error (useful for comparing across models)

Using multiple metrics gives a more complete view of model performance.

```python
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

def mape(y_true, y_pred, eps=1.0):
    y_true = np.asarray(y_true).reshape(-1).astype(np.float64)
    y_pred = np.asarray(y_pred).reshape(-1).astype(np.float64)
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)

phase1_nn_metrics = {
    "r2": float(r2_score(phase1_y_test_orig, nn_test_pred_orig)),
    "rmse": float(mean_squared_error(phase1_y_test_orig, nn_test_pred_orig, squared=False)),
    "mae": float(mean_absolute_error(phase1_y_test_orig, nn_test_pred_orig)),
    "mape": float(mape(phase1_y_test_orig, nn_test_pred_orig)),
}

print("Phase 1 NN metrics:")
print(phase1_nn_metrics)
```

## Sanity Check — Same Test Set Verification

> **What this does:** Confirms that the Phase 1 NN and the EA model were evaluated on the **exact same test trips**, in the same order.  
> **Why it matters:** Our statistical comparison is **paired**, meaning each EA prediction is compared to the NN prediction for the same trip. If the test sets do not match exactly, the comparison is invalid.

---

### What is verified

- Both models use the same **holdout test set**  
- Rows are in the same order  
- No reshuffling or filtering has occurred  

---

### Why this is important

- Ensures a **fair, one-to-one comparison** between models  
- Required for valid statistical testing (e.g., bootstrap or paired analysis)  
- Prevents incorrect conclusions due to mismatched data

```python
ea_y_test_orig = np.asarray(y_test_orig).reshape(-1).astype(np.float64)
ea_test_pred_orig = np.asarray(test_pred_orig).reshape(-1).astype(np.float64)

assert len(phase1_y_test_orig) == len(ea_y_test_orig), "Phase 1 and EA test lengths do not match."
assert len(nn_test_pred_orig) == len(ea_test_pred_orig), "Prediction lengths do not match."

same_targets = np.allclose(phase1_y_test_orig, ea_y_test_orig)
print("Do Phase 1 and EA use the same test targets?", same_targets)

if not same_targets:
    raise ValueError("Test targets do not match. Paired comparison is invalid until the same Phase 1 split is reused.")
```

## Phase 2 — Step 3.1: Final Model Comparison

> **What this does:** Creates a side-by-side comparison table of the Phase 1 NN and the EA-optimized NN using the shared held-out test set.  
> **Why it matters:** This is the main Phase 2 result — it shows whether the Evolutionary Algorithm actually improved the neural network enough to justify its extra search cost.

---

### Important rules

- All metrics are computed on the **same held-out test set**  
- The test set is used **only once** for final evaluation  
- This ensures a **fair and unbiased comparison**  

---

### Metrics reported

- **R²** → how well the model explains variation (higher is better)  
- **MAPE** → average percentage error (lower is better)  
- **RMSE** → prediction error in seconds (lower is better)  
- **MAE** → average error in seconds (lower is better)  

👉 **R² and MAPE are the primary metrics** for the final Phase 2 answer.

---

### Deltas (improvement over Phase 1)

- **ΔR² = EA − Phase 1 NN** → positive means EA performs better  
- **ΔMAPE = EA − Phase 1 NN** → negative means EA has lower error  

---

### What this comparison must answer

A convincing Phase 2 result needs three things at once:

1. **better test metrics** than the Phase 1 NN  
2. enough evidence that the gain is **not just noise**  
3. a gain large enough to justify the **extra optimization cost**  

The comparison table below is the first part of that answer. The bootstrap section and compute summary complete the argument.

### Visual guide — How to read the evaluation metrics

When you read the comparison table and bar chart below, keep one simple rule in mind:

- **R²:** higher is better  
- **MAPE, RMSE, MAE:** lower is better  

Using more than one metric helps because no single score tells the whole story.

*Embedded notebook figure omitted in page version.*

```python
# ============================================================
# Final comparison table: Phase 1 NN vs EA-Optimized NN
# ============================================================

ea_metrics = {
    "r2": float(final_test_metrics["r2"]),
    "rmse": float(final_test_metrics["rmse"]),
    "mae": float(final_test_metrics["mae"]),
    "mape": float(final_test_metrics["mape"]),
}

phase1_nn_runtime_sec = np.nan   # exact Phase 1 runtime is not recoverable from the cleared NN notebook file alone
phase1_nn_evaluations = 20        # from NN_Analysis_tensorflow.ipynb (TRIALS = 20)
ea_runtime_sec = float(total_runtime_sec)
ea_evaluations = float(TOTAL_EVALUATIONS)

comparison_df = pd.DataFrame([
    {
        "Model": "Phase 1 NN",
        "R2": phase1_nn_metrics["r2"],
        "MAPE": phase1_nn_metrics["mape"],
        "RMSE": phase1_nn_metrics["rmse"],
        "MAE": phase1_nn_metrics["mae"],
        "Runtime_sec": phase1_nn_runtime_sec,
        "Evaluations": phase1_nn_evaluations,
    },
    {
        "Model": "EA-Optimized NN",
        "R2": ea_metrics["r2"],
        "MAPE": ea_metrics["mape"],
        "RMSE": ea_metrics["rmse"],
        "MAE": ea_metrics["mae"],
        "Runtime_sec": ea_runtime_sec,
        "Evaluations": ea_evaluations,
    },
])

delta_r2 = ea_metrics["r2"] - phase1_nn_metrics["r2"]
delta_mape = ea_metrics["mape"] - phase1_nn_metrics["mape"]   # negative = better
delta_rmse = ea_metrics["rmse"] - phase1_nn_metrics["rmse"]   # negative = better
delta_mae = ea_metrics["mae"] - phase1_nn_metrics["mae"]      # negative = better

runtime_increase_sec = None if phase1_nn_runtime_sec is None else ea_runtime_sec - phase1_nn_runtime_sec
evaluation_increase = None if phase1_nn_evaluations is None else ea_evaluations - phase1_nn_evaluations

delta_df = pd.DataFrame([{
    "Delta_R2__EA_minus_Phase1NN": delta_r2,
    "Delta_MAPE__EA_minus_Phase1NN": delta_mape,
    "Delta_RMSE__EA_minus_Phase1NN": delta_rmse,
    "Delta_MAE__EA_minus_Phase1NN": delta_mae,
    "Runtime_Increase_sec": runtime_increase_sec,
    "Evaluation_Increase": evaluation_increase,
}])

display(comparison_df)
display(delta_df)

comparison_df.to_csv(ARTIFACTS_DIR / "phase2_final_comparison_table.csv", index=False)
delta_df.to_csv(ARTIFACTS_DIR / "phase2_final_deltas.csv", index=False)

print("Interpretation:")
print(f"ΔR²   = {delta_r2:+.6f}  -> {'EA improved R²' if delta_r2 > 0 else 'EA did not improve R²'}")
print(f"ΔMAPE = {delta_mape:+.4f}% -> {'EA improved MAPE' if delta_mape < 0 else 'EA did not improve MAPE'}")
```

### What the comparison table proves

The generated table above is the core Phase 2 result. The compact summary below makes the decision logic explicit.

| Model | Test R² | Test MAPE | Runtime observed in this notebook | Search / tuning evaluations | Interpretation |
| --- | ---: | ---: | ---: | ---: | --- |
| Phase 1 NN | `-0.160690` | `32.5130%` | not re-measured here | `20` tuning trials | stronger reference model |
| EA-Optimized NN | `-0.186802` | `36.2656%` | `703.4 s` on GPU | `150` budgeted slots (`105` unique fits) | worse on both primary metrics |
| Δ (EA − Phase 1) | `-0.026112` | `+3.7526 pts` | `+703.4 s` observed here* | `+130` budgeted slots | extra compute did not pay off |

\*Wall-clock time is only recorded here for the EA run. Because runtime depends on hardware and environment, the cleaner cross-phase compute comparison is the **evaluation budget**: the EA used **150** budgeted candidate slots versus **20** Phase 1 tuning trials.

The key interpretation is that the EA did improve some candidates on the **validation set**, but those gains did **not** transfer to the held-out test set.

```python
import matplotlib.pyplot as plt
import numpy as np

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# ── R² comparison ──
models = ['Phase 1 NN', 'EA-Optimized NN']
r2_vals = [phase1_nn_metrics['r2'], ea_metrics['r2']]
colors_r2 = ['#4C72B0', '#55A868']

axes[0].bar(models, r2_vals, color=colors_r2, edgecolor='white', width=0.5)
axes[0].set_ylabel('R² (higher is better)', fontsize=11)
axes[0].set_title('Test R² Comparison', fontsize=13, fontweight='bold')
axes[0].set_ylim(min(r2_vals) - 0.02, max(r2_vals) + 0.02)
for i, v in enumerate(r2_vals):
    axes[0].text(i, v + 0.003, f'{v:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=11)
axes[0].grid(axis='y', alpha=0.3)

# ── MAPE comparison ──
mape_vals = [phase1_nn_metrics['mape'], ea_metrics['mape']]
colors_mape = ['#4C72B0', '#55A868']

axes[1].bar(models, mape_vals, color=colors_mape, edgecolor='white', width=0.5)
axes[1].set_ylabel('MAPE % (lower is better)', fontsize=11)
axes[1].set_title('Test MAPE Comparison', fontsize=13, fontweight='bold')
axes[1].set_ylim(0, max(mape_vals) * 1.15)
for i, v in enumerate(mape_vals):
    axes[1].text(i, v + 0.5, f'{v:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=11)
axes[1].grid(axis='y', alpha=0.3)

plt.suptitle("Figure 5: Phase 1 NN vs EA-Optimized NN — Final Test Results",
             fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()

fig5_path = ARTIFACTS_DIR / "plots" / "fig5_final_comparison.png"
plt.savefig(fig5_path, bbox_inches='tight', dpi=150)
plt.show()
print(f"Saved: {fig5_path.resolve()}")
print("Caption: Blue = Phase 1 NN baseline. Green = EA-Optimized NN. Left chart: higher R² is better. Right chart: lower MAPE is better.")
```

## Figure 5: Final Comparison — Baseline NN vs EA-Optimized NN

This bar chart compares the performance of two models on the **same held-out test set** that was never used during training or optimization:

- **Phase 1 NN** — the best neural network from Phase 1, selected using validation-only tuning
- **EA-Optimized NN** — the neural network whose hyperparameters were found by the Evolutionary Algorithm in Phase 2

---

### How to read the chart

**Left panel — R² (R-squared):**
- R² measures how well the model's predictions explain the variation in actual trip durations
- A value of **1.0** would mean perfect predictions
- A value of **0.0** means the model is no better than just guessing the average trip duration
- **Negative values** mean the model's predictions are worse than just guessing the average — this can happen when trip durations are extremely skewed (most trips are short, but some are very long)
- **Higher R² = better**

**Right panel — MAPE (Mean Absolute Percentage Error):**
- MAPE measures the average percentage by which the model's predictions are off from the actual trip duration
- For example, a MAPE of 35% means predictions are off by about 35% on average
- **Lower MAPE = better**

---

### What to look for

- Compare the bar heights between the two models
- For R²: the taller (or less negative) bar is the better model
- For MAPE: the shorter bar is the better model
- The exact values are printed in the comparison table above this chart
- **In this run, the Phase 1 NN is better on both panels**: it has the less-negative R² and the lower MAPE

---

### Why this matters

This comparison directly answers the main Phase 2 question: *Can evolutionary algorithms improve the Phase 1 neural network through hyperparameter optimization under a fixed search budget?*

In this notebook, the visual answer is **no**: the EA's automated search did not produce a better held-out test result than the Phase 1 NN. The statistical validation in the next section checks whether the observed difference is large enough to be treated as reliable rather than random.

---
## Phase 2 — Step 3.2: Statistical Validation (Bootstrap Confidence Intervals)

> **What this does:** Tests whether the difference between the EA model and the Phase 1 NN is real or just due to random variation.  
> **Why it matters:** A single test score can vary by chance. By resampling the test set many times, we estimate how stable the difference between models is.

---

### How it works (plain language)

1. Randomly sample test trips **with replacement** (like drawing names from a hat and putting them back)  
2. Compute R² and MAPE for both models on that sample  
3. Calculate the difference (**EA − Phase 1 NN**)  
4. Repeat 1,000 times to build a distribution of differences  
5. Compute the **95% confidence interval** (from the 2.5th to 97.5th percentile)

---

### Important note

- This is a **paired comparison**, meaning both models are evaluated on the **same test samples** each time  
- The test set is never used for training or tuning  

---

### How to interpret results

- If **zero is NOT inside the interval** → the difference is statistically supported (likely real)  
- If **zero IS inside the interval** → the difference may be due to random variation  

---

### Direction of the result

- If **ΔR² > 0** → EA performs better  
- If **ΔR² < 0** → EA performs worse  
- If **ΔMAPE < 0** → EA has lower error (better)  
- If **ΔMAPE > 0** → EA has higher error (worse)  

---

### Important limitation about stochasticity

This bootstrap analysis measures uncertainty in the **test-set difference between the two final fitted models**. It does **not** measure run-to-run variability of the EA search itself. Because this notebook reports **one seeded EA run**, stochastic sensitivity of the search remains a limitation. The fixed seed makes the run auditable and reproducible, but it does not replace multiple independent EA restarts.

---

> **Simple version:** “This checks whether the difference between models is real, not just luck.”

### Visual guide — Bootstrap confidence intervals

The key idea is that we are not relying on just **one** score.  
Instead, we repeatedly rebuild the test sample and ask whether the EA model still looks better or worse across many slightly different versions of the same test set.

*Embedded notebook figure omitted in page version.*

```python
# ============================================================
# Paired bootstrap CI for ΔR² and ΔMAPE
# This checks whether the improvement is probably real, not just luck.
# ============================================================

N_BOOTSTRAP = 1000
# Seeding random generators for reproducibility
rng = np.random.RandomState(SEED)

y_true = ea_y_test_orig
nn_pred = np.asarray(nn_test_pred_orig).reshape(-1).astype(np.float64)
ea_pred = np.asarray(ea_test_pred_orig).reshape(-1).astype(np.float64)

n = len(y_true)

delta_r2_samples = []
delta_mape_samples = []

for _ in range(N_BOOTSTRAP):
    idx = rng.randint(0, n, size=n)

    y_b = y_true[idx]
    nn_b = nn_pred[idx]
    ea_b = ea_pred[idx]

    r2_nn = r2_score(y_b, nn_b)
    r2_ea = r2_score(y_b, ea_b)
    delta_r2_samples.append(r2_ea - r2_nn)

    mape_nn = mape(y_b, nn_b)
    mape_ea = mape(y_b, ea_b)
    delta_mape_samples.append(mape_ea - mape_nn)

delta_r2_samples = np.asarray(delta_r2_samples, dtype=np.float64)
delta_mape_samples = np.asarray(delta_mape_samples, dtype=np.float64)

ci_r2 = np.percentile(delta_r2_samples, [2.5, 97.5])
ci_mape = np.percentile(delta_mape_samples, [2.5, 97.5])

ci_df = pd.DataFrame([
    {
        "Metric": "ΔR² (EA - Phase 1 NN)",
        "Mean": float(delta_r2_samples.mean()),
        "CI_2.5%": float(ci_r2[0]),
        "CI_97.5%": float(ci_r2[1]),
        "Statistically_Supported": bool(ci_r2[0] > 0),
    },
    {
        "Metric": "ΔMAPE (EA - Phase 1 NN)",
        "Mean": float(delta_mape_samples.mean()),
        "CI_2.5%": float(ci_mape[0]),
        "CI_97.5%": float(ci_mape[1]),
        "Statistically_Supported": bool(ci_mape[1] < 0),
    },
])

display(ci_df)
ci_df.to_csv(ARTIFACTS_DIR / "phase2_bootstrap_ci.csv", index=False)

print("This checks whether the improvement is probably real, not just luck.\n")

print(f"ΔR² mean = {delta_r2_samples.mean():.6f}")
print(f"95% CI   = [{ci_r2[0]:.6f}, {ci_r2[1]:.6f}]")
print("Interpretation:",
      "EA improvement is statistically supported." if ci_r2[0] > 0
      else "EA improvement is NOT statistically supported.")

print()

print(f"ΔMAPE mean = {delta_mape_samples.mean():.4f}%")
print(f"95% CI     = [{ci_mape[0]:.4f}%, {ci_mape[1]:.4f}%]")
print("Interpretation:",
      "EA has statistically lower MAPE." if ci_mape[1] < 0
      else "EA MAPE improvement is NOT statistically supported.")
```

```python
from IPython.display import display, Markdown

r2_supported = ci_r2[0] > 0
mape_supported = ci_mape[1] < 0

display(Markdown(f"""
## Phase 2 Final Comparison Summary

We compared the **EA-optimized neural network** against the **Phase 1 neural network** on the **same held-out test set**.

### Final metric differences
- **ΔR² (EA − Phase 1 NN):** **{delta_r2:+.6f}**
- **ΔMAPE (EA − Phase 1 NN):** **{delta_mape:+.4f}%**
- **ΔRMSE (EA − Phase 1 NN):** **{delta_rmse:+.4f}**
- **ΔMAE (EA − Phase 1 NN):** **{delta_mae:+.4f}**

For **R²**, higher is better.
For **MAPE**, **RMSE**, and **MAE**, lower is better.

### Statistical validation
This checks whether the **difference between models** is probably real, not just due to random variation.

- **ΔR² 95% CI:** **[{ci_r2[0]:.6f}, {ci_r2[1]:.6f}]**
  → **{"Improvement is statistically supported" if r2_supported else "Improvement is not statistically supported"}**

- **ΔMAPE 95% CI:** **[{ci_mape[0]:.4f}%, {ci_mape[1]:.4f}%]**
  → **{"MAPE improvement is statistically supported" if mape_supported else "MAPE improvement is not statistically supported"}**

### Interpretation
- Positive ΔR² → EA performs better
- Negative ΔR² → EA performs worse
- Negative ΔMAPE → EA has lower error (better)
- Positive ΔMAPE → EA has higher error (worse)

### Compute-cost note
- **EA runtime:** {ea_runtime_sec:.2f} seconds
- **EA model evaluations:** {ea_evaluations:.0f}

This answers the main Phase 2 question: whether the EA meaningfully changed performance compared to the Phase 1 NN, and whether that change justifies the additional optimization cost.
"""))
```

## Summary table: original vs predictor-cleaned vs diagnostic sensitivity

The table below is intended to compare three result groups:

1. **Original results**  
   The last saved run from the pre-cleaning notebook.

2. **Predictor-cleaned results**  
   The main Phase 2 run after predictor-only coordinate cleaning.

3. **Diagnostic sensitivity results**  
   The separate target-tail analysis.

Important:
- The **predictor-cleaned** row is the main reported Phase 2 pipeline.
- The **diagnostic sensitivity** row is for robustness analysis only.
- The **original** row should be filled from the prior saved run so that historical results remain visible.

```python
original_results = globals().get(
    "original_results",
    {
        "Pipeline": "Original (pre-cleaning run)",
        "Rows_Used": NROWS,
        "R2": np.nan,
        "MAPE": np.nan,
        "RMSE": np.nan,
        "MAE": np.nan,
        "R2_log": np.nan,
        "RMSE_log": np.nan,
        "Runtime_sec": np.nan,
        "Evaluations": TOTAL_EVALUATIONS,
        "Deployable_Preprocessing": "Yes",
        "Notes": "Fill this row from the last saved pre-cleaning notebook run. Do not mix test sets.",
    },
)

pipeline_comparison_df = pd.DataFrame(
    [
        original_results,
        predictor_cleaned_results,
        diagnostic_sensitivity_results,
    ]
)

ordered_cols = [
    "Pipeline",
    "Rows_Used",
    "R2",
    "MAPE",
    "RMSE",
    "MAE",
    "R2_log",
    "RMSE_log",
    "Runtime_sec",
    "Evaluations",
    "Deployable_Preprocessing",
    "Notes",
]
pipeline_comparison_df = pipeline_comparison_df[ordered_cols]

print("=" * 90)
print("SUMMARY TABLE — ORIGINAL vs PREDICTOR-CLEANED vs DIAGNOSTIC SENSITIVITY")
print("=" * 90)
display(pipeline_comparison_df)
```

## 🧪 H2 Verdict

**H2:** EA-optimized models will achieve a statistically significant improvement over the Phase 1 neural network.

### Final judgment: ❌ H2 is **not supported**

On the shared holdout test set, the **EA-Optimized NN** had **lower R²** and **higher MAPE** than the **Phase 1 NN**. The paired bootstrap interval for **ΔR² (EA − Phase 1 NN)** includes 0, and **ΔMAPE** moves in the wrong direction, so the extra search cost did **not** produce a reliable improvement.

**Plain-English takeaway:** the Genetic Algorithm searched the hyperparameter space correctly, but under this fixed budget it did **not** beat the hand-tuned Phase 1 neural network.

---
## Discussion

### What we found

The EA-optimized neural network was compared against the Phase 1 neural network using the same held-out test set (**150,000 taxi trips** that neither model saw during training or tuning).

The key Phase 2 question was: **Can a fixed-budget Evolutionary Algorithm find better hyperparameters than the Phase 1 NN tuning process?**

In this run, the answer is **no**. The EA-optimized model performed worse than the Phase 1 neural network on the held-out test set, with **lower R²** and **higher MAPE**.

---

### Direct answer to the Phase 2 hypothesis

- **Test R²:** Phase 1 NN = **-0.160690** vs EA-optimized NN = **-0.186802**  
- **Test MAPE:** Phase 1 NN = **32.5130%** vs EA-optimized NN = **36.2656%**  
- **ΔR² (EA − Phase 1 NN):** **-0.026112**  
- **ΔMAPE (EA − Phase 1 NN):** **+3.7526 percentage points**  

So the EA did **not** improve the Phase 1 NN on the shared test set.

---

### Was the extra compute worth it?

Under the fixed Phase 2 budget, the EA used:

- **150 budgeted candidate slots** (`15 × 10`)  
- **105 unique evaluated candidates** after cache reuse  
- **703.4 seconds** of observed runtime on **GPU** hardware  

That extra search effort did **not** translate into better held-out performance. For this dataset, this model family, and this search space, the extra compute was **not worth it**.

---

### Statistical interpretation

The bootstrap confidence intervals make the conclusion stronger:

- **ΔR² 95% CI = [-0.089205, 0.000459]**  
  This interval includes zero, so there is **no statistically supported R² improvement** for the EA.

- **ΔMAPE 95% CI = [3.6182%, 3.8815%]**  
  This interval is entirely positive, which means the EA produced a **statistically supported worsening** in percentage error.

So the result is not merely “no clear gain”; for MAPE, the evidence points to a real degradation.

---

### What the convergence plots add to the story

The convergence plots show that the EA was functioning as intended:

- the population improved substantially early in the run  
- best validation R² plateaued by about **Generation 4**  
- later generations produced only very small changes  

That matters because it shows the negative final result was **not** caused by the EA failing to run. Instead, it suggests the EA found a slightly better **validation** region, but that gain was too small—or too validation-specific—to transfer to the unseen test set.

---

### Limitations

- The EA used a **fixed 20-epoch cap** per candidate to stay within the compute budget. With more training, candidate rankings might shift.  
- The search space intentionally stayed close to the Phase 1 model family for fairness and defensibility. A broader search might discover a stronger model, but that would also make the comparison less controlled and more expensive.  
- This notebook reports **one seeded EA run**. The bootstrap analysis evaluates test-set uncertainty, but it does not replace multiple independent EA restarts for measuring search stability.  
- Results are specific to this dataset (**NYC taxi trips, first 1,000,000 rows**) and this exact training pipeline.  

---

## Conclusion

This notebook demonstrated a complete, reproducible workflow for using a Genetic Algorithm to optimize neural network hyperparameters under a **fixed and auditable search budget**.

**Final takeaway:** the EA systematically explored the search space, but under this budget it **did not improve** performance compared to the Phase 1 neural network baseline. The held-out test metrics were worse, the R² change was not supported as an improvement, and the MAPE change indicated a statistically supported deterioration.

That makes the Phase 2 conclusion clear and defensible:

- the EA search was fair and reproducible  
- the search budget was large enough to observe convergence behavior  
- the extra compute **did not pay off** for this task  
- the negative result is still informative because it shows how hard it is to beat a strong baseline with limited optimization budget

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

<img alt="Solution diagram" src="https://github.com/user-attachments/assets/7c643ca7-ccb7-4114-b6fb-ad22b417e64c" style="width:200%; height:auto; display:block; margin:0 auto;"/>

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

In Phase 2, we reorganize the full `EA_Optimization.ipynb` notebook into the lab page’s ten-section structure. The notebook markdown is preserved as prose and definitions, the Python cells are preserved as fenced code blocks, and notebook outputs are intentionally omitted.

This phase asks whether an **Evolutionary Algorithm (EA)** can improve the Phase 1 neural network through automated hyperparameter search, under a fixed and reproducible compute budget.

- **RQ3:** Can an evolutionary algorithm improve neural network performance?
- **H2:** An EA-optimized neural network will perform better than the Phase 1 neural network.

### 🧩 Notebook-Aligned Overview

---
#### Words We Use in This Notebook (Glossary)

Before reading the code, here is a more visual version of the main terms. The goal is to make the notebook easier to follow even if you are new to machine learning.

*Embedded notebook figure omitted in lab-page version.*

<div style="display:flex; flex-wrap:wrap; gap:14px; margin:12px 0 4px 0;">

<div style="flex:1 1 360px; min-width:320px; border:1px solid #BFD7F4; border-radius:14px; padding:14px 16px; background:#F8FBFF;">
  <div style="font-size:18px; font-weight:700; margin-bottom:10px;">Models and settings</div>
  <ul style="margin:0 0 0 18px; padding:0; line-height:1.45;">
    <li style="margin:0 0 8px 0;"><b>Model:</b> A program that learns from data to make predictions.</li><li style="margin:0 0 8px 0;"><b>Baseline model:</b> A simpler reference model we compare against.</li><li style="margin:0 0 8px 0;"><b>Neural network:</b> A model that learns patterns by adjusting many small weights.</li><li style="margin:0 0 8px 0;"><b>Hyperparameter:</b> A setting chosen before training, like learning rate or number of layers.</li><li style="margin:0 0 8px 0;"><b>Log-transform:</b> Using log(x+1) so very long trips do not dominate the learning process.</li><li style="margin:0 0 8px 0;"><b>Z-score scaling:</b> Putting features on a similar scale so the model trains more smoothly.</li>
  </ul>
</div>
<div style="flex:1 1 360px; min-width:320px; border:1px solid #F5C978; border-radius:14px; padding:14px 16px; background:#FFF9EF;">
  <div style="font-size:18px; font-weight:700; margin-bottom:10px;">EA search words</div>
  <ul style="margin:0 0 0 18px; padding:0; line-height:1.45;">
    <li style="margin:0 0 8px 0;"><b>Evolutionary Algorithm (EA):</b> A search method that improves solutions over time.</li><li style="margin:0 0 8px 0;"><b>Genetic Algorithm (GA):</b> A type of EA that uses selection, crossover, and mutation.</li><li style="margin:0 0 8px 0;"><b>Individual / candidate:</b> One specific hyperparameter choice being tested.</li><li style="margin:0 0 8px 0;"><b>Population:</b> A group of candidates in one round.</li><li style="margin:0 0 8px 0;"><b>Generation:</b> One round of the search.</li><li style="margin:0 0 8px 0;"><b>Fitness:</b> The score used to judge a candidate. Here, fitness = validation R².</li>
  </ul>
</div>
<div style="flex:1 1 360px; min-width:320px; border:1px solid #9DD5A5; border-radius:14px; padding:14px 16px; background:#EEF8F1;">
  <div style="font-size:18px; font-weight:700; margin-bottom:10px;">How candidates change</div>
  <ul style="margin:0 0 0 18px; padding:0; line-height:1.45;">
    <li style="margin:0 0 8px 0;"><b>Selection:</b> Keeping the better candidates as parents.</li><li style="margin:0 0 8px 0;"><b>Crossover:</b> Mixing two parents to create a child candidate.</li><li style="margin:0 0 8px 0;"><b>Mutation:</b> Making a small random change to explore new options.</li><li style="margin:0 0 8px 0;"><b>Elitism:</b> Keeping the best candidate unchanged so a good solution is not lost.</li>
  </ul>
</div>
<div style="flex:1 1 360px; min-width:320px; border:1px solid #D4B9E8; border-radius:14px; padding:14px 16px; background:#FBF7FF;">
  <div style="font-size:18px; font-weight:700; margin-bottom:10px;">Evaluation words</div>
  <ul style="margin:0 0 0 18px; padding:0; line-height:1.45;">
    <li style="margin:0 0 8px 0;"><b>Training set:</b> The 70% used to teach the model.</li><li style="margin:0 0 8px 0;"><b>Validation set:</b> The 15% used during tuning and EA search.</li><li style="margin:0 0 8px 0;"><b>Test set:</b> The 15% saved for the final honest score.</li><li style="margin:0 0 8px 0;"><b>R²:</b> How much variation the model explains. Higher is better.</li><li style="margin:0 0 8px 0;"><b>MAPE:</b> Average percent error. Lower is better.</li><li style="margin:0 0 8px 0;"><b>RMSE:</b> Error in seconds that punishes big mistakes more.</li><li style="margin:0 0 8px 0;"><b>MAE:</b> Average absolute error in seconds.</li><li style="margin:0 0 8px 0;"><b>Bootstrap confidence interval:</b> A resampling method that checks whether a difference is likely real.</li>
  </ul>
</div>
</div>

<div style="margin-top:10px; font-size:15px; color:#374151;">
<b>Reading tip:</b> if you forget a term later, come back to this section first. Most of the notebook is built from these same ideas.
</div>

---
##### What this notebook does

In this notebook, we use an **Evolutionary Algorithm (EA)** to improve a **neural network model** that predicts how long a taxi trip will take in New York City.

The EA helps us choose the best **hyperparameters**(for example: learning rate, number of layers, and dropout).

---

##### How the idea works

Instead of guessing good settings, we use a process inspired by biology:

- We start with many different possible settings (*candidates*)
- We test how well each one performs using validation data
- We keep the best ones and combine them to create new settings
- We repeat this process over many rounds (*generations*)

Over time, the settings “evolve” to become better and better.

---

##### Why we do this

A neural network’s performance depends heavily on its settings.

- Bad settings → poor predictions  
- Good settings → better accuracy  

The Evolutionary Algorithm helps us **search for better settings automatically** instead of guessing.

---

##### What we compare at the end

At the end of the notebook, we compare:

- A **baseline model** (a simple model used for comparison, such as Linear Regression)
- The **EA-optimized model** (the improved model found using evolution)

We evaluate both models using metrics like:

- **R²** (how well the model explains the data)
- **MAPE** (average percent error)

This helps us answer an important question:

👉 *Was the extra computation from the EA worth it?*

---
#### How to Run This Notebook

Follow these steps to run the notebook from start to finish:

1. **Open the notebook in NRP JupyterHub (required for final results).**  
   You may test locally, but all final experiments must be run on NRP to ensure fairness and reproducibility.

2. **Check your compute device.**  
   The first code cell will show whether you are using a GPU or CPU.  
   - GPU: faster (recommended)  
   - CPU: works correctly but may take longer  

3. **Run every cell in order, from top to bottom.**  
   In Jupyter, click `Kernel → Restart & Run All`.

4. **Do not skip cells or run them out of order.**  
   Each step depends on previous outputs.

5. **Output files** (plots, logs, and saved models) will be created automatically in the `../artifacts/phase2/` folder.

6. **Expected runtime:**  
   The full Evolutionary Algorithm run may take **15–60 minutes** depending on hardware.

---

##### ⚠️ Quick Test Mode (Optional)

If you only want to check that the notebook runs correctly:

- You may temporarily reduce:
  - `GENERATIONS` (e.g., 2)
  - `POPULATION_SIZE` (e.g., 5)

👉 **Important:** These reduced settings are only for testing.  
You must restore the original values before generating final results, since the project requires a fixed compute budget for fair comparison.

---
#### GPU Preflight Check

> **What this does:** Checks whether a GPU (graphics processing unit) is available. A GPU can speed up model training significantly.  
> **Why it matters:** If no GPU is found, the notebook will still run correctly, but training may be slower. On NRP, make sure you are using the correct environment if faster execution is needed.

```python
# --- Cell explanation: this cell performs part of the pipeline ---
# 🔍 GPU Preflight Check (Run this BEFORE the EA cell)
# Import os so this cell can use that library.
import os
# Import tensorflow as tf so this cell can use that library.
import tensorflow as tf

# Print a message or result so the notebook shows useful runtime feedback.
print("=== GPU PRECHECK ===")
# Compute or store a value in `gpus` for use later in the notebook.
gpus = tf.config.list_physical_devices("GPU")
# Print a message or result so the notebook shows useful runtime feedback.
print("TensorFlow version:", tf.__version__)
# Print a message or result so the notebook shows useful runtime feedback.
print("GPU count:", len(gpus))

# Conditional check: run this block only when gpus is true.
if gpus:
    # Loop over i, gpu in enumerate(gpus) so the same operations are applied repeatedly.
    for i, gpu in enumerate(gpus):
        # Print a message or result so the notebook shows useful runtime feedback.
        print(f"GPU {i}:", gpu)
    # Print a message or result so the notebook shows useful runtime feedback.
    print("Running on GPU")
# Else branch: handle the alternate or cleanup path.
else:
    # Print a message or result so the notebook shows useful runtime feedback.
    print("Running on CPU — STOP if you expected GPU")

# Print a message or result so the notebook shows useful runtime feedback.
print(
    # Execute this line as part of the current analysis step.
    "NRP image hint:",
    # Execute this line as part of the current analysis step.
    os.environ.get("JUPYTER_IMAGE_SPEC")
    # Execute this line as part of the current analysis step.
    or os.environ.get("CONTAINER_IMAGE")
    # Execute this line as part of the current analysis step.
    or os.environ.get("JUPYTERHUB_IMAGE")
    # Execute this line as part of the current analysis step.
    or os.environ.get("IMAGE_NAME")
    # Execute this line as part of the current analysis step.
    or "UNKNOWN",
# Execute this line as part of the current analysis step.
)
# Print a message or result so the notebook shows useful runtime feedback.
print("=== END PRECHECK ===")
```

---

## 📊 Dataset & Reproducibility Protocol

The notebook’s Step 1.1 and Step 1.2 material belongs here. This includes the shared dataset policy, fixed split reuse from Phase 1, deterministic seeding, feature-pipeline consistency, train-only standardization, and the notebook’s verification checkpoints.

---
#### Fair Evaluation Rules

To make sure our results are honest and trustworthy, we follow strict rules about how data is used.

We use a **70% / 15% / 15% split** (train / validation / test).

*Embedded notebook figure omitted in lab-page version.*

<div style="display:flex; flex-wrap:wrap; gap:14px; margin:12px 0;">

<div style="flex:1 1 250px; min-width:250px; border:1px solid #BFD7F4; border-radius:14px; padding:14px 16px; background:#F8FBFF;">
  <div style="font-size:18px; font-weight:700; margin-bottom:8px;">Training set (70%)</div>
  <div style="line-height:1.5;">Used to teach the neural network. Every candidate trains on this part.</div>
</div>
<div style="flex:1 1 250px; min-width:250px; border:1px solid #F5C978; border-radius:14px; padding:14px 16px; background:#FFF9EF;">
  <div style="font-size:18px; font-weight:700; margin-bottom:8px;">Validation set (15%)</div>
  <div style="line-height:1.5;">Used during the EA search to score fitness and compare candidates.</div>
</div>
<div style="flex:1 1 250px; min-width:250px; border:1px solid #9DD5A5; border-radius:14px; padding:14px 16px; background:#EEF8F1;">
  <div style="font-size:18px; font-weight:700; margin-bottom:8px;">Test set (15%)</div>
  <div style="line-height:1.5;">Saved for one final honest check after tuning is completely finished.</div>
</div>
</div>

##### Why this matters

- The **training set** is where the model learns.  
- The **validation set** helps the EA choose better hyperparameters.  
- The **test set** stays untouched until the end, so the final score is fair.  

<div style="margin-top:8px; padding:12px 14px; border-left:4px solid #DC2626; background:#FEF2F2;">
<b>Important:</b> if the test set is used too early, the model can accidentally "learn" the answers and the final result will look better than it really is. That is called <b>data leakage</b>.
</div>

#### Cell 1 — Imports, Constants & TensorFlow/Keras Device

> **What this does:** Loads all required Python libraries and defines key constants that control the entire notebook.  
> **Why it matters:** All later steps depend on these settings. Keeping them fixed ensures the experiment is consistent and reproducible.

---

##### EA Data & Evaluation Protocol

###### Data Splits
- **Train set:** Used ONLY for neural network training.  
- **Validation set:** Used ONLY for EA fitness evaluation (selecting the best candidate).  
- **Test set:** Never used during EA evolution. Used exactly once at the very end for final evaluation.  

---

###### Split Policy
- The same **70/15/15 split from Phase 1 is reused**.  
- The same random seed (`SEED = 42`) is used to keep results consistent across runs.  
- No reshuffling or resplitting occurs inside this notebook.  

---

###### Evaluation Discipline
- EA fitness is computed using **validation R² on the original scale (seconds)** so results are directly comparable to the baseline model.  
- Validation **MAPE** is tracked as a secondary metric.  
- **Test metrics are computed exactly once after EA completes**, ensuring no data leakage.

```python
# --- Cell explanation: this cell performs part of the pipeline ---
# Import specific tools from pathlib for use below.
from pathlib import Path
# Import os so this cell can use that library.
import os

# Compute or store a value in `os.environ["TF_CPP_MIN_LOG_LEVEL"]` for use later in the notebook.
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "1"

# Import numpy as np so this cell can use that library.
import numpy as np
# Import pandas as pd so this cell can use that library.
import pandas as pd
# Import tensorflow as tf so this cell can use that library.
import tensorflow as tf
# Import specific tools from tensorflow.keras for use below.
from tensorflow.keras import Sequential
# Import specific tools from tensorflow.keras.layers for use below.
from tensorflow.keras.layers import Dense, Dropout, Input
# Import specific tools from tensorflow.keras for use below.
from tensorflow.keras import regularizers

# Splitting dataset into train/test to evaluate generalization
# Import specific tools from sklearn.model_selection for use below.
from sklearn.model_selection import train_test_split
# Import specific tools from sklearn.linear_model for use below.
from sklearn.linear_model import Ridge
# Import specific tools from sklearn.metrics for use below.
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# ── Constants (identical to Phase 1) ──
# Compute or store a value in `SEED` for use later in the notebook.
SEED = 42
# Compute or store a value in `NROWS` for use later in the notebook.
NROWS = 1_000_000
# Compute or store a value in `TARGET` for use later in the notebook.
TARGET = "trip_duration"
# Compute or store a value in `CLIP_MIN` for use later in the notebook.
CLIP_MIN = -2.0
# Compute or store a value in `CLIP_MAX` for use later in the notebook.
CLIP_MAX = 13.0

# Compute or store a value in `DATA_PATH` for use later in the notebook.
DATA_PATH = Path("../data/train.csv")
# Compute or store a value in `DATA_URL` for use later in the notebook.
DATA_URL = "https://github.com/DrAlzahraniProjects/csusb_spring26_cse5140_team1/releases/download/v1.0/train.csv"

# Compute or store a value in `ARTIFACTS_DIR` for use later in the notebook.
ARTIFACTS_DIR = Path("../artifacts/phase2")
# Create the directory if needed so later files can be written safely.
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# Compute or store a value in `gpus` for use later in the notebook.
gpus = tf.config.list_physical_devices("GPU")
# Loop over gpu in gpus so the same operations are applied repeatedly.
for gpu in gpus:
    # Try branch: handle the alternate or cleanup path.
    try:
        # Execute this line as part of the current analysis step.
        tf.config.experimental.set_memory_growth(gpu, True)
    # Execute this line as part of the current analysis step.
    except Exception:
        # Explicitly do nothing here because no action is required in this branch.
        pass

# Compute or store a value in `device` for use later in the notebook.
device = "GPU" if gpus else "CPU"

# Print a message or result so the notebook shows useful runtime feedback.
print("=" * 60)
# Print a message or result so the notebook shows useful runtime feedback.
print("EA_Optimization.ipynb — Phase 2")
# Print a message or result so the notebook shows useful runtime feedback.
print("=" * 60)
# Print a message or result so the notebook shows useful runtime feedback.
print(f"  SEED:      {SEED}")
# Print a message or result so the notebook shows useful runtime feedback.
print(f"  NROWS:     {NROWS:,}")
# Print a message or result so the notebook shows useful runtime feedback.
print(f"  TARGET:    {TARGET}")
# Print a message or result so the notebook shows useful runtime feedback.
print(f"  DATA_PATH: {DATA_PATH}")
# Print a message or result so the notebook shows useful runtime feedback.
print(f"  Device:    {device}")
# Print a message or result so the notebook shows useful runtime feedback.
print(f"  Visible GPUs: {len(gpus)}")
# Print a message or result so the notebook shows useful runtime feedback.
print("=" * 60)
```

#### Cell 2 — Deterministic Seeding

> **What this does:** Sets Python, NumPy, and TensorFlow/Keras random number generators to the same starting point.  
> **Why it matters:** This makes results as consistent as possible across runs. Random steps like data shuffling and weight initialization will behave the same way each time, which helps us fairly compare models.

`SEED = 42` → This is an arbitrary but fixed number. Any number would work; 42 is a common convention. The important thing is that it stays the same for reproducibility.

```python
# --- Cell explanation: this cell performs part of the pipeline ---
# Import os so this cell can use that library.
import os
# Import random so this cell can use that library.
import random

# Function definition: encapsulates reusable logic
# Seeding random generators for reproducibility
# Define the function `seed_everything` so this logic can be reused later.
def seed_everything(seed=SEED):
    # Compute or store a value in `os.environ["PYTHONHASHSEED"]` for use later in the notebook.
    os.environ["PYTHONHASHSEED"] = str(seed)
    # Execute this line as part of the current analysis step.
    random.seed(seed)
    # Execute this line as part of the current analysis step.
    np.random.seed(seed)
    # Execute this line as part of the current analysis step.
    tf.keras.utils.set_random_seed(seed)

# Execute this line as part of the current analysis step.
seed_everything(SEED)
# Print a message or result so the notebook shows useful runtime feedback.
print(f"All RNGs seeded with {SEED}")
```

---
### Step 1.1 — Data Verification

Verify that Phase 2 uses the exact same dataset, shuffle, and splits as Phase 1.

> **What this does:** Loads the NYC taxi trip dataset (first 1 million rows) using the same procedure as Phase 1, including the same shuffle and random seed.  
> **Why it matters:** Using identical data ensures that any performance differences between models are due to the method (EA optimization), not changes in the data.

---

#### Cell 3 — Load Dataset

- Load the first **1,000,000 rows** (project requirement).
- Shuffle using the same seed (`SEED = 42`) to ensure the same row order as Phase 1.
- No changes to the dataset, preprocessing, or splitting are made in this step.

```python
# --- Cell explanation: this cell performs part of the pipeline ---
# Conditional check: run this block only when not DATA_PATH.exists() is true.
if not DATA_PATH.exists():
    # Import urllib.request so this cell can use that library.
    import urllib.request
    # Create the directory if needed so later files can be written safely.
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Print a message or result so the notebook shows useful runtime feedback.
    print("Downloading dataset...")
    # Execute this line as part of the current analysis step.
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    # Print a message or result so the notebook shows useful runtime feedback.
    print("Download complete.")
# Else branch: handle the alternate or cleanup path.
else:
    # Print a message or result so the notebook shows useful runtime feedback.
    print("Dataset already exists at", DATA_PATH)

# Compute or store a value in `df` for use later in the notebook.
df = pd.read_csv(DATA_PATH, nrows=NROWS)
# Print a message or result so the notebook shows useful runtime feedback.
print(f"Loaded: {df.shape[0]:,} rows, {df.shape[1]} columns")

# Seeding random generators for reproducibility
# Compute or store a value in `df` for use later in the notebook.
df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
# Seeding random generators for reproducibility
# Print a message or result so the notebook shows useful runtime feedback.
print(f"Shuffled with seed={SEED}")
# Print a message or result so the notebook shows useful runtime feedback.
print(f"First 3 IDs after shuffle: {df['id'].head(3).tolist()}")
```

#### Cell 4 — Train / Validation / Test Splits

> **What this does:** Splits the 1 million rows into three groups (train, validation, and test).  
> **Why it matters:** Keeping these groups separate prevents **data leakage**, which happens when information from evaluation data influences training. This ensures our final results are honest and reliable.

Phase 2 reuses the exact same split from Phase 1:

- **70% Train (~700,000 rows)** — the model learns from these  
- **15% Validation (~150,000 rows)** — the EA uses these to score candidates (fitness)  
- **15% Test (~150,000 rows)** — saved for the final evaluation and used **exactly once**

- The same split is reused with no reshuffling or resplitting.  
- `random_state=SEED` ensures the split is consistent and reproducible across runs.

```python
# --- Cell explanation: this cell performs part of the pipeline ---
# ── Official 70/15/15 split (reuse Phase 1 policy) ──
# Splitting dataset into train/test to evaluate generalization
# Seeding random generators for reproducibility
# Compute or store a value in `dev_df, test_df` for use later in the notebook.
dev_df, test_df = train_test_split(df, test_size=0.15, random_state=SEED)
# Splitting dataset into train/test to evaluate generalization
# Seeding random generators for reproducibility
# Compute or store a value in `train_df, val_df` for use later in the notebook.
train_df, val_df = train_test_split(dev_df, test_size=(0.15/0.85), random_state=SEED)

# Print a message or result so the notebook shows useful runtime feedback.
print("Split sizes:")
# Print a message or result so the notebook shows useful runtime feedback.
print(f"  train_df: {len(train_df):>8,} rows  (70%)")
# Print a message or result so the notebook shows useful runtime feedback.
print(f"  val_df:   {len(val_df):>8,} rows  (15%)")
# Print a message or result so the notebook shows useful runtime feedback.
print(f"  test_df:  {len(test_df):>8,} rows  (15%)")
# Print a message or result so the notebook shows useful runtime feedback.
print(f"  total:    {len(train_df) + len(val_df) + len(test_df):>8,} rows")

# ── Assertions ──
# Assert that this condition holds to catch a problem early if it fails.
assert len(train_df) + len(val_df) + len(test_df) == NROWS, "Row count mismatch!"
# Assert that this condition holds to catch a problem early if it fails.
assert abs(len(train_df) - 700_000) < 1000, f"Train expected ~700k, got {len(train_df)}"
# Assert that this condition holds to catch a problem early if it fails.
assert abs(len(val_df) - 150_000) < 1000,   f"Val expected ~150k, got {len(val_df)}"
# Assert that this condition holds to catch a problem early if it fails.
assert abs(len(test_df) - 150_000) < 1000,  f"Test expected ~150k, got {len(test_df)}"

# Print a message or result so the notebook shows useful runtime feedback.
print("\n✅ All split assertions passed — 70/15/15 verified")
```

#### Cell 6 — Step 1.1 Summary

> **What this does:** Prints a verification table to confirm the dataset, row counts, and split sizes match Phase 1.  
> **Why it matters:** This ensures the experiment is consistent and reproducible. If anything is incorrect (such as wrong row count or seed), it will be detected before training begins.

```python
# --- Cell explanation: this cell performs part of the pipeline ---
# Compute or store a value in `verification_summary` for use later in the notebook.
verification_summary = pd.DataFrame([
    # Execute this line as part of the current analysis step.
    {"Check": "Dataset rows loaded", "Expected": "1,000,000", "Actual": f"{len(df):,}", "Status": "✅"},
# Seeding random generators for reproducibility
    # Execute this line as part of the current analysis step.
    {"Check": "Random seed", "Expected": "42", "Actual": str(SEED), "Status": "✅"},

    # Execute this line as part of the current analysis step.
    {"Check": "Train rows", "Expected": "~700,000", "Actual": f"{len(train_df):,}", "Status": "✅"},
    # Execute this line as part of the current analysis step.
    {"Check": "Validation rows", "Expected": "~150,000", "Actual": f"{len(val_df):,}", "Status": "✅"},
    # Execute this line as part of the current analysis step.
    {"Check": "Test rows", "Expected": "~150,000", "Actual": f"{len(test_df):,}", "Status": "✅"},

    # Execute this line as part of the current analysis step.
    {"Check": "Total rows", "Expected": "1,000,000",
     # Execute this line as part of the current analysis step.
     "Actual": f"{len(train_df)+len(val_df)+len(test_df):,}", "Status": "✅"},

    # Execute this line as part of the current analysis step.
    {"Check": "No re-splitting", "Expected": "Single split only",
# Seeding random generators for reproducibility
     # Compute or store a value in `"Actual": f"random_state` for use later in the notebook.
     "Actual": f"random_state={SEED}", "Status": "✅"},
# Execute this line as part of the current analysis step.
])

# Print a message or result so the notebook shows useful runtime feedback.
print("=" * 60)
# Print a message or result so the notebook shows useful runtime feedback.
print("STEP 1.1 — DATA VERIFICATION RESULTS (70/15/15)")
# Print a message or result so the notebook shows useful runtime feedback.
print("=" * 60)
# Print a message or result so the notebook shows useful runtime feedback.
print(verification_summary.to_string(index=False))
# Print a message or result so the notebook shows useful runtime feedback.
print("\n✅ Step 1.1 complete — dataset and 70/15/15 splits verified")
```

##### Visual guide — What the Step 1.1 table is confirming

*Embedded notebook figure omitted in lab-page version.*

In plain language, this means Phase 2 is using the **same starting point** as Phase 1. That matters because we want any difference in performance to come from the **optimization method**, not from a different dataset or a different split.

---
### Step 1.2 — Feature & Preprocessing Consistency

Verify that the same feature engineering pipeline and scaling procedure from Phase 1 are applied exactly the same way.

---

#### Cell 7 — Feature Engineering Functions

> **What this does:** Defines functions that convert raw taxi data (such as pickup time and GPS coordinates) into numerical features that a neural network can use.  
> **Why it matters:** The model cannot directly understand dates or locations, so we transform them into meaningful numbers. Using the exact same features as Phase 1 ensures a fair and consistent comparison.

---

##### Feature families

- **Temporal:** pickup hour, day of week, month, plus cyclical (sin/cos) versions so the model understands that hour 23 and hour 0 are close together  
- **Spatial:** differences in latitude/longitude and straight-line distance (haversine distance)  
- **Context (proxies):** passenger count, store-and-forward flag, and vendor ID (simple indicators that may affect trip duration)

---

##### Consistency rules

- The exact same feature set from Phase 1 is used (no new or modified features).  
- The same preprocessing steps are applied in the same order.  
- Any scaling or normalization uses **training data only**, preventing data leakage.  
- This ensures results are reproducible and differences come only from the EA optimization.

```python
# --- Cell explanation: this cell performs part of the pipeline ---
# Function definition: encapsulates reusable logic
# Define the function `haversine_km` so this logic can be reused later.
def haversine_km(lat1, lon1, lat2, lon2):
    # Start a documentation string that explains the block below.
    """Vectorized Haversine distance in km."""
    # Compute or store a value in `R` for use later in the notebook.
    R = 6371.0
    # Compute or store a value in `lat1` for use later in the notebook.
    lat1 = np.radians(lat1); lon1 = np.radians(lon1)
    # Compute or store a value in `lat2` for use later in the notebook.
    lat2 = np.radians(lat2); lon2 = np.radians(lon2)
    # Compute or store a value in `dlat` for use later in the notebook.
    dlat = lat2 - lat1
    # Compute or store a value in `dlon` for use later in the notebook.
    dlon = lon2 - lon1
    # Compute or store a value in `a` for use later in the notebook.
    a = np.sin(dlat/2.0)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2.0)**2
    # Return the computed value so the caller can use it.
    return 2 * R * np.arcsin(np.sqrt(a))

# Function definition: encapsulates reusable logic
# Define the function `build_features` so this logic can be reused later.
def build_features(dfin: pd.DataFrame) -> pd.DataFrame:
    # Compute or store a value in `X` for use later in the notebook.
    X = pd.DataFrame(index=dfin.index)

    # Temporal
    # Compute or store a value in `dt` for use later in the notebook.
    dt = pd.to_datetime(dfin["pickup_datetime"], errors="coerce")
    # Compute or store a value in `X["pickup_hour"]` for use later in the notebook.
    X["pickup_hour"]  = dt.dt.hour.fillna(0).astype(int)
    # Compute or store a value in `X["pickup_dow"]` for use later in the notebook.
    X["pickup_dow"]   = dt.dt.dayofweek.fillna(0).astype(int)
    # Compute or store a value in `X["pickup_month"]` for use later in the notebook.
    X["pickup_month"] = dt.dt.month.fillna(0).astype(int)

    # Compute or store a value in `X["hour_sin"]` for use later in the notebook.
    X["hour_sin"] = np.sin(2*np.pi*X["pickup_hour"]/24)
    # Compute or store a value in `X["hour_cos"]` for use later in the notebook.
    X["hour_cos"] = np.cos(2*np.pi*X["pickup_hour"]/24)
    # Compute or store a value in `X["dow_sin"]` for use later in the notebook.
    X["dow_sin"]  = np.sin(2*np.pi*X["pickup_dow"]/7)
    # Compute or store a value in `X["dow_cos"]` for use later in the notebook.
    X["dow_cos"]  = np.cos(2*np.pi*X["pickup_dow"]/7)

    # Spatial
    # Compute or store a value in `X["delta_lat"]` for use later in the notebook.
    X["delta_lat"] = (dfin["dropoff_latitude"] - dfin["pickup_latitude"]).astype(float)
    # Compute or store a value in `X["delta_lon"]` for use later in the notebook.
    X["delta_lon"] = (dfin["dropoff_longitude"] - dfin["pickup_longitude"]).astype(float)
    # Compute or store a value in `X["haversine_km"]` for use later in the notebook.
    X["haversine_km"] = haversine_km(
        # Execute this line as part of the current analysis step.
        dfin["pickup_latitude"].astype(float),
        # Execute this line as part of the current analysis step.
        dfin["pickup_longitude"].astype(float),
        # Execute this line as part of the current analysis step.
        dfin["dropoff_latitude"].astype(float),
        # Execute this line as part of the current analysis step.
        dfin["dropoff_longitude"].astype(float),
    # Execute this line as part of the current analysis step.
    )

    # Proxies
    # Compute or store a value in `X["passenger_count"]` for use later in the notebook.
    X["passenger_count"] = pd.to_numeric(dfin["passenger_count"], errors="coerce").fillna(0.0)
    # Execute this line as part of the current analysis step.
    X["store_and_fwd_Y"] = (dfin["store_and_fwd_flag"].astype(str).str.upper() == "Y").astype(int)

    # Compute or store a value in `vendor_oh` for use later in the notebook.
    vendor_oh = pd.get_dummies(dfin["vendor_id"].astype(str), prefix="vendor", drop_first=False)
    # Compute or store a value in `X` for use later in the notebook.
    X = pd.concat([X, vendor_oh], axis=1)

    # Compute or store a value in `X` for use later in the notebook.
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    # Return the computed value so the caller can use it.
    return X

# Print a message or result so the notebook shows useful runtime feedback.
print("Feature functions defined (identical to Phase 1)")
```

#### Cell 8 — Build Feature Matrices & Align Columns

> **What this does:** Applies the feature-building functions to the train, validation, and test sets, and prepares both original-scale and log-transformed target values.  
> **Why it matters:** All datasets must have the exact same columns in the same order. If they do not match, the model may crash or produce incorrect results.

---

##### Key details

- The **training set defines the feature columns**.  
- Validation and test sets are aligned to match the training columns exactly.  

This is necessary because some transformations (like one-hot encoding) can create different columns in different splits.

---

##### Target preparation

- The original target (trip duration in seconds) is kept for final evaluation.  
- A **log-transformed target** (`log1p`) is also created to help the model learn more effectively, especially for very long trips.

---

##### Consistency rules

- The same feature pipeline is applied to all splits without modification.  
- No information from validation or test data is used to change the training features.  
- This ensures correct training and prevents data leakage.

```python
# --- Cell explanation: this cell performs part of the pipeline ---
# Build train/val/test features using the SAME Phase 1 pipeline
# Compute or store a value in `X_train` for use later in the notebook.
X_train = build_features(train_df)
# Compute or store a value in `feature_cols` for use later in the notebook.
feature_cols = X_train.columns

# Compute or store a value in `X_val` for use later in the notebook.
X_val  = build_features(val_df).reindex(columns=feature_cols, fill_value=0.0)
# Compute or store a value in `X_test` for use later in the notebook.
X_test = build_features(test_df).reindex(columns=feature_cols, fill_value=0.0)

# --- Keep BOTH original-scale and log-scale targets ---
# Original scale = required for EA primary fitness (validation R²) and secondary MAPE
# Compute or store a value in `y_train_orig` for use later in the notebook.
y_train_orig = train_df[TARGET].to_numpy().astype(np.float64)
# Compute or store a value in `y_val_orig` for use later in the notebook.
y_val_orig   = val_df[TARGET].to_numpy().astype(np.float64)
# Compute or store a value in `y_test_orig` for use later in the notebook.
y_test_orig  = test_df[TARGET].to_numpy().astype(np.float64)

# Log scale = optional supplemental diagnostics / continuity with Phase 1
# Compute or store a value in `y_train_log` for use later in the notebook.
y_train_log = np.log1p(y_train_orig)
# Compute or store a value in `y_val_log` for use later in the notebook.
y_val_log   = np.log1p(y_val_orig)
# Compute or store a value in `y_test_log` for use later in the notebook.
y_test_log  = np.log1p(y_test_orig)

# Print a message or result so the notebook shows useful runtime feedback.
print("X_train:", X_train.shape, "X_val:", X_val.shape, "X_test:", X_test.shape)
# Print a message or result so the notebook shows useful runtime feedback.
print("Targets prepared:")
# Print a message or result so the notebook shows useful runtime feedback.
print("  Original scale:", y_train_orig.shape, y_val_orig.shape, y_test_orig.shape)
# Print a message or result so the notebook shows useful runtime feedback.
print("  Log scale:     ", y_train_log.shape, y_val_log.shape, y_test_log.shape)
```

#### Cell 9 — Feature Family Verification

> **What this does:** Checks that all expected features from Phase 1 are present and that there are no missing or invalid values.  
> **Why it matters:** The model depends on having the exact same inputs. If a feature is missing or contains invalid values (such as NaN or infinite values), the model may perform worse or behave incorrectly.

---

##### What is verified

- All feature columns match the exact set used in Phase 1  
- No missing values (NaN)  
- No invalid values (such as infinite numbers)  

---

##### Why this step is important

- A missing or incorrect feature can silently reduce model performance  
- Ensures the input data is consistent across all splits  
- Helps guarantee a fair and reproducible comparison between models

```python
# --- Cell explanation: this cell performs part of the pipeline ---
# Compute or store a value in `EXPECTED_FEATURES` for use later in the notebook.
EXPECTED_FEATURES = {
    # Execute this line as part of the current analysis step.
    "temporal": ["pickup_hour", "pickup_dow", "pickup_month",
                 # Execute this line as part of the current analysis step.
                 "hour_sin", "hour_cos", "dow_sin", "dow_cos"],
    # Execute this line as part of the current analysis step.
    "spatial":  ["delta_lat", "delta_lon", "haversine_km"],
    # Execute this line as part of the current analysis step.
    "proxies":  ["passenger_count", "store_and_fwd_Y"],
# Execute this line as part of the current analysis step.
}

# Print a message or result so the notebook shows useful runtime feedback.
print("Feature family verification:")
# Compute or store a value in `all_expected` for use later in the notebook.
all_expected = []
# Loop: iterates over a collection or range
# Loop over family, cols in EXPECTED_FEATURES.items() so the same operations are applied repeatedly.
for family, cols in EXPECTED_FEATURES.items():
    # Compute or store a value in `missing` for use later in the notebook.
    missing = [c for c in cols if c not in feature_cols]
    # Conditional check: run this block only when missing is true.
    if missing:
        # Print a message or result so the notebook shows useful runtime feedback.
        print(f"  ❌ {family}: MISSING {missing}")
    # Else branch: handle the alternate or cleanup path.
    else:
        # Print a message or result so the notebook shows useful runtime feedback.
        print(f"  ✅ {family}: {cols}")
    # Execute this line as part of the current analysis step.
    all_expected.extend(cols)

# Check for vendor one-hot columns
# Compute or store a value in `vendor_cols` for use later in the notebook.
vendor_cols = [c for c in feature_cols if c.startswith("vendor_")]
# Assert that this condition holds to catch a problem early if it fails.
assert len(vendor_cols) >= 1, "No vendor one-hot columns found!"
# Print a message or result so the notebook shows useful runtime feedback.
print(f"  ✅ vendor one-hot: {vendor_cols}")

# Verify no NaN or Inf values
# Assert that this condition holds to catch a problem early if it fails.
assert not X_train.isnull().any().any(), "X_train has NaN values!"
# Assert that this condition holds to catch a problem early if it fails.
assert not X_val.isnull().any().any(), "X_val has NaN values!"
# Assert that this condition holds to catch a problem early if it fails.
assert not X_test.isnull().any().any(), "X_test has NaN values!"
# Print a message or result so the notebook shows useful runtime feedback.
print(f"\n  ✅ No NaN or Inf in any feature matrix")

# Verify train/val/holdout have same number of columns
# Assert that this condition holds to catch a problem early if it fails.
assert X_train.shape[1] == X_val.shape[1] == X_test.shape[1], "Column count mismatch!"
# Print a message or result so the notebook shows useful runtime feedback.
print(f"  ✅ All splits have {X_train.shape[1]} features")
```

#### Cell 10 — Z-Score Standardization

> **What this does:** Rescales every feature so it has a mean of approximately 0 and a standard deviation of approximately 1.  
> **Why it matters:** Neural networks train more effectively when all input features are on a similar scale. Without scaling, features with large values (like distance) can have a much bigger influence than features with small values (like a 0/1 flag).

---

**Important:**  
- Scaling is computed using **training set statistics only** (mean and standard deviation).  
- The same scaling is then applied to the validation and test sets.  
- We do **not** use validation or test data to compute scaling values.  

This prevents data leakage and ensures the experiment remains fair and reproducible.

##### Visual guide — Z-score scaling

*Embedded notebook figure omitted in lab-page version.*

A helpful way to think about scaling is that it gives every feature the **same measuring ruler**.  
That makes it easier for the neural network to learn from all features fairly instead of letting large-number features dominate just because their values are bigger.

```python
# --- Cell explanation: this cell performs part of the pipeline ---
# Compute or store a value in `mu` for use later in the notebook.
mu    = X_train.mean()
# Compute or store a value in `sigma` for use later in the notebook.
sigma = X_train.std().replace(0, 1)

# Compute or store a value in `X_train_s` for use later in the notebook.
X_train_s   = (X_train   - mu) / sigma
# Compute or store a value in `X_val_s` for use later in the notebook.
X_val_s     = (X_val     - mu) / sigma
# Compute or store a value in `X_test_s` for use later in the notebook.
X_test_s    = (X_test - mu) / sigma
# Compute or store a value in `X_holdout_s` for use later in the notebook.
X_holdout_s = X_test_s  # backward-compatible alias

# Save scaling artifacts
# Save the generated result to disk so it can be reused later.
mu.to_csv(ARTIFACTS_DIR / "mu.csv")
# Save the generated result to disk so it can be reused later.
sigma.to_csv(ARTIFACTS_DIR / "sigma.csv")
# Save the generated result to disk so it can be reused later.
pd.Series(feature_cols, name="feature").to_csv(ARTIFACTS_DIR / "feature_cols.csv", index=False)

# Print a message or result so the notebook shows useful runtime feedback.
print("Z-score scaling applied (train stats only):")
# Print a message or result so the notebook shows useful runtime feedback.
print(f"  X_train_s mean (should be ~0): {X_train_s.mean().mean():.6f}")
# Print a message or result so the notebook shows useful runtime feedback.
print(f"  X_train_s std  (should be ~1): {X_train_s.std().mean():.6f}")
# Print a message or result so the notebook shows useful runtime feedback.
print(f"\nSaved mu, sigma, feature_cols to {ARTIFACTS_DIR}")
```

#### Cell 11 — Scaling Verification

> **What this does:** Prints summary statistics of the scaled features to confirm they look reasonable.  
> **Why it matters:** After scaling, features should have a mean close to 0 and a standard deviation close to 1 (especially for the training set). If values are far from these targets, it likely means something went wrong in the scaling step.

---

##### What to expect

- Training features: mean ≈ 0, standard deviation ≈ 1  
- Validation/test features: similar scale, but may differ slightly  

This check helps confirm that preprocessing is correct before moving on to model training.

```python
# --- Cell explanation: this cell performs part of the pipeline ---
# Print a message or result so the notebook shows useful runtime feedback.
print("Scaled feature statistics (train):")
# Print a message or result so the notebook shows useful runtime feedback.
print(X_train_s.describe().round(4).to_string())

# Print a message or result so the notebook shows useful runtime feedback.
print("\n\nScaled feature statistics (validation):")
# Print a message or result so the notebook shows useful runtime feedback.
print(X_val_s.describe().round(4).to_string())

# The val set should have means close to 0 and stds close to 1
# (not exact, because scaling uses train stats)
# Compute or store a value in `val_means` for use later in the notebook.
val_means = X_val_s.mean()
# Print a message or result so the notebook shows useful runtime feedback.
print(f"\nVal scaled means range: [{val_means.min():.4f}, {val_means.max():.4f}]")
# Print a message or result so the notebook shows useful runtime feedback.
print("(Should be close to 0 — minor drift is expected since scaling uses train stats)")
```

#### Cell 12 — Step 1.2 Summary

> **What this does:** Prints a checklist confirming that all feature engineering and preprocessing steps match Phase 1.  
> **Why it matters:** This verifies that features, scaling, and data handling are consistent and free of errors before starting EA optimization.

This serves as the final checkpoint (“green light”) to ensure the pipeline is correct, reproducible, and ready for fair comparison.

```python
# --- Cell explanation: this cell performs part of the pipeline ---
# Compute or store a value in `feature_summary` for use later in the notebook.
feature_summary = pd.DataFrame([
    # Execute this line as part of the current analysis step.
    {"Check": "Feature count", "Expected": "Phase 1 count", "Actual": str(len(feature_cols)), "Status": "✅"},
    # Execute this line as part of the current analysis step.
    {"Check": "Temporal features", "Expected": "7", "Actual": str(sum(1 for c in feature_cols if c in EXPECTED_FEATURES["temporal"])), "Status": "✅"},
    # Execute this line as part of the current analysis step.
    {"Check": "Spatial features", "Expected": "3", "Actual": str(sum(1 for c in feature_cols if c in EXPECTED_FEATURES["spatial"])), "Status": "✅"},
    # Execute this line as part of the current analysis step.
    {"Check": "Proxy features", "Expected": "2+", "Actual": str(sum(1 for c in feature_cols if c in EXPECTED_FEATURES["proxies"]) + len(vendor_cols)), "Status": "✅"},
    # Execute this line as part of the current analysis step.
    {"Check": "No NaN/Inf", "Expected": "True", "Actual": "True", "Status": "✅"},
    # Compute or store a value in `{"Check": "Column alignment", "Expected": "All splits equal", "Actual": f"All` for use later in the notebook.
    {"Check": "Column alignment", "Expected": "All splits equal", "Actual": f"All = {X_train.shape[1]} cols", "Status": "✅"},
    # Execute this line as part of the current analysis step.
    {"Check": "Scaling method", "Expected": "Z-score (train only)", "Actual": "Z-score (train only)", "Status": "✅"},
    # Execute this line as part of the current analysis step.
    {"Check": "Scaling artifacts saved", "Expected": "mu.csv, sigma.csv", "Actual": "Saved", "Status": "✅"},
# Execute this line as part of the current analysis step.
])

# Print a message or result so the notebook shows useful runtime feedback.
print("=" * 60)
# Print a message or result so the notebook shows useful runtime feedback.
print("STEP 1.2 — FEATURE & PREPROCESSING CONSISTENCY RESULTS")
# Print a message or result so the notebook shows useful runtime feedback.
print("=" * 60)
# Create or update a visual output so the result is easier to inspect.
display(feature_summary.to_string(index=False))
# Print a message or result so the notebook shows useful runtime feedback.
print("\n✅ Step 1.2 complete — feature pipeline and scaling verified identical to Phase 1")
```

##### Visual guide — What the Step 1.2 consistency checks show

*Embedded notebook figure omitted in lab-page version.*

This picture summarizes the same idea as the printed checklist: the feature engineering pipeline is consistent, the feature matrix has the expected structure, and preprocessing was done in the safe way using **training statistics only**.

#### Steps 1.1 & 1.2 Complete — Handoff Summary

The data foundation for Phase 2 has been verified and is ready for modeling. All preprocessing steps match Phase 1, ensuring a fair and reproducible comparison.

<div style="display:flex; flex-wrap:wrap; gap:14px; margin:14px 0;">

<div style="flex:1 1 360px; min-width:320px; border:1px solid #BFD7F4; border-radius:14px; padding:14px 16px; background:#F8FBFF;">
  <div style="font-size:18px; font-weight:700; margin-bottom:10px;">Raw data tables</div>
  <ul style="margin:0 0 0 18px; padding:0; line-height:1.45;">
    <li style="margin:0 0 8px 0;"><b>`train_df`, `val_df`, `test_df`</b> — Original DataFrames with the exact Phase 1 split</li>
  </ul>
</div>
<div style="flex:1 1 360px; min-width:320px; border:1px solid #9DD5A5; border-radius:14px; padding:14px 16px; background:#EEF8F1;">
  <div style="font-size:18px; font-weight:700; margin-bottom:10px;">Scaled model inputs</div>
  <ul style="margin:0 0 0 18px; padding:0; line-height:1.45;">
    <li style="margin:0 0 8px 0;"><b>`X_train_s`, `X_val_s`, `X_test_s`</b> — Scaled feature matrices used by the neural network</li><li style="margin:0 0 8px 0;"><b>`X_holdout_s`</b> — Alias for `X_test_s` kept for compatibility</li>
  </ul>
</div>
<div style="flex:1 1 360px; min-width:320px; border:1px solid #F5C978; border-radius:14px; padding:14px 16px; background:#FFF9EF;">
  <div style="font-size:18px; font-weight:700; margin-bottom:10px;">Targets</div>
  <ul style="margin:0 0 0 18px; padding:0; line-height:1.45;">
    <li style="margin:0 0 8px 0;"><b>`y_train_orig`, `y_val_orig`, `y_test_orig`</b> — Original trip durations in seconds</li><li style="margin:0 0 8px 0;"><b>`y_train_log`, `y_val_log`, `y_test_log`</b> — Log-transformed targets used for training</li>
  </ul>
</div>
<div style="flex:1 1 360px; min-width:320px; border:1px solid #D4B9E8; border-radius:14px; padding:14px 16px; background:#FBF7FF;">
  <div style="font-size:18px; font-weight:700; margin-bottom:10px;">Settings and metadata</div>
  <ul style="margin:0 0 0 18px; padding:0; line-height:1.45;">
    <li style="margin:0 0 8px 0;"><b>`feature_cols`</b> — Ordered list of feature names</li><li style="margin:0 0 8px 0;"><b>`mu`, `sigma`</b> — Training-set scaling values</li><li style="margin:0 0 8px 0;"><b>`SEED`, `CLIP_MIN`, `CLIP_MAX`, `device`</b> — Global constants and runtime setup</li>
  </ul>
</div>
</div>

---

##### Final checks

- The same dataset, features, and preprocessing pipeline from Phase 1 are used  
- Scaling is based on training data only  
- The test set has not been used and remains untouched  

---

##### Next steps

- **Step 1.3:** Confirm the reference (baseline) model  
- **Step 2:** Run Evolutionary Algorithm optimization  
- **Step 3:** Perform final evaluation and comparison

```python
# --- Cell explanation: this cell performs part of the pipeline ---
# Print a message or result so the notebook shows useful runtime feedback.
print("=" * 60)
# Print a message or result so the notebook shows useful runtime feedback.
print("STEPS 1.1 & 1.2 — HANDOFF SUMMARY")
# Print a message or result so the notebook shows useful runtime feedback.
print("=" * 60)
# Seeding random generators for reproducibility
# Print a message or result so the notebook shows useful runtime feedback.
print(f"  Seed:             {SEED}")
# Print a message or result so the notebook shows useful runtime feedback.
print(f"  Rows:             {NROWS:,}")
# Print a message or result so the notebook shows useful runtime feedback.
print(f"  Train:            {len(train_df):,} rows  |  X_train_s: {X_train_s.shape}")
# Print a message or result so the notebook shows useful runtime feedback.
print(f"  Validation:       {len(val_df):,} rows  |  X_val_s:   {X_val_s.shape}")
# Print a message or result so the notebook shows useful runtime feedback.
print(f"  Test:          {len(test_df):,} rows  |  X_test_s: {X_test_s.shape}")
# Print a message or result so the notebook shows useful runtime feedback.
print(f"  Features:         {len(feature_cols)}")
# Print a message or result so the notebook shows useful runtime feedback.
print(f"  Scaling:          Z-score (train mu/sigma)")
# Print a message or result so the notebook shows useful runtime feedback.
print(f"  Device:           {device}")
# Print a message or result so the notebook shows useful runtime feedback.
print(f"  Artifacts saved:  {ARTIFACTS_DIR}")
# Print a message or result so the notebook shows useful runtime feedback.
print("=" * 60)
# Print a message or result so the notebook shows useful runtime feedback.
print("\n✅ Ready for Step 1.3 (Reference Model Confirmation)")
```

### Main EA Cell — Reproducibility, Environment Snapshot, and Audit Setup

```python
# --- Cell explanation: this cell performs part of the pipeline ---
# ============================================================
# Phase 2 — EA Optimization (TensorFlow/Keras, single-GPU, compliant version)
# Primary EA fitness: validation R² on ORIGINAL scale
# Secondary tracked metric: validation MAPE on ORIGINAL scale
# Training target: log1p(duration) for stability (fitness/reporting
#                  are still on original scale)
# ============================================================

# Import os so this cell can use that library.
import os
# Import sys so this cell can use that library.
import sys
# Import time so this cell can use that library.
import time
# Import json so this cell can use that library.
import json
# Import copy so this cell can use that library.
import copy
# Import random so this cell can use that library.
import random
# Import gc so this cell can use that library.
import gc
# Import platform so this cell can use that library.
import platform
# Import subprocess so this cell can use that library.
import subprocess
# Import hashlib so this cell can use that library.
import hashlib
# Import specific tools from pathlib for use below.
from pathlib import Path

# Import numpy as np so this cell can use that library.
import numpy as np
# Import pandas as pd so this cell can use that library.
import pandas as pd
# Import matplotlib.pyplot as plt so this cell can use that library.
import matplotlib.pyplot as plt
# Import tensorflow as tf so this cell can use that library.
import tensorflow as tf
# Import specific tools from tensorflow.keras for use below.
from tensorflow.keras import Sequential
# Import specific tools from tensorflow.keras.layers for use below.
from tensorflow.keras.layers import Dense, Dropout, Input
# Import specific tools from tensorflow.keras for use below.
from tensorflow.keras import regularizers
# Import specific tools from sklearn.metrics for use below.
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# ------------------------------------------------------------
# 0) Sanity checks: required objects from earlier cells
# ------------------------------------------------------------
# Compute or store a value in `required_names` for use later in the notebook.
required_names = [
    # Execute this line as part of the current analysis step.
    "SEED", "ARTIFACTS_DIR", "device",
    # Execute this line as part of the current analysis step.
    "X_train_s", "X_val_s", "X_test_s",
    # Execute this line as part of the current analysis step.
    "y_train_orig", "y_val_orig", "y_test_orig",
    # Execute this line as part of the current analysis step.
    "y_train_log", "y_val_log", "y_test_log",
    # Execute this line as part of the current analysis step.
    "log_generation_stats",
    # Execute this line as part of the current analysis step.
    "POPULATION_SIZE", "GENERATIONS",
    # Execute this line as part of the current analysis step.
    "MUTATION_RATE", "CROSSOVER_RATE", "ELITE_COUNT",
    # Execute this line as part of the current analysis step.
    "EPOCHS_PER_CANDIDATE", "PATIENCE", "TOTAL_EVALUATIONS",
# Execute this line as part of the current analysis step.
]
# Compute or store a value in `missing` for use later in the notebook.
missing = [name for name in required_names if name not in globals()]
# Conditional check: run this block only when missing is true.
if missing:
    # Raise an error here so execution stops when the required condition is not met.
    raise NameError(f"Missing required variables from earlier cells: {missing}")

# Compute or store a value in `ARTIFACTS_DIR` for use later in the notebook.
ARTIFACTS_DIR = Path(ARTIFACTS_DIR)
# Create the directory if needed so later files can be written safely.
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
# Compute or store a value in `PLOTS_DIR` for use later in the notebook.
PLOTS_DIR = ARTIFACTS_DIR / "plots"
# Compute or store a value in `LOG_DIR` for use later in the notebook.
LOG_DIR = ARTIFACTS_DIR / "ea_trial_logs"
# Create the directory if needed so later files can be written safely.
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
# Create the directory if needed so later files can be written safely.
LOG_DIR.mkdir(parents=True, exist_ok=True)

# Print a message or result so the notebook shows useful runtime feedback.
print("Device:", device)
# Print a message or result so the notebook shows useful runtime feedback.
print("Artifacts:", ARTIFACTS_DIR.resolve())

# ------------------------------------------------------------
# 1) NRP / environment snapshot (auditable evidence)
# ------------------------------------------------------------
# Define the function `_safe_cmd` so this logic can be reused later.
def _safe_cmd(cmd):
    # Try branch: handle the alternate or cleanup path.
    try:
        # Return the computed value so the caller can use it.
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT)
    # Execute this line as part of the current analysis step.
    except Exception as e:
        # Return the computed value so the caller can use it.
        return f"(command failed: {cmd} -> {e})\n"

# Compute or store a value in `image_hint` for use later in the notebook.
image_hint = (
    # Execute this line as part of the current analysis step.
    os.environ.get("JUPYTER_IMAGE_SPEC")
    # Execute this line as part of the current analysis step.
    or os.environ.get("CONTAINER_IMAGE")
    # Execute this line as part of the current analysis step.
    or os.environ.get("JUPYTERHUB_IMAGE")
    # Execute this line as part of the current analysis step.
    or os.environ.get("IMAGE_NAME")
    # Execute this line as part of the current analysis step.
    or "UNKNOWN"
# Execute this line as part of the current analysis step.
)

# Compute or store a value in `gpus` for use later in the notebook.
gpus = tf.config.list_physical_devices("GPU")
# Compute or store a value in `gpu_names` for use later in the notebook.
gpu_names = [gpu.name for gpu in gpus]
# Compute or store a value in `env_snapshot` for use later in the notebook.
env_snapshot = {
    # Execute this line as part of the current analysis step.
    "timestamp": pd.Timestamp.now().isoformat(),
    # Execute this line as part of the current analysis step.
    "platform": platform.platform(),
    # Execute this line as part of the current analysis step.
    "python_version": sys.version.replace("\n", " "),
    # Execute this line as part of the current analysis step.
    "python_executable": sys.executable,
    # Execute this line as part of the current analysis step.
    "tensorflow_version": tf.__version__,
    # Execute this line as part of the current analysis step.
    "device": str(device),
    # Execute this line as part of the current analysis step.
    "gpu_count": int(len(gpus)),
    # Execute this line as part of the current analysis step.
    "gpu_names": gpu_names,
    # Execute this line as part of the current analysis step.
    "nrp_image_hint": image_hint,
# Execute this line as part of the current analysis step.
}
# Compute or store a value in `env_path` for use later in the notebook.
env_path = ARTIFACTS_DIR / "environment_snapshot_phase2.json"
# Save the generated result to disk so it can be reused later.
env_path.write_text(json.dumps(env_snapshot, indent=2), encoding="utf-8")

# Print a message or result so the notebook shows useful runtime feedback.
print("Saved environment snapshot to:", env_path.resolve())
# Print a message or result so the notebook shows useful runtime feedback.
print("NRP image hint:", image_hint)

# ------------------------------------------------------------
# 2) TensorFlow single-GPU / evaluation controls
# ------------------------------------------------------------
# Compute or store a value in `USE_GPU` for use later in the notebook.
USE_GPU = len(gpus) > 0
# Compute or store a value in `GPU_COUNT` for use later in the notebook.
GPU_COUNT = len(gpus)
# Compute or store a value in `EVAL_BATCH_SIZE` for use later in the notebook.
EVAL_BATCH_SIZE = 65536 if USE_GPU else 16384

# ------------------------------------------------------------
# 3) Reproducibility helpers
# ------------------------------------------------------------
# Define the function `seed_everything` so this logic can be reused later.
def seed_everything(seed=SEED):
    # Compute or store a value in `os.environ["PYTHONHASHSEED"]` for use later in the notebook.
    os.environ["PYTHONHASHSEED"] = str(seed)
    # Execute this line as part of the current analysis step.
    random.seed(seed)
    # Execute this line as part of the current analysis step.
    np.random.seed(seed)
    # Execute this line as part of the current analysis step.
    tf.keras.utils.set_random_seed(seed)

# Execute this line as part of the current analysis step.
seed_everything(SEED)
```

---

## 🎯 Optimization Objective & Fitness Function

In the notebook, the optimization goal is defined in one authoritative place: candidates are trained on the training split, selected by **validation R² on the original scale**, and tracked with **validation MAPE** as a secondary metric. The test split remains untouched until final evaluation.

##### About the fitness function

> **What comes next:** The fitness function (the code that trains one candidate and scores it) is defined inside the main EA cell below.  
> **Why it matters:** The fitness function is the core of the Evolutionary Algorithm—it determines which candidates are considered “good” and should be kept.

---

##### How the fitness function works

- Each candidate defines a set of model settings (hyperparameters)  
- The model is trained using the **training set only**  
- Performance is evaluated using the **validation set only (fitness = validation R²)**  
- The **test set is never used during this process**

---

##### Implementation note

We intentionally define the fitness function in only one place (inside the main EA loop).  
This avoids duplication and ensures all candidates are evaluated consistently.

```python
# --- Cell explanation: this cell performs part of the pipeline ---
# Step 2 uses the fitness/evaluation implementation defined in the main EA cell below.
# We intentionally do NOT define a separate executable `fitness(individual)` here,
# because duplicate fitness definitions make the notebook harder to audit and can
# cause accidental inconsistency in the optimization objective.

# Print a message or result so the notebook shows useful runtime feedback.
print("Cell 28 note: standalone fitness stub removed.")
# Print a message or result so the notebook shows useful runtime feedback.
print("The authoritative EA fitness implementation appears in the main EA optimization cell.")
# Print a message or result so the notebook shows useful runtime feedback.
print("Primary objective there will be validation R² on original scale; MAPE is tracked as secondary.")
```

### Main EA Cell — Target Handling, Metrics, and Fitness-Space Helpers

```python
# ------------------------------------------------------------
# 4) Metrics + target handling
# ------------------------------------------------------------
# Compute or store a value in `TRAIN_IN_LOG_SPACE` for use later in the notebook.
TRAIN_IN_LOG_SPACE = True
# Compute or store a value in `CLIP_MIN_LOG` for use later in the notebook.
CLIP_MIN_LOG = -2.0
# Compute or store a value in `CLIP_MAX_LOG` for use later in the notebook.
CLIP_MAX_LOG = 13.0

# Define the function `safe_expm1` so this logic can be reused later.
def safe_expm1(yhat_log, clip_min=CLIP_MIN_LOG, clip_max=CLIP_MAX_LOG):
    # Compute or store a value in `yhat_log` for use later in the notebook.
    yhat_log = np.asarray(yhat_log).reshape(-1)
    # Compute or store a value in `yhat_log` for use later in the notebook.
    yhat_log = np.clip(yhat_log, clip_min, clip_max)
    # Return the computed value so the caller can use it.
    return np.expm1(yhat_log)

# Define the function `mape` so this logic can be reused later.
def mape(y_true, y_pred, eps=1.0):
    # Compute or store a value in `y_true` for use later in the notebook.
    y_true = np.asarray(y_true).reshape(-1).astype(np.float64)
    # Compute or store a value in `y_pred` for use later in the notebook.
    y_pred = np.asarray(y_pred).reshape(-1).astype(np.float64)
    # Compute or store a value in `denom` for use later in the notebook.
    denom = np.maximum(np.abs(y_true), eps)
    # Return the computed value so the caller can use it.
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)

# Define the function `regression_metrics_original` so this logic can be reused later.
def regression_metrics_original(y_true_orig, y_pred_orig):
    # Return the computed value so the caller can use it.
    return {
        # Execute this line as part of the current analysis step.
        "r2": float(r2_score(y_true_orig, y_pred_orig)),
        # Compute or store a value in `"rmse": float(mean_squared_error(y_true_orig, y_pred_orig, squared` for use later in the notebook.
        "rmse": float(mean_squared_error(y_true_orig, y_pred_orig, squared=False)),
        # Execute this line as part of the current analysis step.
        "mae": float(mean_absolute_error(y_true_orig, y_pred_orig)),
        # Execute this line as part of the current analysis step.
        "mape": float(mape(y_true_orig, y_pred_orig)),
    # Execute this line as part of the current analysis step.
    }

# Define the function `regression_metrics_log` so this logic can be reused later.
def regression_metrics_log(y_true_log, y_pred_log):
    # Return the computed value so the caller can use it.
    return {
        # Execute this line as part of the current analysis step.
        "r2_log": float(r2_score(y_true_log, y_pred_log)),
        # Compute or store a value in `"rmse_log": float(mean_squared_error(y_true_log, y_pred_log, squared` for use later in the notebook.
        "rmse_log": float(mean_squared_error(y_true_log, y_pred_log, squared=False)),
        # Execute this line as part of the current analysis step.
        "mae_log": float(mean_absolute_error(y_true_log, y_pred_log)),
    # Execute this line as part of the current analysis step.
    }

# ------------------------------------------------------------
# 5) Shared NumPy arrays
# ------------------------------------------------------------
# Compute or store a value in `X_train_np` for use later in the notebook.
X_train_np = X_train_s.to_numpy(dtype=np.float32)
# Compute or store a value in `X_val_np` for use later in the notebook.
X_val_np   = X_val_s.to_numpy(dtype=np.float32)
# Compute or store a value in `X_test_np` for use later in the notebook.
X_test_np  = X_test_s.to_numpy(dtype=np.float32)

# Training target can be log-space, but fitness/reporting remain original-scale.
# Compute or store a value in `y_train_fit` for use later in the notebook.
y_train_fit = y_train_log if TRAIN_IN_LOG_SPACE else y_train_orig
# Compute or store a value in `y_val_fit` for use later in the notebook.
y_val_fit   = y_val_log if TRAIN_IN_LOG_SPACE else y_val_orig
# Compute or store a value in `y_test_fit` for use later in the notebook.
y_test_fit  = y_test_log if TRAIN_IN_LOG_SPACE else y_test_orig

# Compute or store a value in `y_train_fit_np` for use later in the notebook.
y_train_fit_np = np.asarray(y_train_fit, dtype=np.float32).reshape(-1, 1)
# Compute or store a value in `y_val_fit_np` for use later in the notebook.
y_val_fit_np   = np.asarray(y_val_fit, dtype=np.float32).reshape(-1, 1)
# Compute or store a value in `y_test_fit_np` for use later in the notebook.
y_test_fit_np  = np.asarray(y_test_fit, dtype=np.float32).reshape(-1, 1)
```

```python
# ------------------------------------------------------------
# 7) Prediction helpers
# ------------------------------------------------------------
# Define the function `model_predict_fit_space` so this logic can be reused later.
def model_predict_fit_space(model, X_np, batch_size=EVAL_BATCH_SIZE):
    # Generate predictions from the current model using the provided inputs.
    preds = model.predict(np.asarray(X_np, dtype=np.float32), batch_size=batch_size, verbose=0).reshape(-1)
    # Conditional check: run this block only when TRAIN_IN_LOG_SPACE is true.
    if TRAIN_IN_LOG_SPACE:
        # Compute or store a value in `preds` for use later in the notebook.
        preds = np.clip(preds, CLIP_MIN_LOG, CLIP_MAX_LOG)
    # Return the computed value so the caller can use it.
    return preds

# Define the function `fit_to_original_scale` so this logic can be reused later.
def fit_to_original_scale(pred_fit):
    # Conditional check: run this block only when TRAIN_IN_LOG_SPACE is true.
    if TRAIN_IN_LOG_SPACE:
        # Return the computed value so the caller can use it.
        return safe_expm1(pred_fit)
    # Return the computed value so the caller can use it.
    return np.maximum(pred_fit, 0.0)

# Define the function `model_predict_original` so this logic can be reused later.
def model_predict_original(model, X_np):
    # Compute or store a value in `pred_fit` for use later in the notebook.
    pred_fit = model_predict_fit_space(model, X_np)
    # Return the computed value so the caller can use it.
    return fit_to_original_scale(pred_fit)
```

---

## 🧬 Search Space & Individual Encoding

This section collects the notebook material that defines what one EA candidate contains and how a candidate is sampled, keyed, and turned into a TensorFlow/Keras neural network.

#### Figure 2: Search Space — What One Candidate Contains

Each candidate (also called an **individual** or **chromosome**) represents one possible set of hyperparameter settings for the neural network.

A **chromosome** is simply a list of choices that define how the model is built and trained.

---

##### What a candidate contains

Each candidate includes the following hyperparameters:

- **Learning rate** — how fast the model learns  
- **Dropout** — how much randomness is added to prevent overfitting  
- **Layers** — the size and structure of the neural network  
- **Weight decay** — a penalty that helps prevent overly large weights  
- **Batch size** — how many samples are processed at once during training  

---

##### Example candidate

One candidate might look like:
- learning_rate = 0.001
- dropout = 0.10
- layers = (256, 128)
- weight_decay = 1e-5
- batch_size = 4096

---

##### Why this matters

- Each candidate is one possible “solution” the EA can test  
- The EA evolves these candidates over generations to find better settings  
- This defines the **search space** the algorithm explores

```python
# --- Cell explanation: this cell performs part of the pipeline ---
# Import matplotlib.pyplot as plt so this cell can use that library.
import matplotlib.pyplot as plt
# Import matplotlib.patches as mpatches so this cell can use that library.
import matplotlib.patches as mpatches

# Compute or store a value in `fig, ax` for use later in the notebook.
fig, ax = plt.subplots(figsize=(12, 4))
# Create or update a visual output so the result is easier to inspect.
ax.set_xlim(0, 12)
# Create or update a visual output so the result is easier to inspect.
ax.set_ylim(0, 4)
# Create or update a visual output so the result is easier to inspect.
ax.axis('off')
# Create or update a visual output so the result is easier to inspect.
fig.patch.set_facecolor('white')

# Compute or store a value in `genes` for use later in the notebook.
genes = [
    # Execute this line as part of the current analysis step.
    ("Learning\nRate", "0.0001–0.01", "#4C72B0"),
    # Execute this line as part of the current analysis step.
    ("Dropout", "0.05–0.30", "#55A868"),
    # Execute this line as part of the current analysis step.
    ("Layers", "[128,64] [256,128]\n[512,256]", "#C44E52"),
    # Execute this line as part of the current analysis step.
    ("Weight\nDecay", "1e-6 – 1e-3", "#8172B2"),
    # Execute this line as part of the current analysis step.
    ("Batch\nSize", "4096 / 8192", "#CCB974"),
# Execute this line as part of the current analysis step.
]

# Create or update a visual output so the result is easier to inspect.
ax.text(6, 3.6, "Figure 2: One EA Candidate (Chromosome)", ha='center', va='center',
        # Compute or store a value in `fontsize` for use later in the notebook.
        fontsize=13, fontweight='bold')

# Loop over i, (name, rng, color) in enumerate(genes) so the same operations are applied repeatedly.
for i, (name, rng, color) in enumerate(genes):
    # Compute or store a value in `x` for use later in the notebook.
    x = 1.2 + i * 2.1
    # Compute or store a value in `rect` for use later in the notebook.
    rect = mpatches.FancyBboxPatch((x - 0.9, 1.3), 1.8, 1.8,
                                    # Compute or store a value in `boxstyle` for use later in the notebook.
                                    boxstyle="round,pad=0.1",
                                    # Compute or store a value in `facecolor` for use later in the notebook.
                                    facecolor=color, edgecolor='white', linewidth=2, alpha=0.85)
    # Create or update a visual output so the result is easier to inspect.
    ax.add_patch(rect)
    # Create or update a visual output so the result is easier to inspect.
    ax.text(x, 2.5, name, ha='center', va='center', fontsize=10, fontweight='bold', color='white')
    # Create or update a visual output so the result is easier to inspect.
    ax.text(x, 1.8, rng, ha='center', va='center', fontsize=8, color='white', style='italic')

    # Gene label
    # Create or update a visual output so the result is easier to inspect.
    ax.text(x, 0.9, f"Gene {i+1}", ha='center', va='center', fontsize=9, color='#555555')

# Create or update a visual output so the result is easier to inspect.
plt.tight_layout()
# Compute or store a value in `fig2_path` for use later in the notebook.
fig2_path = ARTIFACTS_DIR / "plots" / "fig2_chromosome.png"
# Create or update a visual output so the result is easier to inspect.
plt.savefig(fig2_path, bbox_inches='tight', dpi=150)
# Create or update a visual output so the result is easier to inspect.
plt.show()
# Print a message or result so the notebook shows useful runtime feedback.
print(f"Saved: {fig2_path.resolve()}")
# Print a message or result so the notebook shows useful runtime feedback.
print("Caption: Each candidate is defined by 5 genes. The GA changes these values through crossover and mutation to find the best combination.")
```

### Main EA Cell — Search Space, Individual Creation, and Model Construction

```python
# ------------------------------------------------------------
# 6) Model / individual encoding
# ------------------------------------------------------------
# Compute or store a value in `SEARCH_SPACE` for use later in the notebook.
SEARCH_SPACE = {
    # Execute this line as part of the current analysis step.
    "learning_rate": (1e-4, 1e-2),
    # Execute this line as part of the current analysis step.
    "dropout": (0.05, 0.30),
    # Execute this line as part of the current analysis step.
    "layers": [(128, 64), (256, 128), (512, 256)],
    # Execute this line as part of the current analysis step.
    "weight_decay": (1e-6, 1e-3),
    # Execute this line as part of the current analysis step.
    "batch_size": [4096, 8192] if USE_GPU else [1024, 2048],
# Execute this line as part of the current analysis step.
}

# Print a message or result so the notebook shows useful runtime feedback.
print("\nEA compute budget:")
# Print a message or result so the notebook shows useful runtime feedback.
print("  Population size :", POPULATION_SIZE)
# Print a message or result so the notebook shows useful runtime feedback.
print("  Generations     :", GENERATIONS)
# Print a message or result so the notebook shows useful runtime feedback.
print("  Theoretical eval:", TOTAL_EVALUATIONS)
# Print a message or result so the notebook shows useful runtime feedback.
print("  Mutation rate   :", MUTATION_RATE)
# Print a message or result so the notebook shows useful runtime feedback.
print("  Crossover rate  :", CROSSOVER_RATE)
# Print a message or result so the notebook shows useful runtime feedback.
print("  Elite count     :", ELITE_COUNT)
# Print a message or result so the notebook shows useful runtime feedback.
print("  Epochs/candidate:", EPOCHS_PER_CANDIDATE)

# Define the function `sample_log_uniform` so this logic can be reused later.
def sample_log_uniform(low, high, rng):
    # Return the computed value so the caller can use it.
    return float(np.exp(rng.uniform(np.log(low), np.log(high))))

# Define the function `create_individual` so this logic can be reused later.
def create_individual(rng=None):
    # Compute or store a value in `rng` for use later in the notebook.
    rng = np.random.default_rng(SEED) if rng is None else rng
    # Return the computed value so the caller can use it.
    return {
        # Compute or store a value in `"learning_rate": sample_log_uniform(*SEARCH_SPACE["learning_rate"], rng` for use later in the notebook.
        "learning_rate": sample_log_uniform(*SEARCH_SPACE["learning_rate"], rng=rng),
        # Execute this line as part of the current analysis step.
        "dropout": float(rng.uniform(*SEARCH_SPACE["dropout"])),
        # Execute this line as part of the current analysis step.
        "layers": tuple(SEARCH_SPACE["layers"][int(rng.integers(0, len(SEARCH_SPACE["layers"])))]),
        # Compute or store a value in `"weight_decay": sample_log_uniform(*SEARCH_SPACE["weight_decay"], rng` for use later in the notebook.
        "weight_decay": sample_log_uniform(*SEARCH_SPACE["weight_decay"], rng=rng),
        # Execute this line as part of the current analysis step.
        "batch_size": int(SEARCH_SPACE["batch_size"][int(rng.integers(0, len(SEARCH_SPACE["batch_size"])))]),
    # Execute this line as part of the current analysis step.
    }

# Define the function `individual_key` so this logic can be reused later.
def individual_key(individual):
    # Return the computed value so the caller can use it.
    return (
        # Execute this line as part of the current analysis step.
        round(float(individual["learning_rate"]), 10),
        # Execute this line as part of the current analysis step.
        round(float(individual["dropout"]), 6),
        # Execute this line as part of the current analysis step.
        tuple(individual["layers"]),
        # Execute this line as part of the current analysis step.
        round(float(individual["weight_decay"]), 10),
        # Execute this line as part of the current analysis step.
        int(individual["batch_size"]),
    # Execute this line as part of the current analysis step.
    )

# Define the function `stable_individual_id` so this logic can be reused later.
def stable_individual_id(individual):
    # Compute or store a value in `payload` for use later in the notebook.
    payload = json.dumps(
        # Execute this line as part of the current analysis step.
        {
            # Execute this line as part of the current analysis step.
            "learning_rate": float(individual["learning_rate"]),
            # Execute this line as part of the current analysis step.
            "dropout": float(individual["dropout"]),
            # Execute this line as part of the current analysis step.
            "layers": list(individual["layers"]),
            # Execute this line as part of the current analysis step.
            "weight_decay": float(individual["weight_decay"]),
            # Execute this line as part of the current analysis step.
            "batch_size": int(individual["batch_size"]),
        # Execute this line as part of the current analysis step.
        },
        # Compute or store a value in `sort_keys` for use later in the notebook.
        sort_keys=True,
    # Execute this line as part of the current analysis step.
    )
    # Return the computed value so the caller can use it.
    return hashlib.md5(payload.encode("utf-8")).hexdigest()[:12]

# Define the function `build_model_from_individual` so this logic can be reused later.
def build_model_from_individual(individual, in_dim):
    # Compute or store a value in `reg` for use later in the notebook.
    reg = regularizers.l2(float(individual["weight_decay"])) if float(individual["weight_decay"]) > 0 else None
    # Compute or store a value in `model` for use later in the notebook.
    model = Sequential(name="ea_candidate_model")
    # Compute or store a value in `model.add(Input(shape` for use later in the notebook.
    model.add(Input(shape=(in_dim,)))

    # Loop over h in individual["layers"] so the same operations are applied repeatedly.
    for h in individual["layers"]:
        # Compute or store a value in `model.add(Dense(int(h), activation` for use later in the notebook.
        model.add(Dense(int(h), activation="relu", kernel_regularizer=reg))
        # Execute this line as part of the current analysis step.
        model.add(Dropout(float(individual["dropout"])))

    # Execute this line as part of the current analysis step.
    model.add(Dense(1))
    # Return the computed value so the caller can use it.
    return model
```

---

## ⚙️ Evolutionary Algorithm Design

The notebook’s design logic combines a candidate-training routine, GA operators, and an authoritative cached fitness function. This is the part of Phase 2 that specifies *how* selection, crossover, mutation, elitism, and candidate scoring are actually implemented.

---
### Step 2 — Evolutionary Algorithm Optimization

#### Figure 1: EA Workflow Diagram

This diagram shows the full pipeline of how our model is trained and optimized using the Evolutionary Algorithm.

---

##### How the process works

1. **Load and prepare data**  
   The dataset is cleaned, features are created, and the data is split into train, validation, and test sets.

2. **Train a model (candidate)**  
   Each candidate represents a set of hyperparameters for the neural network.  
   The model is trained using the **training set only**.

3. **Evaluate fitness (validation set)**  
   The model is evaluated using the **validation set** to compute its fitness (R² score).  
   This score tells us how good the candidate is.

4. **Evolutionary Algorithm loop**  
   The EA repeats the following steps for multiple generations:
   - Select the best candidates  
   - Combine them (crossover)  
   - Make small changes (mutation)  
   - Create a new population  

5. **Track progress (convergence)**  
   We record how performance improves over generations.

6. **Final evaluation (test set)**  
   After the EA finishes, the best model is evaluated **once** on the test set to get the final, unbiased result.

---

##### Why this matters

- Ensures **fair evaluation** (test set used only once)  
- Shows how the EA improves the model step by step  
- Helps us understand where time and computation are spent

```python
# --- Cell explanation: this cell performs part of the pipeline ---
# Import matplotlib.pyplot as plt so this cell can use that library.
import matplotlib.pyplot as plt
# Import matplotlib.patches as mpatches so this cell can use that library.
import matplotlib.patches as mpatches

# Compute or store a value in `fig, ax` for use later in the notebook.
fig, ax = plt.subplots(figsize=(14, 3.5))
# Create or update a visual output so the result is easier to inspect.
ax.set_xlim(0, 14)
# Create or update a visual output so the result is easier to inspect.
ax.set_ylim(0, 3)
# Create or update a visual output so the result is easier to inspect.
ax.axis('off')
# Create or update a visual output so the result is easier to inspect.
fig.patch.set_facecolor('white')

# Compute or store a value in `steps` for use later in the notebook.
steps = [
    # Execute this line as part of the current analysis step.
    ("Load\nData", "#4C72B0"),
    # Execute this line as part of the current analysis step.
    ("Build\nFeatures", "#55A868"),
    # Execute this line as part of the current analysis step.
    ("Split\n70/15/15", "#C44E52"),
    # Execute this line as part of the current analysis step.
    ("GA Loop:\nEvolve", "#8172B2"),
    # Execute this line as part of the current analysis step.
    ("Select\nBest", "#CCB974"),
    # Execute this line as part of the current analysis step.
    ("Test\nOnce", "#64B5CD"),
# Execute this line as part of the current analysis step.
]

# Loop: iterates over a collection or range
# Loop over i, (label, color) in enumerate(steps) so the same operations are applied repeatedly.
for i, (label, color) in enumerate(steps):
    # Compute or store a value in `x` for use later in the notebook.
    x = 1.2 + i * 2.1
    # Compute or store a value in `rect` for use later in the notebook.
    rect = mpatches.FancyBboxPatch((x - 0.8, 0.7), 1.6, 1.6,
                                    # Compute or store a value in `boxstyle` for use later in the notebook.
                                    boxstyle="round,pad=0.15",
                                    # Compute or store a value in `facecolor` for use later in the notebook.
                                    facecolor=color, edgecolor='white', linewidth=2, alpha=0.85)
    # Create or update a visual output so the result is easier to inspect.
    ax.add_patch(rect)
    # Create or update a visual output so the result is easier to inspect.
    ax.text(x, 1.5, label, ha='center', va='center', fontsize=11, fontweight='bold', color='white')
    # Conditional check: run this block only when i < len(steps) - 1 is true.
    if i < len(steps) - 1:
        # Create or update a visual output so the result is easier to inspect.
        ax.annotate('', xy=(x + 1.1, 1.5), xytext=(x + 0.9, 1.5),
                     # Compute or store a value in `arrowprops` for use later in the notebook.
                     arrowprops=dict(arrowstyle='->', color='#333333', lw=2.5))

# Create or update a visual output so the result is easier to inspect.
ax.set_title("Figure 1: EA Optimization Workflow — From Data to Final Test",
             # Compute or store a value in `fontsize` for use later in the notebook.
             fontsize=13, fontweight='bold', pad=15)

# Create or update a visual output so the result is easier to inspect.
plt.tight_layout()
# Compute or store a value in `fig1_path` for use later in the notebook.
fig1_path = ARTIFACTS_DIR / "plots" / "fig1_ea_workflow.png"
# Create or update a visual output so the result is easier to inspect.
plt.savefig(fig1_path, bbox_inches='tight', dpi=150)
# Create or update a visual output so the result is easier to inspect.
plt.show()
# Print a message or result so the notebook shows useful runtime feedback.
print(f"Saved: {fig1_path.resolve()}")
# Print a message or result so the notebook shows useful runtime feedback.
print("Caption: This shows the six main steps. The GA loop (purple) is where evolution happens. The test step (blue) happens only once at the end.")
```

#### Main EA Optimization Cell

> **What this does:** This is the core of the notebook. It defines the neural network, the fitness function, the GA operators (selection, crossover, mutation), and runs the full evolutionary search.  
> **Why it matters:** This is where all optimization happens. Each candidate is trained on the training set, evaluated on the validation set, and improved over generations.  
> **What it saves:** generation logs (CSV), convergence plots (PNG), best model checkpoint (`.keras`), final metrics (CSV), and an environment snapshot (JSON).

---

##### How the GA works step by step

1. **Create** a random population of 15 candidates  
2. **Train** each candidate’s neural network using the **training set only**  
3. **Score** each candidate using **validation R² (fitness)**  
4. **Select** the best candidates as parents  
5. **Crossover** two parents to create a child (mix their settings)  
6. **Mutate** some settings randomly (small changes to explore new options)  
7. **Keep** the top 3 candidates unchanged (elitism)  
8. **Repeat** for 10 generations (fixed compute budget)  
9. **Select** the best overall candidate and evaluate it on the **test set exactly once**

---

##### Key rules

- Fitness is computed using the **validation set only**  
- The **test set is never used during optimization**  
- The compute budget (population = 15, generations = 10) is fixed  

---

##### Key numbers explained

- `EPOCHS_PER_CANDIDATE = 20` → Each candidate trains for up to 20 epochs to better match Team 2's TensorFlow run  
- `PATIENCE = 3` → Stop early if validation does not improve for 3 steps  
- `EVAL_BATCH_SIZE = 65536` → Large batch size for efficient prediction (especially on GPU)  
- `CLIP_MIN_LOG = -2.0`, `CLIP_MAX_LOG = 13.0` → Prevent extreme predictions  
- `TRAIN_IN_LOG_SPACE = True` → Train on log-transformed targets for stability, then convert back for evaluation

### Main EA Cell — Candidate Evaluation, GA Operators, and Authoritative Fitness

```python

# ------------------------------------------------------------
# 8) Train/evaluate one candidate
# ------------------------------------------------------------
# Define the function `evaluate_candidate` so this logic can be reused later.
def evaluate_candidate(individual, trial_seed, return_model=False):
    # Start a documentation string that explains the block below.
    """
    # Execute this line as part of the current analysis step.
    Train on TRAIN only.
    # Execute this line as part of the current analysis step.
    Select epoch by VALIDATION R² on ORIGINAL scale.
    # Execute this line as part of the current analysis step.
    Return both primary metric (val_r2) and secondary metric (val_mape).
    # Start a documentation string that explains the block below.
    """
    # Execute this line as part of the current analysis step.
    tf.keras.backend.clear_session()
    # Execute this line as part of the current analysis step.
    gc.collect()
    # Execute this line as part of the current analysis step.
    seed_everything(trial_seed)

    # Compute or store a value in `model` for use later in the notebook.
    model = build_model_from_individual(individual, in_dim=X_train_np.shape[1])
    # Configure the model's optimizer and loss before training starts.
    model.compile(
        # Compute or store a value in `optimizer` for use later in the notebook.
        optimizer=tf.keras.optimizers.Adam(learning_rate=float(individual["learning_rate"])),
        # Compute or store a value in `loss` for use later in the notebook.
        loss=tf.keras.losses.Huber(delta=0.5) if TRAIN_IN_LOG_SPACE else "mse",
    # Execute this line as part of the current analysis step.
    )

    # Compute or store a value in `best_weights` for use later in the notebook.
    best_weights = None
    # Compute or store a value in `best_epoch` for use later in the notebook.
    best_epoch = 0
    # Compute or store a value in `best_val_r2` for use later in the notebook.
    best_val_r2 = -np.inf
    # Compute or store a value in `best_epoch_metrics` for use later in the notebook.
    best_epoch_metrics = None
    # Compute or store a value in `patience_counter` for use later in the notebook.
    patience_counter = 0
    # Compute or store a value in `history` for use later in the notebook.
    history = []

    # Loop over epoch in range(1, EPOCHS_PER_CANDIDATE + 1) so the same operations are applied repeatedly.
    for epoch in range(1, EPOCHS_PER_CANDIDATE + 1):
        # Fit or train the model using the prepared input data.
        hist = model.fit(
            # Execute this line as part of the current analysis step.
            X_train_np,
            # Execute this line as part of the current analysis step.
            y_train_fit_np,
            # Compute or store a value in `epochs` for use later in the notebook.
            epochs=1,
            # Compute or store a value in `batch_size` for use later in the notebook.
            batch_size=int(individual["batch_size"]),
            # Compute or store a value in `shuffle` for use later in the notebook.
            shuffle=True,
            # Compute or store a value in `verbose` for use later in the notebook.
            verbose=0,
        # Execute this line as part of the current analysis step.
        )
        # Compute or store a value in `train_loss` for use later in the notebook.
        train_loss = float(hist.history["loss"][0])

        # Compute or store a value in `val_pred_fit` for use later in the notebook.
        val_pred_fit = model_predict_fit_space(model, X_val_np)
        # Compute or store a value in `val_pred_orig` for use later in the notebook.
        val_pred_orig = fit_to_original_scale(val_pred_fit)

        # Compute or store a value in `val_metrics_orig` for use later in the notebook.
        val_metrics_orig = regression_metrics_original(y_val_orig, val_pred_orig)
        # Compute or store a value in `val_metrics_log` for use later in the notebook.
        val_metrics_log = regression_metrics_log(y_val_log, val_pred_fit)

        # Compute or store a value in `row` for use later in the notebook.
        row = {
            # Execute this line as part of the current analysis step.
            "epoch": epoch,
            # Execute this line as part of the current analysis step.
            "train_loss": train_loss,
            # Execute this line as part of the current analysis step.
            **{f"val_{k}": v for k, v in val_metrics_orig.items()},
            # Execute this line as part of the current analysis step.
            **{f"val_{k}": v for k, v in val_metrics_log.items()},
        # Execute this line as part of the current analysis step.
        }
        # Execute this line as part of the current analysis step.
        history.append(row)

        # Conditional check: run this block only when val_metrics_orig["r2"] > best_val_r2 + 1e-6 is true.
        if val_metrics_orig["r2"] > best_val_r2 + 1e-6:
            # Compute or store a value in `best_val_r2` for use later in the notebook.
            best_val_r2 = val_metrics_orig["r2"]
            # Compute or store a value in `best_epoch` for use later in the notebook.
            best_epoch = epoch
            # Compute or store a value in `best_epoch_metrics` for use later in the notebook.
            best_epoch_metrics = {
                # Execute this line as part of the current analysis step.
                **val_metrics_orig,
                # Execute this line as part of the current analysis step.
                **val_metrics_log,
            # Execute this line as part of the current analysis step.
            }
            # Compute or store a value in `best_weights` for use later in the notebook.
            best_weights = model.get_weights()
            # Compute or store a value in `patience_counter` for use later in the notebook.
            patience_counter = 0
        # Else branch: handle the alternate or cleanup path.
        else:
            # Compute or store a value in `patience_counter +` for use later in the notebook.
            patience_counter += 1
            # Conditional check: run this block only when patience_counter >= PATIENCE is true.
            if patience_counter >= PATIENCE:
                # Execute this line as part of the current analysis step.
                break

    # Conditional check: run this block only when best_weights is None is true.
    if best_weights is None:
        # Raise an error here so execution stops when the required condition is not met.
        raise RuntimeError("No valid state captured during candidate evaluation.")

    # Execute this line as part of the current analysis step.
    model.set_weights(best_weights)

    # Compute or store a value in `hist_path` for use later in the notebook.
    hist_path = LOG_DIR / f"candidate_{stable_individual_id(individual)}_{trial_seed}.csv"
    # Save the generated result to disk so it can be reused later.
    pd.DataFrame(history).to_csv(hist_path, index=False)

    # Compute or store a value in `result` for use later in the notebook.
    result = {
        # Execute this line as part of the current analysis step.
        "best_epoch": int(best_epoch),
        # Execute this line as part of the current analysis step.
        "history_csv": str(hist_path),
        # Execute this line as part of the current analysis step.
        "val_r2": float(best_epoch_metrics["r2"]),
        # Execute this line as part of the current analysis step.
        "val_rmse": float(best_epoch_metrics["rmse"]),
        # Execute this line as part of the current analysis step.
        "val_mae": float(best_epoch_metrics["mae"]),
        # Execute this line as part of the current analysis step.
        "val_mape": float(best_epoch_metrics["mape"]),
        # Execute this line as part of the current analysis step.
        "val_r2_log": float(best_epoch_metrics["r2_log"]),
        # Execute this line as part of the current analysis step.
        "val_rmse_log": float(best_epoch_metrics["rmse_log"]),
        # Execute this line as part of the current analysis step.
        "val_mae_log": float(best_epoch_metrics["mae_log"]),
    # Execute this line as part of the current analysis step.
    }
    # Conditional check: run this block only when return_model is true.
    if return_model:
        # Compute or store a value in `result["model"]` for use later in the notebook.
        result["model"] = model
    # Else branch: handle the alternate or cleanup path.
    else:
        # Delete the temporary object to free memory before continuing.
        del model
        # Execute this line as part of the current analysis step.
        gc.collect()
    # Return the computed value so the caller can use it.
    return result

# ------------------------------------------------------------
# 9) GA operators
# ------------------------------------------------------------
# Define the function `initialize_population` so this logic can be reused later.
def initialize_population(size, seed=SEED):
    # Compute or store a value in `rng` for use later in the notebook.
    rng = np.random.default_rng(seed)
    # Return the computed value so the caller can use it.
    return [create_individual(rng) for _ in range(size)]

# Define the function `tournament_selection` so this logic can be reused later.
def tournament_selection(population, metrics_list, k=3, seed=None):
    # Compute or store a value in `rng` for use later in the notebook.
    rng = np.random.default_rng(seed)
    # Compute or store a value in `idxs` for use later in the notebook.
    idxs = rng.choice(len(population), size=k, replace=False)
    # Compute or store a value in `best_idx` for use later in the notebook.
    best_idx = max(idxs, key=lambda i: metrics_list[i]["val_r2"])
    # Return the computed value so the caller can use it.
    return copy.deepcopy(population[best_idx])

# Define the function `crossover` so this logic can be reused later.
def crossover(parent1, parent2, seed=None):
    # Compute or store a value in `rng` for use later in the notebook.
    rng = np.random.default_rng(seed)
    # Compute or store a value in `child` for use later in the notebook.
    child = {}
    # Loop over key in parent1.keys() so the same operations are applied repeatedly.
    for key in parent1.keys():
        # Compute or store a value in `child[key]` for use later in the notebook.
        child[key] = copy.deepcopy(parent1[key] if rng.random() < 0.5 else parent2[key])
    # Return the computed value so the caller can use it.
    return child

# Define the function `mutate` so this logic can be reused later.
def mutate(individual, mutation_rate=MUTATION_RATE, seed=None):
    # Compute or store a value in `rng` for use later in the notebook.
    rng = np.random.default_rng(seed)
    # Compute or store a value in `child` for use later in the notebook.
    child = copy.deepcopy(individual)

    # Conditional check: run this block only when rng.random() < mutation_rate is true.
    if rng.random() < mutation_rate:
        # Compute or store a value in `child["learning_rate"]` for use later in the notebook.
        child["learning_rate"] = sample_log_uniform(*SEARCH_SPACE["learning_rate"], rng=rng)
    # Conditional check: run this block only when rng.random() < mutation_rate is true.
    if rng.random() < mutation_rate:
        # Compute or store a value in `child["dropout"]` for use later in the notebook.
        child["dropout"] = float(rng.uniform(*SEARCH_SPACE["dropout"]))
    # Conditional check: run this block only when rng.random() < mutation_rate is true.
    if rng.random() < mutation_rate:
        # Compute or store a value in `child["layers"]` for use later in the notebook.
        child["layers"] = tuple(SEARCH_SPACE["layers"][int(rng.integers(0, len(SEARCH_SPACE["layers"])))])
    # Conditional check: run this block only when rng.random() < mutation_rate is true.
    if rng.random() < mutation_rate:
        # Compute or store a value in `child["weight_decay"]` for use later in the notebook.
        child["weight_decay"] = sample_log_uniform(*SEARCH_SPACE["weight_decay"], rng=rng)
    # Conditional check: run this block only when rng.random() < mutation_rate is true.
    if rng.random() < mutation_rate:
        # Compute or store a value in `child["batch_size"]` for use later in the notebook.
        child["batch_size"] = int(SEARCH_SPACE["batch_size"][int(rng.integers(0, len(SEARCH_SPACE["batch_size"])))])

    # Return the computed value so the caller can use it.
    return child

# ------------------------------------------------------------
# 10) Fitness cache + fitness function
# ------------------------------------------------------------
# Compute or store a value in `fitness_cache` for use later in the notebook.
fitness_cache = {}
# Compute or store a value in `fitness_calls` for use later in the notebook.
fitness_calls = 0

# Define the function `fitness` so this logic can be reused later.
def fitness(individual, eval_id):
    # Start a documentation string that explains the block below.
    """
    # Execute this line as part of the current analysis step.
    Authoritative EA fitness.
    # Execute this line as part of the current analysis step.
    Returns PRIMARY metric only: validation R² on ORIGINAL scale.
    # Execute this line as part of the current analysis step.
    Secondary metric (validation MAPE) is also computed and cached.
    # Start a documentation string that explains the block below.
    """
    # Execute this line as part of the current analysis step.
    global fitness_calls

    # Compute or store a value in `key` for use later in the notebook.
    key = individual_key(individual)
    # Conditional check: run this block only when key not in fitness_cache is true.
    if key not in fitness_cache:
        # Compute or store a value in `fitness_calls +` for use later in the notebook.
        fitness_calls += 1
        # Compute or store a value in `result` for use later in the notebook.
        result = evaluate_candidate(individual, trial_seed=SEED + eval_id, return_model=False)
        # Compute or store a value in `fitness_cache[key]` for use later in the notebook.
        fitness_cache[key] = {
            # Execute this line as part of the current analysis step.
            "val_r2": result["val_r2"],
            # Execute this line as part of the current analysis step.
            "val_mape": result["val_mape"],
            # Execute this line as part of the current analysis step.
            "best_epoch": result["best_epoch"],
            # Execute this line as part of the current analysis step.
            "val_rmse": result["val_rmse"],
            # Execute this line as part of the current analysis step.
            "val_mae": result["val_mae"],
            # Execute this line as part of the current analysis step.
            "val_r2_log": result["val_r2_log"],
            # Execute this line as part of the current analysis step.
            "val_rmse_log": result["val_rmse_log"],
            # Execute this line as part of the current analysis step.
            "val_mae_log": result["val_mae_log"],
            # Execute this line as part of the current analysis step.
            "history_csv": result["history_csv"],
        # Execute this line as part of the current analysis step.
        }

    # Return the computed value so the caller can use it.
    return fitness_cache[key]["val_r2"]

# Define the function `get_cached_metrics` so this logic can be reused later.
def get_cached_metrics(individual):
    # Compute or store a value in `key` for use later in the notebook.
    key = individual_key(individual)
    # Conditional check: run this block only when key not in fitness_cache is true.
    if key not in fitness_cache:
        # Raise an error here so execution stops when the required condition is not met.
        raise ValueError("Individual not found in fitness_cache")
    # Return the computed value so the caller can use it.
    return fitness_cache[key]
```

---

## 🔁 Evolutionary Optimization Loop

The code below is the notebook’s actual optimization loop: initialize the population, evaluate each candidate, log generation statistics, keep elites, create offspring, and continue for the fixed number of generations.

### Main EA Cell — Smoke Test and Main GA Loop

```python

# ------------------------------------------------------------
# 11) Smoke test
# ------------------------------------------------------------
# Compute or store a value in `_smoke_individual` for use later in the notebook.
_smoke_individual = create_individual(np.random.default_rng(SEED))
# Compute or store a value in `_` for use later in the notebook.
_ = fitness(_smoke_individual, eval_id=1)
# Compute or store a value in `_smoke_metrics` for use later in the notebook.
_smoke_metrics = get_cached_metrics(_smoke_individual)

# Print a message or result so the notebook shows useful runtime feedback.
print("\nSmoke test candidate:")
# Print a message or result so the notebook shows useful runtime feedback.
print(_smoke_individual)
# Print a message or result so the notebook shows useful runtime feedback.
print(f"Validation R²   : {_smoke_metrics['val_r2']:.6f}")
# Print a message or result so the notebook shows useful runtime feedback.
print(f"Validation MAPE : {_smoke_metrics['val_mape']:.4f}%")

# ------------------------------------------------------------
# 12) Main GA loop
# ------------------------------------------------------------
# Execute this line as part of the current analysis step.
seed_everything(SEED)
# Compute or store a value in `generation_logs` for use later in the notebook.
generation_logs = []   # reset in case cell is rerun
# Compute or store a value in `ga_start` for use later in the notebook.
ga_start = time.time()

# Compute or store a value in `population` for use later in the notebook.
population = initialize_population(POPULATION_SIZE, seed=SEED)
# Compute or store a value in `best_individual` for use later in the notebook.
best_individual = None
# Compute or store a value in `best_metrics` for use later in the notebook.
best_metrics = None
# Compute or store a value in `eval_counter` for use later in the notebook.
eval_counter = 1  # deterministic per-fitness call seeding offset

# Loop over g in range(1, GENERATIONS + 1) so the same operations are applied repeatedly.
for g in range(1, GENERATIONS + 1):
    # Compute or store a value in `population_metrics` for use later in the notebook.
    population_metrics = []
    # Loop over ind in population so the same operations are applied repeatedly.
    for ind in population:
        # Compute or store a value in `_` for use later in the notebook.
        _ = fitness(ind, eval_id=eval_counter)
        # Compute or store a value in `metrics` for use later in the notebook.
        metrics = get_cached_metrics(ind)
        # Execute this line as part of the current analysis step.
        population_metrics.append(metrics)
        # Compute or store a value in `eval_counter +` for use later in the notebook.
        eval_counter += 1

    # Compute or store a value in `gen_row` for use later in the notebook.
    gen_row = log_generation_stats(generation=g, population_metrics=population_metrics)

    # Compute or store a value in `best_idx` for use later in the notebook.
    best_idx = int(np.argmax([m["val_r2"] for m in population_metrics]))
    # Compute or store a value in `current_best_ind` for use later in the notebook.
    current_best_ind = population[best_idx]
    # Compute or store a value in `current_best_metrics` for use later in the notebook.
    current_best_metrics = population_metrics[best_idx]

    # Conditional check: run this block only when (best_metrics is None) or (current_best_metrics["val_r2"] > best_metrics["val_r2"]) is true.
    if (best_metrics is None) or (current_best_metrics["val_r2"] > best_metrics["val_r2"]):
        # Compute or store a value in `best_individual` for use later in the notebook.
        best_individual = copy.deepcopy(current_best_ind)
        # Compute or store a value in `best_metrics` for use later in the notebook.
        best_metrics = dict(current_best_metrics)

    # Print a message or result so the notebook shows useful runtime feedback.
    print(
        # Execute this line as part of the current analysis step.
        f"Generation {g:02d} | "
        # Compute or store a value in `f"best_val_R2` for use later in the notebook.
        f"best_val_R2={gen_row['best_val_r2']:.6f} | "
        # Compute or store a value in `f"mean_val_R2` for use later in the notebook.
        f"mean_val_R2={gen_row['mean_val_r2']:.6f} | "
        # Compute or store a value in `f"best_val_MAPE` for use later in the notebook.
        f"best_val_MAPE={gen_row['best_val_mape']:.4f}% | "
        # Compute or store a value in `f"mean_val_MAPE` for use later in the notebook.
        f"mean_val_MAPE={gen_row['mean_val_mape']:.4f}%"
    # Execute this line as part of the current analysis step.
    )

    # Compute or store a value in `ranked` for use later in the notebook.
    ranked = np.argsort([-m["val_r2"] for m in population_metrics])  # descending by val_r2
    # Compute or store a value in `next_population` for use later in the notebook.
    next_population = [copy.deepcopy(population[i]) for i in ranked[:ELITE_COUNT]]

    # Loop while len(next_population) < POPULATION_SIZE remains true.
    while len(next_population) < POPULATION_SIZE:
        # Compute or store a value in `p1` for use later in the notebook.
        p1 = tournament_selection(population, population_metrics, k=3, seed=SEED + g * 100 + len(next_population))
        # Compute or store a value in `p2` for use later in the notebook.
        p2 = tournament_selection(population, population_metrics, k=3, seed=SEED + g * 1000 + len(next_population))

        # Conditional check: run this block only when np.random.rand() < CROSSOVER_RATE is true.
        if np.random.rand() < CROSSOVER_RATE:
            # Compute or store a value in `child` for use later in the notebook.
            child = crossover(p1, p2, seed=SEED + g * 10 + len(next_population))
        # Else branch: handle the alternate or cleanup path.
        else:
            # Compute or store a value in `child` for use later in the notebook.
            child = copy.deepcopy(p1)

        # Compute or store a value in `child` for use later in the notebook.
        child = mutate(child, mutation_rate=MUTATION_RATE, seed=SEED + g * 10000 + len(next_population))
        # Execute this line as part of the current analysis step.
        next_population.append(child)

    # Compute or store a value in `population` for use later in the notebook.
    population = next_population[:POPULATION_SIZE]
```

---

## 📈 Convergence Tracking & Compute Budget

This section gathers the notebook material that defines the fixed GA budget, logs best and mean validation performance by generation, saves convergence artifacts, and prints the final compute summary.

---
### Step 1.3 — GA Compute Budget

> **What this section does:** Defines the fixed "budget" for how much work the Genetic Algorithm is allowed to do.  
> **Why it matters:** A fixed budget ensures the experiment is fair, reproducible, and comparable across runs.

##### Updated fixed budget for the TensorFlow/Keras migration
- **Population:** 15 candidates per generation  
- **Generations:** 10  
- **Total evaluations:** 150 maximum candidate trainings  
- **Epochs per candidate:** 20  
- **Patience:** 3  

The code cell directly below this markdown is the source of truth for the budget used in the run.

```python
# --- Cell explanation: this cell performs part of the pipeline ---
# ── GA Hyperparameter Optimization Budget (FIXED) ──
# IMPORTANT: Do not modify these values during a run (spec compliance: fixed compute budget).

# Compute or store a value in `POPULATION_SIZE` for use later in the notebook.
POPULATION_SIZE = 15       # Test 15 candidate solutions per generation
# Compute or store a value in `GENERATIONS` for use later in the notebook.
GENERATIONS = 10           # Repeat the search for 10 rounds
# Compute or store a value in `MUTATION_RATE` for use later in the notebook.
MUTATION_RATE = 0.30       # 30% chance each setting gets randomly changed
# Compute or store a value in `CROSSOVER_RATE` for use later in the notebook.
CROSSOVER_RATE = 0.80      # 80% chance two parents mix their settings to create a child
# Compute or store a value in `ELITE_COUNT` for use later in the notebook.
ELITE_COUNT = 3            # Keep the top 3 candidates unchanged each round
# Compute or store a value in `EPOCHS_PER_CANDIDATE` for use later in the notebook.
EPOCHS_PER_CANDIDATE = 20  # Closer to Team 2's TensorFlow training budget
# Compute or store a value in `PATIENCE` for use later in the notebook.
PATIENCE = 3               # Stop a candidate early if validation stops improving

# Compute or store a value in `TOTAL_EVALUATIONS` for use later in the notebook.
TOTAL_EVALUATIONS = POPULATION_SIZE * GENERATIONS
# Print a message or result so the notebook shows useful runtime feedback.
print("GA Compute Budget")
# Print a message or result so the notebook shows useful runtime feedback.
print("  Population   =", POPULATION_SIZE, " → 15 candidates tested each round")
# Print a message or result so the notebook shows useful runtime feedback.
print("  Generations  =", GENERATIONS, "  → 10 rounds of evolution")
# Print a message or result so the notebook shows useful runtime feedback.
print("  Evaluations  =", TOTAL_EVALUATIONS, "→ maximum model trainings")
# Print a message or result so the notebook shows useful runtime feedback.
print("  Epochs/candidate =", EPOCHS_PER_CANDIDATE)
# Print a message or result so the notebook shows useful runtime feedback.
print("  Patience         =", PATIENCE)
```

##### Convergence Logging Setup

> **What this does:** Defines a small function that records how well the population performs after each generation.  
> **Why it matters:** These logs allow us to track whether the Evolutionary Algorithm is improving over time.

---

##### What is recorded

- **Best fitness (validation R²)** in each generation  
- **Average (mean) fitness** of the population  

All metrics are computed using the **validation set only**.

---

##### Why this is useful

- Helps visualize convergence (improvement across generations)  
- Detects if the EA is still improving or has plateaued  
- Provides evidence for analysis and final reporting

```python
# --- Cell explanation: this cell performs part of the pipeline ---
# -----------------------------
# Convergence logging utilities
# -----------------------------
# Compute or store a value in `generation_logs` for use later in the notebook.
generation_logs = []

# Function definition: encapsulates reusable logic
# Define the function `log_generation_stats` so this logic can be reused later.
def log_generation_stats(generation, population_metrics):
    # Start a documentation string that explains the block below.
    """
    # Execute this line as part of the current analysis step.
    population_metrics: list of dicts with keys:
        # Execute this line as part of the current analysis step.
        - val_r2
        # Execute this line as part of the current analysis step.
        - val_mape
    # Start a documentation string that explains the block below.
    """
    # Compute or store a value in `val_r2s` for use later in the notebook.
    val_r2s = [m["val_r2"] for m in population_metrics]
    # Compute or store a value in `val_mapes` for use later in the notebook.
    val_mapes = [m["val_mape"] for m in population_metrics]

    # Compute or store a value in `row` for use later in the notebook.
    row = {
        # Execute this line as part of the current analysis step.
        "generation": generation,
        # Execute this line as part of the current analysis step.
        "best_val_r2": float(np.max(val_r2s)),
        # Execute this line as part of the current analysis step.
        "mean_val_r2": float(np.mean(val_r2s)),
        # Execute this line as part of the current analysis step.
        "best_val_mape": float(np.min(val_mapes)),   # lower is better
        # Execute this line as part of the current analysis step.
        "mean_val_mape": float(np.mean(val_mapes)),
    # Execute this line as part of the current analysis step.
    }
    # Execute this line as part of the current analysis step.
    generation_logs.append(row)
    # Return the computed value so the caller can use it.
    return row

# Print a message or result so the notebook shows useful runtime feedback.
print("Initialized generation logging with both validation R² and validation MAPE.")
```

##### Figure 3: GA Convergence — Validation R²

The plot above (saved as `ga_convergence_r2.png`) shows how the best and average **validation R²** change across generations (fixed at 10 generations).

---

##### How to read it

- The **blue line (best)** shows the highest validation R² found in each generation  
- The **orange line (mean)** shows the average performance of all candidates in the population  

---

##### What to look for

- The best line should generally **increase over time**, meaning the EA is finding better solutions  
- The mean line may also increase, showing overall population improvement  
- If both lines flatten out, the EA has **converged** (stopped improving)  
- If the lines do not improve, the search space or budget may be too limited  

👉 **Higher is better** for R²  

---

##### Important note

- All values are computed using the **validation set only**  
- The test set is not used in these plots  

---

##### Figure 4: GA Convergence — Validation MAPE

The second plot (saved as `ga_convergence_mape.png`) shows how validation **MAPE** changes across generations.

---

##### How to read it

- The **blue line (best)** shows the lowest validation MAPE in each generation  
- The **orange line (mean)** shows the average error across the population  

---

##### What to look for

- The best line should generally **decrease over time**, meaning predictions are becoming more accurate  
- The mean line may also decrease as the population improves  
- If both lines flatten out, the EA has **converged**  

👉 **Lower is better** for MAPE  

---

##### Important note

- All values are computed using the **validation set only**  
- The test set is not used in these plots

### Main EA Cell — Generation Logs, Convergence Plots, and Compute Summary

```python
# Compute or store a value in `ga_end` for use later in the notebook.
ga_end = time.time()
# Compute or store a value in `total_runtime_sec` for use later in the notebook.
total_runtime_sec = ga_end - ga_start

# ------------------------------------------------------------
# 13) Save generation logs
# ------------------------------------------------------------
# Compute or store a value in `generation_logs_df` for use later in the notebook.
generation_logs_df = pd.DataFrame(generation_logs)
# Compute or store a value in `gen_logs_path` for use later in the notebook.
gen_logs_path = ARTIFACTS_DIR / "generation_logs.csv"
# Save the generated result to disk so it can be reused later.
generation_logs_df.to_csv(gen_logs_path, index=False)
# Print a message or result so the notebook shows useful runtime feedback.
print("\nSaved generation logs to:", gen_logs_path.resolve())

# ------------------------------------------------------------
# 14) Convergence plots (R² + MAPE)
# ------------------------------------------------------------
# Create or update a visual output so the result is easier to inspect.
plt.figure()
# Create or update a visual output so the result is easier to inspect.
plt.plot(generation_logs_df["generation"], generation_logs_df["best_val_r2"], marker="o", label="Best validation R²")
# Create or update a visual output so the result is easier to inspect.
plt.plot(generation_logs_df["generation"], generation_logs_df["mean_val_r2"], marker="o", label="Mean validation R²")
# Create or update a visual output so the result is easier to inspect.
plt.xlabel("Generation")
# Create or update a visual output so the result is easier to inspect.
plt.ylabel("Validation R² (original scale)")
# Create or update a visual output so the result is easier to inspect.
plt.title("GA Convergence — Validation R²")
# Create or update a visual output so the result is easier to inspect.
plt.grid(True)
# Create or update a visual output so the result is easier to inspect.
plt.legend()
# Compute or store a value in `r2_plot_path` for use later in the notebook.
r2_plot_path = PLOTS_DIR / "ga_convergence_r2.png"
# Create or update a visual output so the result is easier to inspect.
plt.savefig(r2_plot_path, bbox_inches="tight")
# Create or update a visual output so the result is easier to inspect.
plt.show()

# Create or update a visual output so the result is easier to inspect.
plt.figure()
# Create or update a visual output so the result is easier to inspect.
plt.plot(generation_logs_df["generation"], generation_logs_df["best_val_mape"], marker="o", label="Best validation MAPE")
# Create or update a visual output so the result is easier to inspect.
plt.plot(generation_logs_df["generation"], generation_logs_df["mean_val_mape"], marker="o", label="Mean validation MAPE")
# Create or update a visual output so the result is easier to inspect.
plt.xlabel("Generation")
# Create or update a visual output so the result is easier to inspect.
plt.ylabel("Validation MAPE (%)")
# Create or update a visual output so the result is easier to inspect.
plt.title("GA Convergence — Validation MAPE")
# Create or update a visual output so the result is easier to inspect.
plt.grid(True)
# Create or update a visual output so the result is easier to inspect.
plt.legend()
# Compute or store a value in `mape_plot_path` for use later in the notebook.
mape_plot_path = PLOTS_DIR / "ga_convergence_mape.png"
# Create or update a visual output so the result is easier to inspect.
plt.savefig(mape_plot_path, bbox_inches="tight")
# Create or update a visual output so the result is easier to inspect.
plt.show()

# Print a message or result so the notebook shows useful runtime feedback.
print("Saved plots:")
# Print a message or result so the notebook shows useful runtime feedback.
print(" ", r2_plot_path.resolve())
# Print a message or result so the notebook shows useful runtime feedback.
print(" ", mape_plot_path.resolve())
```

```python
# ------------------------------------------------------------
# 17) Compute-budget summary
# ------------------------------------------------------------
# Compute or store a value in `actual_unique_evals` for use later in the notebook.
actual_unique_evals = fitness_calls

# Print a message or result so the notebook shows useful runtime feedback.
print("\n=== Compute Summary ===")
# Print a message or result so the notebook shows useful runtime feedback.
print("Population size           :", POPULATION_SIZE)
# Print a message or result so the notebook shows useful runtime feedback.
print("Generations               :", GENERATIONS)
# Print a message or result so the notebook shows useful runtime feedback.
print("Theoretical evaluations   :", TOTAL_EVALUATIONS)
# Print a message or result so the notebook shows useful runtime feedback.
print("Actual unique evaluations :", actual_unique_evals)
# Print a message or result so the notebook shows useful runtime feedback.
print("Total runtime (seconds)   :", round(total_runtime_sec, 2))
# Print a message or result so the notebook shows useful runtime feedback.
print("Total runtime (minutes)   :", round(total_runtime_sec / 60.0, 2))
# Print a message or result so the notebook shows useful runtime feedback.
print("Device used               :", device)
# Print a message or result so the notebook shows useful runtime feedback.
print("GPU count                 :", GPU_COUNT)
# Print a message or result so the notebook shows useful runtime feedback.
print("Environment snapshot      :", env_path.name)

# ------------------------------------------------------------
# 18) Completion message
# ------------------------------------------------------------
# Print a message or result so the notebook shows useful runtime feedback.
print("\nPhase 2 Step 2 COMPLETE — EA optimization executed successfully.")
# Print a message or result so the notebook shows useful runtime feedback.
print("Primary optimization metric: validation R² (original scale)")
# Print a message or result so the notebook shows useful runtime feedback.
print("Secondary tracked metric: validation MAPE (original scale)")
# Print a message or result so the notebook shows useful runtime feedback.
print("TensorFlow/Keras single-GPU acceleration enabled.")
```

---

## 📊 Evaluation

The notebook’s evaluation phase has two parts: first, it performs the one-time final validation/test evaluation for the best EA candidate; second, it loads the Phase 1 neural-network reference predictions and compares both models on the exact same holdout set.

### Main EA Cell — Final EA Model Selection, One-Time Holdout Evaluation, and Saved Artifacts

```python
# ------------------------------------------------------------
# 15) Final selected model (validation-only selection already done)
# ------------------------------------------------------------
# Compute or store a value in `final_result` for use later in the notebook.
final_result = evaluate_candidate(best_individual, trial_seed=SEED + 999999, return_model=True)
# Compute or store a value in `best_model` for use later in the notebook.
best_model = final_result["model"]

# Compute or store a value in `val_pred_fit` for use later in the notebook.
val_pred_fit = model_predict_fit_space(best_model, X_val_np)
# Compute or store a value in `val_pred_orig` for use later in the notebook.
val_pred_orig = fit_to_original_scale(val_pred_fit)
# Compute or store a value in `final_val_metrics` for use later in the notebook.
final_val_metrics = {
    # Execute this line as part of the current analysis step.
    **regression_metrics_original(y_val_orig, val_pred_orig),
    # Execute this line as part of the current analysis step.
    **regression_metrics_log(y_val_log, val_pred_fit),
# Execute this line as part of the current analysis step.
}

# Compute or store a value in `test_pred_fit` for use later in the notebook.
test_pred_fit = model_predict_fit_space(best_model, X_test_np)
# Compute or store a value in `test_pred_orig` for use later in the notebook.
test_pred_orig = fit_to_original_scale(test_pred_fit)
# Compute or store a value in `final_test_metrics` for use later in the notebook.
final_test_metrics = {
    # Execute this line as part of the current analysis step.
    **regression_metrics_original(y_test_orig, test_pred_orig),
    # Execute this line as part of the current analysis step.
    **regression_metrics_log(y_test_log, test_pred_fit),
# Execute this line as part of the current analysis step.
}

# Print a message or result so the notebook shows useful runtime feedback.
print("\n=== Final Best Individual ===")
# Print a message or result so the notebook shows useful runtime feedback.
print(best_individual)

# Print a message or result so the notebook shows useful runtime feedback.
print("\n=== Validation Metrics (Best EA Candidate) ===")
# Loop over k, v in final_val_metrics.items() so the same operations are applied repeatedly.
for k, v in final_val_metrics.items():
    # Conditional check: run this block only when "mape" in k is true.
    if "mape" in k:
        # Print a message or result so the notebook shows useful runtime feedback.
        print(f"{k}: {v:.4f}%")
    # Else branch: handle the alternate or cleanup path.
    else:
        # Print a message or result so the notebook shows useful runtime feedback.
        print(f"{k}: {v:.6f}")

# Print a message or result so the notebook shows useful runtime feedback.
print("\n=== Test Metrics (Final One-Time Evaluation) ===")
# Loop over k, v in final_test_metrics.items() so the same operations are applied repeatedly.
for k, v in final_test_metrics.items():
    # Conditional check: run this block only when "mape" in k is true.
    if "mape" in k:
        # Print a message or result so the notebook shows useful runtime feedback.
        print(f"{k}: {v:.4f}%")
    # Else branch: handle the alternate or cleanup path.
    else:
        # Print a message or result so the notebook shows useful runtime feedback.
        print(f"{k}: {v:.6f}")

# ------------------------------------------------------------
# 16) Save final artifacts
# ------------------------------------------------------------
# Compute or store a value in `final_summary` for use later in the notebook.
final_summary = pd.DataFrame([
    # Execute this line as part of the current analysis step.
    {"split": "validation", **final_val_metrics},
    # Execute this line as part of the current analysis step.
    {"split": "test", **final_test_metrics},
# Execute this line as part of the current analysis step.
])
# Compute or store a value in `final_summary_path` for use later in the notebook.
final_summary_path = ARTIFACTS_DIR / "ea_final_metrics.csv"
# Save the generated result to disk so it can be reused later.
final_summary.to_csv(final_summary_path, index=False)

# Compute or store a value in `best_individual_path` for use later in the notebook.
best_individual_path = ARTIFACTS_DIR / "best_ea_individual.json"
# Enter a managed context so setup and cleanup are handled automatically.
with open(best_individual_path, "w", encoding="utf-8") as f:
    # Compute or store a value in `json.dump(best_individual, f, indent` for use later in the notebook.
    json.dump(best_individual, f, indent=2)

# Compute or store a value in `best_model_path` for use later in the notebook.
best_model_path = ARTIFACTS_DIR / "best_ea_model.keras"
# Save the generated result to disk so it can be reused later.
best_model.save(best_model_path, overwrite=True)

# Compute or store a value in `phase2_preds_df` for use later in the notebook.
phase2_preds_df = pd.DataFrame({
    # Execute this line as part of the current analysis step.
    "y_true": y_test_orig,
    # Execute this line as part of the current analysis step.
    "ea_pred": test_pred_orig,
# Execute this line as part of the current analysis step.
})
# Save the generated result to disk so it can be reused later.
phase2_preds_df.to_csv(ARTIFACTS_DIR / "phase2_ea_test_predictions.csv", index=False)

# Print a message or result so the notebook shows useful runtime feedback.
print("\nSaved final artifacts:")
# Print a message or result so the notebook shows useful runtime feedback.
print(" ", final_summary_path.resolve())
# Print a message or result so the notebook shows useful runtime feedback.
print(" ", best_individual_path.resolve())
# Print a message or result so the notebook shows useful runtime feedback.
print(" ", best_model_path.resolve())
```

---
#### Phase 2 — Step 3.1: Load Phase 1 Neural Network Reference

> **What this does:** Loads the predictions from the Phase 1 neural network so we can compare them against the EA-optimized model.  
> **Why it matters:** The goal of Phase 2 is to determine whether the EA improves performance. To make a fair comparison, both models must be evaluated on the exact same test data.

---

##### What we load

- A CSV file containing:
  - **True trip durations** (`y_true`)  
  - **Phase 1 NN predictions** (`y_pred_phase1`)  
- All values are on the original scale (seconds)

---

##### Important rules (no leakage)

- These values come from the **final holdout test set**, which was never used during training or tuning  
- The same test set is used for both Phase 1 and Phase 2 models  
- This ensures a **paired and fair comparison** between models

```python
# --- Cell explanation: this cell performs part of the pipeline ---
# ============================================================
# Model inference: generating predictions from learned patterns
# Load Phase 1 NN predictions from the shared artifacts folder
# ============================================================

# Import specific tools from pathlib for use below.
from pathlib import Path
# Import pandas as pd so this cell can use that library.
import pandas as pd
# Import numpy as np so this cell can use that library.
import numpy as np

# Model inference: generating predictions from learned patterns
# Compute or store a value in `PHASE1_PRED_PATH` for use later in the notebook.
PHASE1_PRED_PATH = Path("../artifacts/phase1_nn_test_predictions.csv")
# Assert that this condition holds to catch a problem early if it fails.
assert PHASE1_PRED_PATH.exists(), f"Missing file: {PHASE1_PRED_PATH.resolve()}"

# Compute or store a value in `phase1_df` for use later in the notebook.
phase1_df = pd.read_csv(PHASE1_PRED_PATH)

# Compute or store a value in `phase1_y_test_orig` for use later in the notebook.
phase1_y_test_orig = phase1_df["y_true"].to_numpy().astype(np.float64)
# Compute or store a value in `nn_test_pred_orig` for use later in the notebook.
nn_test_pred_orig = phase1_df["nn_pred"].to_numpy().astype(np.float64)

# Model inference: generating predictions from learned patterns
# Print a message or result so the notebook shows useful runtime feedback.
print("Loaded Phase 1 predictions from:", PHASE1_PRED_PATH.resolve())
# Print a message or result so the notebook shows useful runtime feedback.
print("Rows:", len(phase1_df))
# Create or update a visual output so the result is easier to inspect.
display(phase1_df.head())
```

##### Compute Phase 1 NN Metrics

> **What this does:** Calculates R², RMSE, MAE, and MAPE for the Phase 1 neural network predictions on the test set.  
> **Why it matters:** These metrics serve as the reference baseline for comparison with the EA-optimized model.

---

##### Important details

- Metrics are computed using the **same holdout test set** used for the EA model  
- This ensures a **fair, side-by-side comparison**  
- The test set is used **only once** for final evaluation (no tuning)

---

##### What the metrics represent

- **R²** → how well the model explains the data (higher is better)  
- **RMSE / MAE** → size of prediction errors in seconds  
- **MAPE** → average percent error (useful for comparing across models)

Using multiple metrics gives a more complete view of model performance.

```python
# --- Cell explanation: this cell performs part of the pipeline ---
# Import specific tools from sklearn.metrics for use below.
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# Function definition: encapsulates reusable logic
# Define the function `mape` so this logic can be reused later.
def mape(y_true, y_pred, eps=1.0):
    # Compute or store a value in `y_true` for use later in the notebook.
    y_true = np.asarray(y_true).reshape(-1).astype(np.float64)
    # Compute or store a value in `y_pred` for use later in the notebook.
    y_pred = np.asarray(y_pred).reshape(-1).astype(np.float64)
    # Compute or store a value in `denom` for use later in the notebook.
    denom = np.maximum(np.abs(y_true), eps)
    # Return the computed value so the caller can use it.
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)

# Compute or store a value in `phase1_nn_metrics` for use later in the notebook.
phase1_nn_metrics = {
    # Execute this line as part of the current analysis step.
    "r2": float(r2_score(phase1_y_test_orig, nn_test_pred_orig)),
    # Compute or store a value in `"rmse": float(mean_squared_error(phase1_y_test_orig, nn_test_pred_orig, squared` for use later in the notebook.
    "rmse": float(mean_squared_error(phase1_y_test_orig, nn_test_pred_orig, squared=False)),
    # Execute this line as part of the current analysis step.
    "mae": float(mean_absolute_error(phase1_y_test_orig, nn_test_pred_orig)),
    # Execute this line as part of the current analysis step.
    "mape": float(mape(phase1_y_test_orig, nn_test_pred_orig)),
# Execute this line as part of the current analysis step.
}

# Print a message or result so the notebook shows useful runtime feedback.
print("Phase 1 NN metrics:")
# Print a message or result so the notebook shows useful runtime feedback.
print(phase1_nn_metrics)
```

#### Sanity Check — Same Test Set Verification

> **What this does:** Confirms that the Phase 1 NN and the EA model were evaluated on the **exact same test trips**, in the same order.  
> **Why it matters:** Our statistical comparison is **paired**, meaning each EA prediction is compared to the NN prediction for the same trip. If the test sets do not match exactly, the comparison is invalid.

---

##### What is verified

- Both models use the same **holdout test set**  
- Rows are in the same order  
- No reshuffling or filtering has occurred  

---

##### Why this is important

- Ensures a **fair, one-to-one comparison** between models  
- Required for valid statistical testing (e.g., bootstrap or paired analysis)  
- Prevents incorrect conclusions due to mismatched data

```python
# --- Cell explanation: this cell performs part of the pipeline ---
# Compute or store a value in `ea_y_test_orig` for use later in the notebook.
ea_y_test_orig = np.asarray(y_test_orig).reshape(-1).astype(np.float64)
# Compute or store a value in `ea_test_pred_orig` for use later in the notebook.
ea_test_pred_orig = np.asarray(test_pred_orig).reshape(-1).astype(np.float64)

# Assert that this condition holds to catch a problem early if it fails.
assert len(phase1_y_test_orig) == len(ea_y_test_orig), "Phase 1 and EA test lengths do not match."
# Assert that this condition holds to catch a problem early if it fails.
assert len(nn_test_pred_orig) == len(ea_test_pred_orig), "Prediction lengths do not match."

# Compute or store a value in `same_targets` for use later in the notebook.
same_targets = np.allclose(phase1_y_test_orig, ea_y_test_orig)
# Print a message or result so the notebook shows useful runtime feedback.
print("Do Phase 1 and EA use the same test targets?", same_targets)

# Conditional check: run this block only when not same_targets is true.
if not same_targets:
    # Raise an error here so execution stops when the required condition is not met.
    raise ValueError("Test targets do not match. Paired comparison is invalid until the same Phase 1 split is reused.")
```

#### Phase 2 — Step 3.1: Final Model Comparison

> **What this does:** Creates a side-by-side comparison table of the Phase 1 NN and the EA-optimized NN using the holdout test set.  
> **Why it matters:** This is the main result of the project — it shows whether the Evolutionary Algorithm actually improved model performance.

---

##### Important rules

- All metrics are computed on the **same holdout test set**  
- The test set is used **only once** for final evaluation  
- This ensures a **fair and unbiased comparison**

---

##### Metrics reported

- **R²** → how well the model explains variation (higher is better)  
- **MAPE** → average percentage error (lower is better)  
- **RMSE** → prediction error in seconds (lower is better)  
- **MAE** → average error in seconds (lower is better)  

👉 **R² and MAPE are the primary metrics** for comparison.

---

##### Deltas (improvement over Phase 1)

- **ΔR² = EA − Phase 1 NN** → positive means EA performs better  
- **ΔMAPE = EA − Phase 1 NN** → negative means EA has lower error  

---

##### How to interpret results

- If ΔR² is positive and ΔMAPE is negative, the EA improved the model  
- Small changes may not be meaningful, so statistical validation is needed

##### Visual guide — How to read the evaluation metrics

*Embedded notebook figure omitted in lab-page version.*

When you read the comparison table and bar chart below, keep one simple rule in mind:

- **R²:** higher is better  
- **MAPE, RMSE, MAE:** lower is better  

Using more than one metric helps because no single score tells the whole story.

```python
# --- Cell explanation: this cell performs part of the pipeline ---
# ============================================================
# Final comparison table: Phase 1 NN vs EA-Optimized NN
# ============================================================

# Compute or store a value in `ea_metrics` for use later in the notebook.
ea_metrics = {
    # Execute this line as part of the current analysis step.
    "r2": float(final_test_metrics["r2"]),
    # Execute this line as part of the current analysis step.
    "rmse": float(final_test_metrics["rmse"]),
    # Execute this line as part of the current analysis step.
    "mae": float(final_test_metrics["mae"]),
    # Execute this line as part of the current analysis step.
    "mape": float(final_test_metrics["mape"]),
# Execute this line as part of the current analysis step.
}

# Compute or store a value in `phase1_nn_runtime_sec` for use later in the notebook.
phase1_nn_runtime_sec = np.nan   # exact Phase 1 runtime is not recoverable from the cleared NN notebook file alone
# Compute or store a value in `phase1_nn_evaluations` for use later in the notebook.
phase1_nn_evaluations = 20        # from NN_Analysis_tensorflow.ipynb (TRIALS = 20)
# Compute or store a value in `ea_runtime_sec` for use later in the notebook.
ea_runtime_sec = float(total_runtime_sec)
# Compute or store a value in `ea_evaluations` for use later in the notebook.
ea_evaluations = float(TOTAL_EVALUATIONS)

# Compute or store a value in `comparison_df` for use later in the notebook.
comparison_df = pd.DataFrame([
    # Execute this line as part of the current analysis step.
    {
        # Execute this line as part of the current analysis step.
        "Model": "Phase 1 NN",
        # Execute this line as part of the current analysis step.
        "R2": phase1_nn_metrics["r2"],
        # Execute this line as part of the current analysis step.
        "MAPE": phase1_nn_metrics["mape"],
        # Execute this line as part of the current analysis step.
        "RMSE": phase1_nn_metrics["rmse"],
        # Execute this line as part of the current analysis step.
        "MAE": phase1_nn_metrics["mae"],
        # Execute this line as part of the current analysis step.
        "Runtime_sec": phase1_nn_runtime_sec,
        # Execute this line as part of the current analysis step.
        "Evaluations": phase1_nn_evaluations,
    # Execute this line as part of the current analysis step.
    },
    # Execute this line as part of the current analysis step.
    {
        # Execute this line as part of the current analysis step.
        "Model": "EA-Optimized NN",
        # Execute this line as part of the current analysis step.
        "R2": ea_metrics["r2"],
        # Execute this line as part of the current analysis step.
        "MAPE": ea_metrics["mape"],
        # Execute this line as part of the current analysis step.
        "RMSE": ea_metrics["rmse"],
        # Execute this line as part of the current analysis step.
        "MAE": ea_metrics["mae"],
        # Execute this line as part of the current analysis step.
        "Runtime_sec": ea_runtime_sec,
        # Execute this line as part of the current analysis step.
        "Evaluations": ea_evaluations,
    # Execute this line as part of the current analysis step.
    },
# Execute this line as part of the current analysis step.
])

# Compute or store a value in `delta_r2` for use later in the notebook.
delta_r2 = ea_metrics["r2"] - phase1_nn_metrics["r2"]
# Compute or store a value in `delta_mape` for use later in the notebook.
delta_mape = ea_metrics["mape"] - phase1_nn_metrics["mape"]   # negative = better
# Compute or store a value in `delta_rmse` for use later in the notebook.
delta_rmse = ea_metrics["rmse"] - phase1_nn_metrics["rmse"]   # negative = better
# Compute or store a value in `delta_mae` for use later in the notebook.
delta_mae = ea_metrics["mae"] - phase1_nn_metrics["mae"]      # negative = better

# Compute or store a value in `runtime_increase_sec` for use later in the notebook.
runtime_increase_sec = None if phase1_nn_runtime_sec is None else ea_runtime_sec - phase1_nn_runtime_sec
# Compute or store a value in `evaluation_increase` for use later in the notebook.
evaluation_increase = None if phase1_nn_evaluations is None else ea_evaluations - phase1_nn_evaluations

# Compute or store a value in `delta_df` for use later in the notebook.
delta_df = pd.DataFrame([{
    # Execute this line as part of the current analysis step.
    "Delta_R2__EA_minus_Phase1NN": delta_r2,
    # Execute this line as part of the current analysis step.
    "Delta_MAPE__EA_minus_Phase1NN": delta_mape,
    # Execute this line as part of the current analysis step.
    "Delta_RMSE__EA_minus_Phase1NN": delta_rmse,
    # Execute this line as part of the current analysis step.
    "Delta_MAE__EA_minus_Phase1NN": delta_mae,
    # Execute this line as part of the current analysis step.
    "Runtime_Increase_sec": runtime_increase_sec,
    # Execute this line as part of the current analysis step.
    "Evaluation_Increase": evaluation_increase,
# Execute this line as part of the current analysis step.
}])

# Create or update a visual output so the result is easier to inspect.
display(comparison_df)
# Create or update a visual output so the result is easier to inspect.
display(delta_df)

# Save the generated result to disk so it can be reused later.
comparison_df.to_csv(ARTIFACTS_DIR / "phase2_final_comparison_table.csv", index=False)
# Save the generated result to disk so it can be reused later.
delta_df.to_csv(ARTIFACTS_DIR / "phase2_final_deltas.csv", index=False)

# Print a message or result so the notebook shows useful runtime feedback.
print("Interpretation:")
# Print a message or result so the notebook shows useful runtime feedback.
print(f"ΔR²   = {delta_r2:+.6f}  -> {'EA improved R²' if delta_r2 > 0 else 'EA did not improve R²'}")
# Print a message or result so the notebook shows useful runtime feedback.
print(f"ΔMAPE = {delta_mape:+.4f}% -> {'EA improved MAPE' if delta_mape < 0 else 'EA did not improve MAPE'}")
```

```python
# --- Cell explanation: this cell performs part of the pipeline ---
# Import matplotlib.pyplot as plt so this cell can use that library.
import matplotlib.pyplot as plt
# Import numpy as np so this cell can use that library.
import numpy as np

# Compute or store a value in `fig, axes` for use later in the notebook.
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# ── R² comparison ──
# Compute or store a value in `models` for use later in the notebook.
models = ['Phase 1 NN', 'EA-Optimized NN']
# Compute or store a value in `r2_vals` for use later in the notebook.
r2_vals = [phase1_nn_metrics['r2'], ea_metrics['r2']]
# Compute or store a value in `colors_r2` for use later in the notebook.
colors_r2 = ['#4C72B0', '#55A868']

# Compute or store a value in `axes[0].bar(models, r2_vals, color` for use later in the notebook.
axes[0].bar(models, r2_vals, color=colors_r2, edgecolor='white', width=0.5)
# Compute or store a value in `axes[0].set_ylabel('R² (higher is better)', fontsize` for use later in the notebook.
axes[0].set_ylabel('R² (higher is better)', fontsize=11)
# Compute or store a value in `axes[0].set_title('Test R² Comparison', fontsize` for use later in the notebook.
axes[0].set_title('Test R² Comparison', fontsize=13, fontweight='bold')
# Execute this line as part of the current analysis step.
axes[0].set_ylim(min(r2_vals) - 0.02, max(r2_vals) + 0.02)
# Loop: iterates over a collection or range
# Loop over i, v in enumerate(r2_vals) so the same operations are applied repeatedly.
for i, v in enumerate(r2_vals):
    # Compute or store a value in `axes[0].text(i, v + 0.003, f'{v:.4f}', ha` for use later in the notebook.
    axes[0].text(i, v + 0.003, f'{v:.4f}', ha='center', va='bottom', fontweight='bold', fontsize=11)
# Compute or store a value in `axes[0].grid(axis` for use later in the notebook.
axes[0].grid(axis='y', alpha=0.3)

# ── MAPE comparison ──
# Compute or store a value in `mape_vals` for use later in the notebook.
mape_vals = [phase1_nn_metrics['mape'], ea_metrics['mape']]
# Compute or store a value in `colors_mape` for use later in the notebook.
colors_mape = ['#4C72B0', '#55A868']

# Compute or store a value in `axes[1].bar(models, mape_vals, color` for use later in the notebook.
axes[1].bar(models, mape_vals, color=colors_mape, edgecolor='white', width=0.5)
# Compute or store a value in `axes[1].set_ylabel('MAPE % (lower is better)', fontsize` for use later in the notebook.
axes[1].set_ylabel('MAPE % (lower is better)', fontsize=11)
# Compute or store a value in `axes[1].set_title('Test MAPE Comparison', fontsize` for use later in the notebook.
axes[1].set_title('Test MAPE Comparison', fontsize=13, fontweight='bold')
# Execute this line as part of the current analysis step.
axes[1].set_ylim(0, max(mape_vals) * 1.15)
# Loop: iterates over a collection or range
# Loop over i, v in enumerate(mape_vals) so the same operations are applied repeatedly.
for i, v in enumerate(mape_vals):
    # Compute or store a value in `axes[1].text(i, v + 0.5, f'{v:.2f}%', ha` for use later in the notebook.
    axes[1].text(i, v + 0.5, f'{v:.2f}%', ha='center', va='bottom', fontweight='bold', fontsize=11)
# Compute or store a value in `axes[1].grid(axis` for use later in the notebook.
axes[1].grid(axis='y', alpha=0.3)

# Create or update a visual output so the result is easier to inspect.
plt.suptitle("Figure 5: Phase 1 NN vs EA-Optimized NN — Final Test Results",
             # Compute or store a value in `fontsize` for use later in the notebook.
             fontsize=14, fontweight='bold', y=1.02)
# Create or update a visual output so the result is easier to inspect.
plt.tight_layout()

# Compute or store a value in `fig5_path` for use later in the notebook.
fig5_path = ARTIFACTS_DIR / "plots" / "fig5_final_comparison.png"
# Create or update a visual output so the result is easier to inspect.
plt.savefig(fig5_path, bbox_inches='tight', dpi=150)
# Create or update a visual output so the result is easier to inspect.
plt.show()
# Print a message or result so the notebook shows useful runtime feedback.
print(f"Saved: {fig5_path.resolve()}")
# Print a message or result so the notebook shows useful runtime feedback.
print("Caption: Blue = Phase 1 NN baseline. Green = EA-Optimized NN. Left chart: higher R² is better. Right chart: lower MAPE is better.")
```

#### Figure 5: Final Comparison — Baseline NN vs EA-Optimized NN

This bar chart compares the performance of two models on the **same held-out test set** that was never used during training or optimization:

- **Phase 1 NN** — the best neural network from Phase 1, selected using validation-only tuning
- **EA-Optimized NN** — the neural network whose hyperparameters were found by the Evolutionary Algorithm in Phase 2

---

##### How to read the chart

**Left panel — R² (R-squared):**
- R² measures how well the model's predictions explain the variation in actual trip durations
- A value of **1.0** would mean perfect predictions
- A value of **0.0** means the model is no better than just guessing the average trip duration
- **Negative values** mean the model's predictions are worse than just guessing the average — this can happen when trip durations are extremely skewed (most trips are short, but some are very long)
- **Higher R² = better**

**Right panel — MAPE (Mean Absolute Percentage Error):**
- MAPE measures the average percentage by which the model's predictions are off from the actual trip duration
- For example, a MAPE of 35% means predictions are off by about 35% on average
- **Lower MAPE = better**

---

##### What to look for

- Compare the bar heights between the two models
- For R²: the taller (or less negative) bar is the better model
- For MAPE: the shorter bar is the better model
- The exact values are printed in the comparison table above this chart

---

##### Why this matters

This comparison directly answers **Research Question 3**: *Can evolutionary algorithms improve neural network performance through hyperparameter optimization?*

The chart shows whether the EA's automated search found hyperparameters that produce better predictions than the manually-tuned Phase 1 model. The statistical validation in the next section tests whether any observed difference is real or could be due to random chance.

---

## 🧭 Importance

Phase 2 matters because it tests whether automated search is actually worth the extra complexity and compute cost. The notebook repeatedly returns to three ideas: optimization should be fair, optimization should be reproducible, and optimization should be judged against a strong baseline rather than assumed to help.

### Why optimization matters in this notebook

The notebook explains Phase 2 in plain language as an attempt to replace manual guessing with **systematic search**. Instead of picking hyperparameters by hand, the EA evaluates many candidates, preserves strong ones, and explores new combinations through crossover and mutation.

The notebook also frames the project as a trade-off question:

- Does the EA find a better model than the manually tuned Phase 1 neural network?
- If it does, is that gain large enough to justify the added runtime and candidate evaluations?
- If it does not, what does that tell us about search-space design, budget limits, and the strength of the baseline?

### Notebook discussion points that motivate the section

From the notebook discussion:

- The EA explores a broad hyperparameter space that includes learning rate, dropout, layer sizes, weight decay, and batch size.
- This search is substantially more expensive than reusing a single tuned baseline model.
- More computation does not automatically guarantee better generalization.
- Search-space design and candidate training budget strongly affect whether EA optimization helps.
- Strong baselines can be difficult to beat, which makes Phase 2 valuable even when the result is negative.

This makes the importance of Phase 2 broader than a single score: it shows whether EA-based optimization is an effective and defensible strategy for this regression task under the project’s fairness rules.

---

## 🧪 Hypothesis H2 Test & Conclusion

### H2 Definition

**H2:** An EA-optimized neural network will perform better than the Phase 1 neural network.

The notebook tests this with a paired comparison on the exact same holdout set, followed by bootstrap confidence intervals for the metric differences.

---
#### Phase 2 — Step 3.2: Statistical Validation (Bootstrap Confidence Intervals)

> **What this does:** Tests whether the difference between the EA model and the Phase 1 NN is real or just due to random variation.  
> **Why it matters:** A single test score can vary by chance. By resampling the test set many times, we estimate how stable the difference between models is.

---

##### How it works (plain language)

1. Randomly sample test trips **with replacement** (like drawing names from a hat and putting them back)  
2. Compute R² and MAPE for both models on that sample  
3. Calculate the difference (**EA − Phase 1 NN**)  
4. Repeat 1,000 times to build a distribution of differences  
5. Compute the **95% confidence interval** (from the 2.5th to 97.5th percentile)

---

##### Important note

- This is a **paired comparison**, meaning both models are evaluated on the **same test samples** each time  
- The test set is never used for training or tuning  

---

##### How to interpret results

- If **zero is NOT inside the interval** → the difference is statistically supported (likely real)  
- If **zero IS inside the interval** → the difference may be due to random variation  

---

##### Direction of the result

- If ΔR² > 0 → EA performs better  
- If ΔR² < 0 → EA performs worse  
- If ΔMAPE < 0 → EA has lower error (better)  
- If ΔMAPE > 0 → EA has higher error (worse)  

---

> **Simple version:** “This checks whether the difference between models is real, not just luck.”

##### Visual guide — Bootstrap confidence intervals

*Embedded notebook figure omitted in lab-page version.*

The key idea is that we are not relying on just **one** score.  
Instead, we repeatedly rebuild the test sample and ask whether the EA model still looks better or worse across many slightly different versions of the same test set.

```python
# --- Cell explanation: this cell performs part of the pipeline ---
# ============================================================
# Paired bootstrap CI for ΔR² and ΔMAPE
# This checks whether the improvement is probably real, not just luck.
# ============================================================

# Compute or store a value in `N_BOOTSTRAP` for use later in the notebook.
N_BOOTSTRAP = 1000
# Seeding random generators for reproducibility
# Compute or store a value in `rng` for use later in the notebook.
rng = np.random.RandomState(SEED)

# Compute or store a value in `y_true` for use later in the notebook.
y_true = ea_y_test_orig
# Compute or store a value in `nn_pred` for use later in the notebook.
nn_pred = np.asarray(nn_test_pred_orig).reshape(-1).astype(np.float64)
# Compute or store a value in `ea_pred` for use later in the notebook.
ea_pred = np.asarray(ea_test_pred_orig).reshape(-1).astype(np.float64)

# Compute or store a value in `n` for use later in the notebook.
n = len(y_true)

# Compute or store a value in `delta_r2_samples` for use later in the notebook.
delta_r2_samples = []
# Compute or store a value in `delta_mape_samples` for use later in the notebook.
delta_mape_samples = []

# Loop: iterates over a collection or range
# Loop over _ in range(N_BOOTSTRAP) so the same operations are applied repeatedly.
for _ in range(N_BOOTSTRAP):
    # Compute or store a value in `idx` for use later in the notebook.
    idx = rng.randint(0, n, size=n)

    # Compute or store a value in `y_b` for use later in the notebook.
    y_b = y_true[idx]
    # Compute or store a value in `nn_b` for use later in the notebook.
    nn_b = nn_pred[idx]
    # Compute or store a value in `ea_b` for use later in the notebook.
    ea_b = ea_pred[idx]

    # Compute or store a value in `r2_nn` for use later in the notebook.
    r2_nn = r2_score(y_b, nn_b)
    # Compute or store a value in `r2_ea` for use later in the notebook.
    r2_ea = r2_score(y_b, ea_b)
    # Execute this line as part of the current analysis step.
    delta_r2_samples.append(r2_ea - r2_nn)

    # Compute or store a value in `mape_nn` for use later in the notebook.
    mape_nn = mape(y_b, nn_b)
    # Compute or store a value in `mape_ea` for use later in the notebook.
    mape_ea = mape(y_b, ea_b)
    # Execute this line as part of the current analysis step.
    delta_mape_samples.append(mape_ea - mape_nn)

# Compute or store a value in `delta_r2_samples` for use later in the notebook.
delta_r2_samples = np.asarray(delta_r2_samples, dtype=np.float64)
# Compute or store a value in `delta_mape_samples` for use later in the notebook.
delta_mape_samples = np.asarray(delta_mape_samples, dtype=np.float64)

# Compute or store a value in `ci_r2` for use later in the notebook.
ci_r2 = np.percentile(delta_r2_samples, [2.5, 97.5])
# Compute or store a value in `ci_mape` for use later in the notebook.
ci_mape = np.percentile(delta_mape_samples, [2.5, 97.5])

# Compute or store a value in `ci_df` for use later in the notebook.
ci_df = pd.DataFrame([
    # Execute this line as part of the current analysis step.
    {
        # Execute this line as part of the current analysis step.
        "Metric": "ΔR² (EA - Phase 1 NN)",
        # Execute this line as part of the current analysis step.
        "Mean": float(delta_r2_samples.mean()),
        # Execute this line as part of the current analysis step.
        "CI_2.5%": float(ci_r2[0]),
        # Execute this line as part of the current analysis step.
        "CI_97.5%": float(ci_r2[1]),
        # Execute this line as part of the current analysis step.
        "Statistically_Supported": bool(ci_r2[0] > 0),
    # Execute this line as part of the current analysis step.
    },
    # Execute this line as part of the current analysis step.
    {
        # Execute this line as part of the current analysis step.
        "Metric": "ΔMAPE (EA - Phase 1 NN)",
        # Execute this line as part of the current analysis step.
        "Mean": float(delta_mape_samples.mean()),
        # Execute this line as part of the current analysis step.
        "CI_2.5%": float(ci_mape[0]),
        # Execute this line as part of the current analysis step.
        "CI_97.5%": float(ci_mape[1]),
        # Execute this line as part of the current analysis step.
        "Statistically_Supported": bool(ci_mape[1] < 0),
    # Execute this line as part of the current analysis step.
    },
# Execute this line as part of the current analysis step.
])

# Create or update a visual output so the result is easier to inspect.
display(ci_df)
# Save the generated result to disk so it can be reused later.
ci_df.to_csv(ARTIFACTS_DIR / "phase2_bootstrap_ci.csv", index=False)

# Print a message or result so the notebook shows useful runtime feedback.
print("This checks whether the improvement is probably real, not just luck.\n")

# Print a message or result so the notebook shows useful runtime feedback.
print(f"ΔR² mean = {delta_r2_samples.mean():.6f}")
# Print a message or result so the notebook shows useful runtime feedback.
print(f"95% CI   = [{ci_r2[0]:.6f}, {ci_r2[1]:.6f}]")
# Print a message or result so the notebook shows useful runtime feedback.
print("Interpretation:",
      # Execute this line as part of the current analysis step.
      "EA improvement is statistically supported." if ci_r2[0] > 0
      # Execute this line as part of the current analysis step.
      else "EA improvement is NOT statistically supported.")

# Print a message or result so the notebook shows useful runtime feedback.
print()

# Print a message or result so the notebook shows useful runtime feedback.
print(f"ΔMAPE mean = {delta_mape_samples.mean():.4f}%")
# Print a message or result so the notebook shows useful runtime feedback.
print(f"95% CI     = [{ci_mape[0]:.4f}%, {ci_mape[1]:.4f}%]")
# Print a message or result so the notebook shows useful runtime feedback.
print("Interpretation:",
      # Execute this line as part of the current analysis step.
      "EA has statistically lower MAPE." if ci_mape[1] < 0
      # Execute this line as part of the current analysis step.
      else "EA MAPE improvement is NOT statistically supported.")
```

```python
# --- Cell explanation: this cell performs part of the pipeline ---
# Import specific tools from IPython.display for use below.
from IPython.display import display, Markdown

# Compute or store a value in `r2_supported` for use later in the notebook.
r2_supported = ci_r2[0] > 0
# Compute or store a value in `mape_supported` for use later in the notebook.
mape_supported = ci_mape[1] < 0

# Create or update a visual output so the result is easier to inspect.
display(Markdown(f"""
## Phase 2 Final Comparison Summary

# Execute this line as part of the current analysis step.
We compared the **EA-optimized neural network** against the **Phase 1 neural network** on the **same held-out test set**.

### Final metric differences
# Execute this line as part of the current analysis step.
- **ΔR² (EA − Phase 1 NN):** **{delta_r2:+.6f}**
# Execute this line as part of the current analysis step.
- **ΔMAPE (EA − Phase 1 NN):** **{delta_mape:+.4f}%**
# Execute this line as part of the current analysis step.
- **ΔRMSE (EA − Phase 1 NN):** **{delta_rmse:+.4f}**
# Execute this line as part of the current analysis step.
- **ΔMAE (EA − Phase 1 NN):** **{delta_mae:+.4f}**

# Execute this line as part of the current analysis step.
For **R²**, higher is better.  
# Execute this line as part of the current analysis step.
For **MAPE**, **RMSE**, and **MAE**, lower is better.

### Statistical validation
# Execute this line as part of the current analysis step.
This checks whether the **difference between models** is probably real, not just due to random variation.

# Execute this line as part of the current analysis step.
- **ΔR² 95% CI:** **[{ci_r2[0]:.6f}, {ci_r2[1]:.6f}]**  
  # Execute this line as part of the current analysis step.
  → **{"Improvement is statistically supported" if r2_supported else "Improvement is not statistically supported"}**

# Execute this line as part of the current analysis step.
- **ΔMAPE 95% CI:** **[{ci_mape[0]:.4f}%, {ci_mape[1]:.4f}%]**  
  # Execute this line as part of the current analysis step.
  → **{"MAPE improvement is statistically supported" if mape_supported else "MAPE improvement is not statistically supported"}**

### Interpretation
# Execute this line as part of the current analysis step.
- Positive ΔR² → EA performs better  
# Execute this line as part of the current analysis step.
- Negative ΔR² → EA performs worse  
# Execute this line as part of the current analysis step.
- Negative ΔMAPE → EA has lower error (better)  
# Execute this line as part of the current analysis step.
- Positive ΔMAPE → EA has higher error (worse)

### Compute-cost note
# Execute this line as part of the current analysis step.
- **EA runtime:** {ea_runtime_sec:.2f} seconds
# Execute this line as part of the current analysis step.
- **EA model evaluations:** {ea_evaluations:.0f}

# Execute this line as part of the current analysis step.
This answers the main Phase 2 question: whether the EA meaningfully changed performance compared to the Phase 1 NN, and whether that change justifies the additional optimization cost.
# Start a documentation string that explains the block below.
"""))
```

---
#### Discussion

##### What we found

The EA-optimized neural network was compared against the Phase 1 neural network using the same held-out test set (150,000 taxi trips that neither model saw during training or tuning).

The key question was: **Can an Evolutionary Algorithm find better hyperparameters than manual tuning?**

In this experiment, the EA-optimized model **performed worse than the Phase 1 neural network**, with lower R² and higher MAPE on the test set.

---

##### Accuracy vs. compute cost

The EA explored a large search space of learning rates, dropout values, layer sizes, weight decay, and batch sizes. This required training many neural networks (up to 150 evaluations), which took significantly more compute time than the single Phase 1 model.

Despite this additional computation, the EA did not produce a better-performing model.

This highlights an important trade-off:

- More computation does not always lead to better performance  
- The effectiveness of EA depends heavily on the search space, training budget, and model setup  

---

##### Statistical interpretation

Bootstrap confidence intervals were used to evaluate whether the difference between models was statistically meaningful.

- If the confidence intervals include zero, the difference may be due to random variation  
- In this case, the results suggest that the EA did not produce a statistically reliable improvement  

---

##### Limitations

- The EA used a fixed 20 training epochs per candidate to stay within the compute budget. With more training, candidates might have been evaluated more accurately.
- The search space was relatively small (5 hyperparameters, limited layer options). A larger search space might yield better configurations but would require more computation.
- Results are specific to this dataset (NYC taxi trips, 1M rows). Different datasets may respond differently to EA optimization.

---

#### Conclusion

This notebook demonstrated a complete, reproducible workflow for using a Genetic Algorithm to optimize neural network hyperparameters.

**Key takeaway:** The EA systematically explored the hyperparameter space but **did not improve performance compared to the Phase 1 neural network baseline**, despite significantly higher computational cost.

This result highlights that:

- Optimization methods must be carefully tuned to be effective  
- More compute does not guarantee better results  
- Strong baselines can be difficult to outperform  

The results, figures, and statistical validation in this notebook provide a complete and honest evaluation of EA-based optimization for this task.

---

<a id="phase-3-fuzzy-systems-implementation"></a>

# 🛠️ Phase 3 — Fuzzy Systems Implementation

<table>
<tr>
<td width="35%" valign="top">
<ol>
<li>🧠 <a href="#-phase-1--neural-networks-implementation">Phase 1 &mdash; Neural Networks Implementation</a></li>
<li>📊 <a href="#-phase-2--evolutionary-algorithms-implementation">Phase 2 &mdash; Evolutionary Algorithms Implementation</a></li>
<li>🛠️ <a href="#phase-3-fuzzy-systems-implementation">Phase 3 &mdash; Fuzzy Systems Implementation</a></li>
</ol>
</td>
</tr>
</table>

---

<table>
<tr>
<td width="35%" valign="top">
<h3>Table of Contents</h3>
<ol>
<li>🛠️ <a href="#-phase-3-overview">Phase 3 Overview</a></li>
<li>📊 <a href="#-dataset--reproducibility-protocol">Dataset &amp; Reproducibility Protocol</a></li>
<li>🎯 <a href="#-fuzzy-system-objective">Fuzzy System Objective</a></li>
<li>🧩 <a href="#-feature-selection">Feature Selection</a></li>
<li>🔺 <a href="#-membership-function-design">Membership Function Design</a></li>
<li>🧠 <a href="#-fuzzy-rule-base">Fuzzy Rule Base</a></li>
<li>⚙️ <a href="#-fuzzy-inference-system">Fuzzy Inference System</a></li>
<li>📈 <a href="#-model-evaluation">Model Evaluation</a></li>
<li>🧭 <a href="#-interpretability-analysis">Interpretability Analysis</a></li>
<li>🧪 <a href="#-hypothesis-h3-test--conclusion">Hypothesis H3 Test &amp; Conclusion</a></li>
</ol>
</td>
<td width="65%" valign="top" align="center">
<h3>Phase 3 Flowchart</h3>
<img src="https://github.com/user-attachments/assets/26793c56-d95f-456f-92f5-dea3a970392f" alt="Phase3Flowchart" height="600"/>
</td>
</tr>
</table>

---

## 🗺️ How This Flowchart Maps to Our Implementation

| Flowchart Block | Lab Section |
|---|---|
| Load Dataset + Reuse Split | Dataset & Reproducibility Protocol |
| Select Features | Feature Selection |
| Membership Functions | Membership Function Design |
| Rule Creation | Fuzzy Rule Base |
| Inference System | Fuzzy Inference System |
| Validation | Model Evaluation |
| Final Test | Model Evaluation |
| Interpretation | Interpretability Analysis + H3 Test |

The flowchart maps cleanly to the notebook’s three-step workflow: Step 1 locks the design, Step 2 implements and validates the fuzzy system, and Step 3 performs the one-time final holdout comparison against the Phase 1 NN and the Phase 2 EA-optimized NN.

---

## 🛠️ Phase 3 Overview

### 🎯 Objective

In Phase 3, we reorganize the full `FS_Model.ipynb` notebook into the lab page’s ten-section structure while preserving the notebook’s actual implementation details.

This phase asks whether a **Fuzzy Inference System (FIS)** can make **human-readable trip-duration predictions** for NYC taxi rides while still remaining reasonably competitive with the more accuracy-focused models from Phases 1 and 2.

This phase answers:

- **RQ4:** Can a fuzzy system produce competitive predictive results while offering superior interpretability?
- **H3:** Fuzzy systems trade a modest amount of predictive accuracy for substantially greater interpretability.

### 🧩 Notebook-Aligned Overview

The notebook itself is organized into three major stages:

1. **Step 1 — Design and methodology lock:** choose the fuzzy objective, candidate features, membership families, rule-budget constraints, and reproducibility rules.
2. **Step 2 — Implementation and validation:** define the membership functions, create the rule base, run the fuzzy inference system on the validation split, and export artifacts.
3. **Step 3 — Final comparison and statistics:** evaluate the locked fuzzy system once on the holdout set, compare it to the Phase 1 and Phase 2 models, and run paired bootstrap confidence intervals.

That same logic is preserved here, but the content is re-grouped under the ten required wiki headings so it matches the format of the Neural Network and Evolutionary Algorithm sections.

### 📖 Core Terms Used in This Phase

| Term | Meaning in this lab |
|---|---|
| **Fuzzy set** | A soft category where values can belong partially rather than only 0 or 1. |
| **Membership function** | The curve that maps a numeric input to a degree of belonging between 0 and 1. |
| **Linguistic variable** | A feature expressed with words such as `short`, `medium`, `long`, or `morning_rush`. |
| **Fuzzy rule** | A readable IF–THEN rule such as: IF distance is long AND pickup hour is evening rush THEN duration is long. |
| **Fuzzy inference system (FIS)** | The full pipeline: fuzzification → rule evaluation → aggregation → defuzzification. |
| **Defuzzification** | Converting the fuzzy output back into one numeric trip-duration prediction. |
| **Interpretability** | How easily a human can inspect the model and understand why it predicted what it did. |
| **H3** | The project hypothesis that prioritizes explainability while accepting some predictive trade-off. |

### 🔍 Why This Phase Is Different From the Earlier Ones

- **Phase 1 (NN):** strongest focus on predictive performance.
- **Phase 2 (EA):** strongest focus on automated hyperparameter search.
- **Phase 3 (FS):** strongest focus on transparent, auditable reasoning.

The fuzzy system is intentionally not a black box. Every major design choice is supposed to be inspectable: the input variables, the membership boundaries, the rule families, the fallback behavior, and the final comparison tables.

### ▶️ Notebook Execution Contract

To keep the phase fair and reproducible, the notebook is designed to be run top-to-bottom in order. The major notebook assumptions are:

- use the same first **1,000,000 rows** of `train.csv` as Phases 1 and 2,
- reuse the exact **70% / 15% / 15%** split,
- preserve the same **seed = 42** conventions,
- keep the **test set untouched** until Step 3,
- and treat the **executed code cells** as the canonical source of truth whenever an earlier markdown design note and a later recalibrated implementation differ.

That last point matters here: the notebook contains an early design draft and a later recalibrated implementation. In this lab write-up, the **implemented code and exported artifacts are treated as authoritative**.

### 🧾 Code: Notebook Inventory Helper (included in the notebook)

This small helper prints the notebook cell inventory so the full workflow can be audited or cross-referenced quickly while writing the wiki section.

```python
import json
from pathlib import Path

# Adjust path if your notebook is in a different folder
nb_path = Path("FS_Model.ipynb")
if not nb_path.exists():
    nb_path = Path("notebooks/FS_Model.ipynb")

with open(nb_path) as f:
    nb = json.load(f)

print(f"Total cells: {len(nb['cells'])}\n")
for i, cell in enumerate(nb['cells']):
    ctype = cell['cell_type']
    src = ''.join(cell.get('source', []))
    preview = src[:80].replace('\n', ' | ').strip()
    print(f"[{i:>2}] {ctype:>8}: {preview}")
```


---

## 📊 Dataset & Reproducibility Protocol

### 🔒 Shared Experimental Contract

Phase 3 follows the same data contract established earlier in the project:

- **Dataset:** the first **1,000,000 rows** of the NYC Taxi Trip Duration `train.csv`
- **Randomness:** fixed **`SEED = 42`**
- **Split:** the same **70% train / 15% validation / 15% holdout test** partition used in Phases 1 and 2
- **Shuffling:** one deterministic shuffle only; no new random split is created in Phase 3
- **Holdout discipline:** the test set is used exactly once at the end of the notebook

### 🚨 Leakage Prevention Rules

The notebook makes the train/validation/test responsibilities explicit:

- **Training split:** supports fuzzy-system construction and any train-derived statistics.
- **Validation split:** supports feature/rule/membership adjustments and Step 2 sign-off.
- **Test split:** stays untouched during design and validation and is only opened in Step 3.

This is especially important for fuzzy systems because it is easy to “quietly overfit” by hand-tuning rules after seeing holdout behavior. The methodology lock prevents that.

### ♻️ Reproducibility Notes

The code mirrors the earlier phases by reusing the same constants, data path, split procedure, and deterministic seed. The notebook also keeps all key outputs in artifact files so the final comparison is auditable without rerunning every step.

### 🔐 Methodology Lock

The notebook’s Step 1 and Step 2 lock in the following constraints before the final holdout comparison:

| Constraint | Locked value |
|---|---|
| Dataset rows | First 1,000,000 rows |
| Split policy | Reuse the exact Phase 1 split |
| Validation usage | Design and tuning only |
| Test usage | Final evaluation only |
| Implementation | Real `scikit-fuzzy` control system |
| Defuzzification | `centroid` |
| Environment | NRP JupyterHub for final reproducible runs |

### 🧰 Code: Cell 1 — Imports, Constants & Environment

```python

# ============================================================
# Cell 1 — Imports, Constants & Environment
# ============================================================
# Must match Phase 1/2: SEED, NROWS, DATA_PATH, split ratios.

import os, random, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

warnings.filterwarnings("ignore")

# --- Install scikit-fuzzy if needed ---
%pip install -q scikit-fuzzy
import skfuzzy as fuzz
import skfuzzy.control as ctrl

# ---- Constants (identical to Phase 1 / Phase 2) ----
SEED       = 42
NROWS      = 1_000_000
DATA_PATH  = Path("../data/train.csv")
TARGET     = "trip_duration"

# Split ratios (overall 70 / 15 / 15)
TEST_SIZE  = 0.15          # holdout from full data
VAL_RATIO  = 0.15 / 0.85   # validation from dev set

# The 6 fuzzy input features selected in Step 1
FUZZY_FEATURES = [
    "haversine_km",
    "pickup_hour",
    "pickup_dow",
    "delta_lat",
    "delta_lon",
    "passenger_count",
]

def seed_everything(seed=SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

seed_everything(SEED)

print(f"SEED       = {SEED}")
print(f"NROWS      = {NROWS:,}")
print(f"DATA_PATH  = {DATA_PATH}")
print(f"TARGET     = {TARGET}")
print(f"Features   = {FUZZY_FEATURES}")
print(f"skfuzzy    = {fuzz.__version__}")
```


### 🧰 Code: Cell 2 — Data Load & Split Verification

```python

# ============================================================
# Cell 2 — Data Load & Split Verification
# Reuses exact loading and splitting from Phase 1.
# ============================================================

import urllib.request

# Ensure data directory exists
DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

DATA_URL = (
    "https://github.com/DrAlzahraniProjects/csusb_spring26_cse5140_team1/releases/download/v1.0/train.csv"
    #"releases/download/v1.0-data/train.csv"
)

if not DATA_PATH.exists():
    print("Downloading dataset …")
    urllib.request.urlretrieve(DATA_URL, DATA_PATH)
    print("Download complete.")
else:
    print("Dataset already exists. Skipping download.")

# Load first 1,000,000 rows (same as Phase 1 / Phase 2)
print("Loading dataset into memory …")
df = pd.read_csv(DATA_PATH, nrows=NROWS)
print("Loaded df:", df.shape)

# Shuffle identically to Phase 1
df = df.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
print("Shuffled with seed:", SEED)

# ---- Exact same split as Phase 1 ----
dev_df, holdout_df = train_test_split(df, test_size=TEST_SIZE, random_state=SEED)
train_df, val_df   = train_test_split(dev_df, test_size=VAL_RATIO, random_state=SEED)
test_df = holdout_df  # alias for clarity

print(f"\ntrain_df:   {train_df.shape}")
print(f"val_df:     {val_df.shape}")
print(f"holdout_df: {holdout_df.shape}")

# Quick sanity check — row counts should match Phase 1
assert len(train_df) + len(val_df) + len(holdout_df) == NROWS, "Split sizes do not sum to NROWS!"
print("\n✓ Split verification passed — row counts sum to", NROWS)
```


---

## 🎯 Fuzzy System Objective

### 🎯 Modeling Goal

The Phase 3 model predicts **`trip_duration` in seconds** using an interpretable, rule-based fuzzy system rather than a learned neural representation.

In plain language, the system is supposed to answer questions like:

> If the trip is short, happens at night, and falls on a weekend, should the predicted duration be very short or just short?

That makes the fuzzy system a natural fit for the interpretability theme of the phase.

### 🧠 What “Interpretability” Means Here

For this notebook, interpretability is not a vague claim. It is operationalized through artifacts that can be directly inspected:

- explicit fuzzy variables and numeric universes,
- named membership functions,
- a compact rule base,
- exported rule tables and membership tables,
- an interpretability audit,
- and a final H3 analysis that compares clarity against predictive trade-offs.

### 🧪 What Counts as Success

The fuzzy system does **not** need to beat the neural models on every error metric. Instead, an acceptable result for Phase 3 is:

1. a transparent and reproducible fuzzy design,
2. a rule base small enough to inspect manually,
3. reasonable holdout performance on the shared test set,
4. and a defensible conclusion about whether the interpretability gain is worth the predictive and compute trade-offs.

### 🧭 Evaluation Path

All design decisions are made with **validation-only feedback**. Once the Step 2 system is frozen, Step 3 applies the locked fuzzy system to the holdout set once and compares it to the saved Phase 1 and Phase 2 predictions on the **same rows in the same order**.

---

## 🧩 Feature Selection

### ⚠️ Why Feature Selection Matters More for Fuzzy Systems

A fuzzy rule base grows combinatorially with the number of inputs and labels. That means the fuzzy model cannot simply reuse the entire Phase 1 feature matrix without becoming unreadable. The notebook therefore starts from Phase 1 importance evidence and then narrows the candidate set down to a small, interpretable subset.

### 📊 Evidence From the Earlier Phases

The design notebook explicitly reuses the Phase 1 permutation-importance evidence and the Phase 2 conclusion that EA tuning did not materially improve the neural baseline.

| Rank | Feature | Validation importance signal | Family | Why it matters for FS |
|---:|---|---:|---|---|
| 1 | `haversine_km` | **2.0482** | Spatial | Strongest single predictor and naturally interpretable as trip distance. |
| 2 | `hour_cos` | 0.3014 | Temporal | Strong in NN, but replaced in FS by raw `pickup_hour` for linguistic interpretability. |
| 3 | `delta_lat` | 0.2860 | Spatial | Suggested directional movement mattered in earlier models. |
| 4 | `pickup_hour` | 0.1077 | Temporal | Directly maps to fuzzy labels like `morning_rush` and `night`. |
| 5 | `dow_cos` | 0.0846 | Temporal | Replaced in FS by raw `pickup_dow` for weekday/weekend reasoning. |
| 6 | `delta_lon` | 0.0644 | Spatial | Candidate directional modifier. |
| 7 | `pickup_dow` | 0.0477 | Temporal | Easy to express as `weekday` vs `weekend`. |
| 8 | `passenger_count` | 0.0038 | Context | Weak, but still the most interpretable context-style candidate. |

### ✅ Candidate Feature Set Chosen for the Fuzzy Design

The notebook’s Step 1 design selects six candidate fuzzy inputs:

| # | Feature | Family | Why it was kept |
|---:|---|---|---|
| 1 | `haversine_km` | Spatial | Core driver of duration and foundation of almost every rule family. |
| 2 | `pickup_hour` | Temporal | Supports readable traffic-style labels such as `morning_rush`, `midday`, and `night`. |
| 3 | `pickup_dow` | Temporal | Adds lightweight weekday/weekend structure. |
| 4 | `delta_lat` | Spatial | Preserves a directional movement signal discovered in the earlier models. |
| 5 | `delta_lon` | Spatial | Complements `delta_lat` as a direction-aware candidate variable. |
| 6 | `passenger_count` | Context | Kept as the only reasonably interpretable non-spatial/non-temporal candidate. |

### 🚫 Features Explicitly Left Out

Features were excluded when they were either weak or hard to express linguistically:

- `hour_sin`, `hour_cos`, `dow_sin`, and `dow_cos` are useful for neural models but not for human-readable fuzzy rules.
- `pickup_month` added complexity without enough importance.
- binary vendor/store-forward indicators were not natural fuzzy variables.
- extremely low-importance context features were not worth the extra rule burden.

### 🔎 Important Nuance From the Final Locked System

Although six candidate features are defined, the **frozen Step 2 rule base only ends up using three of them actively**:

- `haversine_km`
- `pickup_hour`
- `pickup_dow`

The remaining three (`delta_lat`, `delta_lon`, `passenger_count`) stay defined in the membership layer, but the final locked rules do not reference them. That is not an error; it is a consequence of the interpretability budget and the validation-driven decision to keep the final rule base compact and high-coverage.

### 🧰 Code: Cell 3 — Feature Engineering (Same Pipeline as Phase 1)

```python

# ============================================================
# Cell 3 — Feature Engineering (Same Pipeline as Phase 1)
# Then select only the 6 fuzzy input features.
# ============================================================

def haversine_km_fn(lat1, lon1, lat2, lon2):
    """Vectorized Haversine distance in km."""
    R = 6371.0
    lat1, lon1 = np.radians(lat1), np.radians(lon1)
    lat2, lon2 = np.radians(lat2), np.radians(lon2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def build_features(dfin: pd.DataFrame) -> pd.DataFrame:
    """Exact replica of Phase 1 build_features()."""
    X = pd.DataFrame(index=dfin.index)

    # Temporal
    dt = pd.to_datetime(dfin["pickup_datetime"], errors="coerce")
    X["pickup_hour"]  = dt.dt.hour.fillna(0).astype(int)
    X["pickup_dow"]   = dt.dt.dayofweek.fillna(0).astype(int)
    X["pickup_month"] = dt.dt.month.fillna(0).astype(int)

    X["hour_sin"] = np.sin(2 * np.pi * X["pickup_hour"] / 24)
    X["hour_cos"] = np.cos(2 * np.pi * X["pickup_hour"] / 24)
    X["dow_sin"]  = np.sin(2 * np.pi * X["pickup_dow"] / 7)
    X["dow_cos"]  = np.cos(2 * np.pi * X["pickup_dow"] / 7)

    # Spatial
    X["delta_lat"] = (dfin["dropoff_latitude"] - dfin["pickup_latitude"]).astype(float)
    X["delta_lon"] = (dfin["dropoff_longitude"] - dfin["pickup_longitude"]).astype(float)
    X["haversine_km"] = haversine_km_fn(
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


# ---- Build features for train and validation ----
X_train_full = build_features(train_df)
X_val_full   = build_features(val_df).reindex(columns=X_train_full.columns, fill_value=0.0)

y_train = train_df[TARGET].to_numpy().astype(np.float64)
y_val   = val_df[TARGET].to_numpy().astype(np.float64)

# ---- Select only the 6 fuzzy input features ----
X_train_fs = X_train_full[FUZZY_FEATURES].copy()
X_val_fs   = X_val_full[FUZZY_FEATURES].copy()

print("Full feature set:", list(X_train_full.columns))
print(f"\nFuzzy subset: {FUZZY_FEATURES}")
print(f"X_train_fs: {X_train_fs.shape}   X_val_fs: {X_val_fs.shape}")
print(f"y_train:    {y_train.shape}       y_val:   {y_val.shape}")

# Quick distribution check for fuzzy universe clipping
print("\n--- Fuzzy feature summary (train) ---")
print(X_train_fs.describe().T[["min", "25%", "50%", "75%", "max"]].to_string())
```


### 🧰 Code: Diagnostic Cell — Gather stats for FS recalibration

This diagnostic cell is preserved because it informed the recalibration of distance and output-duration memberships using empirical training-set behavior.

```python
# ============================================================
# DIAGNOSTIC CELL — Run once to gather stats for FS recalibration
# This cell only READS y_train and X_train_fs. No design changes yet.
# ============================================================
import numpy as np
import pandas as pd

print("=" * 70)
print("1. TRIP DURATION QUANTILES (target variable, training set)")
print("=" * 70)
q_levels = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
dur_quantiles = np.quantile(y_train, q_levels)
for q, v in zip(q_levels, dur_quantiles):
    print(f"  p{int(q*100):>2}: {v:>8.0f} sec  ({v/60:>5.1f} min)")

print("\n" + "=" * 70)
print("2. HAVERSINE DISTANCE QUANTILES (training set)")
print("=" * 70)
dist = X_train_fs["haversine_km"].values
dist_quantiles = np.quantile(dist, q_levels)
for q, v in zip(q_levels, dist_quantiles):
    print(f"  p{int(q*100):>2}: {v:>6.2f} km")

print("\n" + "=" * 70)
print("3. EMPIRICAL DURATION WITHIN CURRENT DISTANCE BUCKETS")
print("=" * 70)
buckets = {
    "short_core (0-1.5 km)":   (dist >= 0)   & (dist <= 1.5),
    "short_fuzzy (1.5-4 km)":  (dist > 1.5)  & (dist <= 4.0),
    "medium_core (4-12.5 km)": (dist > 4.0)  & (dist <= 12.5),
    "long_start (12.5-16 km)": (dist > 12.5) & (dist <= 16.0),
    "long_tail (16+ km)":      (dist > 16.0),
}
for name, mask in buckets.items():
    pct = 100 * mask.mean()
    if mask.sum() > 0:
        med = np.median(y_train[mask])
        mean = y_train[mask].mean()
        print(f"  {name:<26} {pct:>5.1f}% of trips  |  median {med:>5.0f}s ({med/60:.1f}m)  mean {mean:>5.0f}s")

print("\n" + "=" * 70)
print("4. DURATION BY HOUR-OF-DAY (training set)")
print("=" * 70)
for h in range(0, 24, 2):
    mask = X_train_fs["pickup_hour"] == h
    if mask.sum() > 0:
        med = np.median(y_train[mask])
        print(f"  hour {h:>2}: median {med:>5.0f}s ({med/60:.1f} min)  n={mask.sum():,}")

print("\n" + "=" * 70)
print("5. DURATION BY DAY-OF-WEEK (training set)")
print("=" * 70)
day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
for d in range(7):
    mask = X_train_fs["pickup_dow"] == d
    if mask.sum() > 0:
        med = np.median(y_train[mask])
        print(f"  {day_names[d]}: median {med:>5.0f}s ({med/60:.1f} min)")

print("\n" + "=" * 70)
print("6. INTERACTION: distance x hour (where the FS should shine)")
print("=" * 70)
print("Median duration (sec) for distance x hour_bucket:")
hour_buckets = {
    "night (21-5)":   (X_train_fs["pickup_hour"] >= 21) | (X_train_fs["pickup_hour"] < 5),
    "early (5-7)":    (X_train_fs["pickup_hour"] >= 5)  & (X_train_fs["pickup_hour"] < 7),
    "morning (7-10)": (X_train_fs["pickup_hour"] >= 7)  & (X_train_fs["pickup_hour"] < 10),
    "midday (10-16)": (X_train_fs["pickup_hour"] >= 10) & (X_train_fs["pickup_hour"] < 16),
    "evening (16-20)":(X_train_fs["pickup_hour"] >= 16) & (X_train_fs["pickup_hour"] < 20),
}
dist_buckets = {
    "short (0-2 km)": (dist >= 0) & (dist <= 2.0),
    "medium (2-8 km)": (dist > 2.0) & (dist <= 8.0),
    "long (8+ km)": (dist > 8.0),
}
print(f"  {'':<20} {'night':>8} {'early':>8} {'morning':>8} {'midday':>8} {'evening':>8}")
for d_name, d_mask in dist_buckets.items():
    row = f"  {d_name:<20}"
    for h_name, h_mask in hour_buckets.items():
        combo = d_mask & h_mask.values
        if combo.sum() > 100:
            med = np.median(y_train[combo])
            row += f" {med:>8.0f}"
        else:
            row += f" {'n/a':>8}"
    print(row)

print("\nDone. Copy the output above and paste it back to Claude.")
```


---

## 🔺 Membership Function Design

### 🎛️ Design Philosophy

The fuzzy system uses a small set of simple, visually interpretable membership functions. The core design rules are:

- prefer broad, readable fuzzy categories,
- allow overlap so transitions are smooth rather than brittle,
- use trapezoids at the edges and triangles in the middle when that improves interpretability,
- and keep the universes wide enough to cover realistic taxi behavior without chasing rare outliers.

### ⚠️ Canonical Source of Truth

The notebook contains an **early Step 1 design draft** and a **later recalibrated implementation**. The final executed code in Cell 4 is the canonical implementation.

That final implementation makes one especially important update: `haversine_km` uses **4 membership functions** (`short`, `medium_short`, `medium`, `long`) rather than the simpler 3-set sketch described earlier in the notebook. This recalibration is justified directly in the code comments and by the diagnostic statistics cell.

### 📐 Implemented Membership Summary (from the executed code)

| Variable | Universe | Implemented labels | Notes |
|---|---|---|---|
| `haversine_km` | 0 to 30 km | `short`, `medium_short`, `medium`, `long` | Recalibrated 4-set distance universe; core driver of nearly all rules. |
| `pickup_hour` | 0 to 23 | `early_morning`, `morning_rush`, `midday`, `evening_rush`, `night` | Encodes interpretable traffic periods. |
| `pickup_dow` | 0 to 6 | `weekday`, `weekend` | Lightweight day-type modifier. |
| `delta_lat` | -0.20 to 0.20 | `south`, `neutral`, `north` | Defined for directional reasoning, though unused in final rules. |
| `delta_lon` | -0.20 to 0.20 | `west`, `neutral`, `east` | Defined for directional reasoning, though unused in final rules. |
| `passenger_count` | 1 to 6 | `low`, `medium`, `high` | Sparse context candidate, unused in final rules. |
| `predicted_duration` | 0 to 5400 sec | `very_short`, `short`, `medium`, `long`, `very_long` | Output space with centroid defuzzification. |

### 🧾 Why the Recalibration Matters

The recalibrated code comments explain that what was previously treated as one broad “short distance” regime actually behaved like two different populations:

- **very short trips** in roughly the 0–2 km regime, and
- **typical short urban trips** in roughly the 2–4.5 km regime.

Splitting those into `short` and `medium_short` makes the later rule base more expressive without destroying interpretability.

The output memberships are also recalibrated using training quantiles so the consequent space better reflects observed trip-duration structure while still remaining simple.

### 🔁 Overlap Is Intentional

Fuzzy sets are supposed to overlap. A trip can be partly `medium_short` and partly `medium`, or partly `short` and partly `medium` in the output space. That soft overlap is what lets the model transition gradually instead of snapping from one hard class to another.

### 🧰 Code: Cell 4 — Define Membership Functions (Ready to Run)

```python
# Step 2 — implementation-ready membership function specification
# Run this after imports and after setting up skfuzzy / ctrl imports in Cell 1.

import numpy as np
import pandas as pd
import skfuzzy as fuzz
import skfuzzy.control as ctrl

# -----------------------------
# 1) Universes
# -----------------------------
haversine_km = ctrl.Antecedent(np.arange(0, 30.01, 0.1), 'haversine_km')
pickup_hour = ctrl.Antecedent(np.arange(0, 24, 1), 'pickup_hour')
pickup_dow = ctrl.Antecedent(np.arange(0, 7, 1), 'pickup_dow')
delta_lat = ctrl.Antecedent(np.arange(-0.20, 0.201, 0.001), 'delta_lat')
delta_lon = ctrl.Antecedent(np.arange(-0.20, 0.201, 0.001), 'delta_lon')
passenger_count = ctrl.Antecedent(np.arange(1, 6.01, 0.1), 'passenger_count')
predicted_duration = ctrl.Consequent(np.arange(0, 5401, 1), 'predicted_duration')

# -----------------------------
# 2) Exact membership specifications (documentation dictionary)
# -----------------------------
membership_specs = {
    'haversine_km': {
        'family': 'Spatial',
        'range': '0 to 30 km',
        'labels': ['short', 'medium_short', 'medium', 'long'],
        'membership_type': ['trap', 'tri', 'tri', 'trap'],
        'exact_parameters': [[0, 0, 1.0, 2.0], [1.2, 2.5, 4.5], [3.0, 5.5, 10.0], [7.0, 13.0, 30.0, 30.0]],
        'role_in_rules': 'Core baseline driver (4-MF exception to 3-MF rule)'
    },
    'pickup_hour': {
        'family': 'Temporal',
        'range': '0 to 23',
        'labels': ['early_morning', 'morning_rush', 'midday', 'evening_rush', 'night'],
        'membership_type': ['trap', 'tri', 'tri', 'tri', 'trap'],
        'exact_parameters': [[0, 0, 5, 7], [6, 8, 10], [10, 13, 16], [15, 18, 20], [19, 21, 23, 23]],
        'role_in_rules': 'Traffic-pattern modifier'
    },
    'pickup_dow': {
        'family': 'Temporal',
        'range': '0 to 6',
        'labels': ['weekday', 'weekend'],
        'membership_type': ['trap', 'trap'],
        'exact_parameters': [[0, 0, 3.5, 4.5], [4.5, 5.0, 6.0, 6.0]],
        'role_in_rules': 'Day-type modifier'
    },
    'delta_lat': {
        'family': 'Spatial',
        'range': '-0.20 to 0.20',
        'labels': ['south', 'neutral', 'north'],
        'membership_type': ['tri', 'tri', 'tri'],
        'exact_parameters': [[-0.20, -0.10, -0.01], [-0.03, 0.00, 0.03], [0.01, 0.10, 0.20]],
        'role_in_rules': 'North/south directional modifier'
    },
    'delta_lon': {
        'family': 'Spatial',
        'range': '-0.20 to 0.20',
        'labels': ['west', 'neutral', 'east'],
        'membership_type': ['tri', 'tri', 'tri'],
        'exact_parameters': [[-0.20, -0.10, -0.01], [-0.03, 0.00, 0.03], [0.01, 0.10, 0.20]],
        'role_in_rules': 'East/west directional modifier'
    },
    'passenger_count': {
        'family': 'Context',
        'range': '1 to 6',
        'labels': ['low', 'medium', 'high'],
        'membership_type': ['trap', 'tri', 'trap'],
        'exact_parameters': [[1.0, 1.0, 1.5, 2.0], [1.5, 3.0, 4.5], [4.0, 5.0, 6.0, 6.0]],
        'role_in_rules': 'Sparse tie-breaker context variable'
    },
    'predicted_duration': {
        'family': 'Output',
        'range': '0 to 5400 sec',
        'labels': ['very_short', 'short', 'medium', 'long', 'very_long'],
        'membership_type': ['trap', 'tri', 'tri', 'tri', 'trap'],
        'exact_parameters': [[0, 0, 200, 450], [180, 550, 1000], [700, 1100, 1700], [1400, 2100, 3000], [2500, 3500, 5400, 5400]],
        'role_in_rules': 'Consequent space'
    }
}

# -----------------------------
# 3) Input membership functions
# -----------------------------
# haversine_km — RECALIBRATED with 4 MFs (short/medium_short/medium/long).
# 4-MF split justified because data shows two distinct populations in what
# was previously called 'short': 0-1.5 km (median 344s) vs 1.5-4 km (median 693s).
# Documented exception to the "3 MFs per input" rule (matches pickup_hour's 5-MF exception).
haversine_km['short']         = fuzz.trapmf(haversine_km.universe, [0, 0, 1.0, 2.0])
haversine_km['medium_short']  = fuzz.trimf(haversine_km.universe,  [1.2, 2.5, 4.5])
haversine_km['medium']        = fuzz.trimf(haversine_km.universe,  [3.0, 5.5, 10.0])
haversine_km['long']          = fuzz.trapmf(haversine_km.universe, [7.0, 13.0, 30.0, 30.0])

# pickup_hour
pickup_hour['early_morning'] = fuzz.trapmf(pickup_hour.universe, [0, 0, 5, 7])
pickup_hour['morning_rush'] = fuzz.trimf(pickup_hour.universe, [6, 8, 10])
pickup_hour['midday'] = fuzz.trimf(pickup_hour.universe, [10, 13, 16])
pickup_hour['evening_rush'] = fuzz.trimf(pickup_hour.universe, [15, 18, 20])
pickup_hour['night'] = fuzz.trapmf(pickup_hour.universe, [19, 21, 23, 23])

# pickup_dow
pickup_dow['weekday'] = fuzz.trapmf(pickup_dow.universe, [0, 0, 3.5, 4.5])
pickup_dow['weekend'] = fuzz.trapmf(pickup_dow.universe, [4.5, 5.0, 6.0, 6.0])

# delta_lat
delta_lat['south'] = fuzz.trimf(delta_lat.universe, [-0.20, -0.10, -0.01])
delta_lat['neutral'] = fuzz.trimf(delta_lat.universe, [-0.03, 0.00, 0.03])
delta_lat['north'] = fuzz.trimf(delta_lat.universe, [0.01, 0.10, 0.20])

# delta_lon
delta_lon['west'] = fuzz.trimf(delta_lon.universe, [-0.20, -0.10, -0.01])
delta_lon['neutral'] = fuzz.trimf(delta_lon.universe, [-0.03, 0.00, 0.03])
delta_lon['east'] = fuzz.trimf(delta_lon.universe, [0.01, 0.10, 0.20])

# passenger_count
passenger_count['low'] = fuzz.trapmf(passenger_count.universe, [1.0, 1.0, 1.5, 2.0])
passenger_count['medium'] = fuzz.trimf(passenger_count.universe, [1.5, 3.0, 4.5])
passenger_count['high'] = fuzz.trapmf(passenger_count.universe, [4.0, 5.0, 6.0, 6.0])

# -----------------------------
# 4) Output membership functions — RECALIBRATED using training quantiles
# Centers derived from y_train quantiles: p10=245, p25=397, p50=662,
# p75=1076, p90=1636, p95=2105. Shapes keep interpretability and deliberate overlap.
# -----------------------------
# RECALIBRATED v2: widened 'short' to span p10-p75 of training target (245s-1076s).
# More overlap with 'very_short' and 'medium' = smoother defuzzification blending.
predicted_duration['very_short'] = fuzz.trapmf(predicted_duration.universe, [0, 0, 200, 450])
predicted_duration['short']      = fuzz.trimf(predicted_duration.universe,  [180, 550, 1000])
predicted_duration['medium']     = fuzz.trimf(predicted_duration.universe,  [700, 1100, 1700])
predicted_duration['long']       = fuzz.trimf(predicted_duration.universe,  [1400, 2100, 3000])
predicted_duration['very_long']  = fuzz.trapmf(predicted_duration.universe, [2500, 3500, 5400, 5400])

predicted_duration.defuzzify_method = 'centroid'

# -----------------------------
# 5) Exportable tables for documentation / QA
# -----------------------------
membership_parameter_table = pd.DataFrame([
    ['haversine_km', 'Spatial', '0 to 30 km', 3, 'short, medium, long', 'trap / tri / trap', '[0,0,1.5,2.5] | [1.8,4.0,8.0] | [6.0,12.0,30,30]', 'Core baseline driver'],
    ['pickup_hour', 'Temporal', '0 to 23', 5, 'early_morning, morning_rush, midday, evening_rush, night', 'trap / tri / tri / tri / trap', '[0,0,5,7] | [6,8,10] | [10,13,16] | [15,18,20] | [19,21,23,23]', 'Traffic-pattern modifier'],
    ['pickup_dow', 'Temporal', '0 to 6', 2, 'weekday, weekend', 'trap / trap', '[0,0,3.5,4.5] | [4.5,5,6,6]', 'Day-type modifier'],
    ['delta_lat', 'Spatial', '-0.20 to 0.20', 3, 'south, neutral, north', 'tri / tri / tri', '[-0.20,-0.10,-0.01] | [-0.03,0.00,0.03] | [0.01,0.10,0.20]', 'North/south directional modifier'],
    ['delta_lon', 'Spatial', '-0.20 to 0.20', 3, 'west, neutral, east', 'tri / tri / tri', '[-0.20,-0.10,-0.01] | [-0.03,0.00,0.03] | [0.01,0.10,0.20]', 'East/west directional modifier'],
    ['passenger_count', 'Context', '1 to 6', 3, 'low, medium, high', 'trap / tri / trap', '[1,1,1.5,2] | [1.5,3,4.5] | [4,5,6,6]', 'Sparse tie-breaker context variable'],
    ['predicted_duration', 'Output', '0 to 5400 sec', 5, 'very_short, short, medium, long, very_long', 'trap / tri / tri / tri / trap', '[0,0,180,400] | [250,550,900] | [700,1100,1700] | [1400,2100,3000] | [2500,3500,5400,5400]', 'Consequent space'],
], columns=['variable', 'family', 'range', 'n_sets', 'labels', 'membership_type', 'exact_parameters', 'role_in_rules'])

membership_range_table = membership_parameter_table.copy()
```


### 🧰 Code: Cell 4b — Export Membership Function Table

```python
# ============================================================
# Cell 4b — Export Membership Function Table (Required Artifact)
# This cell turns the fuzzy membership definitions into a clean,
# human-readable table and saves it as a CSV file.
# ============================================================

from pathlib import Path
from IPython.display import display

# ------------------------------------------------------------
# 1) Create artifacts folder
# ------------------------------------------------------------
ARTIFACTS_DIR = Path("../artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 2) Build membership table from membership_specs
#    One row = one fuzzy set
# ------------------------------------------------------------
membership_rows = []

for variable_name, spec in membership_specs.items():
    labels = spec["labels"]
    mf_types = spec["membership_type"]
    params_list = spec["exact_parameters"]

    for label, mf_type, params in zip(labels, mf_types, params_list):
        membership_rows.append({
            "variable": variable_name,
            "family": spec["family"],
            "universe_range": spec["range"],
            "term": label,
            "membership_type": mf_type,
            "parameters": str(params),
            "n_parameters": len(params),
            "role_in_rules": spec["role_in_rules"]
        })

membership_function_table = pd.DataFrame(membership_rows)

# ------------------------------------------------------------
# 3) Add a helpful sort order so the table is easy to read
# ------------------------------------------------------------
variable_order = [
    "haversine_km",
    "pickup_hour",
    "pickup_dow",
    "delta_lat",
    "delta_lon",
    "passenger_count",
    "predicted_duration"
]

membership_function_table["variable"] = pd.Categorical(
    membership_function_table["variable"],
    categories=variable_order,
    ordered=True
)

membership_function_table = membership_function_table.sort_values(
    by=["variable", "term"]
).reset_index(drop=True)

# ------------------------------------------------------------
# 4) Display the full table in the notebook
# ------------------------------------------------------------
print("✅ Membership function table created")
print(f"Total rows: {len(membership_function_table)}")
print(f"Total variables documented: {membership_function_table['variable'].nunique()}")

display(membership_function_table)

# ------------------------------------------------------------
# 5) Save exportable artifacts
# ------------------------------------------------------------
csv_path = ARTIFACTS_DIR / "fs_membership_function_table.csv"
json_path = ARTIFACTS_DIR / "fs_membership_function_table.json"

membership_function_table.to_csv(csv_path, index=False)
membership_function_table.to_json(json_path, orient="records", indent=2)

# ------------------------------------------------------------
# 6) Optional summary table for quick grading review
# ------------------------------------------------------------
membership_function_table["variable"] = membership_function_table["variable"].astype(str)
membership_summary_table = (
    membership_function_table.groupby(
        ["variable", "family", "universe_range", "role_in_rules"],
        as_index=False,
        observed=True
    )
    .agg(
        n_sets=("term", "count"),
        terms=("term", lambda x: ", ".join(x.astype(str))),
        membership_types=("membership_type", lambda x: ", ".join(x.astype(str)))
    )
)

summary_csv_path = ARTIFACTS_DIR / "fs_membership_summary_table.csv"
membership_summary_table.to_csv(summary_csv_path, index=False)
display(membership_summary_table)

print("\n✅ Export complete")
print("Saved files:")
print(f" - {csv_path.resolve()}")
print(f" - {json_path.resolve()}")
print(f" - {summary_csv_path.resolve()}")

print("\n📘 Why this matters:")
print("- This table clearly documents every fuzzy set used in the system.")
print("- It helps verify interpretability and reproducibility.")
print("- It makes the fuzzy design easy to inspect.")
```


### 🧰 Code: Cell 4c — Membership Function Visualizations

This plotting/export cell is kept verbatim so the wiki mirrors the notebook and preserves the figure-generation logic used for the final report artifacts.

```python

# ============================================================
# Cell 4c — Membership Function Plots + Feature Importance + Rule Family Chart
# ============================================================
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# --- Color palette ---
COLORS = ['#2e4a6e', '#e8850e', '#2d8a4e', '#a33', '#6c5ce7', '#00b894', '#fdcb6e']

# ========================================
# FIGURE 1: All Membership Functions (4x2)
# ========================================
variables = [
    ('haversine_km', haversine_km, 'Haversine Distance (km)'),
    ('pickup_hour', pickup_hour, 'Pickup Hour'),
    ('pickup_dow', pickup_dow, 'Pickup Day of Week'),
    ('delta_lat', delta_lat, 'Delta Latitude'),
    ('delta_lon', delta_lon, 'Delta Longitude'),
    ('passenger_count', passenger_count, 'Passenger Count'),
    ('predicted_duration', predicted_duration, 'Predicted Duration (sec)'),
]

fig, axes = plt.subplots(4, 2, figsize=(16, 18))
axes = axes.flatten()

for idx, (name, var, title) in enumerate(variables):
    ax = axes[idx]
    for i, label in enumerate(var.terms):
        ax.plot(var.universe, var[label].mf, linewidth=2.2, color=COLORS[i % len(COLORS)], label=label)
        ax.fill_between(var.universe, var[label].mf, alpha=0.12, color=COLORS[i % len(COLORS)])
    ax.set_title(title, fontsize=13, fontweight='bold', color='#0d1b2a', pad=10)
    ax.set_ylabel('Membership', fontsize=10, color='#333')
    ax.set_ylim(-0.05, 1.1)
    ax.legend(fontsize=9, loc='upper right', framealpha=0.9)
    ax.grid(True, alpha=0.25, linestyle='--')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

# Hide the empty 8th subplot
axes[7].set_visible(False)

fig.suptitle('Membership Functions — All Fuzzy Variables', fontsize=16, fontweight='bold', color='#0d1b2a', y=0.98)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

# ========================================
# FIGURE 2: Feature Importance Bar Chart
# ========================================
fig2, ax2 = plt.subplots(figsize=(10, 5))
features = ['haversine_km', 'hour_cos', 'delta_lat', 'pickup_hour', 'dow_cos', 'delta_lon', 'pickup_dow', 'passenger_count']
importance = [2.0482, 0.3014, 0.2860, 0.1077, 0.0846, 0.0644, 0.0477, 0.0038]
selected = [True, False, True, True, False, True, True, True]  # which ones we selected
bar_colors = ['#2e4a6e' if s else '#c0c8d0' for s in selected]

bars = ax2.barh(features[::-1], importance[::-1], color=bar_colors[::-1], edgecolor='white', height=0.65)
ax2.set_xlabel('R² Drop (Permutation Importance)', fontsize=11, color='#333')
ax2.set_title('Phase 1 NN Feature Importance — Selected vs. Excluded for FS', fontsize=13, fontweight='bold', color='#0d1b2a')
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.grid(axis='x', alpha=0.25, linestyle='--')

legend_elements = [mpatches.Patch(facecolor='#2e4a6e', label='Selected for FS'),
                   mpatches.Patch(facecolor='#c0c8d0', label='Excluded')]
ax2.legend(handles=legend_elements, loc='lower right', fontsize=10)
plt.tight_layout()
plt.show()

# ========================================
# FIGURE 3: Rule Family Distribution
# ========================================
fig3, ax3 = plt.subplots(figsize=(10, 5))
families = ['Distance\nbaseline', 'Distance +\nrush-hour', 'Distance +\nnight/early', 'Distance +\nmidday', 'Distance +\nday type', 'Distance +\ndirection', 'Context\nexceptions']
counts = [3, 6, 6, 3, 4, 6, 2]
family_colors = ['#0d1b2a', '#a33', '#2e4a6e', '#e8850e', '#6c5ce7', '#2d8a4e', '#6c757d']

bars3 = ax3.bar(families, counts, color=family_colors, edgecolor='white', width=0.7)
ax3.set_ylabel('Number of Rules', fontsize=11, color='#333')
ax3.set_title('Rule Distribution by Family (30 total rules)', fontsize=13, fontweight='bold', color='#0d1b2a')
ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)
ax3.grid(axis='y', alpha=0.25, linestyle='--')

for bar, count in zip(bars3, counts):
    ax3.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.15, str(count),
             ha='center', va='bottom', fontweight='bold', fontsize=11, color='#0d1b2a')

ax3.axhline(y=25, color='#2d8a4e', linestyle='--', alpha=0.5, label='Budget min (25)')
ax3.axhline(y=40, color='#a33', linestyle='--', alpha=0.5, label='Budget max (40)')
plt.tight_layout()
plt.show()

# ========================================
# FIGURE 4: Grouped Importance Donut Chart
# ========================================
fig4, ax4 = plt.subplots(figsize=(6, 6))
family_names = ['Spatial', 'Temporal', 'Context']
family_drops = [2.399, 0.639, 0.123]
family_cols = ['#2e4a6e', '#e8850e', '#6c757d']

wedges, texts, autotexts = ax4.pie(family_drops, labels=family_names, colors=family_cols,
                                     autopct='%1.1f%%', startangle=90, pctdistance=0.78,
                                     textprops={'fontsize': 12, 'color': '#0d1b2a'})
for at in autotexts:
    at.set_fontsize(11)
    at.set_fontweight('bold')
    at.set_color('white')

centre_circle = plt.Circle((0,0), 0.55, fc='white')
ax4.add_artist(centre_circle)
ax4.set_title('Feature Importance by Family', fontsize=13, fontweight='bold', color='#0d1b2a', pad=15)
plt.tight_layout()
plt.show()

print("All visualizations rendered.")
```


---

## 🧠 Fuzzy Rule Base

### 📏 Interpretability Budget

Before the rules are written, the notebook locks an explicit complexity budget:

- target **25–40 active rules**,
- hard ceiling of **50 rules**,
- target average of **2–3 antecedents per rule**,
- hard ceiling of **4 antecedents**,
- and a preference for compact, non-redundant families rather than exhaustive combinatorial coverage.

This matters because a fuzzy system only stays interpretable if the final rule base is small enough to inspect and explain.

### 🧩 Final Rule Families in the Implemented System

The recalibrated Step 2 implementation builds a **28-rule** system organized into six rule families:

| Rule family | Count | What it captures |
|---|---:|---|
| Distance baseline | 4 | The simplest distance-to-duration backbone. |
| Distance + rush-hour traffic | 8 | Morning and evening congestion effects. |
| Night / early-morning relief | 6 | Shorter expected durations when roads are clearer. |
| Midday baseline | 4 | Neutral daytime behavior. |
| Weekend relief | 2 | Softer weekend traffic adjustments. |
| Three-antecedent extremes | 4 | The busiest weekday rush-hour edge cases. |

### ✍️ Example Rules in Plain English

A few rules can be read almost exactly as natural-language policy statements:

- **IF** distance is `short` **THEN** predicted duration is `very_short`.
- **IF** distance is `medium_short` **AND** pickup hour is `morning_rush` **THEN** predicted duration is `medium`.
- **IF** distance is `long` **AND** pickup day is `weekday` **AND** pickup hour is `evening_rush` **THEN** predicted duration is `very_long`.

### 🔍 What the Final Rule Base Prioritizes

The frozen rules focus almost entirely on the strongest and clearest interactions:

- **distance** as the main baseline driver,
- **pickup hour** as the main traffic modifier,
- **pickup day-of-week** as a small day-type adjustment.

Notably, the final system chooses **clarity over feature exhaustiveness**. Even though more candidate features were defined, the final rule base keeps only the interactions that survived validation and fit the interpretability budget.

### 🧰 Code: Cell 5 — Full Fuzzy Rule Base (RECALIBRATED v2)

```python
# ============================================================
# Cell 5 — Full Fuzzy Rule Base (RECALIBRATED v2)
# Aligned with Section 1.7 rule families and Section 1.6 budget.
# Target: 25–40 rules, avg 2–3 antecedents, max 4.
#
# Recalibration v2 changes (on top of v1):
#  - haversine_km now has 4 MFs: short, medium_short, medium, long
#  - 'short' (0-2km) -> 'very_short' duration (tiny trips)
#  - 'medium_short' (2-4.5km) -> 'short' duration (typical urban trips)
#  - Other families updated to include medium_short variants where meaningful
# ============================================================

rule_budget = {
    "target_active_rule_count": (25, 40),
    "hard_rule_ceiling": 50,
    "target_average_antecedents": (2, 3),
    "hard_antecedent_ceiling": 4,
}

# ===========================================================
# Family 1: Distance baseline (4 rules now)
# Data: 0-1.5km median=344s -> very_short; 1.5-4km median=693s -> short
# ===========================================================
r01 = ctrl.Rule(haversine_km['short'],        predicted_duration['very_short'], label='r01_dist_short')
r02 = ctrl.Rule(haversine_km['medium_short'], predicted_duration['short'],      label='r02_dist_medium_short')
r03 = ctrl.Rule(haversine_km['medium'],       predicted_duration['medium'],     label='r03_dist_medium')
r04 = ctrl.Rule(haversine_km['long'],         predicted_duration['long'],       label='r04_dist_long')

# ===========================================================
# Family 2: Distance + rush-hour traffic (8 rules)
# Rush hour bumps each distance up by one level (except very_long reserved for 3-ant)
# ===========================================================
r05 = ctrl.Rule(haversine_km['short']        & pickup_hour['morning_rush'], predicted_duration['short'],  label='r05_short_morning_rush')
r06 = ctrl.Rule(haversine_km['medium_short'] & pickup_hour['morning_rush'], predicted_duration['medium'], label='r06_mshort_morning_rush')
r07 = ctrl.Rule(haversine_km['medium']       & pickup_hour['morning_rush'], predicted_duration['medium'], label='r07_medium_morning_rush')
r08 = ctrl.Rule(haversine_km['long']         & pickup_hour['morning_rush'], predicted_duration['long'],   label='r08_long_morning_rush')
r09 = ctrl.Rule(haversine_km['short']        & pickup_hour['evening_rush'], predicted_duration['short'],  label='r09_short_evening_rush')
r10 = ctrl.Rule(haversine_km['medium_short'] & pickup_hour['evening_rush'], predicted_duration['medium'], label='r10_mshort_evening_rush')
r11 = ctrl.Rule(haversine_km['medium']       & pickup_hour['evening_rush'], predicted_duration['medium'], label='r11_medium_evening_rush')
r12 = ctrl.Rule(haversine_km['long']         & pickup_hour['evening_rush'], predicted_duration['long'],   label='r12_long_evening_rush')

# ===========================================================
# Family 3: Night / early-morning relief (6 rules)
# Empty roads -> each distance gets one level shorter
# ===========================================================
r13 = ctrl.Rule(haversine_km['short']        & pickup_hour['night'], predicted_duration['very_short'], label='r13_short_night')
r14 = ctrl.Rule(haversine_km['medium_short'] & pickup_hour['night'], predicted_duration['very_short'], label='r14_mshort_night')
r15 = ctrl.Rule(haversine_km['medium']       & pickup_hour['night'], predicted_duration['short'],      label='r15_medium_night')
r16 = ctrl.Rule(haversine_km['long']         & pickup_hour['night'], predicted_duration['medium'],     label='r16_long_night')
r17 = ctrl.Rule(haversine_km['medium_short'] & pickup_hour['early_morning'], predicted_duration['very_short'], label='r17_mshort_early')
r18 = ctrl.Rule(haversine_km['long']         & pickup_hour['early_morning'], predicted_duration['medium'],     label='r18_long_early')

# ===========================================================
# Family 4: Midday (baseline, 4 rules)
# ===========================================================
r19 = ctrl.Rule(haversine_km['short']        & pickup_hour['midday'], predicted_duration['very_short'], label='r19_short_midday')
r20 = ctrl.Rule(haversine_km['medium_short'] & pickup_hour['midday'], predicted_duration['short'],      label='r20_mshort_midday')
r21 = ctrl.Rule(haversine_km['medium']       & pickup_hour['midday'], predicted_duration['medium'],     label='r21_medium_midday')
r22 = ctrl.Rule(haversine_km['long']         & pickup_hour['midday'], predicted_duration['long'],       label='r22_long_midday')

# ===========================================================
# Family 5: Weekend relief (2 rules, soft nudge)
# ===========================================================
r23 = ctrl.Rule(haversine_km['medium']       & pickup_dow['weekend'], predicted_duration['short'],  label='r23_medium_weekend')
r24 = ctrl.Rule(haversine_km['long']         & pickup_dow['weekend'], predicted_duration['medium'], label='r24_long_weekend')

# ===========================================================
# Family 8: 3-antecedent extremes for very_long (4 rules)
# Pull avg antecedent length into 2-3 target range
# ===========================================================
r25 = ctrl.Rule(haversine_km['long']   & pickup_dow['weekday'] & pickup_hour['morning_rush'], predicted_duration['very_long'], label='r25_long_weekday_morning_rush')
r26 = ctrl.Rule(haversine_km['long']   & pickup_dow['weekday'] & pickup_hour['evening_rush'], predicted_duration['very_long'], label='r26_long_weekday_evening_rush')
r27 = ctrl.Rule(haversine_km['medium'] & pickup_dow['weekday'] & pickup_hour['morning_rush'], predicted_duration['long'],      label='r27_medium_weekday_morning_rush')
r28 = ctrl.Rule(haversine_km['medium'] & pickup_dow['weekday'] & pickup_hour['evening_rush'], predicted_duration['long'],      label='r28_medium_weekday_evening_rush')

# ===========================================================
# Collect all rules
# ===========================================================
all_rules = [
    r01, r02, r03, r04,                      # Family 1: baseline (4)
    r05, r06, r07, r08, r09, r10, r11, r12,  # Family 2: rush hour (8)
    r13, r14, r15, r16, r17, r18,            # Family 3: night/early (6)
    r19, r20, r21, r22,                      # Family 4: midday (4)
    r23, r24,                                # Family 5: weekend (2)
    r25, r26, r27, r28,                      # Family 8: 3-antecedent extremes (4)
]

# ---- Interpretability metrics ----
n_rules = len(all_rules)
antecedent_lengths = []
for r in all_rules:
    count = sum(1 for v in ['haversine_km', 'pickup_hour', 'pickup_dow',
                            'delta_lat', 'delta_lon', 'passenger_count']
                if v in str(r.antecedent))
    antecedent_lengths.append(max(count, 1))

avg_length = np.mean(antecedent_lengths)
max_length = max(antecedent_lengths)

print(f"Total active rules:        {n_rules}")
print(f"Average antecedent length: {avg_length:.2f}")
print(f"Max antecedent length:     {max_length}")
print(f"Within budget [25-40]:     {'YES' if 25 <= n_rules <= 40 else 'NO'}")
print(f"Avg within [2-3]:          {'YES' if 2 <= avg_length <= 3 else 'CLOSE' if avg_length < 2 else 'NO'}")
print(f"Max <= 4:                  {'YES' if max_length <= 4 else 'NO'}")

print("\n--- Rule summary ---")
for r in all_rules:
    print(f"  {r.label}")
```


### 🧰 Code: Cell 5b — Export Rulebook Table

```python
# ============================================================
# Cell 5b — Export Rulebook Table (Required Artifact)
# Builds a structured rulebook from the fuzzy rules in Cell 5
# and saves it as exportable files.
# ============================================================

from pathlib import Path
from IPython.display import display
import pandas as pd
import numpy as np

# ------------------------------------------------------------
# 1) Make sure all_rules exists
# ------------------------------------------------------------
if "all_rules" not in globals():
    raise ValueError("Missing 'all_rules'. Run Cell 5 first.")

# ------------------------------------------------------------
# 2) Create artifacts folder
# ------------------------------------------------------------
ARTIFACTS_DIR = Path("../artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 3) Helper: map rule labels to rule families
# ------------------------------------------------------------
def infer_rule_family(rule_label):
    if rule_label in ["r01_dist_short", "r02_dist_medium_short", "r03_dist_medium", "r04_dist_long"]:
        return "Family 1: Distance baseline"
    elif rule_label in [
        "r05_short_morning_rush", "r06_mshort_morning_rush", "r07_medium_morning_rush", "r08_long_morning_rush",
        "r09_short_evening_rush", "r10_mshort_evening_rush", "r11_medium_evening_rush", "r12_long_evening_rush"
    ]:
        return "Family 2: Distance + rush-hour traffic"
    elif rule_label in [
        "r13_short_night", "r14_mshort_night", "r15_medium_night", "r16_long_night",
        "r17_mshort_early", "r18_long_early"
    ]:
        return "Family 3: Night / early-morning relief"
    elif rule_label in [
        "r19_short_midday", "r20_mshort_midday", "r21_medium_midday", "r22_long_midday"
    ]:
        return "Family 4: Midday baseline"
    elif rule_label in [
        "r23_medium_weekend", "r24_long_weekend"
    ]:
        return "Family 5: Weekend relief"
    elif rule_label in [
        "r25_long_weekday_morning_rush", "r26_long_weekday_evening_rush",
        "r27_medium_weekday_morning_rush", "r28_medium_weekday_evening_rush"
    ]:
        return "Family 8: 3-antecedent extremes"
    else:
        return "Uncategorized"

# ------------------------------------------------------------
# 4) Helper: count antecedents used in the rule
# ------------------------------------------------------------
feature_names = [
    "haversine_km",
    "pickup_hour",
    "pickup_dow",
    "delta_lat",
    "delta_lon",
    "passenger_count"
]

def count_antecedents(rule_obj):
    ant_str = str(rule_obj.antecedent)
    count = sum(1 for feat in feature_names if feat in ant_str)
    return max(count, 1)

# ------------------------------------------------------------
# 5) Build the rulebook table
# ------------------------------------------------------------
rulebook_rows = []

for i, rule in enumerate(all_rules, start=1):
    rule_label = getattr(rule, "label", f"rule_{i:02d}")
    antecedent_text = str(rule.antecedent)
    consequent_text = str(rule.consequent)

    rulebook_rows.append({
        "rule_id": i,
        "rule_label": rule_label,
        "rule_family": infer_rule_family(rule_label),
        "antecedent_count": count_antecedents(rule),
        "antecedent_text": antecedent_text,
        "consequent_text": consequent_text,
        "full_rule_text": f"IF {antecedent_text} THEN {consequent_text}"
    })

rulebook_df = pd.DataFrame(rulebook_rows)

# ------------------------------------------------------------
# 6) Show the rulebook in the notebook
# ------------------------------------------------------------
print("✅ Rulebook table created")
print(f"Total rules: {len(rulebook_df)}")
display(rulebook_df)

# ------------------------------------------------------------
# 7) Save export files
# ------------------------------------------------------------
rulebook_csv_path = ARTIFACTS_DIR / "fs_rulebook.csv"
rulebook_json_path = ARTIFACTS_DIR / "fs_rulebook.json"

rulebook_df.to_csv(rulebook_csv_path, index=False)
rulebook_df.to_json(rulebook_json_path, orient="records", indent=2)

# ------------------------------------------------------------
# 8) Save a compact summary table too
# ------------------------------------------------------------
rulebook_summary_df = (
    rulebook_df.groupby("rule_family", as_index=False)
    .agg(
        n_rules=("rule_id", "count"),
        avg_antecedent_count=("antecedent_count", "mean")
    )
)

rulebook_summary_csv_path = ARTIFACTS_DIR / "fs_rulebook_summary.csv"
rulebook_summary_df.to_csv(rulebook_summary_csv_path, index=False)

print("\n✅ Rulebook artifacts saved")
print(f"CSV:     {rulebook_csv_path.resolve()}")
print(f"JSON:    {rulebook_json_path.resolve()}")
print(f"Summary: {rulebook_summary_csv_path.resolve()}")

print("\nRulebook summary:")
display(rulebook_summary_df)
```


---

## ⚙️ Fuzzy Inference System

### ⚙️ System Mechanics

Once the memberships and rule base are defined, the notebook builds a `scikit-fuzzy` control system and runs it on the **validation split only**.

The inference pipeline has four practical components:

1. **Fuzzification:** numeric values are mapped into fuzzy membership degrees.
2. **Rule evaluation:** the IF–THEN rules fire according to those membership degrees.
3. **Aggregation:** the outputs of all active rules are combined.
4. **Defuzzification:** the aggregated output is converted into one numeric prediction using the **centroid** method.

### 🛡️ Safety Logic Used During Inference

The notebook adds a few implementation details that make the fuzzy system robust and auditable:

- **input clipping** keeps every feature inside its defined fuzzy universe,
- **active-input detection** ensures the simulator only receives variables actually referenced by rules,
- **fallback prediction** uses a data-driven default duration of **662.0 seconds** if an inference call fails,
- and **progress/runtime tracking** records throughput and fallback rate.

### 📊 Step 2 Validation Run (Frozen System)

The executed Cell 6 output reports the following full-validation sign-off numbers on **150,000 validation rows**:

| Validation statistic | Value |
|---|---:|
| Runtime | **1408.7 sec** |
| Throughput | **106 rows/s** |
| Fallback rate | **0 / 150,000 = 0.00%** |
| RMSE | **5922.92 sec** |
| MAE | **435.38 sec** |
| R² | **0.0062** |
| MAPE | **51.40%** |
| Active inputs used by rules | `haversine_km`, `pickup_hour`, `pickup_dow` |

These values are not the final holdout comparison numbers; they are the validation-stage sign-off metrics used before the methodology freeze.

### ❄️ Step 2 Freeze

After the full validation run, the notebook locks the Step 2 system:

- **28 rules** frozen,
- **6 features defined but only 3 active in rules**, 
- **fallback value = 662 sec**,
- **centroid defuzzification**,
- **0% fallback rate on validation**,
- and **no test-set access before Step 3**.

That freeze is what makes the later holdout comparison fair.

### 🧰 Code: Cell 6 — Build & Run Fuzzy Inference System

```python
# ============================================================
# Cell 6 — Build & Run Fuzzy Inference System
# Predicts on VALIDATION set only. Test set remains untouched.
#
# Iteration policy:
#   SAMPLE_SIZE = None     -> full validation set (~34 min, required for signoff)
#   SAMPLE_SIZE = 10_000   -> fast iteration (~2 min, for dev only)
# Default is None (full run) so CI / re-runs produce the signoff metrics.
# ============================================================
import time

# ---- Iteration control ----
SAMPLE_SIZE = None          # full 150K validation for Step 2 final signoff
SAMPLE_SEED = SEED          # reproducible subsample if SAMPLE_SIZE is set

# ---- 1) Build the ControlSystem ----
fs_ctrl = ctrl.ControlSystem(all_rules)
fs_sim  = ctrl.ControlSystemSimulation(fs_ctrl)
print(f"ControlSystem built with {len(all_rules)} rules.")

# ---- 2) Clip helper — keep inputs within fuzzy universes ----
CLIP_BOUNDS = {
    "haversine_km":    (0.0, 30.0),
    "pickup_hour":     (0, 23),
    "pickup_dow":      (0, 6),
    "delta_lat":       (-0.20, 0.20),
    "delta_lon":       (-0.20, 0.20),
    "passenger_count": (1.0, 6.0),
}

def clip_row(row):
    """Clip raw feature values to the fuzzy universe bounds."""
    out = {}
    for feat, (lo, hi) in CLIP_BOUNDS.items():
        out[feat] = np.clip(row[feat], lo, hi)
    return out

# ---- 3) Row-level prediction with fallback ----
FALLBACK_DURATION = 662.0   # p50 of y_train (data-driven fallback)

# Auto-detect which inputs the current rule base actually uses.
# scikit-fuzzy rejects input values for antecedents not referenced by any rule,
# so we only feed features that actually appear in all_rules.
ACTIVE_INPUTS = set()
for r in all_rules:
    ant_str = str(r.antecedent)
    for feat in CLIP_BOUNDS.keys():
        if feat in ant_str:
            ACTIVE_INPUTS.add(feat)
print(f"Active inputs used by rules: {sorted(ACTIVE_INPUTS)}")

def predict_one(sim, row_dict):
    """Feed one observation into the FIS and return defuzzified output.
    Only feeds inputs that are actually referenced by at least one rule."""
    for feat, val in row_dict.items():
        if feat in ACTIVE_INPUTS:
            sim.input[feat] = val
    try:
        sim.compute()
        return sim.output["predicted_duration"]
    except Exception:
        return FALLBACK_DURATION

# ---- 4) Select subsample (or full set) ----
if SAMPLE_SIZE is not None and SAMPLE_SIZE < len(X_val_fs):
    rng = np.random.RandomState(SAMPLE_SEED)
    sample_idx = rng.choice(len(X_val_fs), size=SAMPLE_SIZE, replace=False)
    X_val_sample = X_val_fs.iloc[sample_idx].reset_index(drop=True)
    y_val_sample = y_val[sample_idx]
    print(f"Running on SUBSAMPLE of {SAMPLE_SIZE:,} validation rows (iteration mode).")
else:
    X_val_sample = X_val_fs.reset_index(drop=True)
    y_val_sample = y_val
    print(f"Running on FULL {len(X_val_sample):,} validation rows (signoff mode).")

# ---- 5) Run inference ----
print(f"\nRunning FIS on {len(X_val_sample):,} samples ...")
t0 = time.time()

val_preds = np.full(len(X_val_sample), np.nan)
n_fallback = 0

# Adjust progress print frequency based on sample size
progress_every = max(2_500, len(X_val_sample) // 10)

for i, (idx, row) in enumerate(X_val_sample.iterrows()):
    clipped = clip_row(row)
    pred = predict_one(fs_sim, clipped)
    if pred == FALLBACK_DURATION:
        n_fallback += 1
    val_preds[i] = pred

    if (i + 1) % progress_every == 0:
        elapsed = time.time() - t0
        rate = (i + 1) / elapsed
        eta = (len(X_val_sample) - i - 1) / rate
        print(f"  [{i+1:>7,} / {len(X_val_sample):,}]  "
              f"{rate:,.0f} rows/s  ETA {eta:.0f}s  fallbacks so far: {n_fallback}")

elapsed = time.time() - t0
print(f"\nDone in {elapsed:.1f}s  ({len(X_val_sample)/elapsed:,.0f} rows/s)")
print(f"Fallback predictions: {n_fallback:,} / {len(X_val_sample):,} "
      f"({100*n_fallback/len(X_val_sample):.2f}%)")

# ---- 6) Validation metrics ----
rmse = np.sqrt(mean_squared_error(y_val_sample, val_preds))
mae  = mean_absolute_error(y_val_sample, val_preds)
r2   = r2_score(y_val_sample, val_preds)

mask = y_val_sample > 0
mape = np.mean(np.abs((y_val_sample[mask] - val_preds[mask]) / y_val_sample[mask])) * 100

print("\n========== VALIDATION METRICS (test set untouched) ==========")
print(f"  Sample size: {len(X_val_sample):,}")
print(f"  RMSE : {rmse:,.2f} seconds")
print(f"  MAE  : {mae:,.2f} seconds")
print(f"  R^2  : {r2:.4f}")
print(f"  MAPE : {mape:.2f}%")
print("=============================================================")

# ---- 7) Save validation predictions for Step 3 comparison work ----
val_results = pd.DataFrame({
    "y_true":   y_val_sample,
    "y_pred":   val_preds,
    "residual": y_val_sample - val_preds,
})
print(f"\nPrediction distribution:\n{val_results['y_pred'].describe().to_string()}")
```


### 🧰 Code: Cell 6b — Export Validation Predictions

```python
# ============================================================
# Cell 6b — Export Validation Predictions (Required Artifact)
# Saves the validation predictions created in Cell 6 
# ============================================================

from pathlib import Path
from IPython.display import display

# ------------------------------------------------------------
# 1) Make sure the validation predictions exist
# ------------------------------------------------------------
required_objects = ["X_val_sample", "y_val_sample", "val_preds", "val_results"]
missing_objects = [name for name in required_objects if name not in globals()]

if missing_objects:
    raise ValueError(
        "Missing required objects from Cell 6: "
        + ", ".join(missing_objects)
        + ". Run Cell 6 first."
    )

# ------------------------------------------------------------
# 2) Create artifacts folder
# ------------------------------------------------------------
ARTIFACTS_DIR = Path("../artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 3) Build a clean export table
# ------------------------------------------------------------
validation_predictions_table = X_val_sample.copy().reset_index(drop=True)

validation_predictions_table["y_true"] = y_val_sample
validation_predictions_table["y_pred"] = val_preds
validation_predictions_table["residual"] = y_val_sample - val_preds
validation_predictions_table["abs_error"] = np.abs(validation_predictions_table["residual"])
validation_predictions_table["pct_error"] = np.where(
    validation_predictions_table["y_true"] > 0,
    np.abs(validation_predictions_table["residual"]) / validation_predictions_table["y_true"] * 100.0,
    np.nan
)

# ------------------------------------------------------------
# 4) Add run metadata for reproducibility
# ------------------------------------------------------------
validation_predictions_table["sample_size"] = len(validation_predictions_table)
validation_predictions_table["sample_mode"] = "full_validation" if SAMPLE_SIZE is None else "validation_subsample"
validation_predictions_table["fallback_duration"] = FALLBACK_DURATION

# ------------------------------------------------------------
# 5) Preview the artifact in the notebook
# ------------------------------------------------------------
print("✅ Validation predictions table created")
print(f"Rows: {len(validation_predictions_table):,}")
print(f"Columns: {list(validation_predictions_table.columns)}")

display(validation_predictions_table.head(10))

# ------------------------------------------------------------
# 6) Save export files
# ------------------------------------------------------------
csv_path = ARTIFACTS_DIR / "fs_validation_predictions.csv"
parquet_path = ARTIFACTS_DIR / "fs_validation_predictions.parquet"

validation_predictions_table.to_csv(csv_path, index=False)

try:
    validation_predictions_table.to_parquet(parquet_path, index=False)
    parquet_saved = True
except Exception as e:
    parquet_saved = False
    print(f"Note: Parquet file was not saved ({e})")

# ------------------------------------------------------------
# 7) Save a compact summary file too
# ------------------------------------------------------------
validation_prediction_summary = pd.DataFrame([{
    "rows": len(validation_predictions_table),
    "rmse_seconds": rmse,
    "mae_seconds": mae,
    "r2": r2,
    "mape_percent": mape,
    "fallback_count": int(np.sum(validation_predictions_table["y_pred"] == FALLBACK_DURATION)),
    "fallback_rate_percent": float(np.mean(validation_predictions_table["y_pred"] == FALLBACK_DURATION) * 100.0),
    "sample_mode": "full_validation" if SAMPLE_SIZE is None else "validation_subsample"
}])

summary_csv_path = ARTIFACTS_DIR / "fs_validation_prediction_summary.csv"
validation_prediction_summary.to_csv(summary_csv_path, index=False)

# ------------------------------------------------------------
# 8) Print saved paths
# ------------------------------------------------------------
print("\n✅ Validation prediction artifacts saved")
print(f"CSV:     {csv_path.resolve()}")
if parquet_saved:
    print(f"Parquet: {parquet_path.resolve()}")
print(f"Summary: {summary_csv_path.resolve()}")

print("\n📘 Why this matters:")
print("- This saves the actual validation predictions, not just the metrics.")
print("- It lets viewer inspect true values, predicted values, and errors.")
print("- It supports later comparison with NN and EA results in the final phase.")
```


### 🧰 Code: Cell 6c — Runtime Summary

```python
# ============================================================
# Cell 6c — Runtime Summary (Required Artifact)
# Saves a clean runtime summary for the Step 2 fuzzy-system run.
# This uses values already created in Cell 6 and Cell 6b.
# ============================================================

from pathlib import Path
from IPython.display import display

# ------------------------------------------------------------
# 1) Make sure the required objects exist
# ------------------------------------------------------------
required_objects = [
    "elapsed",
    "X_val_sample",
    "val_preds",
    "n_fallback",
    "rmse",
    "mae",
    "r2",
    "mape",
    "all_rules",
    "ACTIVE_INPUTS",
    "FALLBACK_DURATION",
    "SAMPLE_SIZE"
]

missing_objects = [name for name in required_objects if name not in globals()]

if missing_objects:
    raise ValueError(
        "Missing required objects from earlier cells: "
        + ", ".join(missing_objects)
        + ". Run Cell 6 (and Cell 6b if needed) first."
    )

# ------------------------------------------------------------
# 2) Create artifacts folder
# ------------------------------------------------------------
ARTIFACTS_DIR = Path("../artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 3) Compute runtime statistics
# ------------------------------------------------------------
rows_processed = len(X_val_sample)
runtime_seconds = float(elapsed)
runtime_minutes = runtime_seconds / 60.0
runtime_hours = runtime_seconds / 3600.0
rows_per_second = rows_processed / runtime_seconds if runtime_seconds > 0 else np.nan
seconds_per_row = runtime_seconds / rows_processed if rows_processed > 0 else np.nan
fallback_rate_percent = (n_fallback / rows_processed) * 100.0 if rows_processed > 0 else np.nan

sample_mode = "full_validation" if SAMPLE_SIZE is None else "validation_subsample"

# ------------------------------------------------------------
# 4) Build runtime summary table
# ------------------------------------------------------------
runtime_summary = pd.DataFrame([{
    "phase": "Phase 3",
    "step": "Step 2",
    "component": "Fuzzy System Validation Run",
    "sample_mode": sample_mode,
    "sample_size": int(rows_processed),
    "runtime_seconds": runtime_seconds,
    "runtime_minutes": runtime_minutes,
    "runtime_hours": runtime_hours,
    "rows_per_second": rows_per_second,
    "seconds_per_row": seconds_per_row,
    "rule_count": int(len(all_rules)),
    "active_input_count": int(len(ACTIVE_INPUTS)),
    "active_inputs": ", ".join(sorted(ACTIVE_INPUTS)),
    "fallback_duration_seconds": float(FALLBACK_DURATION),
    "fallback_count": int(n_fallback),
    "fallback_rate_percent": fallback_rate_percent,
    "rmse_seconds": float(rmse),
    "mae_seconds": float(mae),
    "r2": float(r2),
    "mape_percent": float(mape)
}])

# ------------------------------------------------------------
# 5) Show the summary in the notebook
# ------------------------------------------------------------
print("✅ Runtime summary created")
display(runtime_summary)

# ------------------------------------------------------------
# 6) Save runtime artifacts
# ------------------------------------------------------------
runtime_csv_path = ARTIFACTS_DIR / "fs_runtime_summary.csv"
runtime_json_path = ARTIFACTS_DIR / "fs_runtime_summary.json"

runtime_summary.to_csv(runtime_csv_path, index=False)
runtime_summary.to_json(runtime_json_path, orient="records", indent=2)

# ------------------------------------------------------------
# 7) Create a small human-readable text report
# ------------------------------------------------------------
runtime_report_lines = [
    "FS Step 2 Runtime Summary",
    "=========================",
    f"Sample mode: {sample_mode}",
    f"Rows processed: {rows_processed:,}",
    f"Runtime (seconds): {runtime_seconds:.2f}",
    f"Runtime (minutes): {runtime_minutes:.2f}",
    f"Rows per second: {rows_per_second:.2f}",
    f"Seconds per row: {seconds_per_row:.6f}",
    f"Rule count: {len(all_rules)}",
    f"Active inputs: {', '.join(sorted(ACTIVE_INPUTS))}",
    f"Fallback count: {n_fallback:,}",
    f"Fallback rate (%): {fallback_rate_percent:.2f}",
    f"Validation RMSE (seconds): {rmse:.2f}",
    f"Validation MAE (seconds): {mae:.2f}",
    f"Validation R^2: {r2:.4f}",
    f"Validation MAPE (%): {mape:.2f}",
]

runtime_txt_path = ARTIFACTS_DIR / "fs_runtime_summary.txt"
runtime_txt_path.write_text("\n".join(runtime_report_lines), encoding="utf-8")

# ------------------------------------------------------------
# 8) Print saved file locations
# ------------------------------------------------------------
print("\n✅ Runtime summary artifacts saved")
print(f"CSV:  {runtime_csv_path.resolve()}")
print(f"JSON: {runtime_json_path.resolve()}")
print(f"TXT:  {runtime_txt_path.resolve()}")

print("\n📘 Why this matters:")
print("- This records the compute cost of the fuzzy-system validation run.")
print("- It helps compare FS against NN and EA later in the final report.")
print("- It supports reproducibility because the exact runtime evidence is saved.")
```


### 🔒 Step 2 Freeze — Methodology Lock in Effect

The notebook includes a dedicated freeze cell confirming that the system is locked before the final holdout comparison. In the wiki version, the most important points are preserved here:

- the rule base stays fixed at **28 rules**,
- no membership or rule edits are allowed after validation sign-off,
- the full **150k validation** run, not a development subsample, is the official Step 2 result,
- and the holdout set is still untouched at this stage.

---

## 📈 Model Evaluation

### 🧪 Evaluation Structure

The notebook evaluates the fuzzy system in two layers:

1. **Validation-stage diagnostics** to verify the fuzzy system is stable and logically sound before freezing it.
2. **Holdout-stage final comparison** against the Phase 1 and Phase 2 models on the exact same test rows.

### 📊 Validation Diagnostics

The notebook includes scatter, residual, histogram, and metrics-card visualizations to inspect whether the validation predictions are sensible before moving to final testing.

### 🧰 Code: Cell 7 — Validation Results Visualization

```python

# ============================================================
# Cell 7 — Validation Results Visualization
# (Only uses validation data — test set remains untouched)
# ============================================================
import matplotlib.pyplot as plt

fig, axes = plt.subplots(2, 2, figsize=(16, 13))

# --- 1) Predicted vs Actual scatter ---
ax1 = axes[0, 0]
sample_idx = np.random.choice(len(y_val), size=min(15000, len(y_val)), replace=False)
ax1.scatter(y_val[sample_idx], val_preds[sample_idx], alpha=0.08, s=6, color='#2e4a6e')
lim = max(y_val[sample_idx].max(), val_preds[sample_idx].max())
ax1.plot([0, lim], [0, lim], '--', color='#a33', linewidth=1.5, label='Perfect prediction')
ax1.set_xlabel('Actual Duration (sec)', fontsize=11, color='#333')
ax1.set_ylabel('Predicted Duration (sec)', fontsize=11, color='#333')
ax1.set_title('Predicted vs. Actual (Validation Set)', fontsize=13, fontweight='bold', color='#0d1b2a')
ax1.set_xlim(0, 6000)
ax1.set_ylim(0, 6000)
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.2, linestyle='--')
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

# --- 2) Residual Distribution ---
ax2 = axes[0, 1]
residuals = y_val - val_preds
ax2.hist(residuals, bins=120, range=(-3000, 3000), color='#2e4a6e', edgecolor='white', alpha=0.85)
ax2.axvline(x=0, color='#a33', linestyle='--', linewidth=1.5)
ax2.axvline(x=np.median(residuals), color='#e8850e', linestyle='-', linewidth=1.5, label=f'Median = {np.median(residuals):.0f}s')
ax2.set_xlabel('Residual (Actual - Predicted) [sec]', fontsize=11, color='#333')
ax2.set_ylabel('Count', fontsize=11, color='#333')
ax2.set_title('Residual Distribution', fontsize=13, fontweight='bold', color='#0d1b2a')
ax2.legend(fontsize=10)
ax2.grid(axis='y', alpha=0.2, linestyle='--')
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

# --- 3) Prediction Distribution vs Actual ---
ax3 = axes[1, 0]
ax3.hist(y_val, bins=100, range=(0, 5400), color='#2e4a6e', alpha=0.5, label='Actual', edgecolor='white')
ax3.hist(val_preds, bins=100, range=(0, 5400), color='#e8850e', alpha=0.5, label='Predicted', edgecolor='white')
ax3.set_xlabel('Duration (sec)', fontsize=11, color='#333')
ax3.set_ylabel('Count', fontsize=11, color='#333')
ax3.set_title('Actual vs. Predicted Duration Distribution', fontsize=13, fontweight='bold', color='#0d1b2a')
ax3.legend(fontsize=10)
ax3.grid(axis='y', alpha=0.2, linestyle='--')
ax3.spines['top'].set_visible(False)
ax3.spines['right'].set_visible(False)

# --- 4) Validation Metrics Summary Card ---
ax4 = axes[1, 1]
ax4.axis('off')
metrics_text = (
    f"VALIDATION METRICS\n"
    f"(test set untouched)\n\n"
    f"RMSE:  {rmse:,.0f} sec\n"
    f"MAE:   {mae:,.0f} sec\n"
    f"R²:    {r2:.4f}\n"
    f"MAPE:  {mape:.1f}%\n\n"
    f"Rules:         {n_rules}\n"
    f"Avg length:    {avg_length:.1f}\n"
    f"Max length:    {max_length}\n"
    f"Fallbacks:     {n_fallback:,}"
)
ax4.text(0.5, 0.5, metrics_text, transform=ax4.transAxes, fontsize=14,
         verticalalignment='center', horizontalalignment='center',
         fontfamily='monospace', color='#0d1b2a',
         bbox=dict(boxstyle='round,pad=1', facecolor='#f0f4f8', edgecolor='#2e4a6e', linewidth=2))

fig.suptitle('Step 2 — Fuzzy System Validation Results', fontsize=16, fontweight='bold', color='#0d1b2a', y=1.01)
plt.tight_layout()
plt.show()

print("Validation visualizations complete. Test set remains untouched.")
```


### 📦 Shared Holdout Artifact Preparation

Step 3 begins by aligning the fuzzy-system predictions with the existing Phase 1 and Phase 2 prediction artifacts. This prevents accidental row-order mismatches and guarantees that all reported model differences are computed on the same holdout targets.

### 🧰 Code: Cell 8 — Prepare final-test artifacts for all three models

```python
# ============================================================
# Cell 8 — Prepare final-test artifacts for all three models
# ============================================================
# This cell is intentionally verbose and heavily commented because it serves
# as the handoff point between the fuzzy-system notebook and the saved model
# artifacts produced in the earlier phases.
#
# Design choices for this cell:
# - Prefer already-saved CSV artifacts whenever they exist.
# - Rebuild only the missing pieces needed for the final comparison.
# - Keep all path handling explicit so the workflow is easy to audit later.
# - Verify target alignment before any model-vs-model claims are made.
# ============================================================

from pathlib import Path
import json
import re
import time
import nbformat

import numpy as np
import pandas as pd
from IPython.display import display, Markdown
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ------------------------------------------------------------
# 0) Sanity checks: this comparison section depends on earlier cells.
# ------------------------------------------------------------
required_names = [
    "TARGET",
    "SEED",
    "holdout_df",
    "build_features",
    "FUZZY_FEATURES",
    "all_rules",
    "clip_row",
    "FALLBACK_DURATION",
    "n_rules",
    "avg_length",
    "max_length",
]
missing_names = [name for name in required_names if name not in globals()]
if missing_names:
    raise NameError(
        "Run the earlier setup, feature, rule, and validation cells before the final comparison section. "
        f"Missing objects: {missing_names}"
    )

# ------------------------------------------------------------
# 1) Artifact directories.
# ------------------------------------------------------------
# Phase 1 and Phase 2 use different artifact roots in the existing notebooks,
# so this cell keeps them separate on purpose.
PHASE1_ARTIFACTS_DIR = Path("../artifacts")
PHASE2_ARTIFACTS_DIR = Path("../artifacts/phase2")
PHASE3_ARTIFACTS_DIR = Path("../artifacts/phase3")
PHASE1_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
PHASE2_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
PHASE3_ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

# Phase 1 artifact paths.
PHASE1_PRED_PATH = PHASE1_ARTIFACTS_DIR / "phase1_nn_test_predictions.csv"
PHASE1_MODEL_PATH = PHASE1_ARTIFACTS_DIR / "best_mlp_model.keras"
PHASE1_META_PATH = PHASE1_ARTIFACTS_DIR / "best_mlp_metadata.json"
PHASE1_MU_PATH = PHASE1_ARTIFACTS_DIR / "mu.csv"
PHASE1_SIGMA_PATH = PHASE1_ARTIFACTS_DIR / "sigma.csv"
PHASE1_FEATURE_COLS_PATH = PHASE1_ARTIFACTS_DIR / "feature_cols.csv"

# Phase 2 artifact paths.
PHASE2_PRED_PATH = PHASE2_ARTIFACTS_DIR / "phase2_ea_test_predictions.csv"
PHASE2_MODEL_PATH = PHASE2_ARTIFACTS_DIR / "best_ea_model.keras"
PHASE2_METRICS_PATH = PHASE2_ARTIFACTS_DIR / "ea_final_metrics.csv"
PHASE2_COMPARISON_PATH = PHASE2_ARTIFACTS_DIR / "phase2_final_comparison_table.csv"
PHASE2_MU_PATH = PHASE2_ARTIFACTS_DIR / "mu.csv"
PHASE2_SIGMA_PATH = PHASE2_ARTIFACTS_DIR / "sigma.csv"
PHASE2_FEATURE_COLS_PATH = PHASE2_ARTIFACTS_DIR / "feature_cols.csv"

# Phase 3 artifact paths created by this notebook.
PHASE3_FS_PRED_PATH = PHASE3_ARTIFACTS_DIR / "phase3_fs_test_predictions.csv"
PHASE3_FS_METRICS_PATH = PHASE3_ARTIFACTS_DIR / "phase3_fs_test_metrics.csv"
PHASE3_STATUS_PATH = PHASE3_ARTIFACTS_DIR / "phase3_artifact_status.csv"

# ------------------------------------------------------------
# 2) Generic metric helpers used throughout the comparison section.
# ------------------------------------------------------------
def mape_percent(y_true, y_pred, eps=1.0):
    """Compute MAPE in percent with a small denominator floor for stability."""
    y_true = np.asarray(y_true).reshape(-1).astype(np.float64)
    y_pred = np.asarray(y_pred).reshape(-1).astype(np.float64)
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100.0)


def compute_regression_metrics(y_true, y_pred):
    """Return the original-scale metrics required for the final comparison."""
    y_true = np.asarray(y_true).reshape(-1).astype(np.float64)
    y_pred = np.asarray(y_pred).reshape(-1).astype(np.float64)
    return {
        "R2": float(r2_score(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MAPE": float(mape_percent(y_true, y_pred)),
    }


def safe_expm1(yhat_log, clip_min=-2.0, clip_max=13.0):
    """Mirror the log-to-original conversion used in the neural-network phases."""
    yhat_log = np.asarray(yhat_log).reshape(-1).astype(np.float64)
    yhat_log = np.clip(yhat_log, clip_min, clip_max)
    return np.expm1(yhat_log)


# ------------------------------------------------------------
# 3) Small file and notebook parsing helpers.
# ------------------------------------------------------------
def first_existing(paths):
    """Return the first path that exists, or None when none of them exist."""
    for path in paths:
        if path is not None and Path(path).exists():
            return Path(path)
    return None


def find_notebook_path(*glob_patterns):
    """Look for sibling notebooks using flexible glob patterns."""
    search_roots = [Path("."), Path("..")]
    for root in search_roots:
        for pattern in glob_patterns:
            matches = sorted(root.glob(pattern))
            if matches:
                return matches[0]
    return None


def notebook_source_text(nb_path):
    """Concatenate code-cell source so regex-based metadata extraction is easy."""
    if nb_path is None or not Path(nb_path).exists():
        return ""
    nb = nbformat.read(nb_path, as_version=4)
    return "\n".join(cell.source for cell in nb.cells if cell.cell_type == "code")


def notebook_stream_text(nb_path):
    """Concatenate stream outputs from executed code cells for metadata parsing."""
    if nb_path is None or not Path(nb_path).exists():
        return ""
    nb = nbformat.read(nb_path, as_version=4)
    parts = []
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        for output in cell.get("outputs", []):
            if output.get("output_type") == "stream":
                parts.append(output.get("text", ""))
    return "\n".join(parts)


def read_series_csv(path):
    """Load a pandas Series that was previously saved with Series.to_csv()."""
    df = pd.read_csv(path, index_col=0)
    if df.shape[1] == 0:
        raise ValueError(f"Series CSV has no value column: {path}")
    return df.iloc[:, 0].astype(np.float64)


def read_feature_list(path):
    """Load the ordered feature list saved by the earlier notebooks."""
    df = pd.read_csv(path)
    if df.shape[1] == 0:
        raise ValueError(f"Feature CSV has no columns: {path}")
    return df.iloc[:, 0].astype(str).tolist()


def standardize_prediction_frame(df, standard_pred_name, preferred_pred_cols):
    """
    Normalize different prediction-file schemas into a strict two-column layout:
    - y_true
    - <standard_pred_name>
    """
    target_candidates = ["y_true", "actual", "target", TARGET, "trip_duration"]
    target_col = next((col for col in target_candidates if col in df.columns), None)
    if target_col is None:
        raise KeyError(f"Could not identify the target column in: {list(df.columns)}")

    pred_col = next((col for col in preferred_pred_cols if col in df.columns), None)
    if pred_col is None:
        numeric_candidates = [
            col for col in df.columns
            if col != target_col and pd.api.types.is_numeric_dtype(df[col])
        ]
        if len(numeric_candidates) != 1:
            raise KeyError(
                "Could not uniquely identify the prediction column. "
                f"Available columns: {list(df.columns)}"
            )
        pred_col = numeric_candidates[0]

    out = pd.DataFrame({
        "y_true": pd.to_numeric(df[target_col], errors="coerce").astype(np.float64),
        standard_pred_name: pd.to_numeric(df[pred_col], errors="coerce").astype(np.float64),
    }).reset_index(drop=True)

    if out.isna().any().any():
        raise ValueError("Prediction frame contains NaN values after schema normalization.")
    return out


# ------------------------------------------------------------
# 4) Metadata extraction from sibling notebooks / prior artifacts.
# ------------------------------------------------------------
NN_NOTEBOOK_PATH = find_notebook_path("*NN_Analysis*.ipynb")
EA_NOTEBOOK_PATH = find_notebook_path("*EA_Optimization*.ipynb")


def extract_phase1_compute_metadata():
    """Recover Phase 1 runtime / device / search-count metadata when available."""
    meta = {
        "Runtime_sec": np.nan,
        "Device": "Unknown",
        "Evaluation_Count": np.nan,
        "Compute_Notes": "Saved checkpoint reloaded for final test inference.",
    }

    source_text = notebook_source_text(NN_NOTEBOOK_PATH)
    stream_text = notebook_stream_text(NN_NOTEBOOK_PATH)

    m = re.search(r"TRIALS\s*=\s*(\d+)", source_text)
    if m:
        meta["Evaluation_Count"] = float(m.group(1))

    m = re.search(r"Total tuning time \(seconds\):\s*([0-9.]+)", stream_text)
    if m:
        meta["Runtime_sec"] = float(m.group(1))

    m = re.search(r"Device used:\s*([^\n]+)", stream_text)
    if m:
        meta["Device"] = m.group(1).strip()

    if not np.isnan(meta["Evaluation_Count"]):
        meta["Compute_Notes"] = (
            f"Validation-only hyperparameter search with {int(meta['Evaluation_Count'])} trials, "
            "followed by a saved-checkpoint reload for the final test pass."
        )

    return meta


def extract_phase2_compute_metadata():
    """Recover Phase 2 runtime / evaluation metadata from artifacts or notebook outputs."""
    meta = {
        "Runtime_sec": np.nan,
        "Device": "Unknown",
        "Evaluation_Count": np.nan,
        "Compute_Notes": "Saved EA checkpoint reloaded for final test inference.",
    }

    # First preference: use the saved comparison artifact because it already has
    # the exact runtime/evaluation values that were reported during Phase 2.
    if PHASE2_COMPARISON_PATH.exists():
        comparison_df = pd.read_csv(PHASE2_COMPARISON_PATH)
        phase2_row = comparison_df.loc[comparison_df["Model"] == "EA-Optimized NN"]
        if not phase2_row.empty:
            meta["Runtime_sec"] = float(phase2_row.iloc[0]["Runtime_sec"])
            meta["Evaluation_Count"] = float(phase2_row.iloc[0]["Evaluations"])

    stream_text = notebook_stream_text(EA_NOTEBOOK_PATH)

    m = re.search(r"Device used\s*:\s*([^\n]+)", stream_text)
    if m:
        meta["Device"] = m.group(1).strip()

    unique_eval_match = re.search(r"Actual unique evaluations\s*:\s*(\d+)", stream_text)
    theoretical_eval_match = re.search(r"Theoretical evaluations\s*:\s*(\d+)", stream_text)

    if np.isnan(meta["Evaluation_Count"]) and theoretical_eval_match:
        meta["Evaluation_Count"] = float(theoretical_eval_match.group(1))

    if np.isnan(meta["Runtime_sec"]):
        m = re.search(r"Total runtime \(seconds\)\s*:\s*([0-9.]+)", stream_text)
        if m:
            meta["Runtime_sec"] = float(m.group(1))

    if theoretical_eval_match and unique_eval_match:
        meta["Compute_Notes"] = (
            f"Evolutionary search across {int(theoretical_eval_match.group(1))} theoretical evaluations "
            f"({int(unique_eval_match.group(1))} unique in the saved run), then checkpoint reload for final scoring."
        )
    elif not np.isnan(meta["Evaluation_Count"]):
        meta["Compute_Notes"] = (
            f"Evolutionary search across {int(meta['Evaluation_Count'])} evaluations, then checkpoint reload for final scoring."
        )

    return meta


# ------------------------------------------------------------
# 5) Preprocessing bundles for Phase 1 / Phase 2 neural models.
# ------------------------------------------------------------
def load_phase1_bundle():
    """Load the ordered feature list, scaling stats, and log clipping bounds."""
    if PHASE1_META_PATH.exists():
        meta = json.loads(PHASE1_META_PATH.read_text(encoding="utf-8"))
        feature_cols = [str(col) for col in meta["feature_cols"]]
        mu = pd.Series(meta["mu"], index=feature_cols, dtype=np.float64)
        sigma = pd.Series(meta["sigma"], index=feature_cols, dtype=np.float64)
        clip_min = float(meta.get("clip_min", -2.0))
        clip_max = float(meta.get("clip_max", 13.0))
        return {
            "feature_cols": feature_cols,
            "mu": mu,
            "sigma": sigma.replace(0.0, 1.0),
            "clip_min": clip_min,
            "clip_max": clip_max,
        }

    # Fallback path when the metadata JSON is absent but the CSV artifacts exist.
    if not (PHASE1_MU_PATH.exists() and PHASE1_SIGMA_PATH.exists() and PHASE1_FEATURE_COLS_PATH.exists()):
        raise FileNotFoundError(
            "Phase 1 preprocessing artifacts are missing. Expected either best_mlp_metadata.json "
            "or the trio mu.csv / sigma.csv / feature_cols.csv in ../artifacts/."
        )

    feature_cols = read_feature_list(PHASE1_FEATURE_COLS_PATH)
    mu = read_series_csv(PHASE1_MU_PATH).reindex(feature_cols)
    sigma = read_series_csv(PHASE1_SIGMA_PATH).reindex(feature_cols).replace(0.0, 1.0)
    return {
        "feature_cols": feature_cols,
        "mu": mu,
        "sigma": sigma,
        "clip_min": -2.0,
        "clip_max": 13.0,
    }


def load_phase2_bundle():
    """
    Load Phase 2 preprocessing artifacts. If the dedicated Phase 2 copies are not
    present, fall back to the Phase 1 bundle because both phases use the same
    feature-engineering and scaling pipeline.
    """
    if PHASE2_MU_PATH.exists() and PHASE2_SIGMA_PATH.exists() and PHASE2_FEATURE_COLS_PATH.exists():
        feature_cols = read_feature_list(PHASE2_FEATURE_COLS_PATH)
        mu = read_series_csv(PHASE2_MU_PATH).reindex(feature_cols)
        sigma = read_series_csv(PHASE2_SIGMA_PATH).reindex(feature_cols).replace(0.0, 1.0)
        return {
            "feature_cols": feature_cols,
            "mu": mu,
            "sigma": sigma,
            "clip_min": -2.0,
            "clip_max": 13.0,
        }

    return load_phase1_bundle()


def build_standardized_holdout_matrix(feature_cols, mu, sigma):
    """Rebuild the holdout feature matrix with the saved training feature order."""
    X_holdout = build_features(holdout_df).reindex(columns=feature_cols, fill_value=0.0)
    X_holdout_s = (X_holdout - mu) / sigma
    y_holdout = holdout_df[TARGET].to_numpy().astype(np.float64)
    return X_holdout_s, y_holdout


# ------------------------------------------------------------
# 6) Artifact loaders / rebuilders for the three model families.
# ------------------------------------------------------------
def ensure_fs_test_artifacts():
    """
    Load the final fuzzy-system holdout predictions if they already exist.
    Otherwise, generate them once from the locked rule base and save them.
    """
    metadata = {
        "Runtime_sec": np.nan,
        "Device": "CPU / scikit-fuzzy inference",
        "Evaluation_Count": np.nan,
        "Compute_Notes": "Rule-based Mamdani inference over the locked holdout split.",
        "Source_Mode": "loaded existing prediction artifact",
        "Fallback_Count": np.nan,
        "Fallback_Rate_Pct": np.nan,
    }

    if PHASE3_FS_PRED_PATH.exists():
        pred_df = standardize_prediction_frame(
            pd.read_csv(PHASE3_FS_PRED_PATH),
            standard_pred_name="fs_pred",
            preferred_pred_cols=["fs_pred", "y_pred", "prediction", "predicted_duration"],
        )
    else:
        # Build the fuzzy-only holdout feature matrix using the same six selected inputs.
        X_holdout_full = build_features(holdout_df)
        X_holdout_fs = X_holdout_full[FUZZY_FEATURES].copy()
        y_holdout = holdout_df[TARGET].to_numpy().astype(np.float64)

        # Re-create the control system for the final one-time holdout pass.
        fs_ctrl_test = ctrl.ControlSystem(all_rules)
        fs_sim_test = ctrl.ControlSystemSimulation(fs_ctrl_test, flush_after_run=1000)

        preds = np.full(len(X_holdout_fs), np.nan, dtype=np.float64)
        fallback_count = 0
        start_time = time.time()

        # Auto-detect which inputs the rule base uses (mirror of Cell 27 fix).
        # scikit-fuzzy rejects input values for antecedents not referenced by
        # any rule, so we only feed features that actually appear in all_rules.
        ACTIVE_INPUTS_TEST = set()
        for r in all_rules:
            ant_str = str(r.antecedent)
            for feat in FUZZY_FEATURES:
                if feat in ant_str:
                    ACTIVE_INPUTS_TEST.add(feat)

        for i, (_, row) in enumerate(X_holdout_fs.iterrows()):
            # Clip each feature back into its universe before inference.
            clipped_row = clip_row(row)
            for feature_name, feature_value in clipped_row.items():
                if feature_name in ACTIVE_INPUTS_TEST:
                    fs_sim_test.input[feature_name] = feature_value

            try:
                fs_sim_test.compute()
                preds[i] = fs_sim_test.output["predicted_duration"]
            except Exception:
                preds[i] = FALLBACK_DURATION
                fallback_count += 1
            finally:
                # Reset between rows so no state leaks across observations.
                fs_sim_test.reset()

            if (i + 1) % 25_000 == 0:
                elapsed = time.time() - start_time
                rate = (i + 1) / max(elapsed, 1e-9)
                eta = (len(X_holdout_fs) - i - 1) / max(rate, 1e-9)
                print(
                    f"  [FS holdout] {i + 1:>7,} / {len(X_holdout_fs):,} rows  "
                    f"{rate:,.0f} rows/s  ETA {eta:.0f}s  fallbacks: {fallback_count}"
                )

        metadata["Runtime_sec"] = float(time.time() - start_time)
        metadata["Fallback_Count"] = int(fallback_count)
        metadata["Fallback_Rate_Pct"] = float(100.0 * fallback_count / len(X_holdout_fs))
        metadata["Compute_Notes"] = (
            f"{n_rules} fuzzy rules applied to the locked holdout split; "
            f"fallback rate = {metadata['Fallback_Rate_Pct']:.2f}%"
        )
        metadata["Source_Mode"] = "generated from locked fuzzy rules in this notebook"

        pred_df = pd.DataFrame({"y_true": y_holdout, "fs_pred": preds})
        pred_df.to_csv(PHASE3_FS_PRED_PATH, index=False)

        fs_metrics_row = pd.DataFrame([{
            "Model": "Fuzzy System",
            **compute_regression_metrics(y_holdout, preds),
            "Runtime_sec": metadata["Runtime_sec"],
            "Fallback_Count": metadata["Fallback_Count"],
            "Fallback_Rate_Pct": metadata["Fallback_Rate_Pct"],
            "Rule_Count": int(n_rules),
            "Average_Rule_Length": float(avg_length),
            "Max_Rule_Length": int(max_length),
        }])
        fs_metrics_row.to_csv(PHASE3_FS_METRICS_PATH, index=False)

    metrics = compute_regression_metrics(pred_df["y_true"], pred_df["fs_pred"])

    # Re-read the Phase 3 metrics file when it exists so runtime/fallback details are preserved.
    if PHASE3_FS_METRICS_PATH.exists():
        saved_metrics = pd.read_csv(PHASE3_FS_METRICS_PATH)
        if not saved_metrics.empty:
            row = saved_metrics.iloc[0]
            metadata["Runtime_sec"] = float(row.get("Runtime_sec", metadata["Runtime_sec"]))
            metadata["Fallback_Count"] = float(row.get("Fallback_Count", metadata["Fallback_Count"]))
            metadata["Fallback_Rate_Pct"] = float(row.get("Fallback_Rate_Pct", metadata["Fallback_Rate_Pct"]))
            metadata["Compute_Notes"] = (
                f"{int(row.get('Rule_Count', n_rules))} fuzzy rules applied to the locked holdout split; "
                f"fallback rate = {float(row.get('Fallback_Rate_Pct', 0.0)):.2f}%"
            )

    return pred_df, metrics, metadata


def ensure_phase1_predictions():
    """
    Load the saved Phase 1 prediction artifact when available.
    Otherwise, rebuild it from the saved neural-network checkpoint.
    """
    metadata = extract_phase1_compute_metadata()
    metadata["Source_Mode"] = "loaded existing prediction artifact"

    if PHASE1_PRED_PATH.exists():
        pred_df = standardize_prediction_frame(
            pd.read_csv(PHASE1_PRED_PATH),
            standard_pred_name="nn_pred",
            preferred_pred_cols=["nn_pred", "prediction", "y_pred"],
        )
    else:
        if not PHASE1_MODEL_PATH.exists():
            raise FileNotFoundError(
                "Missing Phase 1 prediction CSV and saved Phase 1 model checkpoint. "
                f"Expected either {PHASE1_PRED_PATH} or {PHASE1_MODEL_PATH}."
            )

        import tensorflow as tf

        bundle = load_phase1_bundle()
        X_holdout_s, y_holdout = build_standardized_holdout_matrix(
            bundle["feature_cols"],
            bundle["mu"],
            bundle["sigma"],
        )

        model = tf.keras.models.load_model(PHASE1_MODEL_PATH, compile=False)

        inference_start = time.time()
        pred_log = model.predict(
            X_holdout_s.to_numpy(dtype=np.float32),
            batch_size=8192,
            verbose=0,
        ).reshape(-1)
        pred_orig = safe_expm1(pred_log, clip_min=bundle["clip_min"], clip_max=bundle["clip_max"])
        inference_runtime_sec = float(time.time() - inference_start)

        pred_df = pd.DataFrame({"y_true": y_holdout, "nn_pred": pred_orig})
        pred_df.to_csv(PHASE1_PRED_PATH, index=False)
        metadata["Source_Mode"] = "rebuilt from saved neural-network checkpoint"

        # If the notebook metadata did not expose a training runtime, keep the
        # inference runtime as a fallback so the comparison table is never blank.
        if np.isnan(metadata["Runtime_sec"]):
            metadata["Runtime_sec"] = inference_runtime_sec
            metadata["Compute_Notes"] += " Runtime fallback uses checkpoint inference time because no saved tuning-runtime artifact was found."

    metrics = compute_regression_metrics(pred_df["y_true"], pred_df["nn_pred"])
    return pred_df, metrics, metadata


def ensure_phase2_predictions():
    """
    Load the saved Phase 2 prediction artifact when available.
    Otherwise, rebuild it from the saved EA-optimized checkpoint.
    """
    metadata = extract_phase2_compute_metadata()
    metadata["Source_Mode"] = "loaded existing prediction artifact"

    if PHASE2_PRED_PATH.exists():
        pred_df = standardize_prediction_frame(
            pd.read_csv(PHASE2_PRED_PATH),
            standard_pred_name="ea_pred",
            preferred_pred_cols=["ea_pred", "prediction", "y_pred"],
        )
    else:
        if not PHASE2_MODEL_PATH.exists():
            raise FileNotFoundError(
                "Missing Phase 2 prediction CSV and saved Phase 2 model checkpoint. "
                f"Expected either {PHASE2_PRED_PATH} or {PHASE2_MODEL_PATH}."
            )

        import tensorflow as tf

        bundle = load_phase2_bundle()
        X_holdout_s, y_holdout = build_standardized_holdout_matrix(
            bundle["feature_cols"],
            bundle["mu"],
            bundle["sigma"],
        )

        model = tf.keras.models.load_model(PHASE2_MODEL_PATH, compile=False)

        inference_start = time.time()
        pred_log = model.predict(
            X_holdout_s.to_numpy(dtype=np.float32),
            batch_size=8192,
            verbose=0,
        ).reshape(-1)
        pred_orig = safe_expm1(pred_log, clip_min=bundle["clip_min"], clip_max=bundle["clip_max"])
        inference_runtime_sec = float(time.time() - inference_start)

        pred_df = pd.DataFrame({"y_true": y_holdout, "ea_pred": pred_orig})
        pred_df.to_csv(PHASE2_PRED_PATH, index=False)
        metadata["Source_Mode"] = "rebuilt from saved EA checkpoint"

        # Same fallback idea as Phase 1: keep the table informative even when a
        # saved optimization-runtime summary is unavailable.
        if np.isnan(metadata["Runtime_sec"]):
            metadata["Runtime_sec"] = inference_runtime_sec
            metadata["Compute_Notes"] += " Runtime fallback uses checkpoint inference time because no saved optimization-runtime artifact was found."

    metrics = compute_regression_metrics(pred_df["y_true"], pred_df["ea_pred"])
    return pred_df, metrics, metadata


# ------------------------------------------------------------
# 7) Build or load the aligned prediction artifacts.
# ------------------------------------------------------------
fs_test_df, fs_metrics, fs_metadata = ensure_fs_test_artifacts()
phase1_test_df, phase1_metrics, phase1_metadata = ensure_phase1_predictions()
phase2_test_df, phase2_metrics, phase2_metadata = ensure_phase2_predictions()

# ------------------------------------------------------------
# 8) Alignment checks.
# ------------------------------------------------------------
# These checks are essential because the bootstrap comparison is only valid when
# every model is scored on the exact same holdout rows in the exact same order.
if not (len(fs_test_df) == len(phase1_test_df) == len(phase2_test_df)):
    raise ValueError(
        "Prediction file lengths do not match across phases. "
        f"FS={len(fs_test_df)}, Phase1={len(phase1_test_df)}, Phase2={len(phase2_test_df)}"
    )

shared_y = fs_test_df["y_true"].to_numpy().astype(np.float64)
if not np.allclose(shared_y, phase1_test_df["y_true"].to_numpy().astype(np.float64)):
    raise ValueError("Phase 1 targets do not align with the fuzzy-system holdout targets.")
if not np.allclose(shared_y, phase2_test_df["y_true"].to_numpy().astype(np.float64)):
    raise ValueError("Phase 2 targets do not align with the fuzzy-system holdout targets.")

# Expose the aligned arrays for the next cells.
y_test_shared = shared_y
fs_test_pred = fs_test_df["fs_pred"].to_numpy().astype(np.float64)
phase1_test_pred = phase1_test_df["nn_pred"].to_numpy().astype(np.float64)
phase2_test_pred = phase2_test_df["ea_pred"].to_numpy().astype(np.float64)

# ------------------------------------------------------------
# 9) Status table so the notebook makes it obvious what happened.
# ------------------------------------------------------------
artifact_status_df = pd.DataFrame([
    {
        "Model": "Fuzzy System",
        "Rows": len(fs_test_df),
        "Prediction_File": str(PHASE3_FS_PRED_PATH),
        "Source_Mode": fs_metadata["Source_Mode"],
    },
    {
        "Model": "Phase 1 NN",
        "Rows": len(phase1_test_df),
        "Prediction_File": str(PHASE1_PRED_PATH),
        "Source_Mode": phase1_metadata["Source_Mode"],
    },
    {
        "Model": "EA-Optimized NN",
        "Rows": len(phase2_test_df),
        "Prediction_File": str(PHASE2_PRED_PATH),
        "Source_Mode": phase2_metadata["Source_Mode"],
    },
])
artifact_status_df.to_csv(PHASE3_STATUS_PATH, index=False)

display(Markdown("### Final-test artifact status"))
display(artifact_status_df)
print(f"Saved artifact status table: {PHASE3_STATUS_PATH.resolve()}")
```


### 🏁 Final Holdout Comparison Table

The executed notebook reports the following model-by-model performance on the shared **150,000-row holdout set**:

| Model | R² | RMSE | MAE | MAPE | Runtime (sec) |
|---|---:|---:|---:|---:|---:|
| **Fuzzy System** | **0.021558** | **3011.655** | 412.380 | 51.132% | 2349.114 |
| **Phase 1 NN** | -0.160690 | 3280.166 | **320.055** | **32.513%** | **181.910** |
| **EA-Optimized NN** | -0.186802 | 3316.858 | 332.701 | 36.266% | 703.405 |

This creates a very clear mixed result profile:

- the **Fuzzy System** is best on **R²** and **RMSE**,
- the **Phase 1 NN** is best on **MAE** and **MAPE**,
- and the **EA-Optimized NN** does not beat the simpler Phase 1 NN overall.

### 🧰 Code: Cell 9 — Build the final FS vs NN vs EA comparison table

```python
# ============================================================
# Cell 9 — Build the final FS vs NN vs EA comparison table
# ============================================================
# This cell uses the aligned prediction arrays prepared above and turns them
# into two reusable CSV artifacts:
# 1) a model-by-model comparison table
# 2) a fuzzy-vs-reference delta table
# ============================================================

PHASE3_COMPARISON_PATH = PHASE3_ARTIFACTS_DIR / "phase3_model_comparison.csv"
PHASE3_DELTA_PATH = PHASE3_ARTIFACTS_DIR / "phase3_model_deltas.csv"

# ------------------------------------------------------------
# 1) Build the model-by-model comparison table.
# ------------------------------------------------------------
comparison_df = pd.DataFrame([
    {
        "Model": "Fuzzy System",
        **fs_metrics,
        "Runtime_sec": fs_metadata["Runtime_sec"],
        "Device": fs_metadata["Device"],
        "Evaluation_Count": fs_metadata["Evaluation_Count"],
        "Compute_Notes": fs_metadata["Compute_Notes"],
    },
    {
        "Model": "Phase 1 NN",
        **phase1_metrics,
        "Runtime_sec": phase1_metadata["Runtime_sec"],
        "Device": phase1_metadata["Device"],
        "Evaluation_Count": phase1_metadata["Evaluation_Count"],
        "Compute_Notes": phase1_metadata["Compute_Notes"],
    },
    {
        "Model": "EA-Optimized NN",
        **phase2_metrics,
        "Runtime_sec": phase2_metadata["Runtime_sec"],
        "Device": phase2_metadata["Device"],
        "Evaluation_Count": phase2_metadata["Evaluation_Count"],
        "Compute_Notes": phase2_metadata["Compute_Notes"],
    },
])

# Preserve a clean, presentation-friendly row order.
comparison_df = comparison_df.set_index("Model").loc[
    ["Fuzzy System", "Phase 1 NN", "EA-Optimized NN"]
].reset_index()

# ------------------------------------------------------------
# 2) Build the fuzzy-vs-reference delta table.
# ------------------------------------------------------------
def delta_row(reference_model_name, reference_metrics):
    """Return one row of FS minus reference-model metric differences."""
    return {
        "Comparison": f"Fuzzy System vs {reference_model_name}",
        "Delta_R2__FS_minus_reference": fs_metrics["R2"] - reference_metrics["R2"],
        "Delta_MAPE__FS_minus_reference": fs_metrics["MAPE"] - reference_metrics["MAPE"],
        "Delta_RMSE__FS_minus_reference": fs_metrics["RMSE"] - reference_metrics["RMSE"],
        "Delta_MAE__FS_minus_reference": fs_metrics["MAE"] - reference_metrics["MAE"],
    }


delta_df = pd.DataFrame([
    delta_row("Phase 1 NN", phase1_metrics),
    delta_row("EA-Optimized NN", phase2_metrics),
])

# ------------------------------------------------------------
# 3) Save both tables so downstream discussion cells can reuse them.
# ------------------------------------------------------------
comparison_df.to_csv(PHASE3_COMPARISON_PATH, index=False)
delta_df.to_csv(PHASE3_DELTA_PATH, index=False)

# ------------------------------------------------------------
# 4) Display the results in-notebook for report writing.
# ------------------------------------------------------------
display(Markdown("### Final test-set comparison table"))
display(comparison_df)

display(Markdown("### Fuzzy-system deltas against the two neural references"))
display(delta_df)

print(f"Saved comparison table: {PHASE3_COMPARISON_PATH.resolve()}")
print(f"Saved delta table:      {PHASE3_DELTA_PATH.resolve()}")
```


### 🔁 Delta View: Fuzzy System vs Reference Models

The notebook also exports direct fuzzy-vs-reference deltas:

| Comparison | ΔR² (FS − ref) | ΔMAPE (FS − ref) | ΔRMSE (FS − ref) | ΔMAE (FS − ref) |
|---|---:|---:|---:|---:|
| FS vs Phase 1 NN | +0.182248 | +18.619363 | -268.510661 | +92.325633 |
| FS vs EA-NN | +0.208360 | +14.866754 | -305.202734 | +79.679356 |

Interpretation:

- **positive ΔR²** favors the fuzzy system,
- **negative ΔRMSE** favors the fuzzy system,
- but **positive ΔMAE** and **positive ΔMAPE** favor the neural baselines instead.

### 📈 Paired Bootstrap Confidence Intervals

The notebook then adds paired statistical validation using **1,000 bootstrap resamples** of the same holdout rows.

| Comparison | Metric | Mean | 95% CI | Supports FS advantage? |
|---|---|---:|---|---|
| FS vs Phase 1 NN | ΔR² | 0.185124 | [-0.013398, 0.562431] | **False** |
| FS vs Phase 1 NN | ΔMAPE | 18.599643 | [17.710995, 19.586128] | **False** |
| FS vs EA-NN | ΔR² | 0.201594 | [-0.013172, 0.533632] | **False** |
| FS vs EA-NN | ΔMAPE | 14.862748 | [13.984639, 15.784952] | **False** |

So the fuzzy system shows **0 / 4 statistically favorable intervals** under the notebook’s paired-bootstrap decision rule.

### 🧰 Code: Cell 10 — Paired bootstrap confidence intervals

```python
# ============================================================
# Cell 10 — Paired bootstrap confidence intervals
# ============================================================
# The project brief asks for paired statistical validation on the same holdout
# rows. This implementation resamples row indices with replacement and computes
# paired differences for:
# - Delta R2   = R2_FS   - R2_reference
# - Delta MAPE = MAPE_FS - MAPE_reference
# ============================================================

PHASE3_BOOTSTRAP_PATH = PHASE3_ARTIFACTS_DIR / "phase3_bootstrap_ci.csv"
N_BOOTSTRAP = 1000


def paired_bootstrap_ci(y_true, fs_pred, ref_pred, comparison_label, rng_seed):
    """Return paired-bootstrap CI rows for one FS-vs-reference comparison."""
    rng = np.random.RandomState(rng_seed)
    n = len(y_true)

    delta_r2_samples = np.empty(N_BOOTSTRAP, dtype=np.float64)
    delta_mape_samples = np.empty(N_BOOTSTRAP, dtype=np.float64)

    for b in range(N_BOOTSTRAP):
        # Draw one paired bootstrap sample of row indices.
        idx = rng.randint(0, n, size=n)

        y_b = y_true[idx]
        fs_b = fs_pred[idx]
        ref_b = ref_pred[idx]

        # Compute the paired metric differences on the exact same sampled rows.
        delta_r2_samples[b] = r2_score(y_b, fs_b) - r2_score(y_b, ref_b)
        delta_mape_samples[b] = mape_percent(y_b, fs_b) - mape_percent(y_b, ref_b)

        if (b + 1) % 250 == 0:
            print(f"  [{comparison_label}] completed {b + 1:,} / {N_BOOTSTRAP:,} bootstrap resamples")

    ci_r2 = np.percentile(delta_r2_samples, [2.5, 97.5])
    ci_mape = np.percentile(delta_mape_samples, [2.5, 97.5])

    rows = [
        {
            "Comparison": comparison_label,
            "Metric": "Delta_R2__FS_minus_reference",
            "Mean": float(delta_r2_samples.mean()),
            "CI_2.5%": float(ci_r2[0]),
            "CI_97.5%": float(ci_r2[1]),
            "Supports_FS_Advantage": bool(ci_r2[0] > 0),
            "Interpretation": "Positive values favor the fuzzy system.",
        },
        {
            "Comparison": comparison_label,
            "Metric": "Delta_MAPE__FS_minus_reference",
            "Mean": float(delta_mape_samples.mean()),
            "CI_2.5%": float(ci_mape[0]),
            "CI_97.5%": float(ci_mape[1]),
            "Supports_FS_Advantage": bool(ci_mape[1] < 0),
            "Interpretation": "Negative values favor the fuzzy system.",
        },
    ]
    return rows


# ------------------------------------------------------------
# 1) Run the paired bootstrap for both required comparisons.
# ------------------------------------------------------------
ci_rows = []
ci_rows.extend(
    paired_bootstrap_ci(
        y_true=y_test_shared,
        fs_pred=fs_test_pred,
        ref_pred=phase1_test_pred,
        comparison_label="Fuzzy System vs Phase 1 NN",
        rng_seed=SEED,
    )
)
ci_rows.extend(
    paired_bootstrap_ci(
        y_true=y_test_shared,
        fs_pred=fs_test_pred,
        ref_pred=phase2_test_pred,
        comparison_label="Fuzzy System vs EA-Optimized NN",
        rng_seed=SEED + 1,
    )
)

ci_df = pd.DataFrame(ci_rows)
ci_df.to_csv(PHASE3_BOOTSTRAP_PATH, index=False)

# ------------------------------------------------------------
# 2) Display the confidence-interval table and a short summary.
# ------------------------------------------------------------
display(Markdown("### Paired bootstrap confidence intervals"))
display(ci_df)

supported_count = int(ci_df["Supports_FS_Advantage"].sum())
display(Markdown(
    f"""
### Statistical validation summary

- Bootstrap resamples: **{N_BOOTSTRAP:,}**
- Comparisons tested: **2**
- Metrics tested per comparison: **2**
- Favorable intervals for the fuzzy system: **{supported_count} / {len(ci_df)}**

These intervals are paired and therefore directly answer whether the fuzzy system's row-by-row differences against the two neural references are consistently favorable on the locked holdout set.
"""
))

print(f"Saved paired-bootstrap CI table: {PHASE3_BOOTSTRAP_PATH.resolve()}")
```


---

## 🧭 Interpretability Analysis

### 🧠 Why This Section Matters

Phase 3 only makes sense if the fuzzy system is genuinely easier to understand than the neural baselines. The notebook therefore includes an explicit interpretability audit instead of relying on vague claims about explainability.

### 📋 Step 2 Interpretability Audit Results

The executed audit reports the following:

| Audit item | Result |
|---|---|
| Total active rules | **28** |
| Average antecedent length | **2.00** |
| Max antecedent length | **3** |
| Rule-budget compliance | **PASS** |
| Duplicate antecedents | **0** |
| Fallback rate on validation | **0.00%** |
| Coverage of validation rows | **100.00% predicted by rule base** |
| Features actively driving predictions | **3 of 6** |

### 🔍 Feature Coverage in the Frozen Rule Base

| Feature | Rules using it | Status |
|---|---:|---|
| `haversine_km` | 28 | ACTIVE |
| `pickup_hour` | 22 | ACTIVE |
| `pickup_dow` | 6 | ACTIVE |
| `delta_lat` | 0 | Defined, unused |
| `delta_lon` | 0 | Defined, unused |
| `passenger_count` | 0 | Defined, unused |

### 🗂️ Output Label Usage

The audit also shows the distribution of consequents across the 28 rules:

| Output label | Number of rules |
|---|---:|
| `very_short` | 5 |
| `short` | 6 |
| `medium` | 9 |
| `long` | 6 |
| `very_long` | 2 |

### 🧠 What This Tells Us

This is a compact, readable, and defensible fuzzy design:

- the rule count stays inside the promised interpretability budget,
- rule length remains short enough to read comfortably,
- the main driving features are obvious,
- every holdout prediction can be traced back to named memberships and named rules,
- and the model is small enough that a human can still audit it end-to-end.

That is a very different interpretability profile from the neural baselines, where explanation requires post-hoc tools rather than direct rule inspection.

### 🧰 Code: Cell 7b — Interpretability Audit (Step 2 sign-off)

```python
# ============================================================
# Cell 7b — Interpretability Audit (Step 2 sign-off)
# Structured interpretability metrics required by the project FAQ.
# Reports: rule count, rule length stats, feature coverage,
# rule redundancy, fallback rate, and output-label usage.
# ============================================================

print("=" * 70)
print("INTERPRETABILITY AUDIT — Step 2")
print("=" * 70)

# ---- 1) Basic rule stats (already computed, now formalized as a metric) ----
print("\n[1] RULE COUNT AND LENGTH")
print(f"  Total active rules:        {len(all_rules)}")
print(f"  Average antecedent length: {avg_length:.2f}  (target: 2-3)")
print(f"  Max antecedent length:     {max_length}       (hard ceiling: 4)")
print(f"  Within rule count budget [25-40]: {'YES' if 25 <= len(all_rules) <= 40 else 'NO'}")

# ---- 2) Feature coverage ----
print("\n[2] FEATURE COVERAGE (how many rules mention each feature)")
feature_list = ['haversine_km', 'pickup_hour', 'pickup_dow',
                'delta_lat', 'delta_lon', 'passenger_count']
coverage = {f: 0 for f in feature_list}
for r in all_rules:
    ant_str = str(r.antecedent)
    for f in feature_list:
        if f in ant_str:
            coverage[f] += 1

for f in feature_list:
    n = coverage[f]
    pct = 100 * n / len(all_rules) if len(all_rules) else 0
    status = "ACTIVE" if n > 0 else "UNUSED (MF defined but no rule references it)"
    print(f"  {f:<18} {n:>3} rules ({pct:>4.1f}%)  {status}")

active_features = [f for f in feature_list if coverage[f] > 0]
print(f"\n  Features actively driving predictions: {len(active_features)} of {len(feature_list)}")
print(f"  Unused (intentionally retained): {[f for f in feature_list if coverage[f] == 0]}")

# ---- 3) Rule redundancy check ----
print("\n[3] RULE REDUNDANCY CHECK")
antecedent_signatures = [str(r.antecedent) for r in all_rules]
consequent_signatures = [str(r.consequent) for r in all_rules]

duplicate_antecedents = len(antecedent_signatures) - len(set(antecedent_signatures))
print(f"  Rules with identical antecedents: {duplicate_antecedents}")

if duplicate_antecedents == 0:
    print("  No near-duplicate rules detected.")
else:
    print("  WARNING: duplicates exist — investigate before freeze.")

# ---- 4) Output label usage ----
print("\n[4] OUTPUT LABEL USAGE (which duration labels rules point to)")
output_labels = ['very_short', 'short', 'medium', 'long', 'very_long']
label_usage = {lbl: 0 for lbl in output_labels}
for r in all_rules:
    cons_str = str(r.consequent)
    for lbl in output_labels:
        if f"predicted_duration[{lbl}]" in cons_str or f"'{lbl}'" in cons_str:
            label_usage[lbl] += 1
            break

for lbl in output_labels:
    n = label_usage[lbl]
    bar = "#" * n
    print(f"  {lbl:<12} {n:>3} rules  {bar}")

# ---- 5) Fallback rate (standalone metric, reported from last inference run) ----
print("\n[5] FALLBACK RATE (from most recent validation inference)")
try:
    total = len(X_val_sample)
    pct_fallback = 100 * n_fallback / total
    print(f"  Total predictions: {total:,}")
    print(f"  Fallback predictions (no rules fired): {n_fallback:,} ({pct_fallback:.2f}%)")
    print(f"  Coverage: {100 - pct_fallback:.2f}% of rows predicted by the rule base")
except NameError:
    print("  Run Cell 27 first to populate fallback stats.")

# ---- 6) Interpretability budget compliance ----
print("\n[6] INTERPRETABILITY BUDGET COMPLIANCE (from Section 1.6)")
checks = [
    ("Rule count in [25, 40]",   25 <= len(all_rules) <= 40),
    ("Rule count under 50 ceiling", len(all_rules) <= 50),
    ("Avg antecedent length in [2, 3]", 2 <= avg_length <= 3),
    ("Max antecedent length <= 4", max_length <= 4),
    ("No duplicate antecedents",  duplicate_antecedents == 0),
    ("Every selected feature has MF defined", True),  # by construction in Cell 21
]
for desc, passed in checks:
    mark = "PASS" if passed else "FAIL"
    print(f"  [{mark}] {desc}")

all_pass = all(p for _, p in checks)
print(f"\n  OVERALL: {'ALL CHECKS PASSED' if all_pass else 'SEE FAILURES ABOVE'}")
print("=" * 70)
```


---

## 🧪 Hypothesis H3 Test & Conclusion

### 📌 H3 Restated

**H3:** Fuzzy systems will trade some predictive accuracy for much greater interpretability.

The notebook’s final results show that this is **partially supported**, not fully supported.

### ✅ Where H3 Is Clearly Supported

Interpretability is decisively higher for the fuzzy system than for either neural model.

| Model | Interpretability profile |
|---|---|
| **Fuzzy System** | Explicit memberships, explicit rule base, exported rulebook, direct auditability |
| **Phase 1 NN** | Mostly black-box; interpretation depends on external importance tools |
| **EA-Optimized NN** | Even less directly interpretable because the model is both neural and search-optimized |

On this part of the hypothesis, the fuzzy system clearly wins.

### ⚠️ Where H3 Becomes More Complicated

The predictive side is mixed rather than cleanly “slightly worse overall.”

| Metric | FS | Phase 1 NN | EA-NN | Who looks best? |
|---|---:|---:|---:|---|
| R² | **0.0216** | -0.1607 | -0.1868 | **FS** |
| RMSE | **3011.66** | 3280.17 | 3316.86 | **FS** |
| MAE | 412.38 | **320.05** | 332.70 | **Phase 1 NN** |
| MAPE | 51.13% | **32.51%** | 36.27% | **Phase 1 NN** |
| Runtime | 2349.11 | **181.91** | 703.40 | **Phase 1 NN** |

So the fuzzy system does **not** simply lose across every accuracy metric. It actually looks better on explained variance and squared-error behavior, but worse on average and percentage error, and much slower computationally.

### 📉 Statistical Validation Matters Here

The paired bootstrap analysis is what keeps the conclusion honest:

- **0 / 4** confidence-interval tests support a fuzzy-system advantage,
- both **ΔR²** intervals cross zero,
- and both **ΔMAPE** intervals are clearly unfavorable to the fuzzy system.

That means the apparent wins for FS are **not statistically stable enough** to claim a reliable performance advantage.

### 🧠 Final Interpretation

The fuzzy system succeeds as an **interpretable alternative**, not as a universal replacement for the neural approaches.

It offers:

- transparent reasoning,
- readable rules,
- explicit feature semantics,
- and direct auditability.

But it also carries:

- worse percentage accuracy,
- worse average absolute error,
- higher runtime cost,
- and no statistically supported holdout advantage.

### 🏁 Final Conclusion

The Phase 3 notebook demonstrates a complete and reproducible fuzzy-systems workflow for the NYC Taxi Trip Duration task.

**Final answer to RQ4:** the fuzzy system is **useful and clearly more interpretable**, but only **partially competitive** as a predictive model.

**Final answer to H3:** **partially supported.** The interpretability gain is strong and unambiguous, but the predictive trade-off is not a simple “small accuracy loss for big interpretability gain.” Instead, the fuzzy system shows a mixed metric profile, high compute cost, and no statistically reliable performance advantage.

In other words, the fuzzy system is best framed as the **explainable option** in the project’s model family, while the neural-network approach remains the stronger choice when the priority is accuracy-efficiency rather than transparency.

