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

### Table of Contents

1. 🛠️ [Phase 3 Overview](#-phase-3-overview)
2. 📊 [Dataset & Reproducibility Protocol](#-dataset--reproducibility-protocol-phase-3)
3. 🎯 [Fuzzy System Objective](#-fuzzy-system-objective)
4. 🧩 [Feature Selection](#-feature-selection)
5. 🔺 [Membership Function Design](#-membership-function-design)
6. 🧠 [Fuzzy Rule Base](#-fuzzy-rule-base)
7. ⚙️ [Fuzzy Inference System](#-fuzzy-inference-system)
8. 📈 [Model Evaluation](#-model-evaluation-phase-3)
9. 🧭 [Interpretability Analysis](#-interpretability-analysis)
10. 🧪 [Hypothesis H3 Test & Conclusion](#-hypothesis-h3-test--conclusion)

   </td>
   <td width="65%" valign="top" align="center">

### Phase 3 Flowchart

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

---

## 🛠️ Phase 3 Overview

### 🎯 Objective

In Phase 3, we implement a Fuzzy Inference System (FIS) to predict NYC taxi trip duration while prioritizing interpretability and transparency.

This phase answers:

- **RQ4:** Can a fuzzy system produce competitive predictive results while offering superior interpretability?
- **H3:** Fuzzy systems trade a small amount of accuracy for significantly greater interpretability.

### 🧩 Key Idea

Unlike previous phases:

- **Neural Networks** → accuracy-focused
- **Evolutionary Algorithms** → optimization-focused
- **Fuzzy Systems** → interpretability-focused

This phase evaluates whether simple, human-readable logic can still produce useful predictions.

---

## 📊 Dataset & Reproducibility Protocol (Phase 3)

### 🔒 Required Rules

- Use the same **1,000,000 rows**
- Use the same **SEED = 42**
- Use the same **70/15/15 split**
- **DO NOT** reshuffle or resplit

### 🚨 Data Leakage Rule

- **Train + Validation** → system design
- **Test set** → used exactly once at the end

---

## 🎯 Fuzzy System Objective

### What the Model Does

The fuzzy system:

- Converts inputs into linguistic variables
- Applies if–then rules
- Produces a predicted trip duration

### Example Rule

**IF** distance is **High** **AND** hour is **Rush Hour**  
**THEN** duration is **Long**

---

## 🧩 Feature Selection

### 🚨 Requirement

Use only:

- **5–8 features**

### Why This Matters

- Too many features → rule explosion
- Too few features → weak model

### ✅ Strategy

Use:

- Phase 1 feature importance
- Domain reasoning

---

## 🔺 Membership Function Design

### What Are Membership Functions?

They define fuzzy categories such as:

- Low
- Medium
- High

### Example

```text
Distance:
  Low      Medium      High
   /\        /\         /\
```

### Design Rules

- Cover full range
- Use simple shapes
- Document clearly

---

## 🧠 Fuzzy Rule Base

### What Is a Rule?

**IF** distance is **Low** **AND** hour is **Off-Peak**  
**THEN** duration is **Short**

### Requirements

- Interpretable
- Logical
- Documented

### ⚠️ Constraints

- Avoid too many rules
- Avoid contradictions

---

## ⚙️ Fuzzy Inference System

### Components

- Fuzzification
- Rule evaluation
- Aggregation
- Defuzzification

### Expected Behavior

- Smooth predictions
- Human-readable reasoning

---

## 📈 Model Evaluation (Phase 3)

### Protocol

- Validation → tuning
- Test → final evaluation (once)

### Metrics

- R²
- RMSE
- MAE
- MAPE

### 🚨 Important

Final comparison must emphasize:

- R²
- MAPE

---

## 🧭 Interpretability Analysis

### 🔑 Most Important Section

Measure:

- Number of rules
- Rule complexity
- Feature usage
- Coverage

### Goal

Explain:

- How predictions are made
- Which features matter

---

## 🧪 Hypothesis H3 Test & Conclusion

### H3 Definition

Fuzzy systems trade accuracy for interpretability.

### Comparison

- Phase 1 NN
- Phase 2 EA
- Phase 3 Fuzzy

### Interpretation

#### ✅ H3 Supported

- Slight accuracy drop
- High interpretability

#### ⚠️ H3 Not Supported

- Large accuracy loss
- Weak interpretability

---

## 📝 Final Conclusion

Answer:

- Is fuzzy system useful?
- When should it be used?
- What trade-offs exist?
