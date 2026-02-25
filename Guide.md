# CSE 5140 Computational Intelligence Project Guide

## 🧠 What Is This Project?

This project is a structured, research-oriented comparison of the three core Computational Intelligence paradigms:

* **Neural Networks (NN)**

* **Evolutionary Algorithms (EA)**

* **Fuzzy Systems (FS)**

The objective is not merely to build models, but to rigorously evaluate trade-offs between:

* **Predictive accuracy**

* **Optimization cost**

* **Interpretability**

* **Reproducibility**

The project is governed by strict fairness, reproducibility, and evaluation constraints defined in the Project Specifications

 and Technical FAQ.

---

## 📌 Project Workflow Overview (10 Steps)

> Use this page as a high-level guide to understand the project lifecycle from start to finish.
>Each step below explains:

>- What the step accomplishes

>- Why it matters theoretically

>- What fairness controls apply

>- How success is measured

<table>
  <tr>
    <td width="50%" valign="top">

### Table of Contents
1. 🧩 [Step 1: Define the Prediction Goal](#step-1)  
2. 🗂️ [Step 2: Prepare Data and Create Controlled Splits](#step-2)  
3. 🧱 [Step 3: Build a Classical Baseline](#step-3)  
4. 🧠 [Step 4: Implement a Neural Network Model](#step-4)  
5. 🔍 [Step 5: Tune and Validate the Neural Network](#step-5)  
6. 🧭 [Step 6: Analyze Feature Influence](#step-6)  
7. 🧬 [Step 7: Optimize with an Evolutionary Algorithm](#step-7)  
8. 🧩 [Step 8: Build a Fuzzy System Model](#step-8)  
9. 📊 [Step 9: Compare All Approaches and Validate Conclusions](#step-9)  
10. ✅ [Step 10: Finalize Reproducible Deliverables](#step-10)
11. 🏁 [Final Perspective](#final-perspective)

    </td>
<td width="200%" valign="top" align="center">

### Project Diagram
<h3>Table of Contents</h3>
<ol>
  <li>🧩 <a href="#step-1">Step 1: Define the Prediction Goal</a></li>
  <li>🗂️ <a href="#step-2">Step 2: Prepare Data and Create Controlled Splits</a></li>
  <li>🧱 <a href="#step-3">Step 3: Build a Classical Baseline</a></li>
  <li>🧠 <a href="#step-4">Step 4: Implement a Neural Network Model</a></li>
  <li>🔍 <a href="#step-5">Step 5: Tune and Validate the Neural Network</a></li>
  <li>🧭 <a href="#step-6">Step 6: Analyze Feature Influence</a></li>
  <li>🧬 <a href="#step-7">Step 7: Optimize with an Evolutionary Algorithm</a></li>
  <li>🧩 <a href="#step-8">Step 8: Build a Fuzzy System Model</a></li>
  <li>📊 <a href="#step-9">Step 9: Compare All Approaches and Validate Conclusions</a></li>
  <li>✅ <a href="#step-10">Step 10: Finalize Reproducible Deliverables</a></li>
  <li>🏁 <a href="#final-perspective">Final Perspective</a></li>
</ol>

<hr/>

<h3 align="center">Project Diagram</h3>
<p align="center">
  <a href="https://github.com/user-attachments/files/25553704/Project.Diagram.pdf">
    <img src="https://github.com/user-attachments/assets/bb08f0ef-c5e5-4ed6-9b00-d06056d5c41d"
         alt="Project Diagram"
         style="width:95%; max-width:1600px; height:auto;" />
  </a>
</p>
---
<a id="step-1"></a>
## 🧩 Step 1: Define the Prediction Goal
### 🎯 What This Step Accomplishes
Identify the target variable to be predicted and clarify what “good performance” means using standard evaluation metrics. Establish the project boundaries and completion criteria.
We clearly define:

* **The target variable**

* **The problem type (regression)**

* **The evaluation metrics**

For Phase 1, the task is regression using:

* **RMSE**

* **MAE**

* **R²**
### 🧠 Why It Matters Theoretically
A model cannot be evaluated meaningfully without a defined success criterion.
* **R² is emphasized because:**

* **It is unitless**

* **It supports cross-dataset comparison**

### ⚖ Fairness Controls

* **Both teams must use identical metric definitions.**

* **Cross-team claims must use normalized metrics (R², later MAPE).**

### ✅ Success Criteria

Clear hypothesis framing (H1, H2, H3) and metric definitions.

---
<a id="step-2"></a>
## 🗂️ Step 2: Prepare Data and Create Controlled Splits
This is one of the most critical methodological steps. Load the dataset using a consistent method, apply reproducible preprocessing, and create stable training/validation splits while reserving a final holdout set for the final evaluation.

### 📦 1M Row Rule

Both teams:

* **Use the first 1,000,000 rows only**

This ensures dataset size parity.

### 🔀 Shuffle Rule (Ordering Bias Prevention)

Since the first 1M rows may contain temporal ordering bias, we:

* **Shuffle after slicing 1M rows**

* **Use a fixed seed**

* **Document the seed for reproducibility**

🧪 50% Holdout Rule (Phase 1 Implementation)

As specified in Phase 1 plan 


* **50% Final Holdout (locked)**

* **Remaining 50% → Development**

     * **2/3 Train**

     * **1/3 Validation**

* **The holdout:**

     * **Is never accessed during tuning**

     * **Is evaluated exactly once**

### 🧠 Why This Matters

This enforces:

* **Strict separation of tuning and evaluation**

* **Protection against information leakage**

* **Fair hypothesis testing**

### ⚖ Leakage Prevention Rules

* **Scaling fit only on training data**

* **Validation used only for tuning**

* **Holdout used once**  


✅ Success Criteria

* **Correct split sizes**

* **No holdout access during tuning**

* **Documented fixed seed**

---
<a id="step-3"></a>
## 🧱 Step 3: Build a Classical Baseline

### 🎯 What This Step Accomplishes

We implement:

* **Linear Regression**

* **Ridge or Lasso** (if needed)

As required in Phase 1

### 🧠 Why It Matters

This prevents a **strawman comparison.**

The FAQ explicitly states the baseline must be properly tuned.

Without a strong baseline:

* **Any NN improvement is meaningless.**

### ⚖ Fairness Controls

* **Same features**

* **Same split**

* **Same scaling pipeline**

* **Validation-based regularization tuning**

### ✅ Success Criteria

Transparent baseline metrics reported before NN.


---
<a id="step-4"></a>
## 🧠 Step 4: Implement a Neural Network Model

### 🎯 What This Step Accomplishes

Design a PyTorch tabular NN with:

* **Hidden layers**

* **Nonlinear activations**

* **Regularization**

### 🧠 Why NN for Tabular Data?

Although tree models are often strong, NN is required because:

* **It is a core CI paradigm**

* **It serves as the optimization target for EA** (Phase 2)

### ⚠ Overfitting Risk

Neural networks:

* **Can memorize large datasets**

* **Require regularization**

We use:

* **Dropout**

* **Weight decay**

* **Early stopping**

* **Train vs validation curve monitoring** 

### ⚖ Fairness Controls

* **Architecture documented**

* **Fixed seeds**

* **Identical compute environment** (NRP)

✅ Success Criteria

Stable validation improvement over baseline (for H1).

---
<a id="step-5"></a>
## 🔍 Step 5: Tune and Validate the Neural Network
### 🎯 What This Step Accomplishes

We run:

* **20–50 hyperparameter trials**

* **Validation-only model selection**

### 🧠 What Defines “Properly Tuned”?

According to FAQ:

* **Documented search space**

* **Finite tuning budget**

* **Validation-based selection**

* **Holdout evaluated once**

### ⚖ Budget Fairness

* **Fixed number of trials**

* **No unlimited tuning**

* **Same compute environment**

### ❌ What Is Forbidden

* **Using holdout during tuning**

* **Manual cherry-picking**

* **Interactive hyperparameter edits after seeing holdout**

### ✅ Success Criteria

Best model selected via validation only.

---
<a id="step-6"></a>
## 🧭 Step 6: Analyze Feature Influence
### 🎯 What This Step Accomplishes

We estimate feature importance using:

* **Permutation importance**

* **SHAP-style methods**

### 🧠 Why It Matters

Accuracy alone does not explain behavior.

We must answer:

* **Which feature families drive prediction?**

### ⚠ Multicollinearity Issue

FAQ notes:

* **Correlated features share attribution**

Solution:

* **Interpret importance at feature-family level**

### ✅ Success Criteria

Clear explanation of dominant feature groups.

---
<a id="step-7"></a>
## 🧬 Step 7: Optimize with an Evolutionary Algorithm
### 🎯 What This Step Accomplishes

EA searches:

* **Hyperparameters**

* **Feature subsets**

* **Architecture variations**

Under fixed compute budget.

### 🧠 Why EA Instead of Grid Search?

EA:

* **Handles mixed discrete + continuous spaces**

* **Aligns with CI theme**

* **Enables joint optimization**

### ⚖ Fairness Controls

* **Fixed generations**

* **Fixed population size**

* **Same hardware**

* **Report wall-clock time**

### ✅ Success Criteria

Statistically meaningful improvement (H2).
---
<a id="step-8"></a>
## 🧩 Step 8: Build a Fuzzy System Model
### 🎯 What This Step Accomplishes

* **Design fuzzy inference system using:**

* **Selected input features**

* **Defined rule base**

* **Interpretable membership functions**

### 🧠 Theoretical Trade-Off

Fuzzy systems:

* **Increase interpretability**

* **Often reduce raw predictive accuracy**

This directly tests H3.

### ⚠ Scalability Constraint

Rules grow combinatorically with features

We must:

* **Limit feature set**

* **Document rule design process**

### ✅ Success Criteria

Clear interpretability justification + quantitative performance.

---
<a id="step-9"></a>
## 📊 Step 9: Compare All Approaches and Validate Conclusions
### 🎯 What This Step Accomplishes

We compare:

* **Baseline**

* **NN**

* **EA-optimized NN**

* **FS**

### 📏 Why Raw RMSE Is Not Used Across Teams

FAQ states:

* **Raw RMSE depends on unit scale**
We use:

* **R²**

* **MAPE** (normalized)

### 📈 Statistical Validation

We use:

* **Bootstrap confidence intervals**

* **Paired tests**

This prevents:

* **Mistaking random noise for improvement**

### 🧠 Core Question (RQ5 & RQ6)

Which method best balances:

* **Accuracy**

* **Compute cost**

* **Interpretability**

---
<a id="step-10"></a>
## ✅ Step 10: Finalize Reproducible Deliverables
### 🎯 What This Step Accomplishes

Ensures:

* **All notebooks run end-to-end**

* **Executed on NRP PyTorch2 stack**

* **Fixed seeds documented**

* **Environment summary provided**

### 🧠 Why NRP Matters

NRP provides:

* **Standardized hardware**

* **Controlled environment**

* **Fair compute comparison**

### ⚠ Sources of Nondeterminism

Even with NRP:

* **GPU kernels**

* **Parallel execution**

We mitigate with:

* **Fixed seeds**

* **Deterministic settings where possible**

### ✅ Success Criteria

* **Restart kernel → Run All → Identical results**

* **No manual steps**

* **Clean environment documentation**

---
<a id="final-perspective"></a>
## 🏁 Final Perspective

This project is not just about “who gets better RMSE.”

It is about:

* **Scientific methodology**

* **Controlled experimentation**

* **Computational fairness**

* **Reproducibility**

* **Evidence-based conclusions**

Each phase builds toward answering:

> What are the real trade-offs between Neural Networks, Evolutionary Algorithms, and Fuzzy Systems for this dataset and application context?

---

## 📎 Notes
- This guide intentionally avoids locking in specific architectures, hyperparameters, or optimization settings.
- Detailed implementation and results belong in the notebooks and report.