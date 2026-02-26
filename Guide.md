# CSE 5140 Computational Intelligence Project Guide

## 🧠 What Is This Project?

This project is a structured, research-oriented comparison of the three core Computational Intelligence paradigms:

- **Neural Networks (NN)**
- **Evolutionary Algorithms (EA)**
- **Fuzzy Systems (FS)**

The objective is not merely to build models, but to rigorously evaluate trade-offs between:

- Predictive accuracy  
- Optimization cost  
- Interpretability  
- Reproducibility  

The project is governed by strict fairness, reproducibility, and evaluation constraints defined in the Project Specifications and Technical FAQ.

---

## 📌 Project Workflow Overview (10 Steps)

Use this page as a high-level guide to understand the project lifecycle from start to finish.

Each step explains:
- What the step accomplishes  
- Why it matters theoretically  
- What fairness controls apply  
- How success is measured  

---

## 📖 Table of Contents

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

---

## 📊 Project Diagram

<p align="center">
  <a href="https://github.com/user-attachments/files/25553704/Project.Diagram.pdf">
    <img 
      src="https://github.com/user-attachments/assets/31bf2b6c-e980-4d04-b943-647d3dda3588"
      alt="Project Diagram"
      style="width:90%; max-width:1500px; height:auto;"
    />
  </a>
</p>

---

<a id="step-1"></a>
## 🧩 Step 1: Define the Prediction Goal

### 🎯 What This Step Accomplishes

Identify the target variable to be predicted and clarify what “good performance” means using standard evaluation metrics.

We clearly define:

- The target variable  
- The problem type (regression)  
- The evaluation metrics  

For Phase 1, the task is regression using:

- RMSE  
- MAE  
- R²  

---

<a id="step-2"></a>
## 🗂️ Step 2: Prepare Data and Create Controlled Splits

Load the dataset using a consistent method, apply reproducible preprocessing, and create stable training/validation splits while reserving a final holdout set.

### 📦 1M Row Rule
- Use the first 1,000,000 rows only  

### 🔀 Shuffle Rule
- Shuffle after slicing  
- Use a fixed seed  
- Document the seed  

### 🧪 50% Holdout Rule
- 50% Final Holdout (locked)  
- Remaining 50% → Development  
  - 2/3 Train  
  - 1/3 Validation  
- Holdout evaluated exactly once  

---

<a id="step-3"></a>
## 🧱 Step 3: Build a Classical Baseline

Implement:
- Linear Regression  
- Ridge or Lasso (if needed)

The baseline must be properly tuned to avoid a strawman comparison.

---

<a id="step-4"></a>
## 🧠 Step 4: Implement a Neural Network Model

Design a PyTorch tabular NN with:
- Hidden layers  
- Nonlinear activations  
- Regularization  

Use:
- Dropout  
- Weight decay  
- Early stopping  

---

<a id="step-5"></a>
## 🔍 Step 5: Tune and Validate the Neural Network

- 20–50 hyperparameter trials  
- Validation-only model selection  
- Holdout evaluated once  

---

<a id="step-6"></a>
## 🧭 Step 6: Analyze Feature Influence

Use:
- Permutation importance  
- SHAP-style methods  

Interpret at feature-family level if multicollinearity exists.

---

<a id="step-7"></a>
## 🧬 Step 7: Optimize with an Evolutionary Algorithm

EA searches:
- Hyperparameters  
- Feature subsets  
- Architecture variations  

Under fixed compute budget.

---

<a id="step-8"></a>
## 🧩 Step 8: Build a Fuzzy System Model

Design a fuzzy inference system using:
- Selected input features  
- Defined rule base  
- Interpretable membership functions  

---

<a id="step-9"></a>
## 📊 Step 9: Compare All Approaches

Compare:
- Baseline  
- NN  
- EA-optimized NN  
- FS  

Use normalized metrics (R², MAPE) and statistical validation.

---

<a id="step-10"></a>
## ✅ Step 10: Finalize Reproducible Deliverables

Ensure:
- Notebooks run end-to-end  
- Executed on NRP  
- Fixed seeds documented  
- Restart → Run All → identical results  

---

<a id="final-perspective"></a>
## 🏁 Final Perspective

This project is about:

- Scientific methodology  
- Controlled experimentation  
- Computational fairness  
- Reproducibility  
- Evidence-based conclusions  

> What are the real trade-offs between Neural Networks, Evolutionary Algorithms, and Fuzzy Systems for this dataset?