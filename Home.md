# CSE 5140 Computational Intelligence Project Guide

## 🧠 What Is This Project?

This project applies **Computational Intelligence** methods to a real-world tabular prediction problem. The goal is to build multiple solution approaches, evaluate them consistently, and summarize the trade-offs between:

- **Predictive performance**
- **Optimization cost**
- **Interpretability**

The project is completed when all required notebooks run end-to-end in the required environment and the final comparison materials (report + presentation) are produced.

---

## 📌 Project Workflow Overview (10 Steps)

> Use this page as a high-level guide to understand the project lifecycle from start to finish.

<table>
  <tr>
    <td width="48%" valign="top">

### Table of Contents
1. 🧩 Step 1: Define the Prediction Goal  
2. 🗂️ Step 2: Prepare Data and Create Controlled Splits  
3. 🧱 Step 3: Build a Classical Baseline  
4. 🧠 Step 4: Implement a Neural Network Model  
5. 🔍 Step 5: Tune and Validate the Neural Network  
6. 🧭 Step 6: Analyze Feature Influence  
7. 🧬 Step 7: Optimize with an Evolutionary Algorithm  
8. 🧩 Step 8: Build a Fuzzy System Model  
9. 📊 Step 9: Compare All Approaches and Validate Conclusions  
10. ✅ Step 10: Finalize Reproducible Deliverables  

    </td>
    <td width="52%" valign="top">

### Project Diagram
<img src="https://github.com/user-attachments/assets/67b91773-032f-4aac-b2b9-fed0bd6dacaa" width="100%"/>
    </td>
  </tr>
</table>

---

## 🧩 Step 1: Define the Prediction Goal
Identify the target variable to be predicted and clarify what “good performance” means using standard evaluation metrics. Establish the project boundaries and completion criteria.

---

## 🗂️ Step 2: Prepare Data and Create Controlled Splits
Load the dataset using a consistent method, apply reproducible preprocessing, and create stable training/validation splits while reserving a final holdout set for the final evaluation.

---

## 🧱 Step 3: Build a Classical Baseline
Implement a simple classical regression model to serve as a reference point. This baseline provides a clear comparison target to measure improvement from more advanced methods.

---

## 🧠 Step 4: Implement a Neural Network Model
Create a neural network solution suitable for tabular data. Include regularization strategies to reduce overfitting and design the training procedure in a reproducible way.

---

## 🔍 Step 5: Tune and Validate the Neural Network
Run a controlled tuning process using only validation results for model selection. Select the best configuration without using the final holdout data until the single final evaluation.

---

## 🧭 Step 6: Analyze Feature Influence
Determine which input features matter most to predictive performance using an interpretability method such as permutation importance or SHAP-style analysis. Summarize the key drivers of prediction.

---

## 🧬 Step 7: Optimize with an Evolutionary Algorithm
Apply an evolutionary optimization approach to improve model performance by searching over model configurations and/or feature choices under a fixed computational budget.

---

## 🧩 Step 8: Build a Fuzzy System Model
Implement a fuzzy inference-based predictor to emphasize interpretability. Define inputs and rules, then evaluate predictive performance to understand the accuracy–interpretability trade-off.

---

## 📊 Step 9: Compare All Approaches and Validate Conclusions
Compare the classical baseline, neural network, evolutionary-optimized approach, and fuzzy system under consistent evaluation settings. Summarize trade-offs using normalized metrics and statistical checks where appropriate.

---

## ✅ Step 10: Finalize Reproducible Deliverables
Ensure the full workflow runs end-to-end in the required environment. Produce final notebooks, environment documentation, the final report, and presentation materials for the demo.

---

## 📎 Notes
- This guide intentionally avoids locking in specific architectures, hyperparameters, or optimization settings.
- Detailed implementation and results belong in the notebooks and report.