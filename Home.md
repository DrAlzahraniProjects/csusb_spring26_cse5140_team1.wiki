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

    </td>
<td width="50%" valign="top" align="center">

### Project Diagram
<img alt="team1_project_flowchart_balanced" src="https://github.com/user-attachments/assets/dbd45ace-6764-4af6-9085-f6a0a2d93001"
     style="height:500px; width:auto; display:block; margin:0 auto;" />
[![Problem Diagram Preview](https://github.com/user-attachments/assets/9ce25776-ab54-47d5-a80b-f0c4d7a87121)](https://github.com/user-attachments/files/25551150/Problem.diagram.pdf)

<p align="center">
  <a href="https://github.com/user-attachments/files/25551150/Problem.diagram.pdf"
     target="_blank">
    <img src="https://github.com/user-attachments/assets/9ce25776-ab54-47d5-a80b-f0c4d7a87121"
         alt="Problem Diagram"
         style="width:80%; max-width:900px; height:auto;" />
  </a>
</p>

</table>

---
<a id="step-1"></a>
## 🧩 Step 1: Define the Prediction Goal
Identify the target variable to be predicted and clarify what “good performance” means using standard evaluation metrics. Establish the project boundaries and completion criteria.

---
<a id="step-2"></a>
## 🗂️ Step 2: Prepare Data and Create Controlled Splits
Load the dataset using a consistent method, apply reproducible preprocessing, and create stable training/validation splits while reserving a final holdout set for the final evaluation.

---
<a id="step-3"></a>
## 🧱 Step 3: Build a Classical Baseline
Implement a simple classical regression model to serve as a reference point. This baseline provides a clear comparison target to measure improvement from more advanced methods.

---
<a id="step-4"></a>
## 🧠 Step 4: Implement a Neural Network Model
Create a neural network solution suitable for tabular data. Include regularization strategies to reduce overfitting and design the training procedure in a reproducible way.

---
<a id="step-5"></a>
## 🔍 Step 5: Tune and Validate the Neural Network
Run a controlled tuning process using only validation results for model selection. Select the best configuration without using the final holdout data until the single final evaluation.

---
<a id="step-6"></a>
## 🧭 Step 6: Analyze Feature Influence
Determine which input features matter most to predictive performance using an interpretability method such as permutation importance or SHAP-style analysis. Summarize the key drivers of prediction.

---
<a id="step-7"></a>
## 🧬 Step 7: Optimize with an Evolutionary Algorithm
Apply an evolutionary optimization approach to improve model performance by searching over model configurations and/or feature choices under a fixed computational budget.

---
<a id="step-8"></a>
## 🧩 Step 8: Build a Fuzzy System Model
Implement a fuzzy inference-based predictor to emphasize interpretability. Define inputs and rules, then evaluate predictive performance to understand the accuracy–interpretability trade-off.

---
<a id="step-9"></a>
## 📊 Step 9: Compare All Approaches and Validate Conclusions
Compare the classical baseline, neural network, evolutionary-optimized approach, and fuzzy system under consistent evaluation settings. Summarize trade-offs using normalized metrics and statistical checks where appropriate.

---
<a id="step-10"></a>
## ✅ Step 10: Finalize Reproducible Deliverables
Ensure the full workflow runs end-to-end in the required environment. Produce final notebooks, environment documentation, the final report, and presentation materials for the demo.

---

## 📎 Notes
- This guide intentionally avoids locking in specific architectures, hyperparameters, or optimization settings.
- Detailed implementation and results belong in the notebooks and report.