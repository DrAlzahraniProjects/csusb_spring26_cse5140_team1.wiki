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
<img width="640" height="1875" alt="team1_project_flowchart_colored" src="https://github.com/user-attachments/assets/2a7f7681-4b16-4d53-8880-9dd994a7dd11" />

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
- Detailed implementation and results belong in the notebooks and report.![alt](url)<html>
<body>
<!--StartFragment--><h1 data-start="545" data-end="603">🌟 CSE 5140 Computational Intelligence Project Wiki 🌟</h1>
<h3 data-start="604" data-end="645">Team 1 – Spring 2026</h3>
<p data-start="647" data-end="750">Welcome! 🎉<br data-start="658" data-end="661">
This Wiki is your complete guide to our semester-long Computational Intelligence project.</p>
<p data-start="752" data-end="815">We will design, implement, and compare the three pillars of CI:</p>
<ul data-start="817" data-end="906">
<li data-start="817" data-end="844">
<p data-start="819" data-end="844">🧠 Neural Networks (NN)</p>
</li>
<li data-start="845" data-end="880">
<p data-start="847" data-end="880">🧬 Evolutionary Algorithms (EA)</p>
</li>
<li data-start="881" data-end="906">
<p data-start="883" data-end="906">🔮 Fuzzy Systems (FS)</p>
</li>
</ul>
<p data-start="908" data-end="1017">By the end of this project, we will not only build working models — we will rigorously compare them based on:</p>
<ul data-start="1019" data-end="1111">
<li data-start="1019" data-end="1034">
<p data-start="1021" data-end="1034">Accuracy 📊</p>
</li>
<li data-start="1035" data-end="1059">
<p data-start="1037" data-end="1059">Optimization Cost ⏱️</p>
</li>
<li data-start="1060" data-end="1083">
<p data-start="1062" data-end="1083">Interpretability 🧾</p>
</li>
<li data-start="1084" data-end="1111">
<p data-start="1086" data-end="1111">Statistical Validity 📈</p>
</li>
</ul>
<p data-start="1113" data-end="1150">Let’s build something competitive. 🚀</p>
<hr data-start="1152" data-end="1155">
<h1 data-start="1157" data-end="1181">📌 1. Project Overview</h1>
<h2 data-start="1183" data-end="1198">🎯 Objective</h2>
<p data-start="1200" data-end="1285">Apply three Computational Intelligence techniques to a real-world dataset and answer:</p>
<blockquote data-start="1287" data-end="1371">
<p data-start="1289" data-end="1371">What are the trade-offs between accuracy, optimization cost, and interpretability?</p>
</blockquote>
<p data-start="1373" data-end="1420">We must move beyond implementation and produce:</p>
<ul data-start="1422" data-end="1530">
<li data-start="1422" data-end="1448">
<p data-start="1424" data-end="1448">Reproducible experiments</p>
</li>
<li data-start="1449" data-end="1474">
<p data-start="1451" data-end="1474">Statistical comparisons</p>
</li>
<li data-start="1475" data-end="1511">
<p data-start="1477" data-end="1511">Professional report &amp; presentation</p>
</li>
<li data-start="1512" data-end="1530">
<p data-start="1514" data-end="1530">Live demo on NRP</p>
</li>
</ul>
<hr data-start="1532" data-end="1535">
<h1 data-start="1537" data-end="1566">🏗️ 2. Project Architecture</h1>
<p data-start="1568" data-end="1610">Our project consists of four major phases:</p>
<div class="TyagGW_tableContainer"><div tabindex="-1" class="group TyagGW_tableWrapper flex flex-col-reverse w-fit">
Phase | Focus | Deliverable
-- | -- | --
Phase 1 | Neural Networks | NN_Analysis.ipynb
Phase 2 | Evolutionary Algorithms | EA_Optimization.ipynb
Phase 3 | Fuzzy Systems | FS_Model.ipynb
Final | Integrated Comparison | Final_Comparison.ipynb + Report

</div></div>
<p data-start="1901" data-end="1920">All notebooks must:</p>
<ul data-start="1922" data-end="1990">
<li data-start="1922" data-end="1938">
<p data-start="1924" data-end="1938">Run end-to-end</p>
</li>
<li data-start="1939" data-end="1958">
<p data-start="1941" data-end="1958">Execute on NRP.ai</p>
</li>
<li data-start="1959" data-end="1990">
<p data-start="1961" data-end="1990">Require no manual interaction</p>
</li>
</ul>
<hr data-start="1992" data-end="1995">
<h1 data-start="1997" data-end="2028">🧠 3. The Three Pillars of CI</h1>
<hr data-start="2030" data-end="2033">
<h2 data-start="2035" data-end="2066">🧠 Neural Networks (Phase 1)</h2>
<h3 data-start="2068" data-end="2090">Research Questions</h3>
<ul data-start="2091" data-end="2167">
<li data-start="2091" data-end="2137">
<p data-start="2093" data-end="2137">How well can NN predict the target variable?</p>
</li>
<li data-start="2138" data-end="2167">
<p data-start="2140" data-end="2167">Which features matter most?</p>
</li>
</ul>
<h3 data-start="2169" data-end="2192">Required Components</h3>
<ul data-start="2193" data-end="2367">
<li data-start="2193" data-end="2229">
<p data-start="2195" data-end="2229">Baseline model (Linear Regression)</p>
</li>
<li data-start="2230" data-end="2262">
<p data-start="2232" data-end="2262">Fully implemented NN (PyTorch)</p>
</li>
<li data-start="2263" data-end="2323">
<p data-start="2265" data-end="2323">Feature importance analysis (SHAP / permutation / weights)</p>
</li>
<li data-start="2324" data-end="2367">
<p data-start="2326" data-end="2334">Metrics:</p>
<ul data-start="2337" data-end="2367">
<li data-start="2337" data-end="2343">
<p data-start="2339" data-end="2343">RMSE</p>
</li>
<li data-start="2346" data-end="2351">
<p data-start="2348" data-end="2351">MAE</p>
</li>
<li data-start="2354" data-end="2358">
<p data-start="2356" data-end="2358">R²</p>
</li>
<li data-start="2361" data-end="2367">
<p data-start="2363" data-end="2367">MAPE</p>
</li>
</ul>
</li>
</ul>
<h3 data-start="2369" data-end="2383">Hypothesis</h3>
<p data-start="2384" data-end="2434">A tuned NN will outperform the classical baseline.</p>
<hr data-start="2436" data-end="2439">
<h2 data-start="2441" data-end="2480">🧬 Evolutionary Algorithms (Phase 2)</h2>
<h3 data-start="2482" data-end="2503">Research Question</h3>
<p data-start="2504" data-end="2551">Can EA improve NN performance via optimization?</p>
<h3 data-start="2553" data-end="2584">Implementation Requirements</h3>
<ul data-start="2585" data-end="2757">
<li data-start="2585" data-end="2617">
<p data-start="2587" data-end="2617">Genetic Algorithm (or similar)</p>
</li>
<li data-start="2618" data-end="2669">
<p data-start="2620" data-end="2629">Optimize:</p>
<ul data-start="2632" data-end="2669">
<li data-start="2632" data-end="2649">
<p data-start="2634" data-end="2649">Hyperparameters</p>
</li>
<li data-start="2652" data-end="2669">
<p data-start="2654" data-end="2669">Feature subsets</p>
</li>
</ul>
</li>
<li data-start="2670" data-end="2698">
<p data-start="2672" data-end="2698">Fixed computational budget</p>
</li>
<li data-start="2699" data-end="2726">
<p data-start="2701" data-end="2726">Convergence visualization</p>
</li>
<li data-start="2727" data-end="2757">
<p data-start="2729" data-end="2757">Performance delta comparison</p>
</li>
</ul>
<h3 data-start="2759" data-end="2773">Hypothesis</h3>
<p data-start="2774" data-end="2838">EA-optimized NN will show statistically significant improvement.</p>
<hr data-start="2840" data-end="2843">
<h2 data-start="2845" data-end="2874">🔮 Fuzzy Systems (Phase 3)</h2>
<h3 data-start="2876" data-end="2897">Research Question</h3>
<p data-start="2898" data-end="2962">Can FS provide competitive results with better interpretability?</p>
<h3 data-start="2964" data-end="2980">Requirements</h3>
<ul data-start="2981" data-end="3130">
<li data-start="2981" data-end="3020">
<p data-start="2983" data-end="3020">Fuzzy inference system (scikit-fuzzy)</p>
</li>
<li data-start="3021" data-end="3051">
<p data-start="3023" data-end="3051">Defined membership functions</p>
</li>
<li data-start="3052" data-end="3077">
<p data-start="3054" data-end="3077">Rule base documentation</p>
</li>
<li data-start="3078" data-end="3102">
<p data-start="3080" data-end="3102">Performance comparison</p>
</li>
<li data-start="3103" data-end="3130">
<p data-start="3105" data-end="3130">Interpretability analysis</p>
</li>
</ul>
<h3 data-start="3132" data-end="3146">Hypothesis</h3>
<p data-start="3147" data-end="3203">FS trades slight accuracy for improved interpretability.</p>
<hr data-start="3205" data-end="3208">
<h1 data-start="3210" data-end="3238">📊 4. Evaluation Framework</h1>
<p data-start="3240" data-end="3278">To ensure fairness and rigor, we will:</p>
<h2 data-start="3280" data-end="3299">📌 Data Protocol</h2>
<ul data-start="3300" data-end="3375">
<li data-start="3300" data-end="3326">
<p data-start="3302" data-end="3326">Use first 1 million rows</p>
</li>
<li data-start="3327" data-end="3349">
<p data-start="3329" data-end="3349">Fixed 70/15/15 split</p>
</li>
<li data-start="3350" data-end="3375">
<p data-start="3352" data-end="3375">Equivalent feature sets</p>
</li>
</ul>
<h2 data-start="3377" data-end="3399">📈 Required Metrics</h2>
<ul data-start="3400" data-end="3479">
<li data-start="3400" data-end="3406">
<p data-start="3402" data-end="3406">RMSE</p>
</li>
<li data-start="3407" data-end="3412">
<p data-start="3409" data-end="3412">MAE</p>
</li>
<li data-start="3413" data-end="3448">
<p data-start="3415" data-end="3448">R² (for cross-dataset comparison)</p>
</li>
<li data-start="3449" data-end="3479">
<p data-start="3451" data-end="3479">MAPE (normalized comparison)</p>
</li>
</ul>
<h2 data-start="3481" data-end="3509">📊 Statistical Validation</h2>
<p data-start="3510" data-end="3526">We will include:</p>
<ul data-start="3527" data-end="3578">
<li data-start="3527" data-end="3545">
<p data-start="3529" data-end="3545">Paired t-test OR</p>
</li>
<li data-start="3546" data-end="3578">
<p data-start="3548" data-end="3578">Bootstrap confidence intervals</p>
</li>
</ul>
<p data-start="3580" data-end="3623">No conclusions without statistical backing.</p>
<hr data-start="3625" data-end="3628">
<h1 data-start="3630" data-end="3665">💻 5. Infrastructure Requirements</h1>
<p data-start="3667" data-end="3694">All final experiments MUST:</p>
<ul data-start="3696" data-end="3793">
<li data-start="3696" data-end="3719">
<p data-start="3698" data-end="3719">Run on NRP JupyterHub</p>
</li>
<li data-start="3720" data-end="3750">
<p data-start="3722" data-end="3750">Use NRP Stack PyTorch2 image</p>
</li>
<li data-start="3751" data-end="3775">
<p data-start="3753" data-end="3775">Execute without errors</p>
</li>
<li data-start="3776" data-end="3793">
<p data-start="3778" data-end="3793">Be reproducible</p>
</li>
</ul>
<p data-start="3795" data-end="3812">We will document:</p>
<ul data-start="3814" data-end="3891">
<li data-start="3814" data-end="3830">
<p data-start="3816" data-end="3830">Python version</p>
</li>
<li data-start="3831" data-end="3849">
<p data-start="3833" data-end="3849">Library versions</p>
</li>
<li data-start="3850" data-end="3867">
<p data-start="3852" data-end="3867">NRP environment</p>
</li>
<li data-start="3868" data-end="3891">
<p data-start="3870" data-end="3891">Compute configuration</p>
</li>
</ul>
<p data-start="3893" data-end="3896">In:</p>
<pre class="overflow-visible! px-0!" data-start="3897" data-end="3927"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(var(--sticky-padding-top)+9*var(--spacing))]"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre!"><span><span>environment_summary.md
</span></span></code></div></div></pre>
<p data-start="3929" data-end="3998">Local experimentation is allowed.<br data-start="3962" data-end="3965">
Final results must come from NRP.</p>
<hr data-start="4000" data-end="4003">
<h1 data-start="4005" data-end="4034">🗂️ 6. Repository Structure</h1>
<p data-start="4036" data-end="4074">Our repository follows this structure:</p>
<pre class="overflow-visible! px-0!" data-start="4076" data-end="4256"><div class="contain-inline-size rounded-2xl corner-superellipse/1.1 relative bg-token-sidebar-surface-primary"><div class="sticky top-[calc(var(--sticky-padding-top)+9*var(--spacing))]"><div class="absolute end-0 bottom-0 flex h-9 items-center pe-2"><div class="bg-token-bg-elevated-secondary text-token-text-secondary flex items-center gap-4 rounded-sm px-2 font-sans text-xs"></div></div></div><div class="overflow-y-auto p-4" dir="ltr"><code class="whitespace-pre!"><span><span>/data
/notebooks
    NN_Analysis.ipynb
    EA_Optimization.ipynb
    FS_Model.ipynb
    Final_Comparison.ipynb
/reports
/presentation
/docs
environment_summary.md
README.md
</span></span></code></div></div></pre>
<p data-start="4258" data-end="4277">Each notebook must:</p>
<ul data-start="4278" data-end="4362">
<li data-start="4278" data-end="4288">
<p data-start="4280" data-end="4288">Be clean</p>
</li>
<li data-start="4289" data-end="4320">
<p data-start="4291" data-end="4320">Contain markdown explanations</p>
</li>
<li data-start="4321" data-end="4343">
<p data-start="4323" data-end="4343">Have labeled outputs</p>
</li>
<li data-start="4344" data-end="4362">
<p data-start="4346" data-end="4362">Run sequentially</p>
</li>
</ul>
<hr data-start="4364" data-end="4367">
<h1 data-start="4369" data-end="4391">👥 7. Team Structure</h1>
<h2 data-start="4393" data-end="4417">🏢 Engineering Titles</h2>
<h3 data-start="4419" data-end="4438">🧠 AI Engineers</h3>
<ul data-start="4439" data-end="4505">
<li data-start="4439" data-end="4454">
<p data-start="4441" data-end="4454">NN Specialist</p>
</li>
<li data-start="4455" data-end="4470">
<p data-start="4457" data-end="4470">EA Specialist</p>
</li>
<li data-start="4471" data-end="4486">
<p data-start="4473" data-end="4486">FS Specialist</p>
</li>
<li data-start="4487" data-end="4505">
<p data-start="4489" data-end="4505">Integration Lead</p>
</li>
</ul>
<h3 data-start="4507" data-end="4528">📊 Data Engineers</h3>
<ul data-start="4529" data-end="4606">
<li data-start="4529" data-end="4543">
<p data-start="4531" data-end="4543">Data Analyst</p>
</li>
<li data-start="4544" data-end="4567">
<p data-start="4546" data-end="4567">Evaluation Specialist</p>
</li>
<li data-start="4568" data-end="4584">
<p data-start="4570" data-end="4584">MLOps Engineer</p>
</li>
<li data-start="4585" data-end="4606">
<p data-start="4587" data-end="4606">Systems Coordinator</p>
</li>
</ul>
<h3 data-start="4608" data-end="4633">🛠️ Support Engineers</h3>
<ul data-start="4634" data-end="4714">
<li data-start="4634" data-end="4654">
<p data-start="4636" data-end="4654">Research Assistant</p>
</li>
<li data-start="4655" data-end="4675">
<p data-start="4657" data-end="4675">Documentation Lead</p>
</li>
<li data-start="4676" data-end="4702">
<p data-start="4678" data-end="4702">Visualization Specialist</p>
</li>
<li data-start="4703" data-end="4714">
<p data-start="4705" data-end="4714">QA Tester</p>
</li>
</ul>
<hr data-start="4716" data-end="4719">
<h1 data-start="4721" data-end="4761">🎯 8. Project Manager Responsibilities</h1>
<p data-start="4763" data-end="4789">The PM is responsible for:</p>
<ul data-start="4791" data-end="4913">
<li data-start="4791" data-end="4808">
<p data-start="4793" data-end="4808">Weekly meetings</p>
</li>
<li data-start="4809" data-end="4828">
<p data-start="4811" data-end="4828">Progress tracking</p>
</li>
<li data-start="4829" data-end="4855">
<p data-start="4831" data-end="4855">Instructor communication</p>
</li>
<li data-start="4856" data-end="4887">
<p data-start="4858" data-end="4887">Final presentation leadership</p>
</li>
<li data-start="4888" data-end="4913">
<p data-start="4890" data-end="4913">Performance evaluations</p>
</li>
</ul>
<h3 data-start="4915" data-end="4930">Weekly Demo</h3>
<p data-start="4931" data-end="4961">10-minute live notebook update</p>
<h3 data-start="4963" data-end="4984">Required Tracking</h3>
<p data-start="4985" data-end="5017">Private progress sheet tracking:</p>
<ul data-start="5018" data-end="5075">
<li data-start="5018" data-end="5030">
<p data-start="5020" data-end="5030">Attendance</p>
</li>
<li data-start="5031" data-end="5048">
<p data-start="5033" data-end="5048">Task completion</p>
</li>
<li data-start="5049" data-end="5064">
<p data-start="5051" data-end="5064">Contributions</p>
</li>
<li data-start="5065" data-end="5075">
<p data-start="5067" data-end="5075">Blockers</p>
</li>
</ul>
<hr data-start="5077" data-end="5080">
<h1 data-start="5082" data-end="5108">🏁 9. Final Deliverables</h1>
<p data-start="5110" data-end="5150">By May 1, 2026, repository must include:</p>
<p data-start="5152" data-end="5281">✅ All notebooks<br data-start="5167" data-end="5170">
✅ Final report (10–15 pages PDF)<br data-start="5202" data-end="5205">
✅ Slide deck (PDF + source)<br data-start="5232" data-end="5235">
✅ environment_summary.md<br data-start="5259" data-end="5262">
✅ Clean README.md</p>
<p data-start="5283" data-end="5310">Presentation occurs during:</p>
<p data-start="5312" data-end="5327">Week of May 5–7</p>
<hr data-start="5329" data-end="5332">
<h1 data-start="5334" data-end="5366">🏆 10. Competition &amp; Incentive</h1>
<p data-start="5368" data-end="5384">Team 1 vs Team 2</p>
<p data-start="5386" data-end="5416">Winning team is determined by:</p>
<ul data-start="5417" data-end="5497">
<li data-start="5417" data-end="5436">
<p data-start="5419" data-end="5436">Technical quality</p>
</li>
<li data-start="5437" data-end="5453">
<p data-start="5439" data-end="5453">Analysis rigor</p>
</li>
<li data-start="5454" data-end="5466">
<p data-start="5456" data-end="5466">Innovation</p>
</li>
<li data-start="5467" data-end="5497">
<p data-start="5469" data-end="5497">Presentation professionalism</p>
</li>
</ul>
<p data-start="5499" data-end="5557">Outstanding contributors on winning team:<br>
+10 bonus points</p>
<hr data-start="5559" data-end="5562">
<h1 data-start="5564" data-end="5597">📚 11. Final Research Questions</h1>
<p data-start="5599" data-end="5614">We must answer:</p>
<h3 data-start="5616" data-end="5623">RQ5</h3>
<p data-start="5624" data-end="5656">What are the trade-offs between:</p>
<ul data-start="5657" data-end="5706">
<li data-start="5657" data-end="5667">
<p data-start="5659" data-end="5667">Accuracy</p>
</li>
<li data-start="5668" data-end="5687">
<p data-start="5670" data-end="5687">Optimization cost</p>
</li>
<li data-start="5688" data-end="5706">
<p data-start="5690" data-end="5706">Interpretability</p>
</li>
</ul>
<h3 data-start="5708" data-end="5715">RQ6</h3>
<p data-start="5716" data-end="5777">Which CI method is most appropriate for this dataset and why?</p>
<p data-start="5779" data-end="5799">Conclusions must be:</p>
<ul data-start="5800" data-end="5859">
<li data-start="5800" data-end="5816">
<p data-start="5802" data-end="5816">Evidence-based</p>
</li>
<li data-start="5817" data-end="5842">
<p data-start="5819" data-end="5842">Statistically validated</p>
</li>
<li data-start="5843" data-end="5859">
<p data-start="5845" data-end="5859">Clearly argued</p>
</li>
</ul>
<hr data-start="5861" data-end="5864">
<h1 data-start="5866" data-end="5900">🔁 12. Reproducibility Checklist</h1>
<p data-start="5902" data-end="5920">Before submission:</p>
<p data-start="5922" data-end="6115">☑ Notebook runs top-to-bottom<br data-start="5951" data-end="5954">
☑ No interactive tuning<br data-start="5977" data-end="5980">
☑ Fixed random seeds<br data-start="6000" data-end="6003">
☑ Clear train/val/test split<br data-start="6031" data-end="6034">
☑ Metrics logged<br data-start="6050" data-end="6053">
☑ Statistical tests included<br data-start="6081" data-end="6084">
☑ Clean markdown explanations</p>
<hr data-start="6117" data-end="6120">
<h1 data-start="6122" data-end="6151">🚀 13. Strategy for Success</h1>
<p data-start="6153" data-end="6186">To win this competition, we will:</p>
<ul data-start="6188" data-end="6348">
<li data-start="6188" data-end="6220">
<p data-start="6190" data-end="6220">Finish each phase 1 week early</p>
</li>
<li data-start="6221" data-end="6251">
<p data-start="6223" data-end="6251">Prioritize statistical rigor</p>
</li>
<li data-start="6252" data-end="6286">
<p data-start="6254" data-end="6286">Maintain clean reproducible code</p>
</li>
<li data-start="6287" data-end="6322">
<p data-start="6289" data-end="6322">Develop presentation slides early</p>
</li>
<li data-start="6323" data-end="6348">
<p data-start="6325" data-end="6348">Practice demo execution</p>
</li>
</ul>
<p data-start="6350" data-end="6384">Most teams stop at implementation.</p>
<p data-start="6386" data-end="6402">We will push to:</p>
<ul data-start="6403" data-end="6447">
<li data-start="6403" data-end="6413">
<p data-start="6405" data-end="6413">Analysis</p>
</li>
<li data-start="6414" data-end="6423">
<p data-start="6416" data-end="6423">Insight</p>
</li>
<li data-start="6424" data-end="6447">
<p data-start="6426" data-end="6447">Professional delivery</p>
</li>
</ul>
<hr data-start="6449" data-end="6452">
<h1 data-start="6454" data-end="6469">🎉 Conclusion</h1>
<p data-start="6471" data-end="6516">This project is not just about coding models.</p>
<p data-start="6518" data-end="6530">It is about:</p>
<ul data-start="6532" data-end="6629">
<li data-start="6532" data-end="6556">
<p data-start="6534" data-end="6556">Engineering discipline</p>
</li>
<li data-start="6557" data-end="6580">
<p data-start="6559" data-end="6580">Scientific comparison</p>
</li>
<li data-start="6581" data-end="6600">
<p data-start="6583" data-end="6600">Team coordination</p>
</li>
<li data-start="6601" data-end="6629">
<p data-start="6603" data-end="6629">Professional communication</p>
</li>
</ul>
<p data-start="6631" data-end="6709">If executed properly, this project will resemble a small research publication.</p>
<p data-start="6711" data-end="6746">Let’s build something that wins. 🚀</p><!--EndFragment-->
</body>
</html>