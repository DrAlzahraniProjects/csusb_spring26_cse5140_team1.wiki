<html>
<body>
<!--StartFragment--><h1 data-start="655" data-end="700">🧠 Phase 1 — Neural Networks Implementation</h1>
<hr data-start="702" data-end="705">
<h2 data-start="707" data-end="729">🧠 Phase 1 Overview</h2>
<h3 data-start="731" data-end="747">🎯 Objective</h3>
<p data-start="749" data-end="883">In Phase 1, we implemented and evaluated a <strong data-start="792" data-end="815">Neural Network (NN)</strong> model for tabular regression on the NYC Taxi Trip Duration dataset.</p>
<p data-start="885" data-end="904">This phase answers:</p>
<ul data-start="906" data-end="1124">
<li data-start="906" data-end="969">
<p data-start="908" data-end="969"><strong data-start="908" data-end="916">RQ1:</strong> How well can a neural network predict trip duration?</p>
</li>
<li data-start="970" data-end="1038">
<p data-start="972" data-end="1038"><strong data-start="972" data-end="980">RQ2:</strong> Which features contribute most to predictive performance?</p>
</li>
<li data-start="1039" data-end="1124">
<p data-start="1041" data-end="1124"><strong data-start="1041" data-end="1048">H1:</strong> A properly tuned neural network will outperform a classical baseline model.</p>
</li>
</ul>
<p data-start="1126" data-end="1248">This directly follows the Phase 1 requirements defined in the Project Specification <span class="" data-state="closed"><span class="relative inline-flex items-center"><button class="ms-1 flex h-[25px] text-[10px] leading-[13px] rounded-xl corner-superellipse/1.1 items-center justify-center gap-1 px-2 relative text-token-text-secondary! hover:text-token-text-primary! hover:bg-token-bg-secondary dark:bg-token-main-surface-secondary dark:hover:bg-token-bg-secondary bg-[#f4f4f4] "><svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" aria-hidden="true" class="h-[16px] w-[16px] object-contain text-token-text-primary! flex-none icon-sm"><use href="/cdn/assets/sprites-core-m5oiq452.svg#554074" fill="currentColor"></use></svg><p class="not-prose mt-0! mb-0! flex-auto truncate">Project-Specifications</p></button></span></span>.</p>
<hr data-start="1250" data-end="1253">
<h3 data-start="1255" data-end="1281">🧩 What We Implemented</h3>
<ol data-start="1283" data-end="1594">
<li data-start="1283" data-end="1328">
<p data-start="1286" data-end="1328">Controlled dataset slicing (first 1M rows)</p>
</li>
<li data-start="1329" data-end="1350">
<p data-start="1332" data-end="1350">Fixed-seed shuffle</p>
</li>
<li data-start="1351" data-end="1378">
<p data-start="1354" data-end="1378">Strict 50% holdout split</p>
</li>
<li data-start="1379" data-end="1426">
<p data-start="1382" data-end="1426">Classical baseline (Linear/Ridge Regression)</p>
</li>
<li data-start="1427" data-end="1460">
<p data-start="1430" data-end="1460">PyTorch tabular neural network</p>
</li>
<li data-start="1461" data-end="1503">
<p data-start="1464" data-end="1503">Hyperparameter tuning (validation-only)</p>
</li>
<li data-start="1504" data-end="1541">
<p data-start="1507" data-end="1541">Single final evaluation on holdout</p>
</li>
<li data-start="1542" data-end="1572">
<p data-start="1545" data-end="1572">Feature importance analysis</p>
</li>
<li data-start="1573" data-end="1594">
<p data-start="1576" data-end="1594">Hypothesis H1 test</p>
</li>
</ol>
<hr data-start="1596" data-end="1599">
<h1 data-start="1601" data-end="1634">📊 Dataset &amp; Splitting Strategy</h1>
<hr data-start="1636" data-end="1639">
<h2 data-start="1641" data-end="1668">Why Only 1 Million Rows?</h2>
<p data-start="1670" data-end="1794">To ensure fairness between teams, both teams must limit analysis to the first 1M rows <span class="" data-state="closed"><span class="relative inline-flex items-center"><button class="ms-1 flex h-[25px] text-[10px] leading-[13px] rounded-xl corner-superellipse/1.1 items-center justify-center gap-1 px-2 relative text-token-text-secondary! hover:text-token-text-primary! hover:bg-token-bg-secondary dark:bg-token-main-surface-secondary dark:hover:bg-token-bg-secondary bg-[#f4f4f4] "><svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" aria-hidden="true" class="h-[16px] w-[16px] object-contain text-token-text-primary! flex-none icon-sm"><use href="/cdn/assets/sprites-core-m5oiq452.svg#554074" fill="currentColor"></use></svg><p class="not-prose mt-0! mb-0! flex-auto truncate">Project-Specifications</p></button></span></span>.</p>
<p data-start="1796" data-end="1810">This prevents:</p>
<ul data-start="1811" data-end="1889">
<li data-start="1811" data-end="1835">
<p data-start="1813" data-end="1835">Dataset size advantage</p>
</li>
<li data-start="1836" data-end="1855">
<p data-start="1838" data-end="1855">Compute imbalance</p>
</li>
<li data-start="1856" data-end="1889">
<p data-start="1858" data-end="1889">Unfair optimization differences</p>
</li>
</ul>
<hr data-start="1891" data-end="1894">
<h2 data-start="1896" data-end="1925">Why Shuffle After Slicing?</h2>
<p data-start="1927" data-end="2033">The FAQ warns that ordering bias may exist (e.g., time-sorted data) <span class="" data-state="closed"><span class="relative inline-flex items-center"><button class="ms-1 flex h-[25px] text-[10px] leading-[13px] rounded-xl corner-superellipse/1.1 items-center justify-center gap-1 px-2 relative text-token-text-secondary! hover:text-token-text-primary! hover:bg-token-bg-secondary dark:bg-token-main-surface-secondary dark:hover:bg-token-bg-secondary bg-[#f4f4f4] "><svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" aria-hidden="true" class="h-[16px] w-[16px] object-contain text-token-text-primary! flex-none icon-sm"><use href="/cdn/assets/sprites-core-m5oiq452.svg#554074" fill="currentColor"></use></svg><p class="not-prose mt-0! mb-0! flex-auto truncate">Project-FAQ</p></button></span></span>.</p>
<p data-start="2035" data-end="2082">If we used the first 1M rows without shuffling:</p>
<ul data-start="2083" data-end="2154">
<li data-start="2083" data-end="2127">
<p data-start="2085" data-end="2127">Early time periods might dominate training</p>
</li>
<li data-start="2128" data-end="2154">
<p data-start="2130" data-end="2154">Model may not generalize</p>
</li>
</ul>
<p data-start="2156" data-end="2162">So we:</p>
<ol data-start="2163" data-end="2264">
<li data-start="2163" data-end="2204">
<p data-start="2166" data-end="2204">Slice first 1M rows (rule requirement)</p>
</li>
<li data-start="2205" data-end="2250">
<p data-start="2208" data-end="2250">Shuffle using fixed seed (bias prevention)</p>
</li>
<li data-start="2251" data-end="2264">
<p data-start="2254" data-end="2264">Then split</p>
</li>
</ol>
<hr data-start="2266" data-end="2269">
<h2 data-start="2271" data-end="2290">Why 50% Holdout?</h2>
<p data-start="2292" data-end="2329">The Phase 1 plan explicitly requires:</p>
<blockquote data-start="2331" data-end="2456">
<p data-start="2333" data-end="2456">Set aside 50% of the data as a final holdout set (never touch until final evaluation) <span class="" data-state="closed"><span class="relative inline-flex items-center"><button class="ms-1 flex h-[25px] text-[10px] leading-[13px] rounded-xl corner-superellipse/1.1 items-center justify-center gap-1 px-2 relative text-token-text-secondary! hover:text-token-text-primary! hover:bg-token-bg-secondary dark:bg-token-main-surface-secondary dark:hover:bg-token-bg-secondary bg-[#f4f4f4] "><svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" aria-hidden="true" class="h-[16px] w-[16px] object-contain text-token-text-primary! flex-none icon-sm"><use href="/cdn/assets/sprites-core-m5oiq452.svg#554074" fill="currentColor"></use></svg><p class="not-prose mt-0! mb-0! flex-auto truncate">Phase-1-Neural-Networks-Impleme…</p></button></span></span></p>
</blockquote>
<p data-start="2458" data-end="2472">This prevents:</p>
<ul data-start="2473" data-end="2545">
<li data-start="2473" data-end="2489">
<p data-start="2475" data-end="2489">Tuning leakage</p>
</li>
<li data-start="2490" data-end="2512">
<p data-start="2492" data-end="2512">Inflated performance</p>
</li>
<li data-start="2513" data-end="2545">
<p data-start="2515" data-end="2545">Overfitting to evaluation data</p>
</li>
</ul>
<p data-start="2547" data-end="2593">The holdout set is evaluated <strong data-start="2576" data-end="2592">exactly once</strong>.</p>
<hr data-start="2595" data-end="2598">
<h2 data-start="2600" data-end="2626">🔢 Code: Data Splitting</h2>
<pre class="overflow-visible! px-0!" data-start="2628" data-end="2858"><div class="relative w-full my-4"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border corner-superellipse/1.1 border-token-border-light bg-token-bg-elevated-secondary rounded-3xl"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="pointer-events-none absolute inset-x-px top-6 bottom-6"><div class="sticky z-1!"><div class="bg-token-bg-elevated-secondary sticky"></div></div></div><div class="corner-superellipse/1.1 rounded-3xl bg-token-bg-elevated-secondary"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼk ͼy"><div class="cm-scroller"><div class="cm-content q9tKkq_readonly"><span class="ͼt">X_dev</span><span>, </span><span class="ͼt">X_holdout</span><span>, </span><span class="ͼt">y_dev</span><span>, </span><span class="ͼt">y_holdout</span><span> </span><span class="ͼn">=</span><span> </span><span class="ͼt">train_test_split</span><span>(</span><br><span>    </span><span class="ͼt">X</span><span>, </span><span class="ͼt">y</span><span>,</span><br><span>    </span><span class="ͼt">test_size</span><span class="ͼn">=</span><span class="ͼq">0.5</span><span>,</span><br><span>    </span><span class="ͼt">random_state</span><span class="ͼn">=</span><span class="ͼq">42</span><br><span>)</span><br><br><span class="ͼt">X_train</span><span>, </span><span class="ͼt">X_val</span><span>, </span><span class="ͼt">y_train</span><span>, </span><span class="ͼt">y_val</span><span> </span><span class="ͼn">=</span><span> </span><span class="ͼt">train_test_split</span><span>(</span><br><span>    </span><span class="ͼt">X_dev</span><span>, </span><span class="ͼt">y_dev</span><span>,</span><br><span>    </span><span class="ͼt">test_size</span><span class="ͼn">=</span><span class="ͼq">1</span><span class="ͼn">/</span><span class="ͼq">3</span><span>,</span><br><span>    </span><span class="ͼt">random_state</span><span class="ͼn">=</span><span class="ͼq">42</span><br><span>)</span></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>
<h3 data-start="2860" data-end="2878">What This Does</h3>
<ul data-start="2880" data-end="2971">
<li data-start="2880" data-end="2901">
<p data-start="2882" data-end="2901">50% → final holdout</p>
</li>
<li data-start="2902" data-end="2931">
<p data-start="2904" data-end="2931">Remaining 50% → development</p>
</li>
<li data-start="2932" data-end="2971">
<p data-start="2934" data-end="2971">Dev split → 2/3 train, 1/3 validation</p>
</li>
</ul>
<p data-start="2973" data-end="2986">This ensures:</p>
<ul data-start="2987" data-end="3078">
<li data-start="2987" data-end="3032">
<p data-start="2989" data-end="3032">Validation is used only for model selection</p>
</li>
<li data-start="3033" data-end="3078">
<p data-start="3035" data-end="3078">Holdout is untouched until final evaluation</p>
</li>
</ul>
<hr data-start="3080" data-end="3083">
<h1 data-start="3085" data-end="3108">🧱 Classical Baseline</h1>
<hr data-start="3110" data-end="3113">
<h2 data-start="3115" data-end="3140">Why We Need a Baseline</h2>
<p data-start="3142" data-end="3236">The specification requires a classical regression model <span class="" data-state="closed"><span class="relative inline-flex items-center"><button class="ms-1 flex h-[25px] text-[10px] leading-[13px] rounded-xl corner-superellipse/1.1 items-center justify-center gap-1 px-2 relative text-token-text-secondary! hover:text-token-text-primary! hover:bg-token-bg-secondary dark:bg-token-main-surface-secondary dark:hover:bg-token-bg-secondary bg-[#f4f4f4] "><svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" aria-hidden="true" class="h-[16px] w-[16px] object-contain text-token-text-primary! flex-none icon-sm"><use href="/cdn/assets/sprites-core-m5oiq452.svg#554074" fill="currentColor"></use></svg><p class="not-prose mt-0! mb-0! flex-auto truncate">Project-Specifications</p></button></span></span>.</p>
<p data-start="3238" data-end="3274">This prevents a “strawman baseline.”</p>
<p data-start="3276" data-end="3302">The FAQ explicitly states:</p>
<blockquote data-start="3304" data-end="3402">
<p data-start="3306" data-end="3402">Baseline must be properly tuned and trained on same splits <span class="" data-state="closed"><span class="relative inline-flex items-center"><button class="ms-1 flex h-[25px] text-[10px] leading-[13px] rounded-xl corner-superellipse/1.1 items-center justify-center gap-1 px-2 relative text-token-text-secondary! hover:text-token-text-primary! hover:bg-token-bg-secondary dark:bg-token-main-surface-secondary dark:hover:bg-token-bg-secondary bg-[#f4f4f4] "><svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" aria-hidden="true" class="h-[16px] w-[16px] object-contain text-token-text-primary! flex-none icon-sm"><use href="/cdn/assets/sprites-core-m5oiq452.svg#554074" fill="currentColor"></use></svg><p class="not-prose mt-0! mb-0! flex-auto truncate">Project-FAQ</p></button></span></span></p>
</blockquote>
<hr data-start="3404" data-end="3407">
<h2 data-start="3409" data-end="3431">What We Implemented</h2>
<ul data-start="3433" data-end="3547">
<li data-start="3433" data-end="3480">
<p data-start="3435" data-end="3480">Linear Regression (with optional Ridge/Lasso)</p>
</li>
<li data-start="3481" data-end="3507">
<p data-start="3483" data-end="3507">Trained on same features</p>
</li>
<li data-start="3508" data-end="3547">
<p data-start="3510" data-end="3547">Tuned regularization using validation</p>
</li>
</ul>
<hr data-start="3549" data-end="3552">
<h2 data-start="3554" data-end="3580">🔢 Code: Baseline Model</h2>
<pre class="overflow-visible! px-0!" data-start="3582" data-end="3689"><div class="relative w-full my-4"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border corner-superellipse/1.1 border-token-border-light bg-token-bg-elevated-secondary rounded-3xl"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="pointer-events-none absolute inset-x-px top-6 bottom-6"><div class="sticky z-1!"><div class="bg-token-bg-elevated-secondary sticky"></div></div></div><div class="corner-superellipse/1.1 rounded-3xl bg-token-bg-elevated-secondary"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼk ͼy"><div class="cm-scroller"><div class="cm-content q9tKkq_readonly"><span class="ͼt">model</span><span> </span><span class="ͼn">=</span><span> </span><span class="ͼt">Ridge</span><span>(</span><span class="ͼt">alpha</span><span class="ͼn">=</span><span class="ͼt">best_alpha</span><span>)</span><br><span class="ͼt">model</span><span class="ͼn">.</span><span>fit(</span><span class="ͼt">X_train</span><span>, </span><span class="ͼt">y_train</span><span>)</span><br><br><span class="ͼt">val_preds</span><span> </span><span class="ͼn">=</span><span> </span><span class="ͼt">model</span><span class="ͼn">.</span><span>predict(</span><span class="ͼt">X_val</span><span>)</span></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>
<hr data-start="3691" data-end="3694">
<h2 data-start="3696" data-end="3725">Why Baseline Must Be Tuned</h2>
<p data-start="3727" data-end="3733">If we:</p>
<ul data-start="3734" data-end="3778">
<li data-start="3734" data-end="3753">
<p data-start="3736" data-end="3753">Do not tune alpha</p>
</li>
<li data-start="3754" data-end="3778">
<p data-start="3756" data-end="3778">Use default parameters</p>
</li>
</ul>
<p data-start="3780" data-end="3785">Then:</p>
<ul data-start="3786" data-end="3833">
<li data-start="3786" data-end="3808">
<p data-start="3788" data-end="3808">Comparison is unfair</p>
</li>
<li data-start="3809" data-end="3833">
<p data-start="3811" data-end="3833">H1 becomes meaningless</p>
</li>
</ul>
<p data-start="3835" data-end="3882">We tune baseline using validation — same as NN.</p>
<hr data-start="3884" data-end="3887">
<h1 data-start="3889" data-end="3921">🧠 Neural Network Architecture</h1>
<hr data-start="3923" data-end="3926">
<h2 data-start="3928" data-end="3950">Architecture Design</h2>
<p data-start="3952" data-end="4021">Following Phase 1 requirements <span class="" data-state="closed"><span class="relative inline-flex items-center"><button class="ms-1 flex h-[25px] text-[10px] leading-[13px] rounded-xl corner-superellipse/1.1 items-center justify-center gap-1 px-2 relative text-token-text-secondary! hover:text-token-text-primary! hover:bg-token-bg-secondary dark:bg-token-main-surface-secondary dark:hover:bg-token-bg-secondary bg-[#f4f4f4] "><svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" aria-hidden="true" class="h-[16px] w-[16px] object-contain text-token-text-primary! flex-none icon-sm"><use href="/cdn/assets/sprites-core-m5oiq452.svg#554074" fill="currentColor"></use></svg><p class="not-prose mt-0! mb-0! flex-auto truncate">Phase-1-Neural-Networks-Impleme…</p></button></span></span>:</p>
<ul data-start="4023" data-end="4121">
<li data-start="4023" data-end="4060">
<p data-start="4025" data-end="4060">Fully connected feedforward network</p>
</li>
<li data-start="4061" data-end="4079">
<p data-start="4063" data-end="4079">ReLU activations</p>
</li>
<li data-start="4080" data-end="4089">
<p data-start="4082" data-end="4089">Dropout</p>
</li>
<li data-start="4090" data-end="4104">
<p data-start="4092" data-end="4104">Weight decay</p>
</li>
<li data-start="4105" data-end="4121">
<p data-start="4107" data-end="4121">Early stopping</p>
</li>
</ul>
<hr data-start="4123" data-end="4126">
<h2 data-start="4128" data-end="4164">🔢 Code: PyTorch Model Definition</h2>
<pre class="overflow-visible! px-0!" data-start="4166" data-end="4546"><div class="relative w-full my-4"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border corner-superellipse/1.1 border-token-border-light bg-token-bg-elevated-secondary rounded-3xl"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="pointer-events-none absolute inset-x-px top-6 bottom-6"><div class="sticky z-1!"><div class="bg-token-bg-elevated-secondary sticky"></div></div></div><div class="corner-superellipse/1.1 rounded-3xl bg-token-bg-elevated-secondary"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼk ͼy"><div class="cm-scroller"><div class="cm-content q9tKkq_readonly"><span class="ͼn">class</span><span> </span><span class="ͼs">TabularNN</span><span>(</span><span class="ͼt">nn</span><span class="ͼn">.</span><span>Module):</span><br><span>    </span><span class="ͼn">def</span><span> </span><span class="ͼt">__init__</span><span>(</span><span class="ͼt">self</span><span>, </span><span class="ͼt">input_dim</span><span>):</span><br><span>        </span><span class="ͼt">super</span><span>()</span><span class="ͼn">.</span><span>__init__()</span><br><span>        </span><span class="ͼt">self</span><span class="ͼn">.</span><span>model </span><span class="ͼn">=</span><span> </span><span class="ͼt">nn</span><span class="ͼn">.</span><span>Sequential(</span><br><span>            </span><span class="ͼt">nn</span><span class="ͼn">.</span><span>Linear(</span><span class="ͼt">input_dim</span><span>, </span><span class="ͼq">128</span><span>),</span><br><span>            </span><span class="ͼt">nn</span><span class="ͼn">.</span><span>ReLU(),</span><br><span>            </span><span class="ͼt">nn</span><span class="ͼn">.</span><span>Dropout(</span><span class="ͼq">0.3</span><span>),</span><br><span>            </span><span class="ͼt">nn</span><span class="ͼn">.</span><span>Linear(</span><span class="ͼq">128</span><span>, </span><span class="ͼq">64</span><span>),</span><br><span>            </span><span class="ͼt">nn</span><span class="ͼn">.</span><span>ReLU(),</span><br><span>            </span><span class="ͼt">nn</span><span class="ͼn">.</span><span>Linear(</span><span class="ͼq">64</span><span>, </span><span class="ͼq">1</span><span>)</span><br><span>        )</span><br><br><span>    </span><span class="ͼn">def</span><span> </span><span class="ͼt">forward</span><span>(</span><span class="ͼt">self</span><span>, </span><span class="ͼt">x</span><span>):</span><br><span>        </span><span class="ͼn">return</span><span> </span><span class="ͼt">self</span><span class="ͼn">.</span><span>model(</span><span class="ͼt">x</span><span>)</span></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>
<hr data-start="4548" data-end="4551">
<h2 data-start="4553" data-end="4582">Why Regularization Matters</h2>
<p data-start="4584" data-end="4642">From FAQ guidance <span class="" data-state="closed"><span class="relative inline-flex items-center"><button class="ms-1 flex h-[25px] text-[10px] leading-[13px] rounded-xl corner-superellipse/1.1 items-center justify-center gap-1 px-2 relative text-token-text-secondary! hover:text-token-text-primary! hover:bg-token-bg-secondary dark:bg-token-main-surface-secondary dark:hover:bg-token-bg-secondary bg-[#f4f4f4] "><svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" aria-hidden="true" class="h-[16px] w-[16px] object-contain text-token-text-primary! flex-none icon-sm"><use href="/cdn/assets/sprites-core-m5oiq452.svg#554074" fill="currentColor"></use></svg><p class="not-prose mt-0! mb-0! flex-auto truncate">Project-FAQ</p></button></span></span>:</p>
<p data-start="4644" data-end="4667">To prevent overfitting:</p>
<ul data-start="4668" data-end="4716">
<li data-start="4668" data-end="4677">
<p data-start="4670" data-end="4677">Dropout</p>
</li>
<li data-start="4678" data-end="4692">
<p data-start="4680" data-end="4692">Weight decay</p>
</li>
<li data-start="4693" data-end="4716">
<p data-start="4695" data-end="4716">Validation monitoring</p>
</li>
</ul>
<p data-start="4718" data-end="4732">Without these:</p>
<ul data-start="4733" data-end="4792">
<li data-start="4733" data-end="4766">
<p data-start="4735" data-end="4766">NN would memorize training data</p>
</li>
<li data-start="4767" data-end="4792">
<p data-start="4769" data-end="4792">H1 test becomes invalid</p>
</li>
</ul>
<hr data-start="4794" data-end="4797">
<h1 data-start="4799" data-end="4825">🔍 Hyperparameter Tuning</h1>
<hr data-start="4827" data-end="4830">
<h2 data-start="4832" data-end="4869">What Makes an NN “Properly Tuned”?</h2>
<p data-start="4871" data-end="4931">From FAQ definition <span class="" data-state="closed"><span class="relative inline-flex items-center"><button class="ms-1 flex h-[25px] text-[10px] leading-[13px] rounded-xl corner-superellipse/1.1 items-center justify-center gap-1 px-2 relative text-token-text-secondary! hover:text-token-text-primary! hover:bg-token-bg-secondary dark:bg-token-main-surface-secondary dark:hover:bg-token-bg-secondary bg-[#f4f4f4] "><svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" aria-hidden="true" class="h-[16px] w-[16px] object-contain text-token-text-primary! flex-none icon-sm"><use href="/cdn/assets/sprites-core-m5oiq452.svg#554074" fill="currentColor"></use></svg><p class="not-prose mt-0! mb-0! flex-auto truncate">Project-FAQ</p></button></span></span>:</p>
<p data-start="4933" data-end="4962">A properly tuned NN includes:</p>
<ul data-start="4963" data-end="5090">
<li data-start="4963" data-end="4988">
<p data-start="4965" data-end="4988">Documented search space</p>
</li>
<li data-start="4989" data-end="5019">
<p data-start="4991" data-end="5019">Finite budget (20–50 trials)</p>
</li>
<li data-start="5020" data-end="5056">
<p data-start="5022" data-end="5056">Selection based only on validation</p>
</li>
<li data-start="5057" data-end="5090">
<p data-start="5059" data-end="5090">Single final holdout evaluation</p>
</li>
</ul>
<hr data-start="5092" data-end="5095">
<h2 data-start="5097" data-end="5116">Parameters Tuned</h2>
<ul data-start="5118" data-end="5191">
<li data-start="5118" data-end="5133">
<p data-start="5120" data-end="5133">Learning rate</p>
</li>
<li data-start="5134" data-end="5153">
<p data-start="5136" data-end="5153">Hidden layer size</p>
</li>
<li data-start="5154" data-end="5166">
<p data-start="5156" data-end="5166">Batch size</p>
</li>
<li data-start="5167" data-end="5176">
<p data-start="5169" data-end="5176">Dropout</p>
</li>
<li data-start="5177" data-end="5191">
<p data-start="5179" data-end="5191">Weight decay</p>
</li>
</ul>
<hr data-start="5193" data-end="5196">
<h2 data-start="5198" data-end="5234">🔢 Code: Tuning Loop (Simplified)</h2>
<pre class="overflow-visible! px-0!" data-start="5236" data-end="5364"><div class="relative w-full my-4"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border corner-superellipse/1.1 border-token-border-light bg-token-bg-elevated-secondary rounded-3xl"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="pointer-events-none absolute inset-x-px top-6 bottom-6"><div class="sticky z-1!"><div class="bg-token-bg-elevated-secondary sticky"></div></div></div><div class="corner-superellipse/1.1 rounded-3xl bg-token-bg-elevated-secondary"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼk ͼy"><div class="cm-scroller"><div class="cm-content q9tKkq_readonly"><span class="ͼn">for</span><span> </span><span class="ͼt">config</span><span> </span><span class="ͼn">in</span><span> </span><span class="ͼt">search_space</span><span>:</span><br><span>    </span><span class="ͼt">model</span><span> </span><span class="ͼn">=</span><span> </span><span class="ͼt">TabularNN</span><span>(...)</span><br><span>    </span><span class="ͼt">train_model</span><span>(...)</span><br><span>    </span><span class="ͼt">val_score</span><span> </span><span class="ͼn">=</span><span> </span><span class="ͼt">evaluate</span><span>(</span><span class="ͼt">model</span><span>, </span><span class="ͼt">X_val</span><span>)</span></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>
<hr data-start="5366" data-end="5369">
<h2 data-start="5371" data-end="5410">Why Validation Is Used for Selection</h2>
<p data-start="5412" data-end="5430">Validation allows:</p>
<ul data-start="5431" data-end="5484">
<li data-start="5431" data-end="5454">
<p data-start="5433" data-end="5454">Fair model comparison</p>
</li>
<li data-start="5455" data-end="5484">
<p data-start="5457" data-end="5484">Hyperparameter optimization</p>
</li>
</ul>
<p data-start="5486" data-end="5507">If holdout were used:</p>
<ul data-start="5508" data-end="5573">
<li data-start="5508" data-end="5547">
<p data-start="5510" data-end="5547">We would contaminate final evaluation</p>
</li>
<li data-start="5548" data-end="5573">
<p data-start="5550" data-end="5573">Results would be biased</p>
</li>
</ul>
<hr data-start="5575" data-end="5578">
<h1 data-start="5580" data-end="5601">📈 Final Evaluation</h1>
<hr data-start="5603" data-end="5606">
<h2 data-start="5608" data-end="5641">🔒 One-Time Holdout Evaluation</h2>
<p data-start="5643" data-end="5678">After selecting best configuration:</p>
<pre class="overflow-visible! px-0!" data-start="5680" data-end="5768"><div class="relative w-full my-4"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border corner-superellipse/1.1 border-token-border-light bg-token-bg-elevated-secondary rounded-3xl"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="pointer-events-none absolute inset-x-px top-6 bottom-6"><div class="sticky z-1!"><div class="bg-token-bg-elevated-secondary sticky"></div></div></div><div class="corner-superellipse/1.1 rounded-3xl bg-token-bg-elevated-secondary"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼk ͼy"><div class="cm-scroller"><div class="cm-content q9tKkq_readonly"><span class="ͼt">best_model</span><span class="ͼn">.</span><span>fit(</span><span class="ͼt">X_train_full</span><span>)</span><br><span class="ͼt">holdout_preds</span><span> </span><span class="ͼn">=</span><span> </span><span class="ͼt">best_model</span><span class="ͼn">.</span><span>predict(</span><span class="ͼt">X_holdout</span><span>)</span></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>
<p data-start="5770" data-end="5788">We evaluate using:</p>
<ul data-start="5790" data-end="5807">
<li data-start="5790" data-end="5796">
<p data-start="5792" data-end="5796">RMSE</p>
</li>
<li data-start="5797" data-end="5802">
<p data-start="5799" data-end="5802">MAE</p>
</li>
<li data-start="5803" data-end="5807">
<p data-start="5805" data-end="5807">R²</p>
</li>
</ul>
<p data-start="5809" data-end="5878">(As required in Phase 1 spec <span class="" data-state="closed"><span class="relative inline-flex items-center"><button class="ms-1 flex h-[25px] text-[10px] leading-[13px] rounded-xl corner-superellipse/1.1 items-center justify-center gap-1 px-2 relative text-token-text-secondary! hover:text-token-text-primary! hover:bg-token-bg-secondary dark:bg-token-main-surface-secondary dark:hover:bg-token-bg-secondary bg-[#f4f4f4] "><svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" aria-hidden="true" class="h-[16px] w-[16px] object-contain text-token-text-primary! flex-none icon-sm"><use href="/cdn/assets/sprites-core-m5oiq452.svg#554074" fill="currentColor"></use></svg><p class="not-prose mt-0! mb-0! flex-auto truncate">Project-Specifications</p></button></span></span>)</p>
<hr data-start="5880" data-end="5883">
<h2 data-start="5885" data-end="5917">Why Holdout Is Evaluated Once</h2>
<p data-start="5919" data-end="5927">Because:</p>
<ul data-start="5929" data-end="6044">
<li data-start="5929" data-end="5966">
<p data-start="5931" data-end="5966">It simulates unseen real-world data</p>
</li>
<li data-start="5967" data-end="6010">
<p data-start="5969" data-end="6010">Prevents overfitting to evaluation metric</p>
</li>
<li data-start="6011" data-end="6044">
<p data-start="6013" data-end="6044">Preserves statistical integrity</p>
</li>
</ul>
<hr data-start="6046" data-end="6049">
<h1 data-start="6051" data-end="6074">🧭 Feature Importance</h1>
<hr data-start="6076" data-end="6079">
<h2 data-start="6081" data-end="6107">Why Feature Importance?</h2>
<p data-start="6109" data-end="6196">RQ2 requires analysis of contributing features <span class="" data-state="closed"><span class="relative inline-flex items-center"><button class="ms-1 flex h-[25px] text-[10px] leading-[13px] rounded-xl corner-superellipse/1.1 items-center justify-center gap-1 px-2 relative text-token-text-secondary! hover:text-token-text-primary! hover:bg-token-bg-secondary dark:bg-token-main-surface-secondary dark:hover:bg-token-bg-secondary bg-[#f4f4f4] "><svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" aria-hidden="true" class="h-[16px] w-[16px] object-contain text-token-text-primary! flex-none icon-sm"><use href="/cdn/assets/sprites-core-m5oiq452.svg#554074" fill="currentColor"></use></svg><p class="not-prose mt-0! mb-0! flex-auto truncate">Project-Specifications</p></button></span></span>.</p>
<p data-start="6198" data-end="6205">We use:</p>
<ul data-start="6206" data-end="6283">
<li data-start="6206" data-end="6230">
<p data-start="6208" data-end="6230">Permutation importance</p>
</li>
<li data-start="6231" data-end="6283">
<p data-start="6233" data-end="6283">Group-level interpretation for correlated features</p>
</li>
</ul>
<p data-start="6285" data-end="6348">(As recommended in FAQ <span class="" data-state="closed"><span class="relative inline-flex items-center"><button class="ms-1 flex h-[25px] text-[10px] leading-[13px] rounded-xl corner-superellipse/1.1 items-center justify-center gap-1 px-2 relative text-token-text-secondary! hover:text-token-text-primary! hover:bg-token-bg-secondary dark:bg-token-main-surface-secondary dark:hover:bg-token-bg-secondary bg-[#f4f4f4] "><svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" aria-hidden="true" class="h-[16px] w-[16px] object-contain text-token-text-primary! flex-none icon-sm"><use href="/cdn/assets/sprites-core-m5oiq452.svg#554074" fill="currentColor"></use></svg><p class="not-prose mt-0! mb-0! flex-auto truncate">Project-FAQ</p></button></span></span>)</p>
<hr data-start="6350" data-end="6353">
<h2 data-start="6355" data-end="6389">🔢 Code: Permutation Importance</h2>
<pre class="overflow-visible! px-0!" data-start="6391" data-end="6506"><div class="relative w-full my-4"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border corner-superellipse/1.1 border-token-border-light bg-token-bg-elevated-secondary rounded-3xl"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="pointer-events-none absolute inset-x-px top-6 bottom-6"><div class="sticky z-1!"><div class="bg-token-bg-elevated-secondary sticky"></div></div></div><div class="corner-superellipse/1.1 rounded-3xl bg-token-bg-elevated-secondary"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼk ͼy"><div class="cm-scroller"><div class="cm-content q9tKkq_readonly"><span class="ͼt">result</span><span> </span><span class="ͼn">=</span><span> </span><span class="ͼt">permutation_importance</span><span>(</span><br><span>    </span><span class="ͼt">best_model</span><span>, </span><span class="ͼt">X_val</span><span>, </span><span class="ͼt">y_val</span><span>,</span><br><span>    </span><span class="ͼt">n_repeats</span><span class="ͼn">=</span><span class="ͼq">5</span><span>,</span><br><span>    </span><span class="ͼt">random_state</span><span class="ͼn">=</span><span class="ͼq">42</span><br><span>)</span></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>
<hr data-start="6508" data-end="6511">
<h2 data-start="6513" data-end="6530">Interpretation</h2>
<p data-start="6532" data-end="6557">We analyze importance at:</p>
<ul data-start="6559" data-end="6632">
<li data-start="6559" data-end="6583">
<p data-start="6561" data-end="6583">Temporal feature level</p>
</li>
<li data-start="6584" data-end="6608">
<p data-start="6586" data-end="6608">Distance feature level</p>
</li>
<li data-start="6609" data-end="6632">
<p data-start="6611" data-end="6632">Context feature level</p>
</li>
</ul>
<p data-start="6634" data-end="6677">Not single correlated columns in isolation.</p>
<hr data-start="6679" data-end="6682">
<h1 data-start="6684" data-end="6707">🧪 Hypothesis H1 Test</h1>
<hr data-start="6709" data-end="6712">
<h2 data-start="6714" data-end="6730">H1 Definition</h2>
<blockquote data-start="6732" data-end="6848">
<p data-start="6734" data-end="6848">A properly tuned neural network will outperform a classical baseline model <span class="" data-state="closed"><span class="relative inline-flex items-center"><button class="ms-1 flex h-[25px] text-[10px] leading-[13px] rounded-xl corner-superellipse/1.1 items-center justify-center gap-1 px-2 relative text-token-text-secondary! hover:text-token-text-primary! hover:bg-token-bg-secondary dark:bg-token-main-surface-secondary dark:hover:bg-token-bg-secondary bg-[#f4f4f4] "><svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" aria-hidden="true" class="h-[16px] w-[16px] object-contain text-token-text-primary! flex-none icon-sm"><use href="/cdn/assets/sprites-core-m5oiq452.svg#554074" fill="currentColor"></use></svg><p class="not-prose mt-0! mb-0! flex-auto truncate">Project-Specifications</p></button></span></span></p>
</blockquote>
<hr data-start="6850" data-end="6853">
<h2 data-start="6855" data-end="6885">What “Properly Tuned” Means</h2>
<p data-start="6887" data-end="6936">From FAQ <span class="" data-state="closed"><span class="relative inline-flex items-center"><button class="ms-1 flex h-[25px] text-[10px] leading-[13px] rounded-xl corner-superellipse/1.1 items-center justify-center gap-1 px-2 relative text-token-text-secondary! hover:text-token-text-primary! hover:bg-token-bg-secondary dark:bg-token-main-surface-secondary dark:hover:bg-token-bg-secondary bg-[#f4f4f4] "><svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" aria-hidden="true" class="h-[16px] w-[16px] object-contain text-token-text-primary! flex-none icon-sm"><use href="/cdn/assets/sprites-core-m5oiq452.svg#554074" fill="currentColor"></use></svg><p class="not-prose mt-0! mb-0! flex-auto truncate">Project-FAQ</p></button></span></span>:</p>
<ul data-start="6938" data-end="7035">
<li data-start="6938" data-end="6960">
<p data-start="6940" data-end="6960">Defined search space</p>
</li>
<li data-start="6961" data-end="6982">
<p data-start="6963" data-end="6982">Fixed tuning budget</p>
</li>
<li data-start="6983" data-end="7011">
<p data-start="6985" data-end="7011">Validation-based selection</p>
</li>
<li data-start="7012" data-end="7035">
<p data-start="7014" data-end="7035">One-time holdout test</p>
</li>
</ul>
<hr data-start="7037" data-end="7040">
<h2 data-start="7042" data-end="7058">Decision Rule</h2>
<p data-start="7060" data-end="7071">We compare:</p>
<ul data-start="7073" data-end="7094">
<li data-start="7073" data-end="7086">
<p data-start="7075" data-end="7086">Baseline R²</p>
</li>
<li data-start="7087" data-end="7094">
<p data-start="7089" data-end="7094">NN R²</p>
</li>
</ul>
<p data-start="7096" data-end="7099">If:</p>
<p data-start="7101" data-end="7144">NN R² &gt; Baseline R² (and gap is meaningful)</p>
<p data-start="7146" data-end="7160">→ H1 Supported</p>
<p data-start="7162" data-end="7172">Otherwise:</p>
<p data-start="7174" data-end="7192">→ H1 Not Supported</p>
<hr data-start="7194" data-end="7197">
<h1 data-start="7199" data-end="7225">🔁 Reproducibility Notes</h1>
<hr data-start="7227" data-end="7230">
<h2 data-start="7232" data-end="7259">Environment Requirements</h2>
<p data-start="7261" data-end="7295">All final experiments must run on:</p>
<ul data-start="7297" data-end="7344">
<li data-start="7297" data-end="7313">
<p data-start="7299" data-end="7313">NRP JupyterHub</p>
</li>
<li data-start="7314" data-end="7330">
<p data-start="7316" data-end="7330">PyTorch2 stack</p>
</li>
<li data-start="7331" data-end="7344">
<p data-start="7333" data-end="7344">Fixed seeds</p>
</li>
</ul>
<p data-start="7346" data-end="7428">(Required in project infrastructure rules <span class="" data-state="closed"><span class="relative inline-flex items-center"><button class="ms-1 flex h-[25px] text-[10px] leading-[13px] rounded-xl corner-superellipse/1.1 items-center justify-center gap-1 px-2 relative text-token-text-secondary! hover:text-token-text-primary! hover:bg-token-bg-secondary dark:bg-token-main-surface-secondary dark:hover:bg-token-bg-secondary bg-[#f4f4f4] "><svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" aria-hidden="true" class="h-[16px] w-[16px] object-contain text-token-text-primary! flex-none icon-sm"><use href="/cdn/assets/sprites-core-m5oiq452.svg#554074" fill="currentColor"></use></svg><p class="not-prose mt-0! mb-0! flex-auto truncate">Project-Specifications</p></button></span></span>)</p>
<hr data-start="7430" data-end="7433">
<h2 data-start="7435" data-end="7462">Reproducibility Measures</h2>
<ul data-start="7464" data-end="7612">
<li data-start="7464" data-end="7484">
<p data-start="7466" data-end="7484">Fixed random seeds</p>
</li>
<li data-start="7485" data-end="7516">
<p data-start="7487" data-end="7516">End-to-end notebook execution</p>
</li>
<li data-start="7517" data-end="7541">
<p data-start="7519" data-end="7541">No manual intervention</p>
</li>
<li data-start="7542" data-end="7575">
<p data-start="7544" data-end="7575">environment_summary.md included</p>
</li>
<li data-start="7576" data-end="7612">
<p data-start="7578" data-end="7612">Holdout untouched until final step</p>
</li>
</ul>
<hr data-start="7614" data-end="7617">
<h1 data-start="7619" data-end="7671">🔄 Flowchart Integration (Add After Iran Finishes)</h1>
<p data-start="7673" data-end="7703">At the top of Phase 1 section:</p>
<pre class="overflow-visible! px-0!" data-start="7705" data-end="7744"><div class="relative w-full my-4"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border corner-superellipse/1.1 border-token-border-light bg-token-bg-elevated-secondary rounded-3xl"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="pointer-events-none absolute inset-x-px top-6 bottom-6"><div class="sticky z-1!"><div class="bg-token-bg-elevated-secondary sticky"></div></div></div><div class="corner-superellipse/1.1 rounded-3xl bg-token-bg-elevated-secondary"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼk ͼy"><div class="cm-scroller"><div class="cm-content q9tKkq_readonly"><span>[Insert Phase 1 Flowchart Here]</span></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>
<hr data-start="7746" data-end="7749">
<h2 data-start="7751" data-end="7790">How This Flowchart Maps to Our Steps</h2>
<div class="TyagGW_tableContainer"><div tabindex="-1" class="group TyagGW_tableWrapper flex flex-col-reverse w-fit">
Flowchart Block | Lab Section
-- | --
Data Load | Dataset & Splitting
Baseline | Classical Baseline
NN Design | Neural Network Architecture
Tuning | Hyperparameter Tuning
Final Test | Final Evaluation
Interpretation | Feature Importance + H1

</div></div><!--EndFragment-->
</body>
</html>