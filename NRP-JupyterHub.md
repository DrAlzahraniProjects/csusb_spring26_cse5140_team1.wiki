<html>
<body>
<!--StartFragment--><h1 data-start="132" data-end="196">🚀 NRP JupyterHub – Our High-Performance Computing Environment</h1>
<p data-start="198" data-end="346">Welcome! 🎉<br data-start="209" data-end="212">
This page explains <strong data-start="231" data-end="249">NRP JupyterHub</strong>, the official High-Performance Computing (HPC) platform we are required to use for this project.</p>
<p data-start="348" data-end="454">If you’ve never used an HPC platform before — don’t worry! We’ll explain everything clearly and simply. 😊</p>
<hr data-start="456" data-end="459">
<h1 data-start="461" data-end="489">🧠 What Is NRP JupyterHub?</h1>
<p data-start="491" data-end="541"><strong data-start="491" data-end="498">NRP</strong> stands for <strong data-start="510" data-end="540">National Research Platform</strong>.</p>
<p data-start="543" data-end="632">NRP JupyterHub is a cloud-based computing system that allows students and researchers to:</p>
<ul data-start="634" data-end="829">
<li data-start="634" data-end="677">
<p data-start="636" data-end="677">💻 Run code on powerful remote machines</p>
</li>
<li data-start="678" data-end="720">
<p data-start="680" data-end="720">⚡ Access GPUs and large memory systems</p>
</li>
<li data-start="721" data-end="777">
<p data-start="723" data-end="777">📒 Use Jupyter Notebooks in a controlled environment</p>
</li>
<li data-start="778" data-end="829">
<p data-start="780" data-end="829">🔁 Ensure experiments are reproducible and fair</p>
</li>
</ul>
<p data-start="831" data-end="978">Instead of running experiments on personal laptops (which all have different hardware), we run everything on <strong data-start="940" data-end="977">the same standardized environment</strong>.</p>
<p data-start="980" data-end="993">This ensures:</p>
<ul data-start="995" data-end="1096">
<li data-start="995" data-end="1028">
<p data-start="997" data-end="1028">Fair comparison between teams</p>
</li>
<li data-start="1029" data-end="1067">
<p data-start="1031" data-end="1067">Consistent performance measurement</p>
</li>
<li data-start="1068" data-end="1096">
<p data-start="1070" data-end="1096">Reliable reproducibility</p>
</li>
</ul>
<hr data-start="1098" data-end="1101">
<h1 data-start="1103" data-end="1139">🎯 Why Are We Required to Use NRP?</h1>
<p data-start="1141" data-end="1189">According to the official Project Specification:</p>
<ul data-start="1191" data-end="1423">
<li data-start="1191" data-end="1269">
<p data-start="1193" data-end="1269">All project phases <strong data-start="1212" data-end="1269">must be implemented and executed using NRP JupyterHub</strong></p>
</li>
<li data-start="1270" data-end="1308">
<p data-start="1272" data-end="1308">All final results must come from NRP</p>
</li>
<li data-start="1309" data-end="1359">
<p data-start="1311" data-end="1359">All teams use the <strong data-start="1329" data-end="1359">same compute configuration</strong></p>
</li>
<li data-start="1360" data-end="1423">
<p data-start="1362" data-end="1423">Notebooks must run <strong data-start="1381" data-end="1423">end-to-end without manual intervention</strong></p>
</li>
</ul>
<p data-start="1425" data-end="1530">The syllabus also emphasizes using <strong data-start="1460" data-end="1489">HPC platforms such as NRP</strong> as part of the course learning outcomes.</p>
<p data-start="1532" data-end="1545">This ensures:</p>
<p data-start="1547" data-end="1617">✔️ Fairness<br data-start="1558" data-end="1561">
✔️ Standardization<br data-start="1579" data-end="1582">
✔️ Professional research practice</p>
<hr data-start="1619" data-end="1622">
<h1 data-start="1624" data-end="1649">🖥️ What Is JupyterHub?</h1>
<p data-start="1651" data-end="1706">JupyterHub is a multi-user version of Jupyter Notebook.</p>
<p data-start="1708" data-end="1725">Think of it like:</p>
<p data-start="1727" data-end="1817">📒 Google Docs — but for coding<br data-start="1758" data-end="1761">
🌐 Running in the cloud<br data-start="1784" data-end="1787">
🔒 Managed by the instructor</p>
<p data-start="1819" data-end="1850">It allows multiple students to:</p>
<ul data-start="1852" data-end="1956">
<li data-start="1852" data-end="1883">
<p data-start="1854" data-end="1883">Log into their own accounts</p>
</li>
<li data-start="1884" data-end="1918">
<p data-start="1886" data-end="1918">Launch the same software image</p>
</li>
<li data-start="1919" data-end="1956">
<p data-start="1921" data-end="1956">Run Python notebooks in a browser</p>
</li>
</ul>
<hr data-start="1958" data-end="1961">
<h1 data-start="1963" data-end="1995">⚙️ What Environment Do We Use?</h1>
<p data-start="1997" data-end="2020">We are required to use:</p>
<blockquote data-start="2022" data-end="2047">
<p data-start="2024" data-end="2047"><strong data-start="2024" data-end="2047">NRP Stack: PyTorch2</strong></p>
</blockquote>
<p data-start="2049" data-end="2075">This environment includes:</p>
<ul data-start="2077" data-end="2202">
<li data-start="2077" data-end="2087">
<p data-start="2079" data-end="2087">Python</p>
</li>
<li data-start="2088" data-end="2099">
<p data-start="2090" data-end="2099">PyTorch</p>
</li>
<li data-start="2100" data-end="2134">
<p data-start="2102" data-end="2134">Scientific computing libraries</p>
</li>
<li data-start="2135" data-end="2163">
<p data-start="2137" data-end="2163">GPU support (if enabled)</p>
</li>
<li data-start="2164" data-end="2202">
<p data-start="2166" data-end="2202">Pre-configured system dependencies</p>
</li>
</ul>
<p data-start="2204" data-end="2244">Docker is <strong data-start="2214" data-end="2226">not used</strong> for this project.</p>
<hr data-start="2246" data-end="2249">
<h1 data-start="2251" data-end="2284">🧭 Step-by-Step: How We Use NRP</h1>
<h2 data-start="2286" data-end="2306">🔐 Step 1: Log In</h2>
<ol data-start="2308" data-end="2407">
<li data-start="2308" data-end="2327">
<p data-start="2311" data-end="2327">Go to <strong data-start="2317" data-end="2327">NRP.ai</strong></p>
</li>
<li data-start="2328" data-end="2375">
<p data-start="2331" data-end="2375">Log in using your instructor-managed account</p>
</li>
<li data-start="2376" data-end="2407">
<p data-start="2379" data-end="2407">Select the correct namespace</p>
</li>
</ol>
<hr data-start="2409" data-end="2412">
<h2 data-start="2414" data-end="2451">🚀 Step 2: Launch Jupyter Notebook</h2>
<ol data-start="2453" data-end="2557">
<li data-start="2453" data-end="2485">
<p data-start="2456" data-end="2485">Select the <strong data-start="2467" data-end="2485">PyTorch2 image</strong></p>
</li>
<li data-start="2486" data-end="2515">
<p data-start="2489" data-end="2515">Start a new Jupyter server</p>
</li>
<li data-start="2516" data-end="2557">
<p data-start="2519" data-end="2557">Wait for the environment to initialize</p>
</li>
</ol>
<hr data-start="2559" data-end="2562">
<h2 data-start="2564" data-end="2598">💻 Step 3: Clone Our Repository</h2>
<p data-start="2600" data-end="2646">Open a <strong data-start="2607" data-end="2619">Terminal</strong> inside JupyterLab and run:</p>
<pre class="overflow-visible! px-0!" data-start="2648" data-end="2794"><div class="relative w-full my-4"><div class=""><div class="relative"><div class="h-full min-h-0 min-w-0"><div class="h-full min-h-0 min-w-0"><div class="border corner-superellipse/1.1 border-token-border-light bg-token-bg-elevated-secondary rounded-3xl"><div class="pointer-events-none absolute inset-x-4 top-12 bottom-4"><div class="pointer-events-none sticky z-40 shrink-0 z-1!"><div class="sticky bg-token-border-light"></div></div></div><div class="pointer-events-none absolute inset-x-px top-6 bottom-6"><div class="sticky z-1!"><div class="bg-token-bg-elevated-secondary sticky"></div></div></div><div class="corner-superellipse/1.1 rounded-3xl bg-token-bg-elevated-secondary"><div class="relative z-0 flex max-w-full"><div id="code-block-viewer" dir="ltr" class="q9tKkq_viewer cm-editor z-10 light:cm-light dark:cm-light flex h-full w-full flex-col items-stretch ͼd ͼr"><div class="cm-scroller"><div class="cm-content q9tKkq_readonly"><span class="ͼl">git</span><span> clone https://github.com/DrAlzahraniProjects/csusb_spring26_cse5140_team1.git</span><br><span class="ͼl">cd</span><span> csusb_spring26_cse5140_team1</span><br><span class="ͼl">git</span><span> pull origin main</span></div></div></div></div></div></div></div></div><div class=""><div class=""></div></div></div></div></div></pre>
<p data-start="2796" data-end="2832">Cloning directly inside NRP ensures:</p>
<ul data-start="2834" data-end="2912">
<li data-start="2834" data-end="2856">
<p data-start="2836" data-end="2856">Correct file paths</p>
</li>
<li data-start="2857" data-end="2887">
<p data-start="2859" data-end="2887">Proper directory structure</p>
</li>
<li data-start="2888" data-end="2912">
<p data-start="2890" data-end="2912">No upload corruption</p>
</li>
</ul>
<hr data-start="2914" data-end="2917">
<h2 data-start="2919" data-end="2957">▶️ Step 4: Run Notebooks End-to-End</h2>
<p data-start="2959" data-end="2964">Open:</p>
<ul data-start="2966" data-end="3059">
<li data-start="2966" data-end="2987">
<p data-start="2968" data-end="2987"><code data-start="2968" data-end="2987">NN_Analysis.ipynb</code></p>
</li>
<li data-start="2988" data-end="3013">
<p data-start="2990" data-end="3013"><code data-start="2990" data-end="3013">EA_Optimization.ipynb</code></p>
</li>
<li data-start="3014" data-end="3032">
<p data-start="3016" data-end="3032"><code data-start="3016" data-end="3032">FS_Model.ipynb</code></p>
</li>
<li data-start="3033" data-end="3059">
<p data-start="3035" data-end="3059"><code data-start="3035" data-end="3059">Final_Comparison.ipynb</code></p>
</li>
</ul>
<p data-start="3061" data-end="3067">Click:</p>
<blockquote data-start="3069" data-end="3094">
<p data-start="3071" data-end="3094"><strong data-start="3071" data-end="3094">Run → Run All Cells</strong></p>
</blockquote>
<p data-start="3096" data-end="3123">The notebooks must execute:</p>
<ul data-start="3125" data-end="3205">
<li data-start="3125" data-end="3143">
<p data-start="3127" data-end="3143">Without errors</p>
</li>
<li data-start="3144" data-end="3169">
<p data-start="3146" data-end="3169">Without manual tuning</p>
</li>
<li data-start="3170" data-end="3205">
<p data-start="3172" data-end="3205">Without interactive adjustments</p>
</li>
</ul>
<p data-start="3207" data-end="3236">This is required for grading.</p>
<hr data-start="3238" data-end="3241">
<h1 data-start="3243" data-end="3272">🔁 What Is Reproducibility?</h1>
<p data-start="3274" data-end="3296">Reproducibility means:</p>
<blockquote data-start="3298" data-end="3353">
<p data-start="3300" data-end="3353">Anyone can run our notebook and get the same results.</p>
</blockquote>
<p data-start="3355" data-end="3374">To ensure this, we:</p>
<ul data-start="3376" data-end="3522">
<li data-start="3376" data-end="3396">
<p data-start="3378" data-end="3396">Fix random seeds</p>
</li>
<li data-start="3397" data-end="3427">
<p data-start="3399" data-end="3427">Use consistent data splits</p>
</li>
<li data-start="3428" data-end="3484">
<p data-start="3430" data-end="3484">Document the environment in <code data-start="3458" data-end="3482">environment_summary.md</code></p>
</li>
<li data-start="3485" data-end="3522">
<p data-start="3487" data-end="3522">Run final experiments only on NRP</p>
</li>
</ul>
<hr data-start="3524" data-end="3527">
<h1 data-start="3529" data-end="3559">⚠️ Sources of Nondeterminism</h1>
<p data-start="3561" data-end="3618">Even with fixed seeds, small variations can occur due to:</p>
<ul data-start="3620" data-end="3704">
<li data-start="3620" data-end="3650">
<p data-start="3622" data-end="3650">GPU kernel execution order</p>
</li>
<li data-start="3651" data-end="3675">
<p data-start="3653" data-end="3675">Parallel computation</p>
</li>
<li data-start="3676" data-end="3704">
<p data-start="3678" data-end="3704">Floating-point precision</p>
</li>
</ul>
<p data-start="3706" data-end="3772">These are normal in machine learning systems and are minimized by:</p>
<ul data-start="3774" data-end="3866">
<li data-start="3774" data-end="3789">
<p data-start="3776" data-end="3789">Fixed seeds</p>
</li>
<li data-start="3790" data-end="3821">
<p data-start="3792" data-end="3821">Stable architecture choices</p>
</li>
<li data-start="3822" data-end="3866">
<p data-start="3824" data-end="3866">Reporting average results when necessary</p>
</li>
</ul>
<hr data-start="3868" data-end="3871">
<h1 data-start="3873" data-end="3909">📊 Why HPC Matters for Our Project</h1>
<p data-start="3911" data-end="3932">Our project includes:</p>
<ul data-start="3934" data-end="4071">
<li data-start="3934" data-end="3953">
<p data-start="3936" data-end="3953">Neural Networks</p>
</li>
<li data-start="3954" data-end="4004">
<p data-start="3956" data-end="4004">Evolutionary Algorithms (multiple generations)</p>
</li>
<li data-start="4005" data-end="4039">
<p data-start="4007" data-end="4039">Large dataset (1 million rows)</p>
</li>
<li data-start="4040" data-end="4071">
<p data-start="4042" data-end="4071">Feature importance analysis</p>
</li>
</ul>
<p data-start="4073" data-end="4100">Running this locally would:</p>
<ul data-start="4102" data-end="4168">
<li data-start="4102" data-end="4113">
<p data-start="4104" data-end="4113">Be slow</p>
</li>
<li data-start="4114" data-end="4138">
<p data-start="4116" data-end="4138">Vary across students</p>
</li>
<li data-start="4139" data-end="4168">
<p data-start="4141" data-end="4168">Create unfair comparisons</p>
</li>
</ul>
<p data-start="4170" data-end="4182">NRP ensures:</p>
<p data-start="4184" data-end="4268">⚡ Consistent compute<br data-start="4204" data-end="4207">
🧪 Scientific fairness<br data-start="4229" data-end="4232">
📈 Professional research standards</p>
<hr data-start="4270" data-end="4273">
<h1 data-start="4275" data-end="4318">🔎 How NRP Connects to Our Project Phases</h1>
<div class="TyagGW_tableContainer"><div tabindex="-1" class="group TyagGW_tableWrapper flex flex-col-reverse w-fit">
Phase | Why NRP Is Important
-- | --
Phase 1 – Neural Networks | Ensures fair GPU training comparison
Phase 2 – Evolutionary Algorithms | Controls compute budget across teams
Phase 3 – Fuzzy Systems | Standardizes runtime measurement
Final Comparison | Ensures all results originate from identical hardware

</div></div>
<hr data-start="4673" data-end="4676">
<h1 data-start="4678" data-end="4693">🏁 Conclusion</h1>
<p data-start="4695" data-end="4748">NRP JupyterHub is more than just a place to run code.</p>
<p data-start="4750" data-end="4761">It ensures:</p>
<ul data-start="4763" data-end="4931">
<li data-start="4763" data-end="4809">
<p data-start="4765" data-end="4809">Fair competition between Team 1 and Team 2</p>
</li>
<li data-start="4810" data-end="4847">
<p data-start="4812" data-end="4847">Reliable and reproducible results</p>
</li>
<li data-start="4848" data-end="4888">
<p data-start="4850" data-end="4888">Professional computational standards</p>
</li>
<li data-start="4889" data-end="4931">
<p data-start="4891" data-end="4931">Alignment with the course requirements</p>
</li>
</ul>
<p data-start="4933" data-end="4980">Using NRP correctly is part of our grade under:</p>
<blockquote data-start="4982" data-end="5021">
<p data-start="4984" data-end="5021">Reproducibility &amp; Documentation (20%)</p></blockquote><!--EndFragment-->
</body>
</html>