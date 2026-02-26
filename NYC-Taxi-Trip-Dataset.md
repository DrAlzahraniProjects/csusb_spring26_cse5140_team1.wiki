<html>
<body>
<!--StartFragment--><h1 data-start="251" data-end="286">🚕 NYC Taxi Trip Duration Dataset</h1>
<p data-start="288" data-end="389">Welcome! 🎉<br data-start="299" data-end="302">
This page explains the dataset used in <strong data-start="341" data-end="388">Team 1’s Computational Intelligence Project</strong>.</p>
<p data-start="391" data-end="522">If you’ve never worked with real-world transportation data before — don’t worry! We’ll break everything down clearly and simply. 😊</p>
<hr data-start="524" data-end="527">
<h1 data-start="529" data-end="555">🧠 What Is This Dataset?</h1>
<p data-start="557" data-end="651">The <strong data-start="561" data-end="595">NYC Taxi Trip Duration Dataset</strong> contains information about taxi rides in New York City.</p>
<p data-start="653" data-end="720">Each row represents <strong data-start="673" data-end="690">one taxi trip</strong> and includes details such as:</p>
<ul data-start="722" data-end="818">
<li data-start="722" data-end="741">
<p data-start="724" data-end="741">Pickup location</p>
</li>
<li data-start="742" data-end="762">
<p data-start="744" data-end="762">Dropoff location</p>
</li>
<li data-start="763" data-end="780">
<p data-start="765" data-end="780">Date and time</p>
</li>
<li data-start="781" data-end="800">
<p data-start="783" data-end="800">Passenger count</p>
</li>
<li data-start="801" data-end="818">
<p data-start="803" data-end="818">Trip duration</p>
</li>
</ul>
<p data-start="820" data-end="920">Our task is to use Computational Intelligence methods to <strong data-start="877" data-end="919">predict how long a taxi trip will take</strong>.</p>
<hr data-start="922" data-end="925">
<h1 data-start="927" data-end="955">🎯 What Are We Predicting?</h1>
<h3 data-start="957" data-end="980">🎯 Target Variable:</h3>
<blockquote data-start="981" data-end="1011">
<p data-start="983" data-end="1011"><code data-start="983" data-end="998">trip_duration</code> (in seconds)</p>
</blockquote>
<p data-start="1013" data-end="1055">This is a <strong data-start="1023" data-end="1045">regression problem</strong>, meaning:</p>
<ul data-start="1057" data-end="1189">
<li data-start="1057" data-end="1104">
<p data-start="1059" data-end="1104">We are predicting a continuous numeric value.</p>
</li>
<li data-start="1105" data-end="1147">
<p data-start="1107" data-end="1147">Not categories (like “short” or “long”).</p>
</li>
<li data-start="1148" data-end="1189">
<p data-start="1150" data-end="1189">Not classes (like “late” or “on time”).</p>
</li>
</ul>
<p data-start="1191" data-end="1260">Instead, we predict the <strong data-start="1215" data-end="1242">exact number of seconds</strong> a trip will take.</p>
<hr data-start="1262" data-end="1265">
<h1 data-start="1267" data-end="1304">📊 Why Is This Problem Interesting?</h1>
<p data-start="1306" data-end="1384">Taxi trip duration prediction is important in real-world applications such as:</p>
<ul data-start="1386" data-end="1519">
<li data-start="1386" data-end="1409">
<p data-start="1388" data-end="1409">🚦 Traffic planning</p>
</li>
<li data-start="1410" data-end="1435">
<p data-start="1412" data-end="1435">📍 Route optimization</p>
</li>
<li data-start="1436" data-end="1458">
<p data-start="1438" data-end="1458">💰 Dynamic pricing</p>
</li>
<li data-start="1459" data-end="1487">
<p data-start="1461" data-end="1487">🚕 Ride-sharing services</p>
</li>
<li data-start="1488" data-end="1519">
<p data-start="1490" data-end="1519">🗺️ Urban mobility analysis</p>
</li>
</ul>
<p data-start="1521" data-end="1551">Accurate predictions can help:</p>
<ul data-start="1553" data-end="1642">
<li data-start="1553" data-end="1574">
<p data-start="1555" data-end="1574">Reduce congestion</p>
</li>
<li data-start="1575" data-end="1604">
<p data-start="1577" data-end="1604">Improve driver efficiency</p>
</li>
<li data-start="1605" data-end="1642">
<p data-start="1607" data-end="1642">Provide better customer estimates</p>
</li>
</ul>
<hr data-start="1644" data-end="1647">
<h1 data-start="1649" data-end="1694">📦 What Information Does Each Trip Contain?</h1>
<p data-start="1696" data-end="1731">Each row includes features such as:</p>
<h3 data-start="1733" data-end="1757">🕒 Temporal Features</h3>
<ul data-start="1758" data-end="1827">
<li data-start="1758" data-end="1771">
<p data-start="1760" data-end="1771">Pickup date</p>
</li>
<li data-start="1772" data-end="1785">
<p data-start="1774" data-end="1785">Pickup hour</p>
</li>
<li data-start="1786" data-end="1799">
<p data-start="1788" data-end="1799">Day of week</p>
</li>
<li data-start="1800" data-end="1807">
<p data-start="1802" data-end="1807">Month</p>
</li>
<li data-start="1808" data-end="1827">
<p data-start="1810" data-end="1827">Weekend indicator</p>
</li>
</ul>
<p data-start="1829" data-end="1888">These help capture traffic patterns and rush-hour behavior.</p>
<hr data-start="1890" data-end="1893">
<h3 data-start="1895" data-end="1918">📍 Spatial Features</h3>
<ul data-start="1919" data-end="2044">
<li data-start="1919" data-end="1948">
<p data-start="1921" data-end="1948">Pickup latitude &amp; longitude</p>
</li>
<li data-start="1949" data-end="1979">
<p data-start="1951" data-end="1979">Dropoff latitude &amp; longitude</p>
</li>
<li data-start="1980" data-end="2044">
<p data-start="1982" data-end="2044">Distance between pickup and dropoff (e.g., Haversine distance)</p>
</li>
</ul>
<p data-start="2046" data-end="2092">These help estimate how far the taxi traveled.</p>
<hr data-start="2094" data-end="2097">
<h3 data-start="2099" data-end="2127">👥 Trip Context Features</h3>
<ul data-start="2128" data-end="2145">
<li data-start="2128" data-end="2145">
<p data-start="2130" data-end="2145">Passenger count</p>
</li>
</ul>
<p data-start="2147" data-end="2197">These may influence travel speed or route choices.</p>
<hr data-start="2199" data-end="2202">
<h1 data-start="2204" data-end="2232">📏 How Big Is the Dataset?</h1>
<p data-start="2234" data-end="2294">To ensure fairness between teams, the project rules require:</p>
<ul data-start="2296" data-end="2431">
<li data-start="2296" data-end="2335">
<p data-start="2298" data-end="2335">Use only the <strong data-start="2311" data-end="2335">first 1,000,000 rows</strong></p>
</li>
<li data-start="2336" data-end="2383">
<p data-start="2338" data-end="2383">Shuffle the data with a <strong data-start="2362" data-end="2383">fixed random seed</strong></p>
</li>
<li data-start="2384" data-end="2431">
<p data-start="2386" data-end="2431">Apply consistent train/validation/test splits</p>
</li>
</ul>
<p data-start="2433" data-end="2488">This ensures a fair comparison across teams and phases.</p>
<hr data-start="2490" data-end="2493">
<h1 data-start="2495" data-end="2521">🔀 How We Split the Data</h1>
<p data-start="2523" data-end="2608">To prevent overfitting and ensure scientific rigor, we follow a strict data protocol:</p>
<ol data-start="2610" data-end="2781">
<li data-start="2610" data-end="2642">
<p data-start="2613" data-end="2642">Load the first 1,000,000 rows</p>
</li>
<li data-start="2643" data-end="2679">
<p data-start="2646" data-end="2679">Shuffle using a fixed random seed</p>
</li>
<li data-start="2680" data-end="2721">
<p data-start="2683" data-end="2721">Reserve <strong data-start="2691" data-end="2721">50% as a final holdout set</strong></p>
</li>
<li data-start="2722" data-end="2781">
<p data-start="2725" data-end="2751">Use the remaining 50% for:</p>
<ul data-start="2755" data-end="2781">
<li data-start="2755" data-end="2765">
<p data-start="2757" data-end="2765">Training</p>
</li>
<li data-start="2769" data-end="2781">
<p data-start="2771" data-end="2781">Validation</p>
</li>
</ul>
</li>
</ol>
<p data-start="2783" data-end="2834">The holdout set is <strong data-start="2802" data-end="2833">never touched during tuning</strong>.</p>
<p data-start="2836" data-end="2878">It is used only once for final evaluation.</p>
<hr data-start="2880" data-end="2883">
<h1 data-start="2885" data-end="2920">📉 How Do We Measure Performance?</h1>
<p data-start="2922" data-end="2965">Since this is a regression problem, we use:</p>
<ul data-start="2967" data-end="3075">
<li data-start="2967" data-end="3003">
<p data-start="2969" data-end="3003"><strong data-start="2969" data-end="2977">RMSE</strong> (Root Mean Squared Error)</p>
</li>
<li data-start="3004" data-end="3035">
<p data-start="3006" data-end="3035"><strong data-start="3006" data-end="3013">MAE</strong> (Mean Absolute Error)</p>
</li>
<li data-start="3036" data-end="3075">
<p data-start="3038" data-end="3075"><strong data-start="3038" data-end="3044">R²</strong> (Coefficient of Determination)</p>
</li>
</ul>
<p data-start="3077" data-end="3128">In the final cross-method comparison phase, we use:</p>
<ul data-start="3130" data-end="3182">
<li data-start="3130" data-end="3138">
<p data-start="3132" data-end="3138"><strong data-start="3132" data-end="3138">R²</strong></p>
</li>
<li data-start="3139" data-end="3182">
<p data-start="3141" data-end="3182"><strong data-start="3141" data-end="3149">MAPE</strong> (Mean Absolute Percentage Error)</p>
</li>
</ul>
<p data-start="3184" data-end="3238">These allow normalized comparison and fair evaluation.</p>
<hr data-start="3240" data-end="3243">
<h1 data-start="3245" data-end="3310">🧩 Why Is This Dataset Suitable for Computational Intelligence?</h1>
<p data-start="3312" data-end="3348">This dataset is ideal for comparing:</p>
<div class="TyagGW_tableContainer"><div tabindex="-1" class="group TyagGW_tableWrapper flex flex-col-reverse w-fit">
Method | Why It Fits
-- | --
Neural Networks | Can model nonlinear relationships between time, distance, and traffic
Evolutionary Algorithms | Can optimize neural network hyperparameters and feature subsets
Fuzzy Systems | Can create interpretable rule-based models for traffic behavior

</div></div>
<hr data-start="4568" data-end="4571">
<h1 data-start="4573" data-end="4588">🏁 Conclusion</h1>
<p data-start="4590" data-end="4634">The NYC Taxi Trip Duration dataset gives us:</p>
<ul data-start="4636" data-end="4790">
<li data-start="4636" data-end="4668">
<p data-start="4638" data-end="4668">A real-world prediction task</p>
</li>
<li data-start="4669" data-end="4699">
<p data-start="4671" data-end="4699">A large structured dataset</p>
</li>
<li data-start="4700" data-end="4737">
<p data-start="4702" data-end="4737">A meaningful regression challenge</p>
</li>
<li data-start="4738" data-end="4790">
<p data-start="4740" data-end="4790">A strong foundation for comparing NN, EA, and FS</p>
</li>
</ul>
<p data-start="4792" data-end="4816">It allows us to explore:</p>
<ul data-start="4818" data-end="4902">
<li data-start="4818" data-end="4846">
<p data-start="4820" data-end="4846">Accuracy vs compute cost</p>
</li>
<li data-start="4847" data-end="4870">
<p data-start="4849" data-end="4870">Optimization impact</p>
</li>
<li data-start="4871" data-end="4902">
<p data-start="4873" data-end="4902">Interpretability trade-offs</p>
</li>
</ul>
<p data-start="4904" data-end="4983">This dataset is the backbone of Team 1’s Computational Intelligence project. 🚀</p><!--EndFragment-->
</body>
</html>