
## 🌿 What Is an Evolutionary Algorithm?

An **Evolutionary** Algorithm (EA) is an optimization method inspired by natural evolution.

Instead of directly solving a problem using formulas, EA:

* **Generates many candidate solutions**

* **Evaluates how “fit” each solution is**

* **Keeps the best ones**

* **Introduces variation**

* **Repeats the process over generations**

Over time, the population improves — just like biological evolution.

## 🐾 Natural Selection Analogy

In nature:

* **Organisms vary slightly**

* **The fittest survive**

* **Traits are passed on**

* **Random mutations introduce diversity**

In EA:

* **Solutions vary slightly**

* **High-performing solutions survive**

* **Good traits are combined**

* **Random mutations explore new possibilities**

Evolutionary pressure drives improvement.

## 🧪 Key Concepts in Evolutionary Algorithms
### 1️⃣ Population

A **population** is a collection of candidate solutions.

In our project, a candidate solution might represent:

* **A specific neural network architecture**

* **A set of hyperparameters**

* **A selected subset of features**

Instead of testing one configuration, EA tests many at once.

### 2️⃣ Fitness Function

The fitness function measures how good a solution is.

In this project, fitness is based on:

* **R²**

* **RMSE**

* **MAE**

(Validation set only — never the holdout set.)

The better the validation performance, the higher the fitness.

This aligns with the Phase 2 research question:

> Can EA improve neural network performance through optimization?


### 3️⃣ Selection

Selection chooses the strongest individuals to survive.

Common strategies:

* **Tournament selection**

* **Rank-based selection**

* **Proportional selection**

Only high-performing solutions contribute to the next generation.

### 4️⃣ Crossover

Crossover combines parts of two strong solutions.

Example:

Parent A:

* **Learning rate = 0.001**

* **Dropout = 0.3**

Parent B:

* **Learning rate = 0.01**

* **Dropout = 0.1**

Child:

* **Learning rate = 0.001**

* **Dropout = 0.1**

Crossover mixes good traits.

### 5️⃣ Mutation

Mutation introduces random variation.

Example:

* **Slightly increase learning rate**

* **Add one hidden layer**

* **Change weight decay**

Mutation prevents stagnation and helps explore new regions of the search space.

6️⃣ Generations

The algorithm repeats:

Evaluate → Select → Crossover → Mutate

for a fixed number of generations.

The Project Specification requires a fixed computational budget (e.g., fixed population size × generations).

This ensures fairness across teams.

## ⚙ Why Use EA to Optimize Neural Networks?

The Tech FAQ explains why EA is appropriate:

* **Works with mixed discrete + continuous variables**

* **Can optimize architecture + hyperparameters together**

* **Does not require gradient information**

* **Aligns with Computational Intelligence theme**

Unlike grid search, EA:

* **Scales better to large search spaces**

* **Can explore complex combinations**

## ⚠ Overfitting Risk in EA

EA can overfit the validation set if not handled carefully.

To prevent this:

* **Fitness is computed on validation only**

* **Holdout set remains untouched**

* **Final model evaluated once on holdout**

This preserves methodological integrity.

## 📈 Trade-Off: Accuracy vs Compute Cost

EA typically:

✔ Improves performance
❌ Requires more computation

This trade-off is central to:

RQ5: Accuracy vs Optimization Cost 

We report:

* **Final accuracy**

* **Total runtime**

* **Number of evaluations**

## 🧠 When Is EA Most Useful?

* **EA is especially helpful when:**

* **The search space is large**

* **Gradients are unavailable**

* **Architecture decisions matter**

* **Feature subsets need optimization**

In this project, EA represents the optimization pillar of Computational Intelligence.