<h1 class="text-text-100 mt-3 -mb-1 text-[1.375rem] font-bold">🔥 <strong>PyTorch: The Deep Learning Framework</strong> 🔥</h1>
<p class="font-claude-response-body break-words whitespace-normal leading-[1.7]">Welcome! 🎉 This page explains <strong>PyTorch</strong>, the deep learning framework we use in <strong>Phase 1</strong> of our project to build and train neural networks. Don't worry if you've never used it before—we'll explain everything in simple terms! 😊</p>
<hr class="border-border-200 border-t-0.5 my-3 mx-1.5">
<h2 class="text-text-100 mt-3 -mb-1 text-[1.125rem] font-bold">🤔 <strong>What Is PyTorch?</strong></h2>
<p class="font-claude-response-body break-words whitespace-normal leading-[1.7]"><strong>PyTorch</strong> is an open-source machine learning framework developed by <strong>Meta (Facebook) AI Research</strong>. It's one of the most popular tools in the world for building and training neural networks. 🧠</p>
<p class="font-claude-response-body break-words whitespace-normal leading-[1.7]">Think of PyTorch as a <strong>toolbox for AI engineers</strong> 🧰:</p>
<ul class="[li_&amp;]:mb-0 [li_&amp;]:mt-1 [li_&amp;]:gap-1 [&amp;:not(:last-child)_ul]:pb-1 [&amp;:not(:last-child)_ol]:pb-1 list-disc flex flex-col gap-1 pl-8 mb-3">
<li class="whitespace-normal break-words pl-2">🧱 It gives you <strong>ready-made building blocks</strong> for creating neural networks.</li>
<li class="whitespace-normal break-words pl-2">🧮 It handles all the <strong>complex math</strong> (calculus and linear algebra) behind the scenes.</li>
<li class="whitespace-normal break-words pl-2">🔬 It lets you <strong>focus on designing and experimenting</strong> with models instead of writing everything from scratch.</li>
</ul>
<p class="font-claude-response-body break-words whitespace-normal leading-[1.7]">PyTorch is widely used in both <strong>academic research</strong> and <strong>industry</strong>, making it a great choice for our project! 🚀</p>
<hr class="border-border-200 border-t-0.5 my-3 mx-1.5">
<h2 class="text-text-100 mt-3 -mb-1 text-[1.125rem] font-bold">🧱 <strong>What Is a Tensor?</strong></h2>
<p class="font-claude-response-body break-words whitespace-normal leading-[1.7]">A <strong>tensor</strong> is the fundamental data structure in PyTorch. Think of it as a <strong>container that holds numbers</strong> — like a supercharged array! 📦</p>
<p class="font-claude-response-body break-words whitespace-normal leading-[1.7]">Here's how tensors relate to things you might already know:</p>
<div class="overflow-x-auto w-full px-2 mb-6">
📐 Structure | 📝 Example | 🔢 Dimensions
-- | -- | --
Scalar | 5 | 0D (just a number)
Vector | [1, 2, 3] | 1D (a list)
Matrix | [[1, 2], [3, 4]] | 2D (a table)
Tensor | A stack of matrices | 3D+ (multi-dimensional)

</div>
<hr class="border-border-200 border-t-0.5 my-3 mx-1.5">
<h2 class="text-text-100 mt-3 -mb-1 text-[1.125rem] font-bold">🔗 <strong>How This Connects to Our Project</strong></h2>
<p class="font-claude-response-body break-words whitespace-normal leading-[1.7]">In our <strong>NYC Taxi Trip Duration</strong> prediction project, PyTorch is the backbone of <strong>Phase 1 (Neural Networks)</strong> 🚕:</p>
<ul class="[li_&amp;]:mb-0 [li_&amp;]:mt-1 [li_&amp;]:gap-1 [&amp;:not(:last-child)_ul]:pb-1 [&amp;:not(:last-child)_ol]:pb-1 list-disc flex flex-col gap-1 pl-8 mb-3">
<li class="whitespace-normal break-words pl-2">📦 <strong>Tensors</strong> store our trip features (coordinates, timestamps, distances).</li>
<li class="whitespace-normal break-words pl-2">📈 <strong>Autograd</strong> computes gradients during backpropagation.</li>
<li class="whitespace-normal break-words pl-2">🧠 <strong>nn.Module</strong> defines our regression model architecture.</li>
<li class="whitespace-normal break-words pl-2">🔄 The <strong>training loop</strong> optimizes our model to minimize prediction error (RMSE).</li>
</ul>
<p class="font-claude-response-body break-words whitespace-normal leading-[1.7]">By leveraging PyTorch, we can efficiently build, train, and evaluate neural networks that predict how long a taxi trip will take in New York City! 🗽</p>
<hr class="border-border-200 border-t-0.5 my-3 mx-1.5">
<h3 class="text-text-100 mt-2 -mb-1 text-base font-bold">🏁 <strong>Conclusion</strong></h3>
<p class="font-claude-response-body break-words whitespace-normal leading-[1.7]">PyTorch is like giving yourself <strong>superpowers for building AI!</strong> 🦸 Instead of writing complex math and gradient computations from scratch, PyTorch lets you focus on what matters — designing great models and getting great results. Ready to see how we engineer features for our model? 🚀</p>
<p class="font-claude-response-body break-words whitespace-normal leading-[1.7]">👉 <a class="underline underline underline-offset-2 decoration-1 decoration-current/40 hover:decoration-current focus:decoration-current" href="Feature-Engineering">🔗 <strong>Next: Feature Engineering</strong></a></p>🔥 PyTorch: The Deep Learning Framework 🔥
Welcome! 🎉 This page explains PyTorch, the deep learning framework we use in Phase 1 of our project to build and train neural networks. Don't worry if you've never used it before—we'll explain everything in simple terms! 😊

🤔 What Is PyTorch?
PyTorch is an open-source machine learning framework developed by Meta (Facebook) AI Research. It's one of the most popular tools in the world for building and training neural networks. 🧠
Think of PyTorch as a toolbox for AI engineers 🧰:

🧱 It gives you ready-made building blocks for creating neural networks.
🧮 It handles all the complex math (calculus and linear algebra) behind the scenes.
🔬 It lets you focus on designing and experimenting with models instead of writing everything from scratch.

PyTorch is widely used in both academic research and industry, making it a great choice for our project! 🚀

🧱 What Is a Tensor?
A tensor is the fundamental data structure in PyTorch. Think of it as a container that holds numbers — like a supercharged array! 📦
Here's how tensors relate to things you might already know:
📐 Structure📝 Example🔢 DimensionsScalar50D (just a number)Vector[1, 2, 3]1D (a list)Matrix[[1, 2], [3, 4]]2D (a table)TensorA stack of matrices3D+ (multi-dimensional)
🚕 How We Use Tensors:
In our project, the input features of each taxi trip (like pickup coordinates, dropoff coordinates, and passenger count) are stored as tensors before being fed into the neural network.

⚙️ What Is Autograd?
Autograd is PyTorch's automatic differentiation engine. It automatically computes gradients (derivatives), which are essential for training a neural network. 📈
🧠 Why Does This Matter?
When training a neural network, we need to figure out how to adjust the model's weights to reduce prediction errors. This requires computing gradients using calculus — specifically, the chain rule of differentiation.
Without autograd, you would have to:

✍️ Manually derive the gradient equations for every layer.
💻 Implement them by hand in code.
🐛 Debug mathematical errors constantly.

Autograd does all of this automatically! ✨ You just define the model and the loss function, and PyTorch figures out the rest.

🧩 What Is a Neural Network Module?
In PyTorch, neural networks are built using torch.nn.Module. This is a base class that provides:

🧱 A clean way to define layers (e.g., linear layers, activation functions).
➡️ A standard forward() method that describes how data flows through the network.
⚙️ Built-in tools for managing parameters (weights and biases).

Think of nn.Module as a blueprint for your neural network. 📋 You define the structure once, and PyTorch handles the rest — including tracking all the learnable parameters.

🔄 How Does Training Work in PyTorch?
Training a neural network in PyTorch follows a simple loop with four steps:

➡️ Forward Pass: Feed input data through the model to get predictions.
📉 Compute Loss: Compare predictions to actual values using a loss function.
⬅️ Backward Pass: Use autograd to compute gradients.
🔧 Update Weights: Adjust the model's parameters using an optimizer.

This loop repeats many times until the model gets good at making predictions! 🎯

💡 Why PyTorch Instead of Writing Everything Manually?
Here's why we chose PyTorch over building everything from scratch:
🔧 Aspect✍️ Manual Implementation🔥 PyTorchGradient ComputationWrite all derivatives by handAutomatic via autogradLayer ManagementBuild from scratch with NumPyUse nn.Module and pre-built layersOptimizationImplement SGD, Adam manuallyUse torch.optimGPU SupportExtremely difficultOne line: .to('cuda')DebuggingVery tediousBuilt-in tools and error messagesCommunityNoneMassive ecosystem of tutorials
PyTorch allows us to focus on model design and experimentation rather than spending time on low-level implementation details. 🚀

🧩 Key PyTorch Concepts at a Glance
📌 Concept📝 DescriptionPyTorchAn open-source deep learning framework for building and training neural networksTensorA multi-dimensional array that holds numerical dataAutogradAutomatic differentiation engine that computes gradientsnn.ModuleBase class for defining neural network architecturesTraining LoopForward pass → Loss → Backward pass → Update weights

🔗 How This Connects to Our Project
In our NYC Taxi Trip Duration prediction project, PyTorch is the backbone of Phase 1 (Neural Networks) 🚕:

📦 Tensors store our trip features (coordinates, timestamps, distances).
📈 Autograd computes gradients during backpropagation.
🧠 nn.Module defines our regression model architecture.
🔄 The training loop optimizes our model to minimize prediction error (RMSE).

By leveraging PyTorch, we can efficiently build, train, and evaluate neural networks that predict how long a taxi trip will take in New York City! 🗽

🏁 Conclusion
PyTorch is like giving yourself superpowers for building AI! 🦸 Instead of writing complex math and gradient computations from scratch, PyTorch lets you focus on what matters — designing great models and getting great results. Ready to see how we engineer features for our model? 🚀
👉 [🔗 Next: Feature Engineering](https://github.com/DrAlzahraniProjects/csusb_spring26_cse5140_team1/wiki/Pytorch/Feature-Engineering)