# Glean project plan

Can we use a dependently typed language and lightweight modular staging to generate verifiable, high-performance machine code? Glean will explore that question in Lean as a tensor DSL atop Vulkan.

Dependent types let a program’s type refer to values such as the dimensions of a matrix. Lean can check that two matrices fit together and express claims about a whole computation, such as whether the loss supplies a gradient to every trainable parameter.

Staging lets us write ordinary Lean functions that build a program for later execution. We want to differentiate, prove properties of and compile that same tensor graph. If a programmer has to translate the model by hand to run it, the proof can describe a different program from the one that trains.

Milestones
-   [ ] Run a small 3-layer MLP
-   [ ] Train the small 3-layer MLP
-   [ ] TODO: start proving stuff
