# TinyMPC Julia Interface

Use [TinyMPC](https://tinympc.org/) to solve model predictive control problems in Julia and generate standalone C++ solvers.

## Install from source

The commands below use Julia 1.11, a C++17 compiler and CMake 3.15 or newer on macOS or Linux.

```bash
git clone --recurse-submodules https://github.com/TinyMPC/tinympc-julia.git
cd tinympc-julia
julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.build("TinyMPC")'
```

If you already cloned the repository, run `git submodule update --init --recursive` from the repository root before building. Repeat the build after changing the C++ sources or switching the pinned revision. The project includes Plots and ForwardDiff.

## Run the examples

Run these commands from the repository root. The first command verifies that Julia can load the native library and solve a cartpole problem.

```bash
julia --project=. examples/cartpole_example_one_solve.jl
julia --project=. examples/cartpole_example_mpc.jl
julia --project=. examples/cartpole_example_reference_constrained.jl
julia --project=. examples/cartpole_example_code_generation.jl
julia --project=. examples/quadrotor_hover_codegen.jl
julia --project=. examples/rocket_landing_constraints.jl
julia --project=. examples/cartpole_interactive_animation.jl
```

The constrained examples save PNG plots in `examples/out`. The animation saves `examples/out/cartpole.gif`. Both generators write to `examples/out`, so build or copy the first generated solver before running the second. For headless plotting, set `GKSwstype=100` before starting Julia.

## Solve a problem

Start Julia with `julia --project=.` from the repository root. Run the Julia snippets in order in the same session. The first example solves a cartpole problem.

```julia
using TinyMPC
using LinearAlgebra

# System matrices (cartpole example)
A = [1.0  0.01  0.0   0.0;
     0.0  1.0   0.039 0.0;
     0.0  0.0   1.002 0.01;
     0.0  0.0   0.458 1.002]
B = reshape([0.0; 0.02; 0.0; 0.067], 4, 1)
Q = diagm([10.0, 1.0, 10.0, 1.0])
R = diagm([1.0])
N = 20  # Horizon length
rho = 1.0

# Create and setup solver
solver = TinyMPCSolver()
setup(solver, A, B, zeros(4), Q, R, rho, 4, 1, N, verbose=false)

# Set initial state and references
x0 = [0.5; 0; 0; 0]  # Initial state
set_x0(solver, x0)
set_x_ref(solver, zeros(4, N))      # State reference trajectory
set_u_ref(solver, zeros(1, N-1))    # Control reference trajectory

# Solve and get solution
solve(solver) == 0 || error("Cartpole solve did not converge")
solution = get_solution(solver)  # Get actual solution

# Access solution
println("First control: $(solution.controls[1])")
states_trajectory = solution.states      # All predicted states (4×20)
controls_trajectory = solution.controls  # All predicted controls (1×19)
```

### Code generation

```julia
# Setup solver with constraints
solver = TinyMPCSolver()
u_min = fill(-0.5, 1, N-1); u_max = fill(0.5, 1, N-1)  # Control bounds (1×19)
setup(solver, A, B, zeros(4), Q, R, rho, 4, 1, N)
set_bound_constraints(solver, fill(-Inf, 4, N), fill(Inf, 4, N), u_min, u_max)

# Generate C++ code
codegen(solver, "out/quickstart")
```

Run the shell commands below from the repository root. The generated folder contains the same solver sources and Eigen headers used by the wrapper. Keep the folder together when moving it. Build and run the standalone example with CMake 3.15+ and a C++17 compiler.

```bash
cmake -S out/quickstart -B out/quickstart/build -DCMAKE_BUILD_TYPE=Release
cmake --build out/quickstart/build
./out/quickstart/build/tiny_codegen_example
```

The example starts with zero initial state and references. Set these inputs again in your application before solving. When upgrading from an earlier version, generate into a fresh folder and compare the control trajectory before deployment. The corrected rho weighting can change the result.

### Adaptive rho

TinyMPC uses fixed rho by default. To enable adaptive rho, pass the option below during setup. The solver computes sensitivities on the first adaptive solve, including in generated code.

```julia
solver = TinyMPCSolver()
setup(solver, A, B, zeros(size(A, 1)), Q, R, 1.0, size(A, 1), size(B, 2), N;
      adaptive_rho=true)
codegen(solver, "out/adaptive")
```

By default, rho stays between 0.7 and 1.2 times the base rho. For example, a base of 85 gives a range of 59.5 to 102. Set positive `adaptive_rho_min` and `adaptive_rho_max` values to use absolute limits.

The default Taylor update approximates the cache. It can change the controls even when the solver reports convergence. To check the approximation on your problem, add `adaptive_rho_recache=true` to the setup call and compare the trajectory with exact cache recomputation. Check that `solve(solver)` returns zero before using the trajectory.

If you already have sensitivity matrices, use `codegen_with_sensitivity` as shown in `examples/quadrotor_hover_codegen.jl`.

## API reference

Pass the solver as the first argument to each function. `get_solution` returns a named tuple with `states` of size `nx × N` and `controls` of size `nu × (N-1)`.

| Function | Purpose |
| --- | --- |
| `set_bound_constraints` | Set lower and upper state bounds, then lower and upper input bounds. |
| `set_linear_constraints`, `set_equality_constraints` | Set linear inequalities or paired inequalities for equalities. |
| `set_cone_constraints` | Set input cones first, then state cones. See the landing example. |
| `update_settings` | Configure tolerances, iteration limits and constraint flags. Specify all flags you want to keep enabled. |
| `compute_sensitivity_autograd` | Compute the four sensitivity matrices by finite differences. |
| `codegen_with_sensitivity` | Generate code using precomputed sensitivities. |

## Run tests

```bash
julia --project=. tests/runtests.jl
```
