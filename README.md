# TinyMPC Julia Interface

Julia wrapper for [TinyMPC](https://tinympc.org/). Supports code generation and interaction with the C/C++ backend. Tested on Ubuntu and macOS.

## Installation

1. **Clone this repo (with submodules):**
   ```bash
   git clone --recurse-submodules https://github.com/TinyMPC/tinympc-julia.git
   cd tinympc-julia
   ```
   If you already cloned without `--recurse-submodules`, run:
   ```bash
   git submodule update --init --recursive
   ```

2. **Install dependencies and activate the package:**
   ```bash
   # Start Julia in the tinympc-julia directory
   julia --project=.
   ```
   
   Then in the Julia REPL:
   ```julia
   # Install all dependencies (including Plots.jl)
   using Pkg
   Pkg.instantiate()
   
   
   
   # Build the C++ library
   Pkg.build("TinyMPC")
 
   # Test that everything works
   using TinyMPC
   solver = TinyMPCSolver()
   ```
   
   **Note:** You may see warnings about `Pkg.resolve()` - these are normal and can be ignored.
   
   If you see `TinyMPCSolver(Base.RefValue{Int64}(0), ...)` printed after creating the solver, installation was successful!

### Running Examples

After installation, you can run any example:
```bash
# From the tinympc-julia directory
julia --project=. examples/cartpole_example_one_solve.jl
julia --project=. examples/cartpole_example_mpc.jl
julia --project=. examples/cartpole_example_reference_constrained.jl
julia --project=. examples/cartpole_example_code_generation.jl
julia --project=. examples/quadrotor_hover_codegen.jl
julia --project=. examples/cartpole_interactive_animation.jl
```

**Note:** The `quadrotor_hover_codegen.jl` example requires ForwardDiff for automatic differentiation (already installed above) You can install it with `Pkg.add("ForwardDiff")`.

## Examples

The `examples/` directory contains scripts demonstrating TinyMPC features:
- `cartpole_example_one_solve.jl` - One-step solve
- `cartpole_example_mpc.jl` - Full MPC loop  
- `cartpole_example_reference_constrained.jl` - Reference tracking and constraints
- `cartpole_example_code_generation.jl` - Code generation
- `quadrotor_hover_codegen.jl` - Quadrotor codegen with sensitivity analysis
- `cartpole_interactive_animation.jl` - Animation from a cartpole problem

## Usage Example

### Basic MPC Workflow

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
status = solve(solver)  # Returns status code (0 = success)
solution = get_solution(solver)  # Get actual solution

# Access solution
println("First control: $(solution.controls[1])")
states_trajectory = solution.states      # All predicted states (4×20)
controls_trajectory = solution.controls  # All predicted controls (1×19)
```

### Constraints API

Constraints are set after setup using dedicated functions. Each call auto-enables the corresponding flags in the C++ core.

```
# Bounds (nx×N, nx×N, nu×(N-1), nu×(N-1))
set_bound_constraints(solver, x_min, x_max, u_min, u_max)

# Linear inequalities: Alin_x x ≤ blin_x, Alin_u u ≤ blin_u
set_linear_constraints(solver, Alin_x, blin_x, Alin_u, blin_u)

# Equalities via two inequalities
set_equality_constraints(solver, Aeq_x, beq_x; Aeq_u=Aeq_u, beq_u=beq_u)

# Second-order cones (inputs first, then states)
set_cone_constraints(solver, Acu, qcu, cu, Acx, qcx, cx)
```

### Code Generation Workflow

```julia
# Setup solver with constraints
solver = TinyMPCSolver()
u_min = fill(-0.5, 1, N-1); u_max = fill(0.5, 1, N-1)  # Control bounds (1×19)
setup(solver, A, B, zeros(4), Q, R, rho, 4, 1, N)
set_bound_constraints(solver, fill(-Inf, 4, N), fill(Inf, 4, N), u_min, u_max)

# Generate C++ code
codegen(solver, "out")
```

The generated folder contains the same solver sources and Eigen headers used by the wrapper. Keep the folder together when moving it. Build and run the standalone example with CMake 3.15+ and a C++17 compiler.

```bash
cmake -S out -B out/build -DCMAKE_BUILD_TYPE=Release
cmake --build out/build
./out/build/tiny_codegen_example
```

The example starts with zero initial state and references. Set these inputs again in your application before solving. When upgrading from an earlier version, generate into a fresh folder and compare the control trajectory before deployment. The corrected rho weighting can change the result.

### Adaptive rho

TinyMPC uses fixed rho by default. To enable adaptive rho, pass the option below during setup. The solver computes sensitivities on the first adaptive solve, including in generated code.

```julia
solver = TinyMPCSolver()
setup(solver, A, B, zeros(size(A, 1)), Q, R, 1.0, size(A, 1), size(B, 2), N;
      adaptive_rho=true)
codegen(solver, "out")
```

By default, rho stays between 0.7 and 1.2 times the base rho. For example, a base of 85 gives a range of 59.5 to 102. Set positive `adaptive_rho_min` and `adaptive_rho_max` values to use absolute limits.

The default Taylor update approximates the cache. It can change the controls even when the solver reports convergence. To check the approximation on your problem, add `adaptive_rho_recache=true` to the setup call and compare the trajectory with exact cache recomputation. Check that `solve(solver)` returns zero before using the trajectory.

If you already have sensitivity matrices, use `codegen_with_sensitivity` as shown in `examples/quadrotor_hover_codegen.jl`.

## API Reference

### Core Functions

```julia
# Setup solver with system matrices
setup(solver, A, B, fdyn, Q, R, rho, nx, nu, N; kwargs...)

# Set initial state and references 
set_x0(solver, x0)
set_x_ref(solver, x_ref)  
set_u_ref(solver, u_ref)

# Solve and get solution
status = solve(solver)        # Returns status code (Int32): 0 = success
solution = get_solution(solver)  # Returns (states=Matrix, controls=Matrix)
```

### Code Generation

```julia
# Generate standalone C++ code
codegen(solver, output_dir)

# Generate code with sensitivity matrices  
codegen_with_sensitivity(solver, output_dir, dK, dP, dC1, dC2)
```

### Sensitivity Analysis

```julia
# Compute sensitivity matrices using built-in autograd function
dK, dP, dC1, dC2 = compute_sensitivity_autograd(solver)
```

### Configuration  

```julia
# Update solver settings
update_settings(solver; abs_pri_tol=1e-6, abs_dua_tol=1e-6, max_iter=100, kwargs...)

# Set bound constraints
set_bound_constraints(solver, x_min, x_max, u_min, u_max)
```

## Solution Structure

The `get_solution()` function returns a NamedTuple with:
- `solution.states` - Full state trajectory (nx × N matrix)
- `solution.controls` - Optimal control sequence (nu × (N-1) matrix)

See [https://tinympc.org/](https://tinympc.org/) for full documentation.