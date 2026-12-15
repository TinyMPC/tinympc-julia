"""
Rocket Landing with Constraints
Based on: https://github.com/TinyMPC/TinyMPC/blob/main/examples/rocket_landing_mpc.cpp
"""

using TinyMPC
using LinearAlgebra
using Plots
using Printf

# Problem dimensions
const NSTATES = 6  # [x, y, z, vx, vy, vz] 
const NINPUTS = 3  # [thrust_x, thrust_y, thrust_z]
const NHORIZON = 10

# System dynamics (from rocket_landing_params_20hz.hpp)
A = [1.0  0.0  0.0  0.05  0.0   0.0;
     0.0  1.0  0.0  0.0   0.05  0.0;
     0.0  0.0  1.0  0.0   0.0   0.05;
     0.0  0.0  0.0  1.0   0.0   0.0;
     0.0  0.0  0.0  0.0   1.0   0.0;
     0.0  0.0  0.0  0.0   0.0   1.0]

B = [0.000125  0.0       0.0;
     0.0       0.000125  0.0;
     0.0       0.0       0.000125;
     0.005     0.0       0.0;
     0.0       0.005     0.0;
     0.0       0.0       0.005]

fdyn = [0.0, 0.0, -0.0122625, 0.0, 0.0, -0.4905]
Q = diagm([101.0, 101.0, 101.0, 101.0, 101.0, 101.0])  # From parameter file
R = diagm([2.0, 2.0, 2.0])  # From parameter file

# Box constraints
x_min = fill(-1e17, NSTATES, NHORIZON)
x_max = fill(1e17, NSTATES, NHORIZON)
u_min = fill(-1e17, NINPUTS, NHORIZON-1)
u_max = fill(1e17, NINPUTS, NHORIZON-1)

# Apply specific bounds
x_min[1, :] .= -5.0; x_max[1, :] .= 5.0      # x position
x_min[2, :] .= -5.0; x_max[2, :] .= 5.0      # y position  
x_min[3, :] .= -0.5; x_max[3, :] .= 100.0    # z position
x_min[4, :] .= -10.0; x_max[4, :] .= 10.0    # x velocity
x_min[5, :] .= -10.0; x_max[5, :] .= 10.0    # y velocity
x_min[6, :] .= -20.0; x_max[6, :] .= 20.0    # z velocity

u_min .= -10.0; u_max .= 105.0               # thrust limits

# SOC constraints 
cx = [0.5]     # coefficients for state cones (mu)
cu = [0.25]    # coefficients for input cones (mu)
Acx = [0]      # start indices for state cones (0-indexed for C++)
Acu = [0]      # start indices for input cones (0-indexed for C++)
qcx = [3]      # dimensions for state cones
qcu = [3]      # dimensions for input cones

# Setup solver
solver = TinyMPCSolver()
setup(solver, A, B, fdyn, Q, R, 1.0, NSTATES, NINPUTS, NHORIZON,
      max_iter=100, abs_pri_tol=1e-5, abs_dua_tol=1e-5)

# Set bound constraints explicitly, auto-enables flags
set_bound_constraints(solver, x_min, x_max, u_min, u_max)

# Set cone constraints (inputs first), auto-enables flags
set_cone_constraints(solver, Int32.(Acu), Int32.(qcu), cu, Int32.(Acx), Int32.(qcx), cx, verbose=true)

# A quadratic descent reaches the ground with zero speed. Pad the endpoint
# so the last prediction horizon can look past the end of the simulation.
steps = 200
dt = A[1, 4]
remaining = max.(1 .- (0:steps+NHORIZON-1) ./ steps, 0.0)
start = [4.0, 2.0, 22.0]
position = start * (remaining .^ 2)'
velocity = (-2 / (steps * dt)) * start * remaining'
x_ref = vcat(position, velocity)
u_ref = (diff(velocity, dims=2) .- fdyn[4:6]) ./ B[4, 1]

xinit = x_ref[:, 1]
xinit[1:2] .+= [0.4, 0.2]  # Start off the reference to exercise feedback.
xgoal = zeros(NSTATES)
x_current = copy(xinit)
traj_matrix = zeros(NSTATES, steps)
ctrl_matrix = zeros(NINPUTS, steps)
tol = 1e-5

for k in 1:steps
    set_x0(solver, x_current)
    set_x_ref(solver, x_ref[:, k:k+NHORIZON-1])
    set_u_ref(solver, u_ref[:, k:k+NHORIZON-2])
    solve(solver) == 0 || error("Solver did not converge at step $k")
    u = get_solution(solver).controls[:, 1]
    x_current .= A * x_current + B * u + fdyn
    traj_matrix[:, k] = x_current
    ctrl_matrix[:, k] = u

    # Check the simulated state and applied control, including both cones.
    feasible = all(u_min[:, 1] .- tol .<= u .<= u_max[:, 1] .+ tol) &&
               all(x_min[:, 1] .- tol .<= x_current .<= x_max[:, 1] .+ tol) &&
               norm(u[1:2]) <= cu[1] * u[3] + tol &&
               norm(x_current[1:2]) <= cx[1] * x_current[3] + tol &&
               x_current[3] >= -tol
    feasible || error("Constraint violation at step $k")
end

distance = norm(x_current[1:3])
speed = norm(x_current[4:6])
@printf("Final distance %.6f m, speed %.6f m/s\n", distance, speed)
distance <= 1e-3 && speed <= 1e-3 || error("Simulation ended before reaching the goal")

# Plotting
time_steps = 1:size(traj_matrix, 2)

p1 = plot(traj_matrix[1, :], traj_matrix[2, :], lw=2, label="Trajectory", 
          title="2D Trajectory (X-Y)", xlabel="X (m)", ylabel="Y (m)")
scatter!(p1, [xinit[1]], [xinit[2]], c=:red, ms=8, label="Start")
scatter!(p1, [xgoal[1]], [xgoal[2]], c=:green, ms=8, label="Goal")

p2 = plot(time_steps, traj_matrix[1, :], label="X", lw=1.5, c=:red,
          title="Position vs Time", xlabel="Time Step", ylabel="Position (m)")
plot!(p2, time_steps, traj_matrix[2, :], label="Y", lw=1.5, c=:green)
plot!(p2, time_steps, traj_matrix[3, :], label="Z", lw=1.5, c=:blue)
hline!(p2, [0], ls=:dash, c=:black, alpha=0.5, label="Ground")

p3 = plot(time_steps, traj_matrix[4, :], label="Vx", lw=1.5, c=:red,
          title="Velocity vs Time", xlabel="Time Step", ylabel="Velocity (m/s)")
plot!(p3, time_steps, traj_matrix[5, :], label="Vy", lw=1.5, c=:green)
plot!(p3, time_steps, traj_matrix[6, :], label="Vz", lw=1.5, c=:blue)

p4 = plot(time_steps, ctrl_matrix[1, :], label="Thrust X", lw=1.5, c=:red,
          title="Thrust vs Time", xlabel="Time Step", ylabel="Thrust (N)")
plot!(p4, time_steps, ctrl_matrix[2, :], label="Thrust Y", lw=1.5, c=:green)
plot!(p4, time_steps, ctrl_matrix[3, :], label="Thrust Z", lw=1.5, c=:blue)

plot(p1, p2, p3, p4, layout=(2,2), size=(1200, 900))
savefig(joinpath(mkpath(joinpath(@__DIR__, "out")), "rocket_landing_constraints.png"))
