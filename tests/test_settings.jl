using Test
isdefined(@__MODULE__, :TinyMPC) || include("../src/TinyMPC.jl")
using .TinyMPC
using LinearAlgebra

@testset "Settings Functionality" begin
    # Test system (cartpole)
    A = [1.0  0.01  0.0   0.0;
         0.0  1.0   0.039 0.0;
         0.0  0.0   1.002 0.01;
         0.0  0.0   0.458 1.002]
    B = reshape([0.0; 0.02; 0.0; 0.067], 4, 1)
    Q = diagm([10.0, 1.0, 10.0, 1.0])
    R = diagm([1.0])
    N = 2  # Small horizon for fast testing
    
    @testset "Basic Settings Update" begin
        solver = TinyMPCSolver()
        
        # Setup with custom tolerance
        status = setup(solver, A, B, zeros(4), Q, R, 1.0, 4, 1, N, 
                       abs_pri_tol=5.0, verbose=false)
        @test status == 0
        
        # Test that solve still works with custom settings
        set_x0(solver, [0.1, 0.0, 0.0, 0.0])
        set_x_ref(solver, zeros(4, N))
        set_u_ref(solver, zeros(1, N-1))
        
        status = solve(solver)
        @test status == 0
    end
    
    @testset "All Settings Parameters" begin
        solver = TinyMPCSolver()
        status = setup(solver, A, B, zeros(4), Q, R, 1.0, 4, 1, N, verbose=false)
        @test status == 0
        
        # Update all settings
        @test_nowarn update_settings(solver,
            abs_pri_tol=1e-4,
            abs_dua_tol=1e-4,
            max_iter=50,
            check_termination=true,
            en_state_bound=false,
            en_input_bound=false,
            en_state_soc=false,
            en_input_soc=false,
            en_state_linear=false,
            en_input_linear=false,
            adaptive_rho=false,
            adaptive_rho_min=0.1,
            adaptive_rho_max=10.0,
            adaptive_rho_enable_clipping=true,
            verbose=false)
        
        # Test that solver still works after settings update
        set_x0(solver, [0.1, 0.0, 0.0, 0.0])
        set_x_ref(solver, zeros(4, N))
        set_u_ref(solver, zeros(1, N-1))
        
        status = solve(solver)
        @test status == 0
    end
    
    @testset "Adaptive rho with automatic sensitivities" begin
        for recache in (false, true)
            solver = TinyMPCSolver()
            n = 16
            @test setup(solver, [1.0 0.1; 0.0 1.0], reshape([0.005, 0.1], 2, 1),
                        zeros(2), diagm([10.0, 1.0]), fill(0.2, 1, 1), 1.0, 2, 1, n;
                        adaptive_rho=true, adaptive_rho_recache=recache,
                        max_iter=500, abs_pri_tol=1e-6, abs_dua_tol=1e-6) == 0
            set_bound_constraints(solver, fill(-Inf, 2, n), fill(Inf, 2, n),
                                  fill(-0.75, 1, n-1), fill(0.75, 1, n-1))
            set_x0(solver, [0.2, -0.05])
            set_x_ref(solver, repeat([0.4, 0.0], 1, n))
            set_u_ref(solver, zeros(1, n-1))
            @test solve(solver) == 0
            @test get_solution(solver).controls[1] ≈ 0.75 atol=1e-5
            mktempdir() do out
                @test codegen(solver, out) == 0
                data = read(joinpath(out, "src", "tiny_data.cpp"), String)
                @test occursin("settings.adaptive_rho = 1;", data)
                @test occursin("settings.adaptive_rho_recache = $(Int(recache));", data)
                @test occursin("settings.adaptive_rho_min = (tinytype)0;", data)
                @test occursin("settings.adaptive_rho_max = (tinytype)0;", data)
            end
        end
    end

    @testset "Max Iterations Setting" begin
        solver = TinyMPCSolver()
        status = setup(solver, A, B, zeros(4), Q, R, 1.0, 4, 1, N, 
                       max_iter=1, verbose=false)  # Very low max_iter
        @test status == 0
        
        # Even with low max_iter, should complete without error
        set_x0(solver, [0.1, 0.0, 0.0, 0.0])
        set_x_ref(solver, zeros(4, N))
        set_u_ref(solver, zeros(1, N-1))
        
        status = solve(solver)
        # Status might be non-zero due to early termination, but should not crash
        @test status >= 0
    end
end
