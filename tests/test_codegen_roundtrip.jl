using Test
using LinearAlgebra
isdefined(@__MODULE__, :TinyMPC) || include("../src/TinyMPC.jl")
using .TinyMPC

@testset "Standalone generated solver matches Julia" begin
    mktempdir() do root
        out = joinpath(root, "generated project")
        solver = TinyMPCSolver()
        N = 16
        setup(solver, [1.0 0.1; 0.0 1.0], reshape([0.005, 0.1], 2, 1),
              zeros(2), diagm([10.0, 1.0]), fill(0.2, 1, 1), 1.0, 2, 1, N;
              max_iter=500, abs_pri_tol=1e-6, abs_dua_tol=1e-6)
        set_bound_constraints(solver, fill(-Inf, 2, N), fill(Inf, 2, N),
                              fill(-0.75, 1, N-1), fill(0.75, 1, N-1))
        @test codegen(solver, out) == 0
        # Regeneration must update stale headers without replacing the directory.
        write(joinpath(out, "tinympc", "types.hpp"), "#error stale runtime")
        write(joinpath(out, "tinympc", "keep.txt"), "keep")
        @test codegen(solver, out) == 0
        @test read(joinpath(out, "tinympc", "keep.txt"), String) == "keep"

        set_x0(solver, [0.2, -0.05])
        set_x_ref(solver, repeat([0.4, 0.0], 1, N))
        set_u_ref(solver, zeros(1, N-1))
        @test solve(solver) == 0
        result = get_solution(solver)
        @test result.controls[1] ≈ 0.75 atol=1e-5
        open(joinpath(out, "expected.txt"), "w") do io
            for values in (result.states, result.controls), value in values
                println(io, value)
            end
        end
        build = joinpath(root, "check")
        run(`cmake -S $(@__DIR__) -B $build -DGENERATED_DIR=$out -DCMAKE_BUILD_TYPE=Release`)
        run(`cmake --build $build --config Release --parallel 2`)
        cd(build) do
            run(`ctest -C Release --output-on-failure`)
        end
    end
end
