using CoolPDLP
using CoolPDLP: ConversionParameters, KKTErrors, Scratch, StepSizes, dual_update!,
    initialize, isbatched, kkt_errors!, mul_A!, mul_At!, nbinstances,
    operator_norm, original_solution, pdhg_update!, perform_conversion, primal_update!,
    restart!, restart_check!, save_last!, step!, termination_check!, termination_status
using JLArrays: JLArray, JLBackend
using LinearAlgebra
import MathOptInterface as MOI
using Random
using SparseArrays
using StableRNGs
using Test

"A problem type that implements nothing."
struct EmptyLP <: AbstractMILP{Float64} end

"`EqualityLP` with the whole PDHG update in one method."
struct FusedLP{T, P <: EqualityLP{T}} <: AbstractMILP{T}
    lp::P
end
for f in (
        :nbvar, :nbcons, :objective_vector, :variable_lower, :variable_upper,
        :constraint_lower, :constraint_upper,
    )
    @eval CoolPDLP.$f(p::FusedLP) = CoolPDLP.$f(p.lp)
end
CoolPDLP.mul_A!(out, p::FusedLP, x) = mul_A!(out, p.lp, x)
CoolPDLP.mul_At!(out, p::FusedLP, y) = mul_At!(out, p.lp, y)
function CoolPDLP.pdhg_update!(
        sol::PrimalDualSolution, scratch::Scratch, step_sizes::StepSizes, p::FusedLP, ::Bool,
    )
    (; c, A, b, t, s) = p.lp
    (; x, y) = sol
    τ, σ = step_sizes.η / step_sizes.ω, step_sizes.η * step_sizes.ω
    xp = max.(x .- τ .* t .* (c .- transpose(A) * y), 0)
    y .+= σ .* s .* (b .- A * (2 .* xp .- x))
    x .= xp
    return sol
end

same(sol1, sol2) = sol1.x == sol2.x && sol1.y == sol2.y

@testset "Missing methods are reported" begin
    p = EmptyLP()
    sol = PrimalDualSolution(zeros(2), zeros(1))
    @testset "$f" for f in (
            nbvar, nbcons, CoolPDLP.objective_vector, CoolPDLP.variable_lower,
            CoolPDLP.variable_upper, CoolPDLP.constraint_lower, CoolPDLP.constraint_upper,
        )
        @test_throws "`$f` is not implemented for `EmptyLP`" f(p)
    end
    @test_throws "`mul_A!` is not implemented for `EmptyLP`" mul_A!(zeros(1), p, zeros(2))
    @test_throws "`mul_At!` is not implemented for `EmptyLP`" mul_At!(zeros(2), p, zeros(1))
    @test_throws "`preprocess` is not implemented for `EmptyLP`" preprocess(p, sol, PDLP())
    @test_throws "must define it" solve(p, sol, PDLP())
    @test_throws ArgumentError nbvar(p)
end

@testset "Defaults of the optional accessors" begin
    p = random_equality_lp(StableRNG(0), 4, 7)
    @test CoolPDLP.objective_constant(p) === 0.0
    @test CoolPDLP.row_scaling(p) === 1.0
    @test CoolPDLP.column_scaling(p) === 1.0
    @test CoolPDLP.bound_scaling(p) === 1.0
    @test CoolPDLP.objective_scaling(p) === 1.0
    @test eltype(p) === Float64
    @test !isbatched(p)
    @test nbinstances(p) == 1
end

@testset "Products alone: same iterates as the MILP" begin
    rng = StableRNG(0)
    milps, milp_batch = random_milp_batch(rng, 20, 30, 0.4, 3)
    @testset "$name, batch size $(nbinstances(milp))" for (name, alg) in (
                "PDHG" => () -> PDHG(; max_kkt_passes = 1000),
                "PDLP" => () -> PDLP(; max_kkt_passes = 5000),
                "PDLP, Float64 KKT errors of Float32 iterates" =>
                    () -> PDLP(Float32; kkt_type = Float64, max_kkt_passes = 5000),
            ),
            milp in (milps[1], milp_batch)
        algo = alg()
        p = CountingLP(milp)
        @test isbatched(p) == isbatched(milp)
        @test nbinstances(p) == nbinstances(milp)
        sol_ref, stats_ref = solve(milp, algo)
        sol, stats = solve(p, algo)
        @test same(sol, sol_ref)
        @test stats.kkt_passes == stats_ref.kkt_passes
        @test stats.err ≈ stats_ref.err rtol = 0
        @test eltype(stats.err.gap) === algo.generic.kkt_type
        @test termination_status(stats) == termination_status(stats_ref)
        # every product of the solve went through the two methods of the problem type, on top of
        # the two per iteration of the power method behind the default `operator_norm`
        @test p.products[] > CoolPDLP.matrix_products(stats)
        @test iseven(p.products[] - CoolPDLP.matrix_products(stats))
    end
end

@testset "Default operator norm" begin
    milp, _ = CoolPDLP.random_milp_and_sol(StableRNG(1), 20, 30, 0.4)
    params = PDLP().step_size
    @test operator_norm(CountingLP(milp), params) == operator_norm(milp, params)
    @test operator_norm(milp, params) ≈ opnorm(Matrix(milp.A)) rtol = 1.0e-2
    p = random_equality_lp(StableRNG(1), 6, 9)
    scaled = Diagonal(sqrt.(p.s)) * p.A * Diagonal(sqrt.(p.t))
    @test operator_norm(p, params) ≈ opnorm(scaled)
end

@testset "Zero solution" begin
    milp, _ = CoolPDLP.random_milp_and_sol(StableRNG(1), 5, 8, 0.4)
    sol = PrimalDualSolution(CountingLP(milp))
    @test sol.x == zeros(8)
    @test sol.y == zeros(5)
    fused = FusedLP(random_equality_lp(StableRNG(1), 5, 8))
    @test_throws "define `PrimalDualSolution(::FusedLP)`" PrimalDualSolution(fused)
end

@testset "Conversion" begin
    p = random_equality_lp(StableRNG(0), 4, 7)
    params(T, backend) = ConversionParameters(T, Int, SparseMatrixCSC; backend)
    @test perform_conversion(p, params(Float64, nothing)) === p
    p_jl = perform_conversion(p, params(Float64, JLBackend()))
    @test p_jl.c isa JLArray{Float64}
    @test p_jl.A isa JLArray{Float64}
    @test Array(p_jl.b) == p.b
    @test_throws "asks for values of type Float32 but `EqualityLP` holds Float64" perform_conversion(
        p, params(Float32, nothing)
    )
end

@testset "Update steps with diagonal step sizes" begin
    p = random_equality_lp(StableRNG(0), 8, 15)
    milp = scaled_milp(p)
    d1, d2 = sqrt.(p.s), sqrt.(p.t)

    @testset "Adjoint products" begin
        rng = StableRNG(2)
        x, y = randn(rng, 15), randn(rng, 8)
        @test dot(mul_A!(zeros(8), p, x), y) ≈ dot(x, mul_At!(zeros(15), p, y))
    end

    @testset "KKT errors are those of the original problem" begin
        rng = StableRNG(3)
        sol = PrimalDualSolution(rand(rng, 15), randn(rng, 8))
        sol_scaled = PrimalDualSolution(sol.x ./ d2, sol.y ./ d1)
        @testset "$norm, $rule" for (norm, rule) in (
                (L2Norm(), FiniteBounds()), (LInfNorm(), FiniteBounds()), (L2Norm(), ActiveBounds()),
            )
            err = kkt_errors!(KKTErrors(sol), Scratch(sol), sol, p, norm, rule)
            err_ref = kkt_errors!(KKTErrors(sol), Scratch(sol), sol_scaled, milp, norm, rule)
            @test err ≈ err_ref
            (; x, y) = sol
            @test err.gap ≈ abs(dot(p.c, x) - dot(p.b, y))
            @test !iszero(err.primal)
            @test !iszero(err.dual)
        end
    end

    @testset "$name" for (name, alg) in (
            "PDHG" => () -> PDHG(; max_kkt_passes = 10^5),
            "PDLP" => () -> PDLP(),
        )
        algo = alg()
        start(q) = initialize(q, PrimalDualSolution(q), algo; starting_time = time())
        state, state_ref = start(p), start(milp)
        @test state.step_sizes.η ≈ state_ref.step_sizes.η rtol = 1.0e-2
        @test state.step_sizes.ω ≈ state_ref.step_sizes.ω
        # the power method of the reference is only accurate to its tolerance
        state_ref.step_sizes.η = state.step_sizes.η
        @testset "Steps" begin
            for _ in 1:50
                step!(state, p)
                step!(state_ref, milp)
            end
            @test !iszero(state.sol.x)
            @test state.sol.x ≈ d2 .* state_ref.sol.x
            @test state.sol.y ≈ d1 .* state_ref.sol.y
        end
        @testset "Solve" begin
            solve!(state, p, algo)
            solve!(state_ref, milp, algo)
            @test termination_status(state.stats) == MOI.OPTIMAL
            @test state.stats.kkt_passes == state_ref.stats.kkt_passes
            @test state.sol.x ≈ d2 .* state_ref.sol.x rtol = 1.0e-6
            @test state.stats.err ≈ state_ref.stats.err rtol = 1.0e-6
            sol = CoolPDLP.get_solution(state, p, algo)
            sol_ref = CoolPDLP.get_solution(state_ref, milp, algo)
            @test sol.x ≈ sol_ref.x rtol = 1.0e-6
            @test sol.y ≈ sol_ref.y rtol = 1.0e-6
            @test objective_value(sol.x, p) ≈ dot(p.c, sol.x)
        end
    end

    @testset "Whole solve, $name" for (name, algo) in ("PDHG" => PDHG(), "PDLP" => PDLP())
        sol, stats = solve(p, algo)
        @test termination_status(stats) == MOI.OPTIMAL
        @test p.A * sol.x ≈ p.b rtol = 1.0e-3
        @test all(>=(0), sol.x)
    end

    @testset "Whole update in one method" begin
        fused = FusedLP(p)
        algo = PDLP()
        sol0 = PrimalDualSolution(p)
        state = initialize(p, copy(sol0), algo; starting_time = time())
        (; step_sizes, scratch) = state
        sol, sol_fused = copy(sol0), copy(sol0)
        for _ in 1:20
            pdhg_update!(sol, scratch, step_sizes, p, true)
            pdhg_update!(sol_fused, scratch, step_sizes, fused, true)
        end
        @test !iszero(sol.x)
        @test sol_fused.x ≈ sol.x
        @test sol_fused.y ≈ sol.y
    end
end

@testset "Solution of the original problem" begin
    milp_init, sol_init = CoolPDLP.random_milp_and_sol(StableRNG(4), 10, 15, 0.4)
    algo = PDLP()
    milp, sol = preprocess(milp_init, sol_init, algo)
    p = CountingLP(milp)
    # the method for any problem type against the one of `MILP`
    generic = invoke(
        original_solution, Tuple{PrimalDualSolution, AbstractMILP}, sol, p
    )
    @test generic.x ≈ original_solution(sol, milp).x
    @test generic.y ≈ original_solution(sol, milp).y
    @test generic.x ≈ sol_init.x
    @test generic.y ≈ sol_init.y
    @test !(sol.x ≈ sol_init.x)
end

@testset "Crossed bounds" begin
    milp, _ = CoolPDLP.random_milp_and_sol(StableRNG(5), 5, 8, 0.4)
    crossed = MILP(;
        milp.c, lv = milp.uv .+ 1, uv = milp.uv, milp.A, milp.lc, milp.uc,
    )
    sol, stats = solve(CountingLP(crossed), PDLP())
    @test termination_status(stats) == MOI.INFEASIBLE
end
