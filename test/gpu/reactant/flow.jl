# Min-cost-flow LPs solved by a Reactant-compiled `solve!` whose constraint operands are
# matrix-free: the products with the incidence matrix are a gather and a scatter over the arcs,
# and no sparse matrix is traced. The references are plain Julia solves with the incidence
# matrix stored as a `SparseMatrixCSC`, which involve neither Reactant nor a kernel launched
# through it, and HiGHS for the optimal values.

using CoolPDLP
using CoolPDLP: termination_status
using HiGHS: HiGHS
using JuMP: JuMP
using LinearAlgebra
import MathOptInterface as MOI
using Reactant
using Reactant: to_rarray
using SparseArrays
using StableRNGs
using Test

include("flow_fixtures.jl")

flow_algorithm(; kwargs...) = PDLP(
    Float64, Int, SparseMatrixCSC;
    backend = nothing, time_limit = Inf, record_error_history = false, show_progress = false,
    kwargs...
)

"""
    highs_optimal_value(net)

Solve the min-cost-flow LP of `net` with HiGHS and return its optimal value.
"""
function highs_optimal_value(net)
    model = JuMP.Model(HiGHS.Optimizer)
    JuMP.set_silent(model)
    A = incidence_matrix(net.nv, net.tail, net.head)
    JuMP.@variable(model, 0 <= x[a in eachindex(net.capacity)] <= net.capacity[a])
    JuMP.@constraint(model, A * x .== net.supply)
    JuMP.@objective(model, Min, dot(net.cost, x))
    JuMP.optimize!(model)
    JuMP.termination_status(model) == MOI.OPTIMAL || error("HiGHS did not solve the flow problem")
    return JuMP.objective_value(model)
end

"""
    solve_flow(net, algo; costs=net.cost)

Solve the min-cost-flow LP of `net` three times with `algo`, from the same starting point: in
plain Julia with the sparse incidence matrix, in plain Julia with the gather/scatter operators,
and with the gather/scatter operators in a Reactant-compiled loop.

Return the original problem, the preconditioned one, the traced problem and algorithm of the
compiled run, and the three final states.
"""
function solve_flow(net, algo; costs = net.cost)
    milp_init = flow_milp(net; costs)
    sol_init = PrimalDualSolution(milp_init)

    # TODO: preprocessing and initialization read the entries of the sparse matrix, for the
    # scalings and for the operator norm behind the step size. Both have a closed form or a
    # matrix-free estimate for an incidence matrix; a problem type that supplies them would not
    # need the sparse matrix on the host either.
    milp, sol = preprocess(milp_init, sol_init, algo)
    state = initialize(milp, sol, algo; starting_time = time())
    # `solve!` mutates the state, so every run gets its own copy of the starting one
    state_op = deepcopy(state)
    state_r = to_rarray(state; track_numbers = true)
    solve!(state, milp, algo)

    milp_op = with_incidence_operators(milp, net)
    solve!(state_op, milp_op, algo)

    milp_r = to_rarray(milp_op; track_numbers = true)
    algo_r = to_rarray(algo; track_numbers = true)
    compiled_solve! = @compile sync = true solve!(state_r, milp_r, algo_r)
    compiled_solve!(state_r, milp_r, algo_r)

    return (; milp_init, milp, milp_r, algo_r, state, state_op, state_r)
end

"The primal solution of a final state in the scaling of the original problem, on the host."
original_x(state, milp) = milp.D2.diag .* unwrap(state.sol.x)

@testset verbose = true "Incidence products by gather and scatter" begin
    rng = StableRNG(0)
    α, β = 0.7, -0.3
    nbatch = 3
    # the second network has more than 1024 nodes and arcs
    @testset "$name" for (name, net) in (
            ("42 nodes", grid_network(rng, 6, 7)), ("1200 nodes", grid_network(rng, 30, 40)),
        )
        ne = length(net.tail)
        @testset "Structure" begin
            arcs = collect(zip(net.tail, net.head))
            @test !allunique(arcs)  # parallel arcs
            @test any(a -> reverse(a) in arcs, arcs)  # antiparallel arcs
            @test (1, 1) in arcs  # self loop
            @test !(net.nv in net.tail) && !(net.nv in net.head)  # isolated node
            @test abs(sum(net.supply)) <= 1.0e-10 * sum(abs, net.supply)
        end

        A0 = incidence_matrix(net.nv, net.tail, net.head)
        milp, _ = preprocess(flow_milp(net), PrimalDualSolution(flow_milp(net)), flow_algorithm())
        (; D1, D2) = milp
        loops = net.tail .== net.head

        @testset "Scalings of the preconditioner" begin
            # the entries of a self loop cancel: its column is stored as one zero and keeps
            # the scaling 1, so the stored scaling is not constant over the arcs
            @test all(iszero, nonzeros(A0)[nzrange(A0, findfirst(loops))])
            @test all(isone, D2.diag[loops])
            @test all(==(inv(sqrt(2.0))), D2.diag[.!loops])
            @test arc_scaling(D2.diag, net.tail, net.head) === inv(sqrt(2.0))
            @test !all(isone, D1.diag)
            A = with_incidence_operators(milp, net).A
            @test isnothing(A.d2) && isnothing(transpose(A).d2)
            @test A.d1 == inv(sqrt(2.0)) .* D1.diag
        end

        @testset "Scalings that vary over the arcs" begin
            (; c, lv, uv, lc, uc, int_var) = milp
            D2_varied = Diagonal(collect(range(0.5, 1.5; length = ne)))
            milp_varied = MILP(; c, lv, uv, milp.A, milp.At, lc, uc, D1, D2 = D2_varied, int_var)
            A = with_incidence_operators(milp_varied, net).A
            @test A.d1 === D1.diag && A.d2 === D2_varied.diag
        end

        # the constant arc scaling multiplied into the node scaling, checked against the
        # matrices that the preconditioner scaled entry by entry, and both scalings as vectors
        # of no particular structure
        general = (0.5 .+ rand(rng, net.nv), 0.5 .+ rand(rng, ne))
        cases = [
            ("preconditioner", with_incidence_operators(milp, net).A, milp.A, milp.At, true),
            (
                "general scalings", IncidenceOperator(net.tail, net.head, general...),
                Diagonal(general[1]) * A0 * Diagonal(general[2]),
                Diagonal(general[2]) * sparse(transpose(A0)) * Diagonal(general[1]),
                ne < 1024,  # compiled on the smaller network only, to bound the compilations
            ),
        ]
        @testset "$scaling" for (scaling, A, stored_A, stored_At, compiled) in cases
            @test size(A) == (net.nv, ne) && size(transpose(A)) == (ne, net.nv)
            @test size(A, 1) == net.nv && size(A, 2) == ne && size(A, 3) == 1
            @test eltype(A) == eltype(transpose(A)) == Float64
            @test transpose(transpose(A)) isa IncidenceOperator

            @testset "$label, $shape" for (label, op, stored) in
                    (("A", A, stored_A), ("Aᵀ", transpose(A), stored_At)),
                    (shape, dims) in (("vector", ()), ("batch", (nbatch,)))

                b = randn(rng, size(op, 2), dims...)
                c0 = randn(rng, size(op, 1), dims...)
                products = (
                    ((c, K, b) -> mul!(c, K, b), stored * b),
                    ((c, K, b) -> mul!(c, K, b, α, β), α * (stored * b) + β * c0),
                    ((c, K, b) -> mul!(c, K, b, -1, false), -(stored * b)),
                )
                @testset "Plain arrays" begin
                    for (product!, expected) in products
                        @test product!(copy(c0), op, b) ≈ expected rtol = 1.0e-12
                    end
                end
                compiled && @testset "Compiled" begin
                    op_r, b_r = to_rarray(op; track_numbers = true), to_rarray(b)
                    @test isnothing(op_r.d2) == isnothing(op.d2)
                    for (product!, expected) in products
                        c_r = to_rarray(copy(c0))
                        @jit product!(c_r, op_r, b_r)
                        @test Array(c_r) ≈ expected rtol = 1.0e-12
                    end
                end
            end
        end
    end

    @testset "Constant arc scaling" begin
        tail, head = [1, 2, 2, 3], [2, 3, 2, 1]  # the third arc is a self loop
        @test arc_scaling([0.5, 0.5, 2.0, 0.5], tail, head) === 0.5
        d2 = [0.5, 0.25, 2.0, 0.5]
        @test arc_scaling(d2, tail, head) === d2
        @test arc_scaling([3.0], [1], [1]) === 1.0
        @test_throws DimensionMismatch arc_scaling([0.5, 0.5], tail, head)
    end

    @testset "Size checks" begin
        (; tail, head) = diamond_network()
        @test_throws "tail and head need one entry per arc" IncidenceOperator(
            tail, head[1:4], ones(4), ones(5)
        )
        @test_throws "d2 needs one entry per arc" IncidenceTransposeOperator(
            tail, head, ones(4), ones(4)
        )
        A = IncidenceOperator(tail, head, ones(4), ones(5))
        @test_throws "operator of size (4, 5)" mul!(zeros(5), A, zeros(5))
        @test_throws "operator of size (5, 4)" mul!(zeros(5), transpose(A), zeros(4, 2))
    end
end

@testset verbose = true "Min-cost flow with gather/scatter operands" begin
    # Every variable of these LPs has two finite bounds, so the dual residual of `kkt_errors!`
    # is zero whatever the dual iterate: a solve stops on the primal residual and the gap alone.
    # Optimal values are therefore compared at a tight tolerance, and the operand types with
    # each other at the default one.
    tight = (; termination_reltol = 1.0e-8, max_kkt_passes = 100_000)

    @testset "Known optimum" begin
        net = diamond_network()
        (; milp_init, milp, state_op, state_r) = solve_flow(net, flow_algorithm(; tight...))
        @testset "$name" for (name, final) in (("plain", state_op), ("compiled", state_r))
            @test termination_status(final.stats) == MOI.OPTIMAL
            x = original_x(final, milp)
            @test x ≈ [2, 1, 1, 1, 2] rtol = 1.0e-6
            @test objective_value(x, milp_init) ≈ 9 rtol = 1.0e-6
        end
    end

    net = grid_network(StableRNG(1), 30, 40)

    @testset "Optimal value of a 1200-node grid" begin
        (; milp_init, milp, state, state_op, state_r) = solve_flow(net, flow_algorithm(; tight...))
        optimum = highs_optimal_value(net)
        @testset "$name" for (name, final) in
            (("sparse", state), ("plain", state_op), ("compiled", state_r))
            @test termination_status(final.stats) == MOI.OPTIMAL
            x = original_x(final, milp)
            @test objective_value(x, milp_init) ≈ optimum rtol = 1.0e-6
            @test is_feasible(x, milp_init; cons_tol = 1.0e-4)
        end
        @test unwrap(state_r.stats.kkt_passes) == state.stats.kkt_passes
    end

    # A scatter adds the arcs of a node in another order than a product by rows of the sparse
    # matrix, and XLA may reorder sums further, so the iterates agree to rounding amplified by
    # the iterations and not bit for bit.
    rtol = 1.0e-8

    @testset "Same solve as with the sparse matrix" begin
        (; milp_r, algo_r, state, state_op, state_r) = solve_flow(net, flow_algorithm())
        @test termination_status(state.stats) == MOI.OPTIMAL
        @testset "Plain" begin
            test_agreement(state, state_op; rtol)
        end
        @testset "Compiled" begin
            test_agreement(state, state_r; rtol)
        end
        @testset "No sparse matrix in the compiled program" begin
            @test milp_r.A isa IncidenceOperator
            @test milp_r.At isa IncidenceTransposeOperator
            # the constant arc scaling is part of the node scaling, so the only
            # floating-point arrays of the operands hold one entry per node
            @test isnothing(milp_r.A.d2) && isnothing(milp_r.At.d2)
            float_arrays = [
                getfield(op, name) for op in (milp_r.A, milp_r.At) for
                    name in fieldnames(typeof(op)) if
                    getfield(op, name) isa AbstractArray{<:AbstractFloat}
            ]
            @test !isempty(float_arrays) && all(a -> length(a) == net.nv, float_arrays)
            hlo = repr(@code_hlo solve!(state_r, milp_r, algo_r))
            @test occursin("stablehlo.gather", hlo)
            @test occursin("stablehlo.scatter", hlo)
            # the sparse formats launch their products as KernelAbstractions kernels
            @test !occursin("kernel_call", hlo)
        end
    end

    @testset "Batch of three cost vectors" begin
        costs = hcat(net.cost, reverse(net.cost), 2 .* net.cost)
        (; state, state_op, state_r) = solve_flow(net, flow_algorithm(); costs)
        @test termination_status(state.stats) == MOI.OPTIMAL
        @test size(unwrap(state_r.sol.x)) == size(costs)
        # guard against a vacuous comparison: the instances must not all be the same problem
        @test allunique(unwrap(state_r.stats.err.gap))
        @testset "Plain" begin
            test_agreement(state, state_op; rtol)
        end
        @testset "Compiled" begin
            test_agreement(state, state_r; rtol)
        end
    end
end
