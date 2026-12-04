using CoolPDLP
using KernelAbstractions: KernelAbstractions
using LinearAlgebra
using NNlib: NNlib
using Random
using SparseArrays

"""
    IncidenceOperator(tail, head, d1, d2)

Matrix-free `Diagonal(d1) * A * Diagonal(d2)`, where `A` is the node × arc incidence matrix of
the arcs `tail[a] → head[a]`: `+1` at the tail and `-1` at the head of every arc.

A product scatters over the arcs with `NNlib.scatter`, which Reactant compiles to
`stablehlo.scatter`. Parallel arcs are separate columns and a self loop is a zero column, as in
the sparse matrix assembled with duplicate entries summed. `d1` holds one entry per node. `d2`
holds one entry per arc, or is `nothing` for arcs that are not scaled: a scaling shared by all
arcs can be multiplied into `d1` instead, as [`with_incidence_operators`](@ref) does.

Under Reactant, `tail` and `head` must hold `Int64`: `Reactant.Ops.scatter` has no method
taking an update function together with indices of another type.
"""
struct IncidenceOperator{Vi, V, S}
    # TODO: with indices passed to `stablehlo.scatter` as they are, these could be `Int32`
    tail::Vi
    head::Vi
    # TODO: for a preconditioned incidence matrix, `d1` is `(2 deg)^(-1/2)` for a node of degree
    # `deg`: one floating-point entry per node, read by both products. A problem type that
    # supplies its own update steps could fold it into the dual step size.
    d1::V
    d2::S
    function IncidenceOperator{Vi, V, S}(tail, head, d1, d2) where {Vi, V, S}
        check_incidence(tail, head, d2)
        return new{Vi, V, S}(tail, head, d1, d2)
    end
end

"""
    IncidenceTransposeOperator(tail, head, d1, d2)

Transpose `Diagonal(d2) * Aᵀ * Diagonal(d1)` of the [`IncidenceOperator`](@ref) with the same
arguments. A product gathers over the arcs with `NNlib.gather`, which Reactant compiles to
`stablehlo.gather`.
"""
struct IncidenceTransposeOperator{Vi, V, S}
    tail::Vi
    head::Vi
    d1::V
    d2::S
    function IncidenceTransposeOperator{Vi, V, S}(tail, head, d1, d2) where {Vi, V, S}
        check_incidence(tail, head, d2)
        return new{Vi, V, S}(tail, head, d1, d2)
    end
end

const AnyIncidenceOperator = Union{IncidenceOperator, IncidenceTransposeOperator}

function IncidenceOperator(tail, head, d1, d2)
    return IncidenceOperator{typeof(tail), typeof(d1), typeof(d2)}(tail, head, d1, d2)
end
function IncidenceTransposeOperator(tail, head, d1, d2)
    return IncidenceTransposeOperator{typeof(tail), typeof(d1), typeof(d2)}(tail, head, d1, d2)
end

function check_incidence(tail, head, d2)
    Base.require_one_based_indexing(tail, head)
    if length(tail) != length(head)
        throw(
            DimensionMismatch(
                "tail and head need one entry per arc, got $(length(tail)) and $(length(head))"
            )
        )
    end
    return check_arc_scaling(d2, length(tail))
end

check_arc_scaling(::Nothing, ne) = nothing
function check_arc_scaling(d2, ne)
    Base.require_one_based_indexing(d2)
    if length(d2) != ne
        throw(DimensionMismatch("d2 needs one entry per arc, got $(length(d2)) for $ne arcs"))
    end
    return nothing
end

"""
    arc_scaling(d2, tail, head)

Return the scaling of the arcs `tail[a] → head[a]` as a number if `d2` has the same value on
every arc that is not a self loop, and the vector `d2` itself otherwise.

The column of a self loop is zero, so its entry of `d2` does not enter any product. The
preconditioner gives such a column the scaling 1, and every other column of an incidence matrix
the scaling `1 / √2`.
"""
function arc_scaling(d2::AbstractVector, tail, head)
    scalings = (d2[a] for a in eachindex(d2, tail, head) if tail[a] != head[a])
    isempty(scalings) && return one(eltype(d2))
    return allequal(scalings) ? first(scalings) : d2
end

function LinearAlgebra.transpose(op::IncidenceOperator)
    return IncidenceTransposeOperator(op.tail, op.head, op.d1, op.d2)
end
function LinearAlgebra.transpose(op::IncidenceTransposeOperator)
    return IncidenceOperator(op.tail, op.head, op.d1, op.d2)
end

nbnodes(op::AnyIncidenceOperator) = length(op.d1)
nbarcs(op::AnyIncidenceOperator) = length(op.tail)

Base.size(op::IncidenceOperator) = (nbnodes(op), nbarcs(op))
Base.size(op::IncidenceTransposeOperator) = (nbarcs(op), nbnodes(op))
Base.size(op::AnyIncidenceOperator, d::Integer) = d <= 2 ? size(op)[d] : 1
Base.eltype(op::AnyIncidenceOperator) = eltype(op.d1)
function KernelAbstractions.get_backend(op::AnyIncidenceOperator)
    return KernelAbstractions.get_backend(op.d1)
end

# `NNlib.gather` and `NNlib.scatter` index the last dimension of the data, while a batch holds
# one column per instance, with the nodes or the arcs along its first dimension
indexed_last(x::AbstractVector) = x
indexed_last(x::AbstractMatrix) = permutedims(x)
indexed_first(x::AbstractVector) = x
indexed_first(x::AbstractMatrix) = permutedims(x)

"""
    incidence_gather(y, tail, head)

Compute `Aᵀ * y`, whose entry for arc `a` is `y[tail[a]] - y[head[a]]`, for a vector `y` or a
batch with one column per instance.
"""
function incidence_gather(y::AbstractVecOrMat, tail, head)
    yl = indexed_last(y)
    return indexed_first(NNlib.gather(yl, tail) .- NNlib.gather(yl, head))
end

"""
    incidence_scatter(x, tail, head, nv)

Compute `A * x` for a network of `nv` nodes: `x[a]` is added to node `tail[a]` and subtracted
from node `head[a]`, for a vector `x` or a batch with one column per instance.
"""
function incidence_scatter(x::AbstractVecOrMat, tail, head, nv::Integer)
    xl = indexed_last(x)
    Ax = NNlib.scatter(+, xl, tail; dstsize = (size(xl)[1:(end - 1)]..., nv))
    NNlib.scatter!(-, Ax, xl, head)
    return indexed_first(Ax)
end

function check_product_sizes(c, op::AnyIncidenceOperator, b)
    if size(c, 1) != size(op, 1) || size(b, 1) != size(op, 2) || size(c, 2) != size(b, 2)
        throw(
            DimensionMismatch(
                "operator of size $(size(op)) with an input of size $(size(b)) and an output of size $(size(c))"
            )
        )
    end
    return nothing
end

scaled(d, x) = d .* x
scaled(::Nothing, x) = x

# `β === false` is the literal the solver passes to discard the previous content of `c`
function scale_into!(c, d, product, α::Number, β::Number)
    scaled_product = scaled(d, product)
    if β === false
        c .= α .* scaled_product
    else
        c .= α .* scaled_product .+ β .* c
    end
    return c
end

# TODO: a PDHG iteration calls these two products one after the other, each with its own pass
# over the arcs. A problem type that supplies the whole primal-dual update could do both in one.
function LinearAlgebra.mul!(c, op::IncidenceOperator, b, α::Number, β::Number)
    check_product_sizes(c, op, b)
    product = incidence_scatter(scaled(op.d2, b), op.tail, op.head, nbnodes(op))
    return scale_into!(c, op.d1, product, α, β)
end

function LinearAlgebra.mul!(c, op::IncidenceTransposeOperator, b, α::Number, β::Number)
    check_product_sizes(c, op, b)
    product = incidence_gather(op.d1 .* b, op.tail, op.head)
    return scale_into!(c, op.d2, product, α, β)
end

LinearAlgebra.mul!(c, op::AnyIncidenceOperator, b) = mul!(c, op, b, true, false)

"""
    incidence_matrix(nv, tail, head)

Build the sparse node × arc incidence matrix of the arcs `tail[a] → head[a]` on `nv` nodes.

Duplicate entries are summed, so the column of a self loop is zero.
"""
function incidence_matrix(nv::Integer, tail, head)
    Base.require_one_based_indexing(tail, head)
    arcs = eachindex(tail, head)
    values = vcat(ones(length(arcs)), -ones(length(arcs)))
    return sparse(vcat(tail, head), vcat(arcs, arcs), values, nv, length(arcs))
end

"""
    diamond_network()

Return a network of 4 nodes and 5 arcs whose minimum-cost flow is known.

Three units go from node 1 to node 4. The paths 1 → 2 → 4, 1 → 2 → 3 → 4 and 1 → 3 → 4 cost 2,
3 and 4 per unit, and the capacities of the arcs 2 → 4 and 1 → 2 limit the first one to one
unit and the first two together to two units. The only optimal flow is therefore
`[2, 1, 1, 1, 2]`, of cost 9.
"""
function diamond_network()
    return (;
        nv = 4,
        tail = [1, 1, 2, 2, 3],
        head = [2, 3, 4, 3, 4],
        cost = [1.0, 3.0, 1.0, 1.0, 1.0],
        capacity = [2.0, 2.0, 1.0, 2.0, 3.0],
        supply = [3.0, 0.0, 0.0, -3.0],
    )
end

"""
    grid_network(rng, rows, cols)

Build a random min-cost-flow network on a `rows × cols` grid of nodes.

Every node has an arc to its right neighbor and one to the node below, which has one back
(an antiparallel pair). Every seventh arc is duplicated with a cost and a capacity of its own
(parallel arcs), node 1 has a self loop, and one more node has no arc at all. Costs and
capacities are positive and finite, and the supplies are the node balances of a random flow
within the capacities, so the problem is feasible.
"""
function grid_network(rng::AbstractRNG, rows::Integer, cols::Integer)
    node = LinearIndices((rows, cols))
    tail, head = Int[], Int[]
    for j in 1:cols, i in 1:rows
        if j < cols
            push!(tail, node[i, j]); push!(head, node[i, j + 1])
        end
        if i < rows
            push!(tail, node[i, j]); push!(head, node[i + 1, j])
            push!(tail, node[i + 1, j]); push!(head, node[i, j])
        end
    end
    duplicated = 1:7:length(tail)
    tail, head = vcat(tail, tail[duplicated], 1), vcat(head, head[duplicated], 1)
    nv = rows * cols + 1
    ne = length(tail)
    cost = 1 .+ 19 .* rand(rng, ne)
    capacity = 1 .+ 9 .* rand(rng, ne)
    supply = incidence_matrix(nv, tail, head) * (capacity .* rand(rng, ne))
    return (; nv, tail, head, cost, capacity, supply)
end

"""
    flow_milp(net; costs=net.cost)

Build the min-cost-flow LP of `net` with its incidence matrix stored as a sparse matrix:

    min cᵀx   s.t.   A * x = supply,   0 ≤ x ≤ capacity

`costs` may be a matrix with one column per instance of a batch.
"""
function flow_milp(net; costs = net.cost)
    A = incidence_matrix(net.nv, net.tail, net.head)
    # TODO: every row is an equality and every lower bound is zero, but the solver's
    # projections and KKT errors handle them as general two-sided bounds. A problem type that
    # supplies these steps could use the standard form directly.
    return MILP(;
        c = costs, lv = zero(net.capacity), uv = net.capacity,
        A, At = sparse(transpose(A)), lc = net.supply, uc = copy(net.supply),
    )
end

"""
    with_incidence_operators(milp, net)

Return the preconditioned `milp` of `net` with its sparse constraint matrices replaced by an
[`IncidenceOperator`](@ref) and its transpose, carrying the scalings of the preconditioner.

If [`arc_scaling`](@ref) finds the column scaling constant, the operators hold it multiplied
into the row scaling and no array with one entry per arc. Otherwise they hold both diagonals.
"""
function with_incidence_operators(milp::MILP, net)
    (; c, c0, lv, uv, lc, uc, D1, D2, int_var) = milp
    (; tail, head) = net
    d2 = arc_scaling(D2.diag, tail, head)
    # TODO: `MILP` has no other way to receive products than its fields `A` and `At`, and
    # preprocessing needs matrices there, hence this replacement after the fact. A problem type
    # that supplies its own products would be built once and need neither.
    A = if d2 isa Number
        IncidenceOperator(tail, head, d2 .* D1.diag, nothing)
    else
        IncidenceOperator(tail, head, D1.diag, d2)
    end
    return MILP(; c, c0, lv, uv, A, At = transpose(A), lc, uc, D1, D2, int_var)
end
