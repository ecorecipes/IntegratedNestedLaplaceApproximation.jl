# inlabru's hierarchical mesh bases (make_hierarchical_mesh_basis) and SPDE
# models in such a basis (inla.spde2.pcmatern_B): a function space spanned by
# combinations of a mesh's basis functions, its Matérn model's matrices
# Bᵀ Mₖ B, and the mapper B of its components. Docs: docs/src/guide/bru.md.

"""
    hierarchical_mesh_basis(mesh; forward = true, method = :graphdistance, alpha = 1, numerics = ExactNumerics())

Hierarchical basis functions on a mesh (inlabru's experimental
`make_hierarchical_mesh_basis`): a sparse `n × n` matrix `B` whose columns
are combinations of the mesh's `n` basis functions, for the reparameterised
SPDE models of [`ReparamSpace`](@ref). The mesh's nodes are linked as its
stiffness matrix `G₁` links them (its non-zero off-diagonal values;
[`fem_matrices`](@ref) under `numerics`), and distances are numbers of links.
The first function is centred at the first node and reaches as far as the
node farthest from it (the first node of each further part of the mesh
starts another); each next one is centred at the node farthest from the
centres so far (the first such, by number), and reaches as far as that
distance `r`: it is 1 at its centre and 0 from distance `r` on. Inside, by
`method`:

* `:graphdistance` (inlabru's default): `1 - d/r` at distance `d`;
* `:laplace`: the harmonic extension under `G₁` (`alpha = 1`), under the
  biharmonic `G₂` (`alpha = 2`), or their mixture `(2 - α) x₁ + (α - 1) x₂`;
* `:laplace2`: the extension under the operator `(2 - α) G₁ + (α - 1) G₂`;
* `:graphlaplace`, `:graphlaplace2`: as these, with the graph Laplacian of
  the links and its square for `G₁` and `G₂`.

`alpha = nothing` takes `(1 + d)/2` for a mesh of dimension `d`. The columns
come in the order of their centres, or the reverse without `forward`.
Under [`INLACompat`](@ref), `:graphdistance` gives inlabru's matrix bit for
bit; the others solve their systems with Julia's sparse solvers, where R's
Matrix package solves them with its own (agreeing to rounding). inlabru
documents `:laplace` and `alpha = (1 + d)/2` as the defaults, but its code
takes `:graphdistance` and `alpha = 1`, as here (inlabru bug 017; the fork
`ecorecipes/inlabru`'s `fix/017-hierarchical-basis-documented-defaults` documents the code's defaults).
"""
function hierarchical_mesh_basis(mesh::AbstractMesh; forward::Bool = true, method::Symbol = :graphdistance,
                                 alpha::Union{Nothing, Real} = 1, numerics::Numerics = ExactNumerics())
    α = alpha === nothing ? (1 + manifold_dim(mesh)) / 2 : Float64(alpha)
    1 <= α <= 2 || throw(ArgumentError("alpha must lie in [1, 2]"))
    method in (:graphdistance, :laplace, :laplace2, :graphlaplace, :graphlaplace2) ||
        throw(ArgumentError("method must be :graphdistance, :laplace, :laplace2, :graphlaplace or :graphlaplace2"))
    fem = fem_matrices(mesh, 2; numerics)
    G1, G2 = SparseMatrixCSC{Float64, Int}(sparse(fem.g1)), SparseMatrixCSC{Float64, Int}(sparse(fem.g2))
    n = size(G1, 1)
    links = [Int[] for _ in 1:n]
    rows, vals = rowvals(G1), nonzeros(G1)
    for j in 1:n, p in nzrange(G1, j)
        i = rows[p]
        i != j && vals[p] != 0 && push!(links[j], i)
    end
    if method in (:graphlaplace, :graphlaplace2)
        A = sparse([i for j in 1:n for i in links[j]], [j for j in 1:n for _ in links[j]], 1.0, n, n)
        G1 = sparse(Diagonal(vec(sum(A; dims = 2)))) - A
        G2 = G1 * G1
    end
    columns = Tuple{Vector{Int}, Vector{Float64}}[]
    function add_function!(start, distance, radius)
        inner = [i for i in 1:n if distance[i] < radius && i != start]
        isempty(inner) && return push!(columns, ([start], [1.0]))
        values = basis_function_values(method, α, start, inner, distance, radius, G1, G2)
        return push!(columns, (vcat(start, inner), values))
    end
    # Breadth-first distances from `start` up to `radius` (all, by default).
    function distances(start; radius = typemax(Int))
        d = fill(Inf, n)
        d[start] = 0
        front, level = [start], 0
        while !isempty(front) && level < radius
            level += 1
            next = Int[]
            for i in front, k in links[i]
                isinf(d[k]) && (d[k] = level; push!(next, k))
            end
            front = next
        end
        return d
    end
    D = fill(Inf, n)
    while any(isinf, D)
        start = findfirst(isinf, D)
        local_d = distances(start)
        reached = findall(isfinite, local_d)
        radius = Int(maximum(local_d[reached]))
        D[reached] .= local_d[reached]
        add_function!(start, local_d, radius)
    end
    while any(>(0), D)
        start = argmax(D)
        radius = Int(D[start])
        local_d = distances(start; radius)
        D .= min.(D, local_d)
        add_function!(start, local_d, radius)
    end
    k = length(columns)
    I = reduce(vcat, first.(columns))
    J = reduce(vcat, [fill(forward ? c : k + 1 - c, length(first(columns[c]))) for c in 1:k])
    return sparse(I, J, reduce(vcat, last.(columns)), n, k)
end

# A basis function's values at its centre and inner nodes.
function basis_function_values(method::Symbol, α, start, inner, distance, radius, G1, G2)
    method === :graphdistance && return vcat(1.0, [(radius - distance[i]) / radius for i in inner])
    extension(G) = vcat(1.0, -(G[inner, inner] \ Vector(G[inner, start])))
    if method in (:laplace, :graphlaplace)
        values = zeros(length(inner) + 1)
        α < 2 && (values .+= (2 - α) .* extension(G1))
        α > 1 && (values .+= (α - 1) .* extension(G2))
        return values
    end
    return extension((2 - α) .* G1 .+ (α - 1) .* G2)
end

"""
    ReparamSpace(mesh, B)

The function space spanned by combinations of a mesh's basis functions:
column `j` of `B` (`nbasis(mesh) × k`, sparse) holds the weights of the
`j`th function, such as [`hierarchical_mesh_basis`](@ref)'s. Its
[`basis`](@ref) at points is the mesh's times `B` (R's sparse product under
[`INLACompat`](@ref)). [`spde2_pcmatern`](@ref)`(ReparamSpace(mesh, B); ...)`
is the mesh's Matérn model in this basis (inlabru's
`inla.spde2.pcmatern_B`): its matrices are `Bᵀ Mₖ B`, as inlabru computes
them, and a component of it is mapped by
[`ReparamMapper`](@ref)`(MeshMapper(mesh), B)`, the latent values being the
weights of the functions. As inlabru's, `B` is square and the model
stationary.
"""
struct ReparamSpace{M <: AbstractMesh} <: AbstractMesh
    mesh::M
    B::SparseMatrixCSC{Float64, Int}
    function ReparamSpace(mesh::M, B::AbstractMatrix) where {M <: AbstractMesh}
        size(B, 1) == nbasis(mesh) ||
            throw(DimensionMismatch("B has $(size(B, 1)) rows for a mesh of $(nbasis(mesh)) basis functions"))
        return new{M}(mesh, SparseMatrixCSC{Float64, Int}(sparse(B)))
    end
end

nbasis(s::ReparamSpace) = size(s.B, 2)
manifold_dim(s::ReparamSpace) = manifold_dim(s.mesh)
basis(s::ReparamSpace, points; numerics::Numerics = ExactNumerics(), kwargs...) =
    isempty(kwargs) ? sparse_product(basis(s.mesh, points; numerics), s.B, numerics) :
    spde_basis(s, points; numerics, kwargs...)                                      # groups and replicates
Base.show(io::IO, s::ReparamSpace) = print(io, "ReparamSpace(", s.mesh, ", ", nbasis(s), " functions)")

function spde2_pcmatern(space::ReparamSpace; n_iid_group::Integer = 1, numerics::Numerics = ExactNumerics(), kwargs...)
    size(space.B, 2) == size(space.B, 1) ||
        throw(DimensionMismatch("the basis of a reparameterised SPDE model is square (as inlabru's)"))
    n_iid_group == 1 || throw(ArgumentError("a reparameterised SPDE model has one group (as inlabru's)"))
    return reparametrised(spde2_pcmatern(space.mesh; numerics, kwargs...), space, numerics)
end

# The model `m` of a mesh in the basis of `space`: Bᵀ Mₖ B, R's products
# (t(B) %*% M %*% B) under INLACompat, with the model's B matrices, priors and
# Matérn parameters.
function reparametrised(m::SPDE2, space::ReparamSpace, numerics::Numerics)
    Bt = SparseMatrixCSC{Float64, Int}(sparse(transpose(space.B)))
    M = map(A -> sparse_product(sparse_product(Bt, A, numerics), space.B, numerics), m.matrices)
    return SPDE2(space, M, m.B, m.hyper; transform = m.transform, kind = m.kind, n_iid_group = m.n_iid_group,
                 numerics, matern = m.matern)
end

# A fit under other numerics rebuilds the matrices in them (R's products).
function with_numerics(m::SPDE2{<:ReparamSpace}, numerics::Numerics)
    (m.matern === nothing || (m.numerics isa INLACompat) == (numerics isa INLACompat)) && return m
    a = m.matern
    base = matern_model(m.mesh.mesh, a.alpha, a.B_tau, a.B_kappa, m.hyper, m.kind, a.fractional_method,
                        m.n_iid_group; numerics)
    return reparametrised(base, m.mesh, numerics)
end

model_mapper(m::SPDE2{<:ReparamSpace}) = ReparamMapper(MeshMapper(m.mesh.mesh), m.mesh.B)
