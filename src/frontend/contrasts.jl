# inla()'s `contrasts`, R's `contrasts` argument of model.matrix: the coding
# of factors among the fixed effects, by StatsModels' codings or R's names.
# Ordered factors (CategoricalArrays' ordered arrays, through the package's
# extension INLACategoricalArraysExt) take R's default for them, contr.poly.

"""
    RContrasts(name; levels = nothing)
    RContrasts(matrix, colnames = string.(1:size(matrix, 2)); levels = nothing)

R's contrasts as a StatsModels contrast coding, with R's matrices and R's
names of the columns (the factor's name followed by the column's): by name,
`"contr.treatment"` (indicators of all levels but the first, named by their
levels), `"contr.SAS"` (all but the last), `"contr.sum"` (the last level
`-1` in every column, named 1, 2, …), `"contr.helmert"` (named 1, 2, …) and
`"contr.poly"` (orthonormal polynomials in the levels' positions, named
`.L`, `.Q`, `.C`, `^4`, …, see [`r_contr_poly`](@ref)); or a matrix with
one row per level and its columns' names, as R takes a contrast matrix and
its `colnames` (1, 2, … when it has none). `levels` fixes the order of the
levels (R's `levels` of the factor; by default the data's: a
`CategoricalArray`'s levels, the sorted values otherwise).

[`inla`](@ref) takes them, by name or as `RContrasts`, in `contrasts`. As in
R, the default is `contr.treatment`, and `contr.poly` for an ordered factor
(an ordered `CategoricalArray`, with CategoricalArrays loaded).
"""
struct RContrasts{N <: Numerics} <: StatsModels.AbstractContrasts
    name::Symbol
    matrix::Union{Nothing, Matrix{Float64}}
    colnames::Vector{String}
    levels::Union{Nothing, Vector}
    numerics::N
end

const R_CONTRASTS = (:treatment, :SAS, :sum, :helmert, :poly)

function RContrasts(name::Union{AbstractString, Symbol}; levels = nothing)
    s = String(name)
    short = Symbol(startswith(s, "contr.") ? s[7:end] : s)
    short in R_CONTRASTS ||
        throw(ArgumentError("unknown contrasts $(repr(s)); R's are " * join(("\"contr.$c\"" for c in R_CONTRASTS), ", ")))
    return RContrasts(short, nothing, String[], levels === nothing ? nothing : collect(levels), ExactNumerics())
end

RContrasts(matrix::AbstractMatrix, colnames = string.(1:size(matrix, 2)); levels = nothing) =
    RContrasts(:matrix, Matrix{Float64}(matrix), String.(collect(colnames)), levels === nothing ? nothing : collect(levels),
               ExactNumerics())

# The contrasts computed with a fit's numerics (contr.poly's arithmetic).
contrasts_numerics(C::RContrasts, numerics::Numerics) = RContrasts(C.name, C.matrix, C.colnames, C.levels, numerics)
contrasts_numerics(C, ::Numerics) = C

StatsModels.DataAPI.levels(C::RContrasts) = C.levels

function StatsModels.contrasts_matrix(C::RContrasts, baseind, n)
    C.name === :treatment && return Matrix(1.0I, n, n)[:, 2:n]
    C.name === :SAS && return Matrix(1.0I, n, n)[:, 1:(n - 1)]
    C.name === :sum && return [Matrix(1.0I, n - 1, n - 1); fill(-1.0, 1, n - 1)]
    C.name === :helmert && return [j == i - 1 ? Float64(j) : j < i - 1 ? 0.0 : -1.0 for i in 1:n, j in 1:(n - 1)]
    C.name === :poly && return r_contr_poly(n, C.numerics)
    size(C.matrix, 1) == n || throw(DimensionMismatch("the contrast matrix has $(size(C.matrix, 1)) rows for $n levels"))
    return C.matrix
end

function StatsAPI.coefnames(C::RContrasts, levels::AbstractVector, baseind::Integer)
    n = length(levels)
    C.name === :treatment && return levels[2:n]
    C.name === :SAS && return levels[1:(n - 1)]
    C.name in (:sum, :helmert) && return string.(1:(n - 1))
    C.name === :poly && return [k <= 3 ? (".L", ".Q", ".C")[k] : "^$k" for k in 1:(n - 1)]
    return C.colnames
end

"""
    r_contr_poly(n, numerics = ExactNumerics())

R's `contr.poly(n)`: the orthonormal polynomial contrasts of `n` ordered
levels (`n × (n - 1)`), the `Q` of the QR factorisation of the monomials
`yᵢʲ` (`j = 0, …, n - 1`) of the levels' centred positions
`yᵢ = i - (n + 1)/2`, signed by the diagonal of its `R`, without its
constant column: column `k` is the polynomial of degree `k` with a positive
leading coefficient.

They are computed by the Lanczos recurrence (the QR of those monomials,
without forming them) with full reorthogonalisation, accurate to rounding
for any `n`. Under [`INLACompat`](@ref) with INLACompatGPL they are R's bit
for bit, by R's QR of the monomials (LINPACK's `dqrdc2` on R's reference
BLAS), for `n < 23`. From 23 levels on, that QR finds the monomials of the
highest degrees collinear (to its tolerance, 1e-7), so that `qr.qy` applies
only its first `rank` reflections, and from 24 levels on it pivots them to
the end; `contr.poly` ignores both, and R's columns of the highest degrees
(from degree 21 on, for 23 levels) are not the polynomials they are named
after (an R bug, which the package corrects under both numerics).
"""
r_contr_poly(n::Integer, ::Numerics = ExactNumerics()) = r_contr_poly(MITBackend(), n)
r_contr_poly(n::Integer, ::INLACompat) = r_contr_poly(n < R_CONTR_POLY_RANK_DEFICIENT ? gpl_backend() : MITBackend(), n)

# The number of levels from which R's QR finds the monomials rank deficient.
const R_CONTR_POLY_RANK_DEFICIENT = 23

function r_contr_poly(::MITBackend, n::Integer)
    y = (1:n) .- (n + 1) / 2
    Q = zeros(n, n)
    Q[:, 1] .= 1 / sqrt(n)
    for j in 2:n
        v = y .* view(Q, :, j - 1)
        for _ in 1:2, k in 1:(j - 1)
            q = view(Q, :, k)
            v .-= dot(q, v) .* q
        end
        Q[:, j] .= v ./ norm(v)
    end
    return Q[:, 2:n]
end

"""
    ordered_factor(column)

Whether a data column is an ordered factor, which R codes with `contr.poly`
by default: an ordered `CategoricalArray` (with CategoricalArrays loaded).
"""
ordered_factor(column) = false

# The StatsModels hints for the fixed effects' factors: inla()'s `contrasts`
# (a coding, R's name of one, or a matrix, by factor) with the fit's
# numerics, and R's contr.poly for the other ordered factors among `vars`.
function contrast_hints(contrasts, numerics::Numerics, covariates = (;), vars = Symbol[])
    hints = Dict{Symbol, Any}()
    contrasts === nothing || for (k, v) in pairs(contrasts)
        hints[Symbol(k)] = contrasts_numerics(contrast_coding(v), numerics)
    end
    for v in vars
        haskey(hints, v) || !hasproperty(covariates, v) || !ordered_factor(getproperty(covariates, v)) ||
            (hints[v] = contrasts_numerics(RContrasts(:poly), numerics))
    end
    return hints
end
contrast_coding(c::StatsModels.AbstractContrasts) = c
contrast_coding(c::Union{AbstractString, Symbol}) = RContrasts(c)
contrast_coding(c::AbstractMatrix) = RContrasts(c)
contrast_coding(c) = throw(ArgumentError("contrasts are StatsModels codings, R's names or matrices, not $(repr(c))"))
