# The second-order random walk on a regular lattice, a thin-plate spline
# (R-INLA's `rw2d`). Docs: docs/src/guide/inla.md.

"""
    RW2D(nrow, ncol; cyclic = false, zero_boundary = false, scale_model = false, precision = nothing,
         numerics = ExactNumerics())

The second-order random walk on a regular `nrow × ncol` lattice (R-INLA's
`rw2d`), a discretised thin-plate spline. Node `k = i + (j - 1) nrow` is the
cell in row `i` and column `j` (R-INLA's `inla.lattice2node`), and the term's
values are `1, …, nrow·ncol`. The precision is `Q = τ c R` with the
discretised thin-plate penalty `∫ f_xx² + 2f_xy² + f_yy²`,

    R = I ⊗ R₂ + R₂ ⊗ I + 2 R₁ ⊗ R₁,

`R₁` and `R₂` being the first- and second-order random-walk structures
along the columns and rows (`R₁ ⊗ R₁` from the mixed differences). In the
interior its stencil is 20 at the centre, -8 at the axis neighbours, 2 at the
diagonal neighbours and 1 two steps along an axis; near the edges the
missing differences give R-INLA's boundary values (corner diagonal 4). The
null space is spanned by `1`, `i` and `j`, so the rank deficiency is 3.

* `cyclic = true` puts the lattice on a torus (circulant `R₁`, `R₂`; rank
  deficiency 1; at least 5 rows and columns);
* `zero_boundary = true` (R-INLA's `bvalue = 0`) conditions on zeros outside
  the lattice, which gives the interior stencil everywhere and a proper model;
* `scale_model = true` scales `R` so that the geometric mean of the marginal
  variances, under constraints spanning the null space, is one
  (`GMRFLib_rw2d_scale`; exact, or R-INLA's regularised computation under
  [`INLACompat`](@ref)).

`constr = true` (the default) is one sum-to-zero constraint. The normalising
constant is R-INLA's `(N - r)(log(1/√(2π)) + ½ log τ)`. Under
[`INLACompat`](@ref) the precision is stored on R-INLA's graph, GMRFLib's
5 × 5 lattice neighbourhood of each cell, with zeros outside the stencil.

Hyperparameter: `log τ` (`LogGamma(1, 5e-5)`, initial 4).
"""
struct RW2D <: AbstractLatentModel
    nrow::Int
    ncol::Int
    cyclic::Bool
    zero_boundary::Bool
    scale_model::Bool
    structure::SparseMatrixCSC{Float64, Int}
    scale_constant::Float64
    precision::Hyperparameter
end

function RW2D(nrow::Integer, ncol::Integer; cyclic::Bool = false, zero_boundary::Bool = false,
              scale_model::Bool = false, precision = nothing, numerics::Numerics = ExactNumerics())
    nrow >= 3 && ncol >= 3 || throw(ArgumentError("rw2d needs at least 3 rows and 3 columns"))
    cyclic && zero_boundary && throw(ArgumentError("rw2d cannot be both cyclic and with a zero boundary"))
    R = rw2d_structure(nrow, ncol, cyclic, zero_boundary)
    # R-INLA's graph is GMRFLib's 5 × 5 lattice neighbourhood, zeros outside the stencil.
    numerics isa INLACompat && (R = on_pattern(R, gmrflib_lattice_pattern(nrow, ncol, 2, 2, cyclic)))
    m = RW2D(nrow, ncol, cyclic, zero_boundary, scale_model, R, 1.0, override(default_log_precision(), precision))
    scale_model || return m
    return RW2D(nrow, ncol, cyclic, zero_boundary, true, R, rw2d_scale_constant(m, numerics), m.precision)
end

"""
    gmrflib_lattice_pattern(nrow, ncol, nb_row, nb_col, cyclic)

The pattern of GMRFLib's lattice graph (`GMRFLib_graph_mk_lattice`) with the
diagonal: each cell of the `nrow × ncol` lattice (node `i + (j - 1) nrow`)
and the cells at most `nb_row` rows and `nb_col` columns away, on the torus if
`cyclic`. R-INLA's rw2d and matern2d take it as their graph, whose entries
outside the stencil are zeros.
"""
function gmrflib_lattice_pattern(nrow::Integer, ncol::Integer, nb_row::Integer, nb_col::Integer, cyclic::Bool)
    nb_row, nb_col = min(nrow - 1, nb_row), min(ncol - 1, nb_col)
    I, J = Int[], Int[]
    for j in 0:(ncol - 1), i in 0:(nrow - 1)
        rows = cyclic ? ((i - nb_row):(i + nb_row)) : (max(0, i - nb_row):min(nrow - 1, i + nb_row))
        cols = cyclic ? ((j - nb_col):(j + nb_col)) : (max(0, j - nb_col):min(ncol - 1, j + nb_col))
        for jj in cols, ii in rows
            push!(I, mod(ii, nrow) + mod(jj, ncol) * nrow + 1)
            push!(J, i + j * nrow + 1)
        end
    end
    n = nrow * ncol
    return sparse(I, J, fill(true, length(I)), n, n, |)
end

# The entries of A on `pattern`, which contains A's, explicit zeros elsewhere.
function on_pattern(A::SparseMatrixCSC, pattern::SparseMatrixCSC{Bool})
    I, J, _ = findnz(pattern)
    return sparse(I, J, [A[i, j] for (i, j) in zip(I, J)], size(A)...)
end

# a S with S's stored entries, explicit zeros included (a .* S drops them).
scale_entries(S::SparseMatrixCSC, a) = SparseMatrixCSC(size(S)..., copy(S.colptr), copy(S.rowval), a .* nonzeros(S))

function rw2d_structure(nrow, ncol, cyclic, zero_boundary)
    # first- and second-order structures along one axis of length k
    function axis(order, k)
        cyclic && return cyclic_rw_structure(order, k)
        if zero_boundary
            stencil = order == 1 ? (2.0, -1.0) : (6.0, -4.0, 1.0)
            return spdiagm((d => fill(stencil[abs(d) + 1], k - abs(d)) for d in -order:order)...)
        end
        return rw_structure(order, 1.0:k)
    end
    Ir, Ic = sparse(1.0I, nrow, nrow), sparse(1.0I, ncol, ncol)
    return kron(Ic, axis(2, nrow)) + kron(axis(2, ncol), Ir) + 2 * kron(axis(1, ncol), axis(1, nrow))
end

nlatent(m::RW2D) = m.nrow * m.ncol
nvalues(m::RW2D) = nlatent(m)
hyperparameters(m::RW2D) = [m.precision]
precision(m::RW2D, θ) = scale_entries(m.structure, exp(θ[1]) * m.scale_constant)
# GMRFLib_rw2d: c (τ s) with τ by libamath's exp.
precision(m::RW2D, θ::AbstractVector{Float64}, ::INLACompat) = scale_entries(m.structure, amath_exp(θ[1]) * m.scale_constant)
intrinsic_rank_deficiency(m::RW2D) = m.zero_boundary ? 0 : m.cyclic ? 1 : 3
default_constr(::RW2D) = true
log_normalizing_constant(m::RW2D, θ, r) = precision_constant(nlatent(m), r, θ[1])
function bind_values(m::RW2D, values; numerics = ExactNumerics())
    check_nvalues(m, values)
    m.scale_model || numerics isa INLACompat || return m
    return RW2D(m.nrow, m.ncol; cyclic = m.cyclic, zero_boundary = m.zero_boundary, scale_model = m.scale_model,
                precision = m.precision, numerics = numerics)
end

function null_space(m::RW2D)
    m.zero_boundary && return zeros(nlatent(m), 0)
    m.cyclic && return ones(nlatent(m), 1)
    i = repeat(0:(m.nrow - 1), m.ncol)
    j = repeat(0:(m.ncol - 1); inner = m.nrow)
    return hcat(ones(nlatent(m)), i .- m.nrow / 2, j .- m.ncol / 2)
end

# exp(mean log Σᵢᵢ) for Σ the covariance of R under constraints spanning its
# null space (R-INLA's GMRFLib_rw2d_scale: rows 1, i - nrow/2, j - ncol/2).
function rw2d_scale_constant(m::RW2D, ::Numerics)
    R = m.structure
    N = null_space(m)
    n = size(R, 1)
    v = size(N, 2) == 0 ? diag(inv(Matrix(R))) : constrained_variances(R, Matrix(N'), N)
    return scaling_constant(v, ones(n), n)
end

# GMRFLib_rw2d_scale: Q⁻¹ of R + √ε ε^¼ I on R-INLA's lattice graph under
# those constraints (none with a zero boundary, nor the ridge) by GMRFLib, then
# exp(Σᵢ log Σᵢᵢ / n) with libamath's log and exp.
function rw2d_scale_constant(m::RW2D, ::INLACompat)
    n = nlatent(m)
    N = null_space(m)
    constraint = size(N, 2) == 0 ? nothing : GMRFLibConstraint(Matrix(N'), zeros(size(N, 2)); scale = true)
    ridge = constraint === nothing ? 0.0 : GSL_SQRT_DBL_EPSILON * GSL_ROOT4_DBL_EPSILON
    Σ = gmrflib_scale_qinv(m.structure, constraint; ridge = ridge)
    s = 0.0
    for i in 1:n
        s += amath_log(Σ[i, i])
    end
    return amath_exp(s / n)
end

"""
    RW2DIID(nrow, ncol; cyclic = false, zero_boundary = false, precision = nothing, phi = nothing,
            numerics = ExactNumerics())

R-INLA's `rw2diid`: the [`BYM2`](@ref) construction with a scaled
[`RW2D`](@ref) structure `R*` on the `nrow × ncol` lattice in place of the
scaled Besag model. The latent vector is `(η, u)` of length `2n`,
`η = (√(1 - φ) v + √φ u)/√τ` with `v ~ N(0, I)`, so

    Q = [τ/(1-φ) I   -√(φτ)/(1-φ) I;  -√(φτ)/(1-φ) I   φ/(1-φ) I + R*].

The term's values `1, …, n` index `η`. `constr = true` (the default) is one
sum-to-zero constraint on `u`; the rank deficiency is that of `R*` (3).

Hyperparameters: `log τ` (`PCPrecision(1, 0.01)`, initial 4) and `logit φ`
(initial 3) with the PC prior of [`PCBYM2Phi`](@ref) (`u = 0.5`, `α = 0.5`;
`phi = PCBYM2Phi(u, α)` changes them) for the eigenvalues of `R*`. Under [`INLACompat`](@ref) the φ prior is
R-INLA's table (`inla.pc.rw2diid.phi`), which approximates `R*` by the
squared Laplacian on a torus 1.55 times larger (see [`rw2diid_phi_table`](@ref)).

As for BYM2, R-INLA's normalising constant omits `(n - r) log(1/√(2π))` of
the `u` part; it is included here.
"""
struct RW2DIID <: AbstractLatentModel
    rw2d::RW2D
    precision::Hyperparameter
    phi::Hyperparameter
end

function RW2DIID(nrow::Integer, ncol::Integer; cyclic::Bool = false, zero_boundary::Bool = false, precision = nothing,
                 phi = nothing, numerics::Numerics = ExactNumerics())
    rw = RW2D(nrow, ncol; cyclic = cyclic, zero_boundary = zero_boundary, scale_model = true, numerics = numerics)
    τ = Hyperparameter("Log precision", LogTransform(), PCPrecision(1.0, 0.01), 4.0; user_name = "Precision")
    φ = override(Hyperparameter("Logit phi", LogitTransform(), PCBYM2Phi(0.5, 0.5), 3.0; user_name = "Phi"), phi)
    return RW2DIID(rw, override(τ, precision), attach_phi_prior(φ, (u, α) -> rw2diid_phi_prior(rw, u, α, numerics)))
end

nlatent(m::RW2DIID) = 2 * nlatent(m.rw2d)
nvalues(m::RW2DIID) = nlatent(m.rw2d)
hyperparameters(m::RW2DIID) = [m.precision, m.phi]
default_constr(::RW2DIID) = true
intrinsic_rank_deficiency(m::RW2DIID) = intrinsic_rank_deficiency(m.rw2d)
sum_to_zero_constraints(m::RW2DIID) = LinearConstraints([zeros(1, nvalues(m)) ones(1, nvalues(m))], [0.0])

precision(m::RW2DIID, θ) = rw2diid_precision(m, exp(θ[1]), to_user(LogitTransform(), θ[2]), precision(m.rw2d, [0.0]))

# Qfunc_rw2diid (inla-Qfunc.c): libamath's exp for τ and φ = 1/(1 + exp(-θ₂)),
# and the scaled rw2d as GMRFLib_rw2d evaluates it.
precision(m::RW2DIID, θ::AbstractVector{Float64}, numerics::INLACompat) =
    rw2diid_precision(m, amath_exp(θ[1]), 1.0 / (1.0 + amath_exp(-θ[2])), precision(m.rw2d, [0.0], numerics))

# The u block keeps the rw2d structure's pattern (R-INLA's graph, with the
# stencil's zero entries), φ/(1 - φ) added to its diagonal.
function rw2diid_precision(m::RW2DIID, τ, φ, R)
    n = nvalues(m)
    E = sparse(1.0I, n, n)
    d = φ / (1 - φ)
    U = SparseMatrixCSC{promote_type(typeof(d), eltype(R))}(R)
    for i in 1:n
        U[i, i] = d + U[i, i]
    end
    return [(τ / (1 - φ)) * E (-sqrt(φ * τ) / (1 - φ)) * E;
            (-sqrt(φ * τ) / (1 - φ)) * E U]
end

function log_normalizing_constant(m::RW2DIID, θ, r)
    n = nvalues(m)
    φ = to_user(LogitTransform(), θ[2])
    return (2n - r) * LOG_NORMC_GAUSSIAN + n / 2 * (θ[1] - log1p(-φ))
end

function bind_values(m::RW2DIID, values; numerics = ExactNumerics())
    check_nvalues(m, values)
    rw = bind_values(m.rw2d, 1:nvalues(m); numerics = numerics)
    return RW2DIID(rw, m.precision, attach_phi_prior(m.phi, (u, α) -> rw2diid_phi_prior(rw, u, α, numerics)))
end

"""
    rw2diid_phi_prior(rw2d, u, α, numerics)

The default prior of `logit φ` in [`RW2DIID`](@ref): [`PCBYM2Phi`](@ref)
for the eigenvalues of the scaled rw2d structure, or under
[`INLACompat`](@ref) R-INLA's table ([`rw2diid_phi_table`](@ref)).
"""
function rw2diid_phi_prior(rw::RW2D, u::Real, α::Real, numerics::Numerics)
    γ = sort(eigvals(Symmetric(Matrix(precision(rw, [0.0])))); rev = true)
    k = intrinsic_rank_deficiency(rw)
    n = length(γ)
    γinv = vcat(1 ./ γ[1:(n - k)], zeros(k))
    numerics isa INLACompat || return PCBYM2Phi(γinv, u, α)
    return with_numerics(() -> PCBYM2Phi(γinv, u, α; table = rw2diid_phi_table(rw.nrow, rw.ncol, u, α)), numerics)
end

"""
    rw2diid_phi_table(nrow, ncol, u, α)

R-INLA's table of the PC prior of `logit φ` for `rw2diid`
(`inla.pc.rw2diid.phi`), in R's arithmetic. The lattice is enlarged by 1.55
in each direction to the next size with only the factors 2, 3 and 5, and the
scaled rw2d structure is approximated by the squared five-point Laplacian on
that torus, scaled so that the generalised-inverse variance is one
([`rw2diid_eigenvalues`](@ref)). The distances `√(-Σᵢ log(1 + φ(1/γᵢ - 1)))`
at `logit φ ∈ {-15, …, 12}` (1000 points) then go through the same table
construction as BYM2's (see [`bym2_phi_prior`](@ref)).
"""
function rw2diid_phi_table(nrow, ncol, u, α)
    good = [2^i * 3^j * 5^k for i in 0:12, j in 0:7, k in 0:5]
    good = sort(filter(s -> 8 <= s <= 4096, vec(good)))
    n1, n2 = (good[findfirst(>=(1.55 * s), good)] for s in (nrow, ncol))
    e = sort(rw2diid_eigenvalues(n1, n2); rev = true)
    N = length(e)
    γinvm1 = vcat(1 ./ e[1:(N - 1)], 0.0) .- 1.0
    φ = 1 ./ (1 .+ libm_exp.(.-r_seq(-15.0, 12.0, 1000)))
    d = map(φ) do p
        bb = r_sum(libm_log1p.(p .* γinvm1))                                    # R sums in order
        return bb <= 0.0 ? sqrt(0.0 - bb) : 0.0
    end
    return pc_phi_table(φ, d, u, α)
end

"""
    rw2diid_eigenvalues(n1, n2)

The eigenvalues behind rw2diid's φ table: of the squared five-point
Laplacian on the `n1 × n2` torus, scaled so that its generalised inverse
has unit variance, at least 0. R-INLA computes them with R's `fft()`
(`inla.pc.rw2diid.phi`'s `make.base`, `inverse` and `eigenvalues`,
[`rinla_rw2diid_eigenvalues`](@ref)), which INLACompatGPL provides
(`fft.c`, under the GPL); without it, the package evaluates
`(4 - 2cos(2πi/n₁) - 2cos(2πj/n₂))²` and the scale in closed form, which
differ in the last bits, so that rw2diid fits agree with R-INLA's to about
10⁻³ posterior sds.
"""
rw2diid_eigenvalues(n1::Integer, n2::Integer) = rw2diid_eigenvalues(gpl_backend(), n1, n2)
function rw2diid_eigenvalues(::MITBackend, n1::Integer, n2::Integer)
    λ = vec([(4 - 2cos(2π * i / n1) - 2cos(2π * j / n2))^2 for i in 0:(n1 - 1), j in 0:(n2 - 1)])
    smallest = minimum(λ)
    c = sum(1 / l for l in λ if l > smallest) / length(λ)
    return max.(0.0, c .* λ)
end

"""
    rinla_rw2diid_eigenvalues(fft, n1, n2)

`inla.pc.rw2diid.phi`'s eigenvalues in R's arithmetic, given R's `fft`
(`fft(z; inverse)`): the five-point Laplacian's stencil on the `n1 × n2`
torus squared through two transforms (`make.base`), scaled by the `[1, 1]`
element of its generalised inverse (`inverse`, rank deficiency 1), and
transformed (`eigenvalues`), with R's complex division and multiplication
([`r_complex_divide`](@ref), [`r_complex_multiply`](@ref)).
"""
function rinla_rw2diid_eigenvalues(fft, n1::Integer, n2::Integer)
    N = n1 * n2
    s = sqrt(Float64(N))
    dft(x) = r_complex_divide.(fft(x), s)                                       # DFT2
    idft(x) = r_complex_divide.(fft(x; inverse = true), s)                      # IDFT2
    square(z) = r_complex_multiply(complex(1.0, 0.0), r_complex_multiply(z, z))  # R_cpow_n(z, 2)
    base = zeros(n1, n2)
    base[1, 1] = 4.0
    base[1, 2] = base[2, 1] = base[n1, 1] = base[1, n2] = -1.0
    base = real.(idft(square.(dft(base)))) .* s
    eig = real.(dft(base))
    smallest = minimum(eig)
    eig = [e > smallest ? 1 / e : 0.0 for e in eig]
    base = base .* (real.(idft(eig)) ./ N)[1, 1]
    ev = real.(r_complex_multiply.(complex(s, 0.0), dft(base)))
    return [v > 0 ? v : 0.0 for v in vec(ev)]                                   # pmax(0, ·)
end
