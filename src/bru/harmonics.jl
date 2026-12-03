# A mapper of cosine and sine functions of the input (inlabru's
# bm_harmonics), written from inlabru's documentation of the basis.

"""
    HarmonicsMapper(order = 1; scaling = 1, intercept = true, interval = (0, 1))

Cosine and sine functions of the input (inlabru's `bm_harmonics`): a
constant (with `intercept`), then for `k = 1, …, order` the pair
`cos(2πk x̃)`, `sin(2πk x̃)` of `x̃ = (x - a)/(b - a)`, so that one period of
the first order spans `interval = (a, b)`. The latent size is
`intercept + 2 order`.

The constant and each order's pair of functions are multiplied by their
element of `scaling` (`intercept + order` values, or one for all). With iid
coefficients this gives the effect a spectral prior: each order contributes
a variance proportional to the square of its scaling.

Under [`INLACompat`](@ref) the functions are the C library's `cos` and
`sin`, as in R, and the angles `(2π k) x̃` are computed as inlabru computes
them; an absent input gives a zero row.

```julia
season = Component("season", :week; model = IID(precision = (initial = 0.0, fixed = true)),
                   mapper = HarmonicsMapper(2; scaling = [1, 0.5], intercept = false, interval = (0, 52)))
```
"""
struct HarmonicsMapper <: AbstractMapper
    order::Int
    scaling::Vector{Float64}
    intercept::Bool
    interval::Tuple{Float64, Float64}
    function HarmonicsMapper(order::Integer = 1; scaling = 1.0, intercept::Bool = true, interval = (0.0, 1.0))
        order >= 0 || throw(ArgumentError("the order of a HarmonicsMapper is at least 0, not $order"))
        n = intercept + order
        s = scaling isa Real ? fill(Float64(scaling), n) : Vector{Float64}(collect(scaling))
        length(s) == n ||
            throw(ArgumentError("`scaling` has one value for the intercept and each order, $n, not $(length(s))"))
        a, b = Float64.(Tuple(interval))
        b > a || throw(ArgumentError("`interval` is (a, b) with a < b, not ($a, $b)"))
        return new(Int(order), s, intercept, (a, b))
    end
end

latent_size(m::HarmonicsMapper) = m.intercept + 2 * m.order
mapper_values(m::HarmonicsMapper) = collect(1:latent_size(m))
jacobian(m::HarmonicsMapper, input) = jacobian(m, input, ExactNumerics())

function jacobian(m::HarmonicsMapper, input, numerics::Numerics)
    n = input_rows(input)
    A = zeros(n, latent_size(m))
    present = [!isabsent(x) for x in input]
    m.intercept && (A[present, 1] .= m.scaling[1])
    a, b = m.interval
    x = [present[i] ? (Float64(input[i]) - a) / (b - a) : 0.0 for i in 1:n]
    off = Int(m.intercept)
    for k in 1:m.order
        s = m.scaling[m.intercept + k]
        angle = (2 * Float64(π) * k) .* x
        A[present, off + 1] .= harmonic_cos.(Ref(numerics), angle[present]) .* s
        A[present, off + 2] .= harmonic_sin.(Ref(numerics), angle[present]) .* s
        off += 2
    end
    return sparse(A)
end

harmonic_cos(::INLACompat, x::Float64) = libm_cos(x)
harmonic_cos(::Numerics, x::Float64) = cos(x)
harmonic_sin(::INLACompat, x::Float64) = libm_sin(x)
harmonic_sin(::Numerics, x::Float64) = sin(x)
