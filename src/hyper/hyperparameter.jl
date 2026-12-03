"""
    Hyperparameter(name, transform, prior, initial; fixed = false, user_name = name)

A model hyperparameter: its names on the internal and user scales (R-INLA's,
e.g. "Log precision" and "Precision"), the [`HyperTransform`](@ref) between
the scales, a [`HyperPrior`](@ref) on the internal scale, and an initial
value on the internal scale. A fixed hyperparameter keeps its initial value
and is not part of the inference.
"""
struct Hyperparameter
    name::String
    transform::HyperTransform
    prior::HyperPrior
    initial::Float64
    fixed::Bool
    user_name::String
end

function Hyperparameter(name::AbstractString, transform::HyperTransform, prior::HyperPrior,
                        initial::Real; fixed::Bool = false, user_name::AbstractString = name)
    return Hyperparameter(String(name), transform, prior, Float64(initial), fixed, String(user_name))
end

"""
    override(h::Hyperparameter, spec)

Apply a user specification to a default hyperparameter. `spec` may be:

* `nothing`: keep the default;
* a `Hyperparameter`: replace the default entirely, transform included (a
  family then takes the hyperparameter's user-scale value through the new
  transform);
* a [`HyperPrior`](@ref): replace the prior;
* a Distributions.jl distribution: replace the prior by that distribution of
  the user-scale value (a [`UserScalePrior`](@ref));
* a `NamedTuple` with any of `prior`, `initial` (internal scale), `fixed` and
  `value` (user scale, which sets the initial value).
"""
override(h::Hyperparameter, ::Nothing) = h
override(::Hyperparameter, new::Hyperparameter) = new
override(h::Hyperparameter, prior::HyperPrior) =
    Hyperparameter(h.name, h.transform, prior, h.initial, h.fixed, h.user_name)
override(h::Hyperparameter, d::UnivariateDistribution) = override(h, UserScalePrior(d, h.transform))
user_prior(prior::HyperPrior, ::HyperTransform) = prior
user_prior(d::UnivariateDistribution, transform::HyperTransform) = UserScalePrior(d, transform)
function override(h::Hyperparameter, spec::NamedTuple)
    allowed = (:prior, :initial, :fixed, :value)
    for k in keys(spec)
        k in allowed || throw(ArgumentError("unknown hyperparameter field `$k`; use one of $allowed"))
    end
    haskey(spec, :initial) && haskey(spec, :value) &&
        throw(ArgumentError("give either `initial` (internal scale) or `value` (user scale), not both"))
    initial = haskey(spec, :value) ? to_internal(h.transform, spec.value) : get(spec, :initial, h.initial)
    prior = haskey(spec, :prior) ? user_prior(spec.prior, h.transform) : h.prior
    return Hyperparameter(h.name, h.transform, prior, initial, get(spec, :fixed, h.fixed), h.user_name)
end
