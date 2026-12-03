# Posterior predictive draws of the observations, from any family with a
# distribution to sample (built-in or Family).

"""
    posterior_predictive([rng,] result::INLAResult, n)

`n` draws from the posterior predictive distribution of the observations:
for each joint posterior sample of the hyperparameters and the linear
predictors ([`posterior_sample`](@ref)), one response of each observation,
drawn from its likelihood's distribution at those values. Returns a matrix
with one row per row of the linear predictor and one column per draw, `NaN`
in the rows without an observation. A family given only by its log-density
cannot be sampled.
"""
function posterior_predictive(rng::AbstractRNG, r::INLAResult, n::Integer)
    model = r.compiled.model
    s = posterior_sample(rng, r, n)
    Y = fill(NaN, npredictor(model), n)
    for j in 1:n
        full = component_theta(model, s.theta[:, j])
        for (b, block) in enumerate(model.observations)
            scales = observation_scales(model, full, b)
            for (i, row) in enumerate(block.rows)
                η = s.predictor[row, j]
                # R-INLA's lp.scale scales the offset-free part of the predictor.
                scales === nothing || (η = scaled_predictor(scales[i], η - model.offset[row], model.offset[row]))
                Y[row, j] = rand(rng, distribution(block.likelihood, η, full[b], observation_aux(block.aux, i)))
            end
        end
    end
    return Y
end
posterior_predictive(r::INLAResult, n::Integer) = posterior_predictive(Random.default_rng(), r, n)
