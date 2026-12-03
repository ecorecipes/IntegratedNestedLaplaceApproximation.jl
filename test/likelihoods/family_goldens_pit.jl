# Models of the PIT goldens (test/reference/R/compat_pit.R), as formula, data
# and keyword arguments of `compile`/`inla`: y ~ 1 + x, the family by its
# R-INLA name and control.family options (rinla_family), with the censoring
# intervals and strata as auxiliary data and the inla.mdata responses of
# tpoisson and binomialmix as MData.

using IntegratedNestedLaplaceApproximation: StatsModels, compile
using DataFrames: DataFrame

const PIT_GOLDENS = ["binomial", "xbinomial", "cbinomial", "nbinomial", "nbinomial2", "t", "stochvolt",
                     "zeroinflatedpoisson0", "zeroinflatedpoisson1", "zeroinflatedpoisson2",
                     "zeroinflatedbinomial0", "zeroinflatedbinomial1", "zeroinflatedbinomial2",
                     "zeroinflatednbinomial0", "zeroinflatednbinomial1", "zeroinflatednbinomial2",
                     "nzpoisson", "poisson_special1", "beta", "beta_censor", "cenpoisson", "cenpoisson2",
                     "zeroinflatedcenpoisson0", "zeroinflatedcenpoisson1", "tpoisson",
                     "zeroinflatednbinomial1strata2", "zeroinflatednbinomial1strata3", "binomialmix"]
const PIT_FAMILY_OPTIONS = Dict("beta_censor" => (censor = 0.05,))

function pit_family_spec(name)
    g = load_golden("pit_" * name)
    d = g.inputs.data
    df = DataFrame(y = gvec(d[:y]), x = gvec(d[:x]))
    for c in (:E, :Ntrials, :k, :m, :low, :high)
        haskey(d, c) && (df[!, c] = gvec(d[c]))
    end
    haskey(d, :strata) && (df.strata = Int.(gvec(d.strata)))
    family = name == "cenpoisson2" ? CensoredPoisson :
             name == "zeroinflatedcenpoisson0" ? Hurdle{CensoredPoisson} :
             name == "zeroinflatedcenpoisson1" ? ZeroInflated{CensoredPoisson} :
             rinla_family(String(only(g.inputs.family)); get(PIT_FAMILY_OPTIONS, name, (;))...)
    formula = StatsModels.@formula(y ~ 1 + x)
    if name == "tpoisson"
        df.Y = mdata(df.y, df.E, gvec(d.event), gvec(d.off), 1, gvec(d.z))
        return g, StatsModels.@formula(Y ~ 1 + x), df, (; family)
    elseif name == "binomialmix"
        df.Y = mdata(df.y, reduce(hcat, [gvec(d[Symbol("z$j")]) for j in 1:5]), hcat(gvec(d.w1), gvec(d.w2)))
        return g, StatsModels.@formula(Y ~ 1 + x), df, (; family, Ntrials = :Ntrials)
    end
    aux = haskey(d, :low) ? (low = :low, high = :high) : occursin("cenpoisson", name) ? (low = 2, high = 4) :
          haskey(d, :strata) ? (strata = :strata,) : haskey(d, :k) ? (cluster_size = :m,) : nothing
    data = haskey(d, :E) ? (E = :E,) : haskey(d, :Ntrials) ? (Ntrials = :Ntrials,) : haskey(d, :k) ? (Ntrials = :k,) : (;)
    return g, formula, df, (; family, data..., (aux === nothing ? (;) : (; aux))...)
end
