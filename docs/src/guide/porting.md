```@meta
CurrentModule = IntegratedNestedLaplaceApproximation
```

# Porting from R-INLA

R-INLA names its likelihoods and links by strings (`family = "nbinomial"`,
`control.family = list(control.link = list(model = "probit"))`); the
package takes Julia values instead: Distributions.jl distributions, the
package's families and GLM.jl links, with R-INLA's parameterisations,
priors and hyperparameter names. `inla` and [`observation`](@ref) take only
these. When porting R code, [`rinla_family`](@ref) and [`rinla_link`](@ref)
translate R-INLA's names:

```julia
rinla_family("poisson")                       # Poisson()
rinla_family("zeroinflatedpoisson1")          # ZeroInflated(Poisson())
rinla_family("weibullsurv"; variant = 1)      # Likelihood(Weibull; survival = true, variant = 1)
rinla_family("binomial"; link = "probit")     # Likelihood(Binomial; link = ProbitLink())
rinla_family("qkumar"; quantile = 0.5)        # Likelihood(Kumaraswamy; quantile = 0.5)
rinla_link("quantile"; quantile = 0.75)       # QuantileLink(0.75)

inla(@inlaformula(y ~ 1 + x + f(g, IID())), df; family = rinla_family("nbinomial"), E = :E)
```

The keywords of `rinla_family` are R-INLA's `control.family` settings under
the package's names, as [`Likelihood`](@ref) takes them: `variant`, a
`link` (a link, or the name of one without settings), the hyperparameters
by name (`size = PCMGamma(5)` for R-INLA's
`hyper = list(size = list(prior = "pc.mgamma", param = 5))`) and the
family's options. Those of `rinla_link` are R-INLA's `control.link`
settings: `quantile` and `a`, and the hyperparameters of the links that
have them. R-INLA's offsets, numbers of trials and scales (`E`, `Ntrials`,
`scale`) are keywords of `inla`; other data that families read are columns
named in `aux`, e.g. `aux = (strata = :s,)`.

The tables below are generated from the helpers. "Data" lists what each
family reads besides the response: `E`, `Ntrials` and `scale` are keywords
of `inla`, the others entries of its `aux`. In the Julia expressions, `q`
is a quantile level, `k` a number of strata and `a` the loga link's
parameter. The survival likelihoods take [`SurvivalTime`](@ref) responses,
and those of R-INLA's `inla.mdata` (0poisson, nmix, occupancy, ...)
[`mdata`](@ref) responses. R-INLA's default link is `nothing` here, the
family's own.

## Likelihoods

```@eval
using IntegratedNestedLaplaceApproximation, Markdown
const INLA = IntegratedNestedLaplaceApproximation
code(s) = "`" * s * "`"
function data_names(name)
    settings = name in ("qkumar", "qloglogistic", "qloglogisticsurv") ? (quantile = 0.5,) :
               name == "tstrata" ? (strata = 2,) : name == "pom" ? (classes = 3,) : (;)
    family = rinla_family(name; settings...)
    ℓ = family isa Likelihood ? family : Likelihood(family)
    return join(code.(string.(keys(INLA.aux_defaults(ℓ)))), ", ")
end
rows = ["| R-INLA | Julia | Data |", "|:--|:--|:--|"]
for name in sort(collect(union(keys(INLA.RINLA_FAMILIES), keys(INLA.RINLA_UNPORTED_FAMILIES))))
    if haskey(INLA.RINLA_FAMILIES, name)
        entry = INLA.RINLA_FAMILIES[name]
        push!(rows, "| $(code(name)) | $(code(entry.julia)) | $(data_names(name)) |")
    else
        push!(rows, "| $(code(name)) | not ported: $(INLA.RINLA_UNPORTED_FAMILIES[name]) | |")
    end
end
Markdown.parse(join(rows, "\n"))
```

## Links

```@eval
using IntegratedNestedLaplaceApproximation, Markdown
const INLA = IntegratedNestedLaplaceApproximation
code(s) = "`" * s * "`"
rows = ["| R-INLA | Julia |", "|:--|:--|"]
for name in sort(collect(union(keys(INLA.RINLA_LINKS), keys(INLA.RINLA_UNPORTED_LINKS))))
    if haskey(INLA.RINLA_LINKS, name)
        entry = INLA.RINLA_LINKS[name]
        push!(rows, "| $(code(name)) | $(code(entry.julia)) |")
    else
        push!(rows, "| $(code(name)) | not ported: $(INLA.RINLA_UNPORTED_LINKS[name]) |")
    end
end
Markdown.parse(join(rows, "\n"))
```

R-INLA's `inla.models()` also lists the quantile link for nbinomial,
cennbinomial2, 0poisson, 0poissonS, 1poisson and 1poissonS, and the
population quantile link for 0poissonS and 1poissonS, but its program
aborts for them; the package's families refuse them when the likelihood is
made.

## Coordinate reference systems

fmesher's `fm_crs(x)` is [`CRS`](@ref)`(x)` and `fm_transform(x, crs, crs0 =
from)` is [`transform_crs`](@ref)`(x, crs; from)`; EPSG codes, PROJ strings and
transformations need Proj.jl (`using Proj`). `fm_crs` reads a string again
from its PROJ string, which loses the datum of many CRSs (`"EPSG:27700"`
becomes the Airy ellipsoid's, some 100 m off): `CRS(text)`, under the
default [`ExactNumerics`](@ref), keeps it, and `CRS(text; numerics =
INLACompat())` gives fmesher's CRS, and with it fmesher's transformations
bit for bit. Make CRSs with the numerics of the computation that uses them.
