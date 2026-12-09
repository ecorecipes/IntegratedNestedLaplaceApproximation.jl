# Zero-inflated and hurdle models
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The model](#the-model)
- [Fitting the models](#fitting-the-models)
- [Results](#results)
  - [The zero-inflated negative binomial
    model](#the-zero-inflated-negative-binomial-model)
  - [Zero probabilities](#zero-probabilities)
- [Comparing the models](#comparing-the-models)
- [A hurdle with its own predictor for the
  zeros](#a-hurdle-with-its-own-predictor-for-the-zeros)
- [Zero inflation that depends on
  covariates](#zero-inflation-that-depends-on-covariates)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

Counts often have more zeros than a Poisson or negative binomial model
predicts. Two kinds of model add them. A **zero-inflated** model
(Lambert 1992) mixes a point mass at zero with a count distribution $f$:
a zero is either structural, with probability $p$, or a zero of $f$. A
**hurdle** model (Mullahy 1986) separates the zeros from the positive
counts: a zero has probability $p$, and a positive count follows $f$
truncated at zero. R-INLA has three types of each, which the package
names, for $f$ Poisson or negative binomial with mean $\lambda_i$:

| Type | Julia (R-INLA) | $P(Y_i = 0)$ | $P(Y_i = y)$, $y > 0$ |
|:---|:---|:---|:---|
| 0, hurdle | `Hurdle(Poisson())` (`zeroinflatedpoisson0`) | $p$ | $(1 - p)\, f(y) / (1 - f(0))$ |
| 1, zero-inflated | `ZeroInflated(Poisson())` (`zeroinflatedpoisson1`) | $p + (1 - p) f(0)$ | $(1 - p)\, f(y)$ |
| 2, zero-inflated, $p$ from the mean | `MeanZeroInflated(Poisson())` (`zeroinflatedpoisson2`) | $p_i + (1 - p_i) f(0)$, $p_i = 1 - \left(\frac{\lambda_i}{1 + \lambda_i}\right)^{\alpha}$ | $(1 - p_i)\, f(y)$ |

and likewise with `NegativeBinomial()`. In these, $p$ (or $\alpha$) is a
hyperparameter, the same for every observation. A zero probability that
depends on covariates needs a second linear predictor:
`Inflated(Poisson())`, R-INLA’s `0poisson`, takes one made of fixed
effects through `mdata` (R-INLA’s `inla.mdata`), and a hurdle whose two
parts have their own predictors is two models, a binary one for the
zeros and a zero-truncated one for the positive counts.

The vignette follows Wang et al. (2018, ch. 4), whose data are the
numbers of articles of biochemistry PhD students (Long 1990), the
inlabru article on ZIP and ZAP models of Perepolkin and Lindgren (2026)
and Rustand et al. (2026, sec. 3.5); Zeileis et al. (2008) analyse the
same data by maximum likelihood. The models are fitted with integrated
nested Laplace approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026), with figures drawn
by Plots.jl (Christ et al. 2023). The [R
vignette](R/20_zero_inflation.qmd) fits the same models with R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, Plots, Statistics
```

## Data

Long (1990) recorded the number of articles (`art`) that 915
biochemistry PhD students published in the last three years of their
PhD, with their sex (`fem`, 1 for women), marital status (`mar`, 1 for
married), number of children under six (`kid5`), the prestige of their
PhD department (`phd`) and the number of articles of their mentor in the
same years (`ment`). The data are distributed with R’s brinla package
(Faraway et al. 2023), the package of Wang et al. (2018), under the GNU
General Public License, so they are not part of this repository: the [R
vignette](R/20_zero_inflation.qmd) writes them to the CSV file read here
(render it first), with the mentors’ counts rounded (brinla stores 8 as
7.999999).

``` julia
articles = CSV.read("articles.csv", DataFrame)
first(articles, 6)
```

<div><div style = "float: left;"><span>6×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |   art |   fem |   mar |  kid5 |     phd |  ment |
|----:|------:|------:|------:|------:|--------:|------:|
|     | Int64 | Int64 | Int64 | Int64 | Float64 | Int64 |
|   1 |     3 |     0 |     1 |     2 |    1.38 |     8 |
|   2 |     0 |     0 |     0 |     0 |    4.29 |     7 |
|   3 |     4 |     0 |     0 |     0 |    3.85 |    47 |
|   4 |     1 |     0 |     1 |     1 |    3.59 |    19 |
|   5 |     1 |     0 |     1 |     0 |    1.81 |     0 |
|   6 |     1 |     0 |     1 |     1 |    3.59 |     6 |

</div>

``` julia
sort(combine(groupby(articles, :art), nrow => :students), :art)
```

<div><div style = "float: left;"><span>15×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |   art | students |
|----:|------:|---------:|
|     | Int64 |    Int64 |
|   1 |     0 |      275 |
|   2 |     1 |      246 |
|   3 |     2 |      178 |
|   4 |     3 |       84 |
|   5 |     4 |       67 |
|   6 |     5 |       27 |
|   7 |     6 |       17 |
|   8 |     7 |       12 |
|   9 |     8 |        1 |
|  10 |     9 |        2 |
|  11 |    10 |        1 |
|  12 |    11 |        1 |
|  13 |    12 |        2 |
|  14 |    16 |        1 |
|  15 |    19 |        1 |

</div>

``` julia
(mean = mean(articles.art), variance = var(articles.art))
```

    (mean = 1.692896174863388, variance = 3.7097416029941037)

Almost a third of the students, 275, published nothing, and the variance
is more than twice the mean.

## The model

All the models share the linear predictor of the count’s mean (Wang et
al. 2018, ch. 4),

$$\log \lambda_i = \beta_0 + \beta_1 \text{fem}_i + \beta_2 \text{mar}_i + \beta_3 \text{kid5}_i
  + \beta_4 \text{phd}_i + \beta_5 \text{ment}_i,$$

with the package’s default priors, R-INLA’s: $N(0, 1000)$ for the
coefficients, a flat prior for the intercept, and its defaults for the
zero probability $p$ (a normal prior on its logit), for $\alpha$, and a
penalised complexity prior for the negative binomial’s size.

## Fitting the models

`waic` and `cpo` ask for WAIC and the conditional predictive ordinates
(CPOs) used to compare the models below.

``` julia
formula = @inlaformula(art ~ 1 + fem + mar + kid5 + phd + ment)
criteria = (waic = true, cpo = true)
families = ["Poisson" => Poisson(), "negative binomial" => NegativeBinomial(), "ZIP0" => Hurdle(Poisson()),
            "ZIP1" => ZeroInflated(Poisson()), "ZIP2" => MeanZeroInflated(Poisson()),
            "ZINB0" => Hurdle(NegativeBinomial()), "ZINB1" => ZeroInflated(NegativeBinomial()),
            "ZINB2" => MeanZeroInflated(NegativeBinomial())]
fits = [name => inla(formula, articles; family, criteria...) for (name, family) in families]
fit_zinb = last(fits[7])
```

    INLAResult (ExactNumerics, 2 hyperparameters)

    Fixed effects:
     Row │ name         mean        sd         0.025quant   0.5quant    0.975quant ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ (Intercept)   0.277058   0.139254    0.00400708   0.277076    0.550009  ⋯
       2 │ fem          -0.217906   0.0724169  -0.359824    -0.217924   -0.0758879
       3 │ mar           0.149172   0.081842   -0.0112732    0.149172    0.309619
       4 │ kid5         -0.176292   0.0528955  -0.279965    -0.176301   -0.0725708
       5 │ phd           0.0145697  0.0359157  -0.0558173    0.0145611   0.0850053 ⋯
       6 │ ment          0.0287511  0.0034489   0.0220103    0.0287433   0.0355358
                                                                   2 columns omitted

    Hyperparameters:
     Row │ name                               mean       sd         0.025quant   0 ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ size for nbinomial_1 zero-inflat…  2.40681    0.313426   1.85017      2 ⋯
       2 │ zero-probability parameter for z…  0.0138972  0.0148108  0.000865499  0
                                                                   3 columns omitted

    log marginal likelihood: -1605.4439831572015 (integration), -1605.4680212293508 (Gaussian)
    WAIC: 3138.1937388206334 (effective parameters 7.457027792500854)

## Results

### The zero-inflated negative binomial model

The type 1 zero-inflated negative binomial model:

``` julia
fit_zinb.summary_fixed
```

<div><div style = "float: left;"><span>6×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode | kld |
|---:|:---|---:|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 0.277058 | 0.139254 | 0.00400708 | 0.277076 | 0.550009 | 0.277108 | 1.07247e-6 |
| 2 | fem | -0.217906 | 0.0724169 | -0.359824 | -0.217924 | -0.0758879 | -0.21796 | 1.12036e-6 |
| 3 | mar | 0.149172 | 0.081842 | -0.0112732 | 0.149172 | 0.309619 | 0.149171 | 9.65629e-7 |
| 4 | kid5 | -0.176292 | 0.0528955 | -0.279965 | -0.176301 | -0.0725708 | -0.176319 | 9.42348e-7 |
| 5 | phd | 0.0145697 | 0.0359157 | -0.0558173 | 0.0145611 | 0.0850053 | 0.0145439 | 1.23416e-6 |
| 6 | ment | 0.0287511 | 0.0034489 | 0.0220103 | 0.0287433 | 0.0355358 | 0.0287276 | 1.81965e-5 |

</div>

Women publish about $e^{-0.22} \approx 0.80$ times as many articles as
men, and each child under six lowers the rate by about 16%; each of the
mentor’s articles raises it by about 3%. The prestige of the department
makes no difference once the mentor’s output is known.

### Zero probabilities

The zero probabilities of the types 0 and 1, and the $\alpha$ of the
types 2, with their posterior means and 95% credible intervals:

``` julia
zero_parameters = reduce(vcat, [begin
                                    h = filter(:name => n -> occursin(r"zero-probability|alpha", n), fit.summary_hyperpar)
                                    DataFrame(model = name, parameter = h.name, mean = h.mean,
                                              lower = h[!, "0.025quant"], upper = h[!, "0.975quant"])
                                end for (name, fit) in fits[3:8]])
```

<div><div style = "float: left;"><span>6×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model | parameter | mean | lower | upper |
|---:|:---|:---|---:|---:|---:|
|  | String | String | Float64 | Float64 | Float64 |
| 1 | ZIP0 | zero-probability parameter for zero-inflated poisson_0 | 0.300513 | 0.271262 | 0.330594 |
| 2 | ZIP1 | zero-probability parameter for zero-inflated poisson_1 | 0.155479 | 0.115184 | 0.196012 |
| 3 | ZIP2 | zero-probability parameter for zero-inflated poisson_2 | 0.462149 | 0.341104 | 0.591964 |
| 4 | ZINB0 | zero-probability parameter for zero-inflated nbinomial_0 | 0.300566 | 0.271449 | 0.330757 |
| 5 | ZINB1 | zero-probability parameter for zero-inflated nbinomial_1 | 0.0138972 | 0.000865499 | 0.0534564 |
| 6 | ZINB2 | parameter alpha for zero-inflated nbinomial2 | 0.157739 | 0.0697421 | 0.292148 |

</div>

The hurdles put the probability of a zero at the observed proportion,
about 0.30, as they must. The zero-inflated Poisson needs about 16%
structural zeros, but the zero-inflated negative binomial almost none,
about 1%: its overdispersion already accounts for the zeros.

## Comparing the models

The log marginal likelihood, WAIC (Watanabe 2010) and the logarithmic
score of the CPOs (Held et al. 2010), smaller being better for the last
two:

``` julia
compare(fits) = DataFrame(model = first.(fits), mlik = [fit.mlik.integration for (_, fit) in fits],
                          WAIC = [fit.waic.waic for (_, fit) in fits],
                          log_score = [-sum(log, fit.cpo.cpo) for (_, fit) in fits],
                          failures = [count(>(0), fit.cpo.failure) for (_, fit) in fits])
compare(fits)
```

<div><div style = "float: left;"><span>8×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model             |     mlik |    WAIC | log_score | failures |
|----:|:------------------|---------:|--------:|----------:|---------:|
|     | String            |  Float64 | Float64 |   Float64 |    Int64 |
|   1 | Poisson           | -1690.01 | 3321.77 |   1660.98 |        0 |
|   2 | negative binomial | -1602.98 | 3136.46 |   1568.24 |        0 |
|   3 | ZIP0              | -1680.78 | 3299.88 |   1650.02 |        0 |
|   4 | ZIP1              | -1662.03 | 3262.31 |   1631.25 |        0 |
|   5 | ZIP2              |  -1656.7 | 3248.92 |   1624.53 |        0 |
|   6 | ZINB0             | -1630.32 | 3189.49 |   1594.77 |        0 |
|   7 | ZINB1             | -1605.44 | 3138.19 |   1569.11 |        0 |
|   8 | ZINB2             | -1613.71 | 3142.24 |   1571.14 |        0 |

</div>

The negative binomial models beat the Poisson ones by far: the counts
are overdispersed beyond their zeros. The plain negative binomial and
its zero-inflated versions of types 1 and 2 have WAICs about 105 to 115
below that of the best Poisson model, the type 2 zero-inflated one; the
plain negative binomial and the type 1 zero-inflated one are best and
nearly equal, and the hurdle (type 0) is the worst of the negative
binomial models. The expected numbers of zeros, at the posterior means
of the linear predictors and hyperparameters, show why:

``` julia
λ(fit) = exp.(fit.summary_linear_predictor.mean)
hyper(fit, pattern) = only(filter(:name => n -> occursin(pattern, n), fit.summary_hyperpar).mean)
nb_zero(size, μ) = pdf(NegativeBinomial(size, size / (size + μ)), 0)
p_zip, p_zinb = hyper(last(fits[4]), "zero-probability"), hyper(fit_zinb, "zero-probability")
(observed = count(==(0), articles.art), Poisson = sum(exp.(-λ(last(fits[1])))),
 negative_binomial = sum(nb_zero.(hyper(last(fits[2]), "size"), λ(last(fits[2])))),
 ZIP1 = sum(p_zip .+ (1 - p_zip) .* exp.(-λ(last(fits[4])))),
 ZINB1 = sum(p_zinb .+ (1 - p_zinb) .* nb_zero.(hyper(fit_zinb, "size"), λ(fit_zinb))))
```

    (observed = 275, Poisson = 191.92566619249928, negative_binomial = 276.205048642816, ZIP1 = 263.62139012581116, ZINB1 = 278.85013541754495)

The Poisson model predicts about 192 zeros of the 275 observed. The
negative binomial predicts about 276 without any inflation, while the
zero-inflated Poisson reaches about 263 only by adding structural zeros.

## A hurdle with its own predictor for the zeros

In the hurdles above, every student has the same probability of
publishing nothing. With their own linear predictor, the zeros and the
positive counts are two separate models, as their likelihoods factorise
(Mullahy 1986; Perepolkin and Lindgren 2026): a logistic regression of
whether a student published anything, and a zero-truncated Poisson model
(`truncated(Poisson(); lower = 1)`, R-INLA’s `nzpoisson`) of how many
articles those who published wrote. Linear combinations give the
probability of publishing nothing for a married man without young
children, from a department of median prestige, against his mentor’s
output:

``` julia
articles.published = Int.(articles.art .> 0)
mentors = 0:60
profile = LinearCombinations("(Intercept)" => ones(length(mentors)), "mar" => ones(length(mentors)),
                             "phd" => fill(median(articles.phd), length(mentors)), "ment" => collect(mentors))
hurdle_zero = inla(@inlaformula(published ~ 1 + fem + mar + kid5 + phd + ment), articles; family = Binomial(),
                   criteria..., lincombs = profile)
hurdle_count = inla(formula, articles[articles.art .> 0, :]; family = truncated(Poisson(); lower = 1), criteria...)
parts(fit) = fit.summary_fixed[:, ["name", "mean", "0.025quant", "0.975quant"]]
innerjoin(parts(hurdle_zero), parts(hurdle_count); on = :name, renamecols = "_zero" => "_count")
```

<div><div style = "float: left;"><span>6×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean_zero | 0.025quant_zero | 0.975quant_zero | mean_count | 0.025quant_count | 0.975quant_count |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | (Intercept) | 0.236377 | -0.342825 | 0.81558 | 0.667943 | 0.427934 | 0.907952 |
| 2 | fem | -0.252867 | -0.564704 | 0.0589689 | -0.229208 | -0.357028 | -0.101388 |
| 3 | mar | 0.32852 | -0.0258704 | 0.682911 | 0.0970664 | -0.0456679 | 0.239801 |
| 4 | kid5 | -0.287008 | -0.504818 | -0.0691988 | -0.14318 | -0.238147 | -0.0482123 |
| 5 | phd | 0.0219126 | -0.134016 | 0.177841 | -0.0124465 | -0.0738017 | 0.0489087 |
| 6 | ment | 0.0813516 | 0.0558367 | 0.106867 | 0.018683 | 0.0142134 | 0.0231527 |

</div>

The two parts tell different stories. Children and the mentor change
both whether and how much a student publishes. Marriage mainly changes
whether, with a coefficient of about 0.33 in the zero part and 0.10 in
the count part, whose interval includes zero; sex mainly changes how
much, with a coefficient of about -0.23 in the count part, and an
interval that includes zero in the zero part. The criteria of the two
parts add up:

``` julia
(mlik = hurdle_zero.mlik.integration + hurdle_count.mlik.integration,
 WAIC = hurdle_zero.waic.waic + hurdle_count.waic.waic,
 log_score = -sum(log, hurdle_zero.cpo.cpo) - sum(log, hurdle_count.cpo.cpo))
```

    (mlik = -1675.0257586520097, WAIC = 3241.927513233079, log_score = 1621.0435156444107)

The hurdle beats every Poisson model, the zero-inflated ones included,
but not the negative binomial models: the positive counts are still
overdispersed. <a href="#fig-zero" class="quarto-xref">Figure 1</a>
shows the probability of publishing nothing: about 0.35 for a student
whose mentor published nothing, falling to about 0.1 when the mentor
published 20 articles and 0.02 at 40.

``` julia
inverse_logit(x) = 1 / (1 + exp(-x))
zero_probability = map(enumerate(mentors)) do (k, m)
    z = transform_marginal(x -> 1 - inverse_logit(x), hurdle_zero.marginals_lincomb_derived[k])
    (ment = m, mean = mean(z), lower = quantile(z, 0.025), upper = quantile(z, 0.975))
end |> DataFrame
plot(zero_probability.ment, zero_probability.mean;
     ribbon = (zero_probability.mean .- zero_probability.lower, zero_probability.upper .- zero_probability.mean),
     fillalpha = 0.2, color = :black, label = "", xlabel = "mentor's articles", ylabel = "probability of no article",
     size = (600, 300))
```

<div id="fig-zero">

![](20_zero_inflation_files/figure-commonmark/fig-zero-output-1.svg)

Figure 1: Posterior mean and 95% credible interval of the probability
that a married man without young children, from a department of median
prestige, publishes no article, against his mentor’s articles.

</div>

``` julia
filter(:ment => in((0, 10, 20, 40)), zero_probability)
```

<div><div style = "float: left;"><span>4×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |  ment |      mean |      lower |     upper |
|----:|------:|----------:|-----------:|----------:|
|     | Int64 |   Float64 |    Float64 |   Float64 |
|   1 |     0 |  0.347644 |   0.274422 |  0.426647 |
|   2 |    10 |  0.191592 |   0.146974 |  0.242992 |
|   3 |    20 | 0.0962966 |  0.0618959 |  0.141425 |
|   4 |    40 | 0.0221852 | 0.00819346 | 0.0483475 |

</div>

## Zero inflation that depends on covariates

`Inflated(Poisson())`, R-INLA’s `0poisson`, is a zero-inflated Poisson
whose zero probability has a second linear predictor of fixed effects.
Its response is built by `mdata`: the counts, then the covariates of the
zero probability, here an intercept and the mentor’s articles in tens
(`ment10`); the offsets $E$ are 1, as by default. The coefficients of
that predictor are hyperparameters, found by numerical optimisation and
best kept on a scale of order 1, hence the tens. The likelihood takes
their number from the responses and names them `beta1` and `beta2`;
their default priors, normal with precision 10 and the intercept’s mean
at -4, favour a small zero probability, and vaguer normal priors with
precision 0.1 let the data speak:

``` julia
articles.ment10 = articles.ment ./ 10
articles.Y = mdata(articles.art, 1, articles.ment10)
zero_inflated = Likelihood(Inflated(Poisson()); beta1 = GaussianPrior(0, 0.1), beta2 = GaussianPrior(0, 0.1))
fit_0poisson = inla(@inlaformula(Y ~ 1 + fem + mar + kid5 + phd + ment), articles; family = zero_inflated, criteria...)
fit_0poisson.summary_hyperpar
```

<div><div style = "float: left;"><span>2×7 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name | mean | sd | 0.025quant | 0.5quant | 0.975quant | mode |
|---:|:---|---:|---:|---:|---:|---:|---:|
|  | String | Float64 | Float64 | Float64 | Float64 | Float64 | Float64 |
| 1 | beta1 for 0poisson observations | -0.665212 | 0.202433 | -1.04886 | -0.670704 | -0.256017 | -0.688685 |
| 2 | beta2 for 0poisson observations | -1.36925 | 0.394788 | -2.18531 | -1.3503 | -0.641996 | -1.2874 |

</div>

``` julia
compare(["ZIP1" => last(fits[4]), "0poisson" => fit_0poisson])
```

<div><div style = "float: left;"><span>2×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model    |     mlik |    WAIC | log_score | failures |
|----:|:---------|---------:|--------:|----------:|---------:|
|     | String   |  Float64 | Float64 |   Float64 |    Int64 |
|   1 | ZIP1     | -1662.03 | 3262.31 |   1631.25 |        0 |
|   2 | 0poisson | -1649.55 | 3233.88 |    1617.0 |        0 |

</div>

Students of more productive mentors are less often structural zeros: ten
of the mentor’s articles lower the log odds of a structural zero by
about 1.4. The zero probability that varies improves on the constant one
of type 1, by about 30 in WAIC, but not enough to catch up with the
negative binomial models.

## Comparison with R-INLA

The [R vignette](R/20_zero_inflation.qmd) fits the models with R-INLA’s
official build and with the forked build that carries the fixes of the
R-INLA bugs that this package fixes. Here they are also fitted with
`INLACompat()`, which reproduces R-INLA’s approximations and needs the
companion package INLACompatGPL (Frost 2026a); the type 1 zero-inflated
Poisson model:

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_zip = last(fits[4])
fit_zip_compat = inla(formula, articles; family = ZeroInflated(Poisson()), criteria..., numerics = INLACompat())
comparison_table(fit_zip, fit_zip_compat, "zip1")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| (Intercept) | 0.55155 (0.1138) | 0.55154 (0.1138) | 0.55133 (0.113) | 0.55154 (0.1138) |
| fem | -0.23157 (0.05863) | -0.23157 (0.05863) | -0.23161 (0.05819) | -0.23157 (0.05863) |
| mar | 0.13204 (0.06609) | 0.13205 (0.06609) | 0.13209 (0.06554) | 0.13205 (0.06609) |
| kid5 | -0.17071 (0.04327) | -0.17071 (0.04327) | -0.17075 (0.04291) | -0.17071 (0.04327) |
| phd | 0.0027509 (0.02849) | 0.0027511 (0.02849) | 0.0027624 (0.02824) | 0.0027511 (0.02849) |
| ment | 0.021485 (0.002161) | 0.021485 (0.002161) | 0.021491 (0.002151) | 0.021485 (0.002161) |
| zero-probability parameter for zero-inflated poisson_1 | 0.15548 (0.0206) | 0.15545 (0.0206) | 0.15526 (0.02059) | 0.15545 (0.0206) |
| log marginal likelihood | -1662.03 | -1661.65 | -1661.70 | -1661.65 |

`INLACompat()` reproduces the forked build’s fits bit for bit, this one
and the other ten, WAIC included. The official build differs from the
forked one by up to 0.012 posterior standard deviations, through fixes
that the R vignette’s section “Official and forked R-INLA” names. The
default numerics differ from R-INLA by less than 0.035 posterior
standard deviations. Their log marginal likelihoods are 0.37 to 0.39
below R-INLA’s for the models with one hyperparameter, and 0.44 to 0.48
above for those with two, as R-INLA’s estimate includes an offset that
depends on its integration design (see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read the articles of 915 PhD students, written by the R vignette
    from R’s brinla package.
2.  Fitted Poisson and negative binomial models and their zero-inflated
    and hurdle versions of types 0, 1 and 2, and looked at their zero
    probabilities.
3.  Compared the models by marginal likelihood, WAIC, CPOs and the
    numbers of zeros they predict.
4.  Fitted a hurdle whose zeros have their own linear predictor, as a
    logistic and a zero-truncated Poisson model, and drew the
    probability of publishing nothing.
5.  Fitted a zero-inflated Poisson whose zero probability depends on a
    covariate, with `Inflated(Poisson())` and `mdata`.
6.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-bezanson2017julia" class="csl-entry">

Bezanson, Jeff, Alan Edelman, Stefan Karpinski, and Viral B. Shah. 2017.
“Julia: A Fresh Approach to Numerical Computing.” *SIAM Review* 59 (1):
65–98. <https://doi.org/10.1137/141000671>.

</div>

<div id="ref-christ2023plots" class="csl-entry">

Christ, Simon, Daniel Schwabeneder, Christopher Rackauckas, Michael
Krabbe Borregaard, and Thomas Breloff. 2023.
“<span class="nocase">Plots.jl</span> – a User Extendable Plotting API
for the Julia Programming Language.” *Journal of Open Research Software*
11: 5. <https://doi.org/10.5334/jors.431>.

</div>

<div id="ref-faraway2023brinla" class="csl-entry">

Faraway, Julian, Ryan Yue, and Xiaofeng Wang. 2023. *Brinla: Bayesian
Regression with INLA*. <https://github.com/julianfaraway/brinla>.

</div>

<div id="ref-frost2026inlacompatgpl" class="csl-entry">

Frost, Simon. 2026a. *<span class="nocase">INLACompatGPL.jl</span>:
GPL-Licensed Companion of
<span class="nocase">IntegratedNestedLaplaceApproximation.jl</span>:
R-INLA’s GSL, Rmath and Inlabru Code for INLACompat*.
<https://github.com/ecorecipes/INLACompatGPL.jl>.

</div>

<div id="ref-frost2026integratednestedlaplaceapproximation"
class="csl-entry">

Frost, Simon. 2026b.
*<span class="nocase">IntegratedNestedLaplaceApproximation.jl</span>:
Integrated Nested Laplace Approximation in Julia: R-INLA and
<span class="nocase">inlabru</span>*.
<https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl>.

</div>

<div id="ref-held2010posterior" class="csl-entry">

Held, Leonhard, Birgit Schrödle, and Håvard Rue. 2010. “Posterior and
Cross-Validatory Predictive Checks: A Comparison of MCMC and INLA.” In
*Statistical Modelling and Regression Structures*, edited by Thomas
Kneib and Gerhard Tutz. Physica-Verlag HD.
<https://doi.org/10.1007/978-3-7908-2413-1_6>.

</div>

<div id="ref-lambert1992zero" class="csl-entry">

Lambert, Diane. 1992. “Zero-Inflated Poisson Regression, with an
Application to Defects in Manufacturing.” *Technometrics* 34 (1): 1–14.
<https://doi.org/10.2307/1269547>.

</div>

<div id="ref-long1990origins" class="csl-entry">

Long, J. Scott. 1990. “The Origins of Sex Differences in Science.”
*Social Forces* 68 (4): 1297–316. <https://doi.org/10.2307/2579146>.

</div>

<div id="ref-mullahy1986specification" class="csl-entry">

Mullahy, John. 1986. “Specification and Testing of Some Modified Count
Data Models.” *Journal of Econometrics* 33 (3): 341–65.
<https://doi.org/10.1016/0304-4076(86)90002-3>.

</div>

<div id="ref-perepolkin2026zip" class="csl-entry">

Perepolkin, Dmytro, and Finn Lindgren. 2026. *ZIP and ZAP Models*.
Inlabru article.
<https://inlabru-org.github.io/inlabru/articles/zip_zap_models.html>.

</div>

<div id="ref-rue2026inla" class="csl-entry">

Rue, Håvard, Finn Lindgren, Esmail Abdul Fattah, Elias Teixeira
Krainski, and Sara Martino. 2026. *INLA: Full Bayesian Analysis of
Latent Gaussian Models Using Integrated Nested Laplace Approximations*.
<https://www.r-inla.org>.

</div>

<div id="ref-rue2009approximate" class="csl-entry">

Rue, Håvard, Sara Martino, and Nicolas Chopin. 2009. “Approximate
Bayesian Inference for Latent Gaussian Models by Using Integrated Nested
Laplace Approximations.” *Journal of the Royal Statistical Society
Series B: Statistical Methodology* 71 (2): 319–92.
<https://doi.org/10.1111/j.1467-9868.2008.00700.x>.

</div>

<div id="ref-rue2017bayesian" class="csl-entry">

Rue, Håvard, Andrea Riebler, Sigrunn H. Sørbye, Janine B. Illian, Daniel
P. Simpson, and Finn K. Lindgren. 2017. “Bayesian Computing with INLA: A
Review.” *Annual Review of Statistics and Its Application* 4 (1):
395–421. <https://doi.org/10.1146/annurev-statistics-060116-054045>.

</div>

<div id="ref-rustand2026bayesian" class="csl-entry">

Rustand, Denis, Janet van Niekerk, Elias Krainski, and Håvard Rue. 2026.
*Bayesian Survival, Longitudinal, and Joint Models with INLA*. Chapman &
Hall/CRC. <https://doi.org/10.1201/9781003646822>.

</div>

<div id="ref-wang2018bayesian" class="csl-entry">

Wang, Xiaofeng, Yuryan Yue, and Julian J. Faraway. 2018. *Bayesian
Regression Modeling with INLA*. Chapman & Hall/CRC.
<https://doi.org/10.1201/9781351165761>.

</div>

<div id="ref-watanabe2010asymptotic" class="csl-entry">

Watanabe, Sumio. 2010. “Asymptotic Equivalence of Bayes Cross Validation
and Widely Applicable Information Criterion in Singular Learning
Theory.” *Journal of Machine Learning Research* 11 (116): 3571–94.
<https://jmlr.org/papers/v11/watanabe10a.html>.

</div>

<div id="ref-zeileis2008regression" class="csl-entry">

Zeileis, Achim, Christian Kleiber, and Simon Jackman. 2008. “Regression
Models for Count Data in R.” *Journal of Statistical Software* 27 (8):
1–25. <https://doi.org/10.18637/jss.v027.i08>.

</div>

</div>
