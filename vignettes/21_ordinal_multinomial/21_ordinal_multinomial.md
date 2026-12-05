# Ordinal and multinomial responses
Simon Frost

- [Overview](#overview)
- [Setup](#setup)
- [Data](#data)
- [The models](#the-models)
  - [Proportional odds with judges](#proportional-odds-with-judges)
  - [Multinomial logit](#multinomial-logit)
- [Fitting the models](#fitting-the-models)
- [Results](#results)
  - [Wine bitterness](#wine-bitterness)
  - [Cut points and class
    probabilities](#cut-points-and-class-probabilities)
  - [The prior of the cut points](#the-prior-of-the-cut-points)
  - [Choices](#choices)
- [The multinomial–Poisson
  transformation](#the-multinomialpoisson-transformation)
- [Comparison with R-INLA](#comparison-with-r-inla)
- [Summary](#summary)
- [References](#references)

## Overview

An **ordinal** response falls in one of $K$ ordered classes, such as a
rating from 1 to 5. The **proportional odds model** (McCullagh 1980)
treats it as a coarsened logistic variable: with increasing **cut
points** $\alpha_1 < \dots < \alpha_{K-1}$,

$$P(Y_i \le k) = \operatorname{logit}^{-1}(\alpha_k - \eta_i), \qquad k = 1, \dots, K - 1,$$

so a larger linear predictor $\eta_i$ moves the response to higher
classes, and $e^{\beta}$ multiplies the odds of a higher class against a
lower one at every cut point alike. The linear predictor has no
intercept, which the cut points absorb.

A **multinomial** response is a choice among unordered alternatives. The
multinomial logit model gives individual $i$ the utility
$V_{ij} = \mathbf{x}_{ij}^\top \boldsymbol\beta$ for alternative $j$ and
the choice probabilities

$$P(Y_i = j) = \frac{\exp(V_{ij})}{\sum_l \exp(V_{il})}.$$

Its likelihood is that of Poisson counts $y_{ij}$, 1 for the chosen
alternative and 0 for the others, with a free intercept $\phi_i$ for
each individual: the **multinomial–Poisson transformation** (Baker
1994),

$$y_{ij} \sim \text{Poisson}(\exp(\phi_i + V_{ij})).$$

| Model | Julia (R-INLA) |
|:---|:---|
| proportional odds | `CumulativeOrdinal()` (`pom`), cut points as hyperparameters with a Dirichlet prior |
| multinomial logit | `Poisson()` with `f(id, IID(...))` of fixed, tiny precision |

The vignette follows Rustand et al. (2026, sec. 3.8) for the
proportional odds model, applied to the wine tasting data of Randall
(1989) from R’s ordinal package (Christensen 2026), and the R-INLA
vignette of Serafini (2024) for the multinomial logit model, with
simulated choices. The models are fitted with integrated nested Laplace
approximations (INLA, Rue et al. 2009) in
IntegratedNestedLaplaceApproximation.jl (Frost 2026b), a Julia (Bezanson
et al. 2017) port of R-INLA (Rue et al. 2017, 2026), checked against R’s
ordinal and survival packages (Christensen 2026; Therneau 2026), with
figures drawn by Plots.jl (Christ et al. 2023). The [R
vignette](R/21_ordinal_multinomial.qmd) fits the same models with
R-INLA.

## Setup

``` julia
using IntegratedNestedLaplaceApproximation
using CSV, DataFrames, JSON, Plots, Random, Statistics
```

## Data

Nine judges rated the bitterness of wines on a scale of 1 (least) to 5
(most bitter), two bottles from each of four conditions of making them:
a cold or warm temperature during crushing (`temp`), with or without
contact of the juice with the skins (`contact`) (Randall 1989). R’s
ordinal package (Christensen 2026) has the 72 ratings; it is distributed
under the GNU General Public License, so the data are not part of this
repository: the [R vignette](R/21_ordinal_multinomial.qmd) writes them
to the CSV file read here (render it first).

``` julia
wine = CSV.read("wine.csv", DataFrame)
first(wine, 6)
```

<div><div style = "float: left;"><span>6×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | rating | temp      | contact   | bottle | judge |
|----:|-------:|:----------|:----------|-------:|------:|
|     |  Int64 | DataStri… | DataStri… |  Int64 | Int64 |
|   1 |      2 | cold      | no        |      1 |     1 |
|   2 |      3 | cold      | no        |      2 |     1 |
|   3 |      3 | cold      | yes       |      3 |     1 |
|   4 |      4 | cold      | yes       |      4 |     1 |
|   5 |      4 | warm      | no        |      5 |     1 |
|   6 |      4 | warm      | no        |      6 |     1 |

</div>

``` julia
wine.condition = wine.temp .* " " .* wine.contact
sort(unstack(combine(groupby(wine, [:rating, :condition]), nrow => :n), :condition, :n; fill = 0), :rating)
```

<div><div style = "float: left;"><span>5×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | rating | cold no | cold yes | warm no | warm yes |
|----:|-------:|--------:|---------:|--------:|---------:|
|     |  Int64 |   Int64 |    Int64 |   Int64 |    Int64 |
|   1 |      1 |       4 |        1 |       0 |        0 |
|   2 |      2 |       9 |        7 |       5 |        1 |
|   3 |      3 |       5 |        8 |       8 |        5 |
|   4 |      4 |       0 |        2 |       3 |        7 |
|   5 |      5 |       0 |        0 |       2 |        5 |

</div>

Warm crushing and contact with the skins both make the wine more bitter:
the cold wines without contact are rated 1 to 3, the warm ones with
contact 2 to 5.

The choices are simulated by `generate_data.jl`, after Serafini (2024):
1000 individuals choose one of three alternatives, A, B and C, whose
prices (`price_A`, `price_B`, `price_C`) vary between individuals, as
does their income (`income`):

``` julia
choices = CSV.read("choices.csv", DataFrame)
first(choices, 6)
```

<div><div style = "float: left;"><span>6×6 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |    id |  income | price_A | price_B | price_C | choice    |
|----:|------:|--------:|--------:|--------:|--------:|:----------|
|     | Int64 | Float64 | Float64 | Float64 | Float64 | DataStri… |
|   1 |     1 |   1.977 |    0.83 |    2.96 |     4.0 | A         |
|   2 |     2 |   0.447 |    1.52 |    2.16 |    2.95 | B         |
|   3 |     3 |  -0.237 |    2.12 |    3.71 |     4.1 | A         |
|   4 |     4 |   0.039 |    1.07 |    2.91 |    4.14 | B         |
|   5 |     5 |  -0.518 |    2.37 |    3.03 |    3.83 | A         |
|   6 |     6 |   0.381 |    1.86 |     4.5 |    4.02 | B         |

</div>

``` julia
combine(groupby(choices, :choice), nrow => :n)
```

<div><div style = "float: left;"><span>3×2 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | choice    |     n |
|----:|:----------|------:|
|     | DataStri… | Int64 |
|   1 | A         |   441 |
|   2 | B         |   276 |
|   3 | C         |   283 |

</div>

## The models

### Proportional odds with judges

Each judge has a random effect $b_j$, for a tendency to rate wines more
or less bitter:

$$\eta_i = \beta_1\, \text{warm}_i + \beta_2\, \text{contact}_i + b_{j(i)}, \qquad b_j \sim N(0, \sigma_b^2).$$

The coefficients have the package’s default prior, R-INLA’s,
$N(0, 1000)$; the judges’ standard deviation a penalised complexity
prior (Simpson et al. 2017) with $P(\sigma_b > 3) = 0.01$, as a standard
deviation of 3 on the logit scale would be large; and the cut points
R-INLA’s Dirichlet prior: the class probabilities at $\eta = 0$ are
Dirichlet with parameters 3. The covariates are indicators, as the model
has no intercept:

``` julia
wine.warm = Int.(wine.temp .== "warm")
wine.contact_yes = Int.(wine.contact .== "yes")
```

    72-element Vector{Int64}:
     0
     0
     1
     1
     0
     0
     1
     1
     0
     0
     ⋮
     1
     0
     0
     1
     1
     0
     0
     1
     1

### Multinomial logit

The utility of alternative $j$ for individual $i$ has an
**alternative-specific** covariate with a generic coefficient, the
price, and an **individual-specific** covariate with
alternative-specific coefficients, the income, plus alternative-specific
constants:

$$V_{ij} = \alpha_j + \beta\, \text{price}_{ij} + \gamma_j\, \text{income}_i,
\qquad \alpha_A = \gamma_A = 0.$$

Only differences between alternatives matter, as the probabilities are
unchanged when the same amount is added to every $V_{ij}$, so the
constants and the income’s coefficients of alternative A are zero. The
data for the Poisson model have one row per individual and alternative,
with indicators of the alternatives B and C for the constants and the
income in the column of the alternative:

``` julia
alternatives = ["A", "B", "C"]
long = DataFrame(id = repeat(choices.id; inner = 3), alternative = repeat(alternatives, nrow(choices)))
long.y = Int.(long.alternative .== repeat(choices.choice; inner = 3))
long.price = vec(permutedims(Matrix(choices[:, [:price_A, :price_B, :price_C]])))
income = repeat(choices.income; inner = 3)
long.asc_B = Int.(long.alternative .== "B")
long.asc_C = Int.(long.alternative .== "C")
long.income_B = long.asc_B .* income
long.income_C = long.asc_C .* income
first(long, 6)
```

<div><div style = "float: left;"><span>6×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row |    id | alternative |     y |   price | asc_B | asc_C | income_B | income_C |
|----:|------:|:------------|------:|--------:|------:|------:|---------:|---------:|
|     | Int64 | String      | Int64 | Float64 | Int64 | Int64 |  Float64 |  Float64 |
|   1 |     1 | A           |     1 |    0.83 |     0 |     0 |      0.0 |      0.0 |
|   2 |     1 | B           |     0 |    2.96 |     1 |     0 |    1.977 |      0.0 |
|   3 |     1 | C           |     0 |     4.0 |     0 |     1 |      0.0 |    1.977 |
|   4 |     2 | A           |     0 |    1.52 |     0 |     0 |      0.0 |      0.0 |
|   5 |     2 | B           |     1 |    2.16 |     1 |     0 |    0.447 |      0.0 |
|   6 |     2 | C           |     0 |    2.95 |     0 |     1 |      0.0 |    0.447 |

</div>

## Fitting the models

The proportional odds model is the `CumulativeOrdinal()` family, with
`0 +` to drop the intercept; the number of classes comes from the data,
and the default prior of the cut points is the Dirichlet prior with
parameters 3, `DirichletCutpoints(3, K)`, R-INLA’s.

``` julia
judge_model = IID(; precision = PCPrecision(3, 0.01))
fit_wine = inla(@inlaformula(rating ~ 0 + warm + contact_yes + f(judge, judge_model)), wine;
                family = CumulativeOrdinal())
```

    INLAResult (ExactNumerics, 5 hyperparameters)

    Fixed effects:
     Row │ name         mean     sd        0.025quant  0.5quant  0.975quant  mode  ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ warm         2.01886  0.464565    1.13051    2.00902     2.95733  1.986 ⋯
       2 │ contact_yes  1.08297  0.427325    0.255787   1.07924     1.93266  1.072
                                                                   2 columns omitted

    Random effect judge: 9 nodes

    Hyperparameters:
     Row │ name                 mean       sd        0.025quant  0.5quant   0.975q ⋯
    ─────┼──────────────────────────────────────────────────────────────────────────
       1 │ theta1 for POM       -1.93754   0.525116   -2.96674   -1.93754    -0.90 ⋯
       2 │ theta2 for POM        0.823705  0.185693    0.457871   0.824521    1.18
       3 │ theta3 for POM        0.660904  0.172782    0.317105   0.663155    0.99
       4 │ theta4 for POM        0.381338  0.243454   -0.108186   0.38678     0.84
       5 │ Precision for judge   1.79206   1.75091     0.273826   1.27973     6.37 ⋯
                                                                   2 columns omitted

    log marginal likelihood: -105.13839298187578 (integration), -105.18866584485403 (Gaussian)

The multinomial logit is a Poisson model whose individual intercepts
$\phi_i$ are an `IID` effect with its log precision fixed at
$\log 10^{-6}$, so vague that the intercepts are free:

``` julia
id_model = IID(; precision = (initial = log(1e-6), fixed = true))
fit_choice = inla(@inlaformula(y ~ 0 + price + asc_B + asc_C + income_B + income_C + f(id, id_model)), long;
                  family = Poisson())
fit_choice.summary_fixed
```

<div><div style = "float: left;"><span>5×8 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name     |     mean |        sd | 0.025quant | 0.5quant | 0.975quant |     mode |     kld |
|----:|:---------|---------:|----------:|-----------:|---------:|-----------:|---------:|--------:|
|     | String   |  Float64 |   Float64 |    Float64 |  Float64 |    Float64 |  Float64 | Float64 |
|   1 | price    | -1.04771 | 0.0914528 |   -1.22696 | -1.04771 |   -0.86847 | -1.04771 |     0.0 |
|   2 | asc_B    | 0.621823 |   0.11988 |   0.386862 | 0.621823 |   0.856783 | 0.621823 |     0.0 |
|   3 | asc_C    |  1.56517 |   0.19905 |    1.17504 |  1.56517 |     1.9553 |  1.56517 |     0.0 |
|   4 | income_B | 0.569898 | 0.0900858 |   0.393334 | 0.569898 |   0.746463 | 0.569898 |     0.0 |
|   5 | income_C |  1.04147 | 0.0967326 |   0.851879 |  1.04147 |    1.23106 |  1.04147 |     0.0 |

</div>

## Results

### Wine bitterness

On the odds scale, with posterior medians and 95% credible intervals:

``` julia
DataFrame(name = fit_wine.summary_fixed.name, median = exp.(fit_wine.summary_fixed[!, "0.5quant"]),
          lower = exp.(fit_wine.summary_fixed[!, "0.025quant"]), upper = exp.(fit_wine.summary_fixed[!, "0.975quant"]))
```

<div><div style = "float: left;"><span>2×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name        |  median |   lower |   upper |
|----:|:------------|--------:|--------:|--------:|
|     | String      | Float64 | Float64 | Float64 |
|   1 | warm        | 7.45602 | 3.09725 | 19.2465 |
|   2 | contact_yes | 2.94245 | 1.29148 | 6.90787 |

</div>

Warm crushing multiplies the odds of a more bitter rating by about 7.5,
and contact with the skins by about 3. The judges differ: the posterior
of their standard deviation, from that of their precision,

``` julia
σ = transform_marginal(t -> exp(-t / 2), fit_wine.internal_marginals_hyperpar["Log precision for judge"])
(mean = mean(σ), lower = quantile(σ, 0.025), median = quantile(σ, 0.5), upper = quantile(σ, 0.975))
```

    (mean = 0.9530433900638251, lower = 0.39610985948375665, median = 0.8839766438212475, upper = 1.911009265534785)

has a mean of about 0.95 on the logit scale. R’s ordinal package fits
the same model by maximum likelihood with `clmm()`, with the Laplace
approximation of the judges’ effects (Christensen 2026); the [R
vignette](R/21_ordinal_multinomial.qmd) writes its estimates to
`R/results_clmm.json`:

``` julia
clmm = JSON.parsefile("R/results_clmm.json")
```

    JSON.Object{String, Any} with 4 entries:
      "warm"        => 3.063
      "contact_yes" => 1.83489
      "judge_sd"    => 1.13113
      "cutpoints"   => Any[-1.62367, 1.51337, 4.22853, 6.08877]

Its estimates are larger: 3.06 for warm crushing and 1.83 for contact,
against posterior means of about 2.0 and 1.1, and 1.13 for the judges’
standard deviation. The difference comes mostly from the prior of the
cut points (see below).

### Cut points and class probabilities

The cut points are $\alpha_1 = \theta_1$ and
$\alpha_k = \alpha_{k-1} + e^{\theta_k}$, so their posteriors, and those
of the class probabilities, come from joint samples of the
hyperparameters and the coefficients. `posterior_sample` draws 4000,
with a seeded random number generator; the hyperparameters’ rows of
`theta`, on the internal scale, are the four $\theta_k$, then the
judges’ log precision:

``` julia
samples = posterior_sample(Xoshiro(1), fit_wine, 4000)
alpha = cumsum(vcat(samples.theta[1:1, :], exp.(samples.theta[2:4, :])); dims = 1)
beta = vcat(samples["warm"], samples["contact_yes"])
DataFrame(cutpoint = 1:4, mean = vec(mean(alpha; dims = 2)), sd = vec(std(alpha; dims = 2)))
```

<div><div style = "float: left;"><span>4×3 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | cutpoint |     mean |       sd |
|----:|---------:|---------:|---------:|
|     |    Int64 |  Float64 |  Float64 |
|   1 |        1 | -1.98198 | 0.528416 |
|   2 |        2 | 0.345031 | 0.422002 |
|   3 |        3 |  2.30956 | 0.491978 |
|   4 |        4 |  3.82849 |  0.59141 |

</div>

The class probabilities of the four conditions, for an average judge
($b_j = 0$), are differences of the cumulative probabilities
(<a href="#fig-classes" class="quarto-xref">Figure 1</a>):

``` julia
inverse_logit(x) = 1 / (1 + exp(-x))
conditions = [("cold, no contact", 0, 0), ("cold, contact", 0, 1), ("warm, no contact", 1, 0), ("warm, contact", 1, 1)]
classes = reduce(vcat, map(conditions) do (condition, warm, contact)
    η = warm .* beta[1, :] .+ contact .* beta[2, :]
    cumulative = vcat(inverse_logit.(alpha .- η'), ones(1, size(alpha, 2)))
    p = cumulative .- vcat(zeros(1, size(alpha, 2)), cumulative[1:4, :])
    DataFrame(condition = condition, rating = 1:5, mean = vec(mean(p; dims = 2)),
              lower = [quantile(p[k, :], 0.025) for k in 1:5], upper = [quantile(p[k, :], 0.975) for k in 1:5])
end)
panels = map(conditions) do (condition, _, _)
    c = classes[classes.condition .== condition, :]
    p = bar(c.rating, c.mean; color = :grey80, linecolor = :grey80, label = "", title = condition, titlefontsize = 9,
            ylims = (0, 0.8), xlabel = "rating", ylabel = condition == "cold, no contact" ? "probability" : "")
    scatter!(p, c.rating, c.mean; yerror = (c.mean .- c.lower, c.upper .- c.mean), markersize = 0,
             color = :black, markerstrokecolor = :black, label = "")
end
plot(panels...; layout = (1, 4), size = (800, 300))
```

<div id="fig-classes">

![](21_ordinal_multinomial_files/figure-commonmark/fig-classes-output-1.svg)

Figure 1: Posterior means and 95% credible intervals of the
probabilities of each rating, for an average judge, under the four
conditions.

</div>

A cold wine without contact is most likely rated 2, with probability
about 0.45, and a warm wine with contact 4 or 5, about 0.34 each.

### The prior of the cut points

The Dirichlet prior with parameters $a$ acts like about $a$ extra
ratings in each class at $\eta = 0$, where 18 of the 72 ratings lie
(cold wines without contact). With $a = 3$ it pulls the class
probabilities there towards equal ones, and so the cut points together
and the coefficients towards zero. With $a = 1$, a uniform distribution
of the class probabilities, the estimates move towards `clmm()`’s; the
prior is the hyperparameter `theta1`’s, given with the number of
classes:

``` julia
fit_wine_flat = inla(@inlaformula(rating ~ 0 + warm + contact_yes + f(judge, judge_model)), wine;
                     family = Likelihood(CumulativeOrdinal(); classes = 5, theta1 = DirichletCutpoints(1, 5)))
judge_sd(fit) = mean(transform_marginal(t -> exp(-t / 2), fit.internal_marginals_hyperpar["Log precision for judge"]))
DataFrame(model = ["Dirichlet(3)", "Dirichlet(1)", "clmm"],
          warm = [fit_wine.summary_fixed.mean[1], fit_wine_flat.summary_fixed.mean[1], clmm["warm"]],
          contact_yes = [fit_wine.summary_fixed.mean[2], fit_wine_flat.summary_fixed.mean[2], clmm["contact_yes"]],
          judge_sd = [judge_sd(fit_wine), judge_sd(fit_wine_flat), clmm["judge_sd"]])
```

<div><div style = "float: left;"><span>3×4 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | model        |    warm | contact_yes | judge_sd |
|----:|:-------------|--------:|------------:|---------:|
|     | String       | Float64 |     Float64 |  Float64 |
|   1 | Dirichlet(3) | 2.01886 |     1.08297 | 0.953043 |
|   2 | Dirichlet(1) | 2.61095 |     1.50139 |  1.05317 |
|   3 | clmm         |   3.063 |     1.83489 |  1.13113 |

</div>

With $a = 1$ the coefficients are about 30 to 40% larger, closer to
`clmm()`’s. With 72 ratings the prior of the cut points matters, and a
check of its influence like this one is worth making.

### Choices

The posterior means and 95% credible intervals beside the values that
simulated the choices:

``` julia
truth = [-1, 0.5, 1.5, 0.5, 1]
hcat(fit_choice.summary_fixed[:, [:name, :mean, Symbol("0.025quant"), Symbol("0.975quant")]], DataFrame(truth = truth))
```

<div><div style = "float: left;"><span>5×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name     |     mean | 0.025quant | 0.975quant |   truth |
|----:|:---------|---------:|-----------:|-----------:|--------:|
|     | String   |  Float64 |    Float64 |    Float64 | Float64 |
|   1 | price    | -1.04771 |   -1.22696 |   -0.86847 |    -1.0 |
|   2 | asc_B    | 0.621823 |   0.386862 |   0.856783 |     0.5 |
|   3 | asc_C    |  1.56517 |    1.17504 |     1.9553 |     1.5 |
|   4 | income_B | 0.569898 |   0.393334 |   0.746463 |     0.5 |
|   5 | income_C |  1.04147 |   0.851879 |    1.23106 |     1.0 |

</div>

Every interval holds its true value. A higher price makes an alternative
less likely, and a higher income makes B and, more so, C more likely
against A.

## The multinomial–Poisson transformation

Why the Poisson model works: given the coefficients, the Poisson
likelihood of individual $i$’s counts is maximised over $\phi_i$ at
$e^{\phi_i} = 1/\sum_l e^{V_{il}}$, which turns the Poisson
probabilities of the counts into the multinomial probabilities, up to a
constant (Baker 1994). A free $\phi_i$ needs a vague prior, here a
precision fixed at $10^{-6}$, a standard deviation of 1000. With one
choice per individual, the multinomial logit is also a conditional
logistic regression with the individuals as strata, which R’s survival
package fits by maximum likelihood with `clogit()` (Therneau 2026); the
[R vignette](R/21_ordinal_multinomial.qmd) writes its estimates to
`R/results_clogit.json`. The Poisson model reproduces its estimates and
standard errors:

``` julia
clogit = JSON.parsefile("R/results_clogit.json")
DataFrame(name = String.(clogit["name"]), clogit = Float64.(clogit["estimate"]), clogit_se = Float64.(clogit["se"]),
          inla_mean = fit_choice.summary_fixed.mean, inla_sd = fit_choice.summary_fixed.sd)
```

<div><div style = "float: left;"><span>5×5 DataFrame</span></div><div style = "clear: both;"></div></div><div class = "data-frame" style = "overflow-x: scroll;">

| Row | name     |   clogit | clogit_se | inla_mean |   inla_sd |
|----:|:---------|---------:|----------:|----------:|----------:|
|     | String   |  Float64 |   Float64 |   Float64 |   Float64 |
|   1 | price    | -1.04381 | 0.0914575 |  -1.04771 | 0.0914528 |
|   2 | asc_B    |  0.61923 |  0.119884 |  0.621823 |   0.11988 |
|   3 | asc_C    |  1.55935 |  0.199059 |   1.56517 |   0.19905 |
|   4 | income_B | 0.566884 |  0.090087 |  0.569898 | 0.0900858 |
|   5 | income_C |  1.03592 |  0.096734 |   1.04147 | 0.0967326 |

</div>

The same trick fits the conditional logistic regression of
step-selection functions, whose strata play the role of the individuals
here (see the vignette `18_conditional_logit`), and lets random effects
enter the utilities as in any Poisson model (Serafini 2024).

## Comparison with R-INLA

The [R vignette](R/21_ordinal_multinomial.qmd) fits the models with
R-INLA’s official build and with the forked build that carries the fixes
of the R-INLA bugs that this package fixes. Here they are also fitted
with `INLACompat()`, which reproduces R-INLA’s approximations and needs
the companion package INLACompatGPL (Frost 2026a); the proportional odds
model:

``` julia
using INLACompatGPL
include("../comparison.jl")
fit_wine_compat = inla(@inlaformula(rating ~ 0 + warm + contact_yes + f(judge, judge_model)), wine;
                       family = CumulativeOrdinal(), numerics = INLACompat())
comparison_table(fit_wine, fit_wine_compat, "wine")
```

|  | Julia | Julia, `INLACompat()` | R-INLA, official | R-INLA, forked |
|:---|---:|---:|---:|---:|
| warm | 2.0189 (0.4646) | 2.024 (0.4656) | 2.0239 (0.4657) | 2.0239 (0.4657) |
| contact_yes | 1.083 (0.4273) | 1.086 (0.4284) | 1.0859 (0.4284) | 1.0859 (0.4284) |
| theta1 for POM | -1.9375 (0.5251) | -1.9453 (0.5298) | -1.9455 (0.5301) | -1.9455 (0.5301) |
| theta2 for POM | 0.82371 (0.1857) | 0.82631 (0.1857) | 0.82646 (0.1857) | 0.82646 (0.1857) |
| theta3 for POM | 0.6609 (0.1728) | 0.66304 (0.1728) | 0.66311 (0.1728) | 0.66311 (0.1728) |
| theta4 for POM | 0.38134 (0.2435) | 0.38362 (0.2433) | 0.38363 (0.2433) | 0.38363 (0.2433) |
| Precision for judge | 1.7921 (1.751) | 1.7836 (1.784) | 1.784 (1.786) | 1.784 (1.786) |
| log marginal likelihood | -105.14 | -108.28 | -108.28 | -108.28 |

`INLACompat()` reproduces the forked build’s multinomial logit fit bit
for bit, but not quite its proportional odds fits, which differ by up to
0.002 posterior standard deviations here (0.009 with the Dirichlet(1)
prior): the package’s reproduction of R-INLA’s `pom` family is not
exact. The official build differs from the forked one by less than 1e-5
posterior standard deviations, through fixes that the R vignette’s
section “Official and forked R-INLA” names. The default numerics differ
from R-INLA by less than 0.075 posterior standard deviations (0.013 in
the fixed effects), and their log marginal likelihood is 3.1 above
R-INLA’s, as R-INLA’s estimate includes an offset that depends on its
integration design, here a central composite design in five dimensions
(see [numerics and
parity](https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/guide/numerics/)).

## Summary

In this vignette we:

1.  Read the wine ratings, written by the R vignette from R’s ordinal
    package, and simulated choices among three alternatives.
2.  Fitted a proportional odds model of the ratings with a random judge
    effect (`CumulativeOrdinal`), with the Dirichlet prior on the cut
    points.
3.  Derived the cut points and the class probabilities from joint
    posterior samples, compared the fit with ordinal’s `clmm()`, and
    checked the influence of the prior of the cut points.
4.  Fitted a multinomial logit model with alternative-specific and
    individual-specific covariates as a Poisson model with free
    individual intercepts, and checked it against survival’s `clogit()`.
5.  Compared the fits with R-INLA’s official and forked builds.

## References

<div id="refs" class="references csl-bib-body hanging-indent">

<div id="ref-baker1994multinomial" class="csl-entry">

Baker, Stuart G. 1994. “The Multinomial-Poisson Transformation.” *The
Statistician* 43 (4): 495–504. <https://doi.org/10.2307/2348134>.

</div>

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

<div id="ref-christensen2026ordinal" class="csl-entry">

Christensen, Rune Haubo Bojesen. 2026. *Ordinal: Regression Models for
Ordinal Data*. <https://CRAN.R-project.org/package=ordinal>.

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

<div id="ref-mccullagh1980regression" class="csl-entry">

McCullagh, Peter. 1980. “Regression Models for Ordinal Data.” *Journal
of the Royal Statistical Society Series B: Statistical Methodology* 42
(2): 109–27. <https://doi.org/10.1111/j.2517-6161.1980.tb01109.x>.

</div>

<div id="ref-randall1989analysis" class="csl-entry">

Randall, J. H. 1989. “The Analysis of Sensory Data by Generalized Linear
Model.” *Biometrical Journal* 31 (7): 781–93.
<https://doi.org/10.1002/bimj.4710310703>.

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

<div id="ref-serafini2024multinomial" class="csl-entry">

Serafini, Francesco. 2024. *Multinomial Logit Models with INLA*. R-INLA
vignette.
<https://github.com/hrue/r-inla/blob/devel/rinla/vignettes/multinomial.Rmd>.

</div>

<div id="ref-simpson2017penalising" class="csl-entry">

Simpson, Daniel, Håvard Rue, Andrea Riebler, Thiago G. Martins, and
Sigrunn H. Sørbye. 2017. “Penalising Model Component Complexity: A
Principled, Practical Approach to Constructing Priors.” *Statistical
Science* 32 (1): 1–28. <https://doi.org/10.1214/16-STS576>.

</div>

<div id="ref-therneau2026survival" class="csl-entry">

Therneau, Terry M. 2026. *Survival: Survival Analysis*.
<https://CRAN.R-project.org/package=survival>.

</div>

</div>
