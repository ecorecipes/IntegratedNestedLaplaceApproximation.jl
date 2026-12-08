using Documenter
using IntegratedNestedLaplaceApproximation

# The published repository; its CI deploys the pages to gh-pages.
const REPO = "github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl"

# The vignettes and their R companions, copied into docs/src/tutorials/ as
# pages (docs/vignettes.jl).
include("vignettes.jl")
const VIGNETTE_PAGES = vignette_navigation(sync_vignettes())

makedocs(;
    sitename = "IntegratedNestedLaplaceApproximation.jl",
    modules = [IntegratedNestedLaplaceApproximation],
    repo = Remotes.GitHub("ecorecipes", "IntegratedNestedLaplaceApproximation.jl"),
    format = Documenter.HTML(; prettyurls = get(ENV, "CI", nothing) == "true", size_threshold = 1_000_000,
                             size_threshold_warn = 300_000, search_size_threshold_warn = 8_000_000,
                             canonical = "https://ecorecipes.github.io/IntegratedNestedLaplaceApproximation.jl/stable/",
                             edit_link = "main", repolink = "https://$REPO"),
    pages = [
        "Home" => "index.md",
        "Guide" => [
            "Fitting models" => "guide/models.md",
            "R-INLA models" => "guide/inla.md",
            "Porting from R-INLA" => "guide/porting.md",
            "Model averaging and INLA within MCMC" => "guide/model_averaging.md",
            "Spatial models" => "guide/spatial.md",
            "inlabru models" => "guide/bru.md",
            "inlabru and fmesher coverage" => "guide/inlabru_coverage.md",
            "Excursion sets and contour maps" => "guide/excursions.md",
            "Joint models" => "guide/joint_models.md",
            "Adding a likelihood" => "guide/likelihoods.md",
            "Numerics and parity" => "guide/numerics.md",
            "Performance" => "guide/performance.md",
            "Family parity with R-INLA" => "guide/family_parity.md",
            "R-INLA coverage" => "guide/rinla_coverage.md",
        ],
        "Vignettes" => VIGNETTE_PAGES,
        "API reference" => [
            "Front end" => "api/front_end.md",
            "inlabru" => "api/inlabru.md",
            "Latent models" => "api/latent_models.md",
            "Extended latent models" => "api/extended_latent_models.md",
            "Likelihoods" => "api/likelihoods_and_links.md",
            "Links" => "api/links.md",
            "More likelihood families" => "api/more_likelihood_families.md",
            "Likelihood families" => "api/families.md",
            "Hyperparameters and priors" => "api/hyperparameters_and_priors.md",
            "Meshes and SPDE models" => "api/meshes_and_spde_models.md",
            "3-D meshes" => "api/meshes_3d.md",
            "Domains, grids and mesh tools" => "api/domains_grids_and_mesh_tools.md",
            "Coordinate reference systems" => "api/coordinate_reference_systems.md",
            "Model and inference" => "api/model_and_inference.md",
            "Marginals and model criteria" => "api/marginals_and_model_criteria.md",
            "Excursions" => "api/excursions.md",
            "Numerics and Gaussian Markov random fields" => "api/numerics_and_gaussian_markov_random_fields.md",
            "Module" => "api/module.md",
        ],
        "Design notes" => "design.md",
        "Upstream bugs and fixes" => "upstream_fixes.md",
        "Licences" => "licences.md",
    ],
    checkdocs = :exports,
)

# GitHub Actions deploys the pages (.github/workflows/Documentation.yml);
# local builds do not try.
get(ENV, "GITHUB_ACTIONS", nothing) == "true" &&
    deploydocs(; repo = "$REPO.git", devbranch = "main", push_preview = false)
