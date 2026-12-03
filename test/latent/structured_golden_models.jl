# Models matching the structured-model goldens (test/reference/R/structured_models.R).

using IntegratedNestedLaplaceApproximation: LatentGaussianModel, ObservationBlock, bind

golden_edges(g) = (Int.(gvec(g.inputs.edges.i)), Int.(gvec(g.inputs.edges.j)))

function golden_graph(g)
    i, j = golden_edges(g)
    n = gint(g.inputs.n)
    return sparse(vcat(i, j), vcat(j, i), ones(2length(i)), n, n)
end

const STRUCTURED_GOLDENS = ("latent_besag", "latent_besag_scaled", "latent_bym", "latent_bym2", "latent_besagproper",
                            "latent_besagproper2", "latent_generic0", "latent_generic1", "latent_seasonal", "latent_ar2",
                            "latent_z", "latent_group_ar1", "latent_group_exchangeable", "latent_replicate", "latent_copy")

"""
    structured_terms(name, g; numerics)

The latent terms and likelihood family of a structured-model golden.
"""
function structured_terms(name, g; numerics = ExactNumerics())
    d = g.inputs.data
    if name in ("latent_besag", "latent_besag_scaled", "latent_bym", "latent_bym2", "latent_besagproper",
                "latent_besagproper2", "latent_generic1")
        W = golden_graph(g)
        model = name == "latent_besag" ? Besag(W) :
            name == "latent_besag_scaled" ? Besag(W; scale_model = true, numerics = numerics) :
            name == "latent_bym" ? BYM(W) :
            name == "latent_bym2" ? BYM2(W; numerics = numerics) :
            name == "latent_besagproper" ? BesagProper(W) :
            name == "latent_besagproper2" ? BesagProper2(W) : Generic1(W)
        return [LatentTerm("region", model)], Poisson
    elseif name == "latent_generic0"
        C = g.inputs.C
        n = gint(C.n)
        A = sparse(Int.(gvec(C.i)), Int.(gvec(C.j)), gvec(C.x), n, n)
        return [LatentTerm("idx", Generic0(A + A' - Diagonal(diag(A))))], Normal
    elseif name == "latent_seasonal"
        return [LatentTerm("t", Seasonal(length(gvec(d.t)); period = gint(g.inputs.period)))], Normal
    elseif name == "latent_ar2"
        return [LatentTerm("t", AR(gint(g.inputs.order), length(gvec(d.t))))], Poisson
    elseif name == "latent_z"
        Z = gmatrix(g.inputs.Z)
        return [LatentTerm("id", ZModel(Z))], Normal
    elseif name == "latent_group_ar1"
        t, gr = gvec(d.t), gvec(d.g)
        return [LatentTerm("t", RW1(1:Int(maximum(t))); group = GroupAR1(Int(maximum(gr))))], Normal
    elseif name == "latent_group_exchangeable"
        i, gr = gvec(d.i), gvec(d.g)
        return [LatentTerm("i", IID(Int(maximum(i))); group = bind(GroupExchangeable(), Int(maximum(gr))))], Normal
    elseif name == "latent_replicate"
        t, r = gvec(d.t), gvec(d.r)
        return [LatentTerm("t", AR1(Int(maximum(t))); nrep = Int(maximum(r)))], Poisson
    elseif name == "latent_copy"
        n = Int(maximum(gvec(d.i)))
        return [LatentTerm("i", IID(n)), LatentTerm("j", bind(Copy("i"; fixed = false), n))], Normal
    end
    error("unknown golden $name")
end

function structured_model(name; numerics = ExactNumerics())
    g = load_golden(name)
    cf = g.output.configs
    terms, family = structured_terms(name, g; numerics = numerics)
    A = gsparse(cf.A; symmetric = false)
    y = gvec(g.inputs.data.y)
    aux = haskey(g.inputs.data, :E) ? (E = gvec(g.inputs.data.E),) : (;)
    obs = ObservationBlock(Likelihood(family), 1:length(y), y; aux = aux)
    return g, LatentGaussianModel(terms, FixedEffects(["(Intercept)"]), A, [obs])
end
