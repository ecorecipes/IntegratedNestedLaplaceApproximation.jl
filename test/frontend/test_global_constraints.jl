using DataFrames: DataFrame
using IntegratedNestedLaplaceApproximation: rinla_model

# control.expert's globalconstr (test/reference/R/global_constraints.R):
# R-INLA's fits bit for bit, and the constraints hold at the mode.

function global_constraints_data()
    d = load_golden("global_constraints").inputs.data
    return DataFrame(x = gvec(d.x), t = Int.(gvec(d.t)), g = Int.(gvec(d.g)), g2 = Int.(gvec(d.g2)), E = gvec(d.E),
                     y = gvec(d.y))
end

@testset "control_expert's globalconstr: R-INLA's bit for bit" begin
    g = load_golden("global_constraints")
    df = global_constraints_data()
    A, e = gmatrix(g.inputs.A), gvec(g.inputs.e)
    cases = ((:terms_and_fixed, @inlaformula(y ~ 1 + x + f(t, RW1()) + f(g, IID())), (A = A, e = e)),
             (:copy, @inlaformula(y ~ 1 + x + f(g2, Copy("g")) + f(t, RW1()) + f(g, IID())),
              (A = vec(gmatrix(g.inputs.A_copy)), e = 0.0)))
    for (name, formula, globalconstr) in cases
        o = g.output[name]
        C = reshape(globalconstr.A, :, length(globalconstr.A) ÷ length(globalconstr.e))
        for numerics in (INLACompat(), ExactNumerics())
            r = inla(formula, df; family = Poisson(), E = :E, numerics = numerics, cmin = 0,
                     control_expert = (globalconstr = globalconstr,))
            if numerics isa INLACompat
                test_bit_for_bit(r, o)
                # R-INLA's mode$x: the last Newton iterate, constrained to its tolerance
                @test parity_match(r.theta.latent_mode, gvec(o.mode.x)[(end - size(C, 2) + 1):end];
                                   rtol = STANDALONE_STAGE.latent, atol = STANDALONE_STAGE.latent, what = "latent mode")
            end
            # the Gaussian approximations' means satisfy the constraints (R-INLA's
            # to its constr.marginal.diagonal, added to the constraints' covariance)
            tol = numerics isa INLACompat ? 1e-5 : 1e-9
            @test all(isapprox(C * c.laplace.mode, vcat(globalconstr.e); atol = tol) for c in r.theta.configurations)
        end
    end
    # the columns of A follow R-INLA's latent field, whatever the formula's order
    parts = rinla_model(@inlaformula(y ~ 1 + x + f(g2, Copy("g")) + f(t, RW1()) + f(g, IID())), df)
    c = compile(parts.formula, parts.data; random = parts.random, family = Poisson(),
                control_expert = (globalconstr = (A = vec(gmatrix(g.inputs.A_copy)), e = 0.0),))
    C = c.model.constraints.C[end:end, :]
    @test [t.name for t in c.model.terms] == ["t", "g", "g2"]
    @test findall(!iszero, vec(C)) == [first(c.model.ranges[1]), first(c.model.ranges[3])]
    @test_throws DimensionMismatch inla(@inlaformula(y ~ 1 + f(g, IID())), df; family = Poisson(),
                                        control_expert = (globalconstr = (A = ones(1, 4), e = 0.0),))
    @test_throws ArgumentError inla(@inlaformula(y ~ 1 + f(g, IID())), df; family = Poisson(),
                                    control_expert = (globalconstr = (A = ones(1, 5),),))
    @test_throws ArgumentError inla(@inlaformula(y ~ 1 + f(g, IID())), df; family = Poisson(),
                                    control_expert = (cpo_manual = true,))
end
