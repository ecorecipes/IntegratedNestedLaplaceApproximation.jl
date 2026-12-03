using DataFrames: DataFrame

# R-INLA's inla.group and inla.idx (test/reference/R/inla_group.R): the bins
# and their medians bit for bit, and a fit with f(inla.group(x), ...) terms.

@testset "bin_covariate and node_index: R-INLA's bit for bit" begin
    g = load_golden("inla_group")
    xs = g.inputs.xs
    value(v) = v == "NA" ? missing : gnum(v)
    for c in g.output.cases
        name = only(c.x)
        x = [value(v) for v in xs[Symbol(name)]]
        n, method, idx_only = gint(c.n), Symbol(only(c.method)), only(c.idx_only)
        @test !only(c.error)
        # (a constant x in one group, and n = 1 with idx.only, as R-INLA with
        # the fixes bins them: fix/091-inla-group-n1-idx-only and fix/092-inla-group-quantile-single-break)
        ours = bin_covariate(x; n = n, method = method, idx_only = idx_only)
        theirs = [value(v) for v in c.value]
        same = all(zip(ours, theirs)) do (a, b)
            ismissing(a) ? (ismissing(b) || (b isa Float64 && isnan(b))) : isequal(a, b)
        end
        @test length(ours) == length(theirs) && same
    end
    @test node_index([1, 4, 2]) == Int.(gvec(g.output.idx.plain))
    @test node_index([1, 2, 3, 1]; n = 3, group = [1, 2, 2, 3], ngroup = 3, replicate = [1, 1, 2, 2], nrep = 2) ==
          Int.(gvec(g.output.idx.grouped))
    @test_throws ArgumentError bin_covariate([1.0, 2.0]; method = :kmeans)
    @test_throws ArgumentError bin_covariate([1.0, 2.0]; n = 0)
    @test_throws ArgumentError node_index([1, 4]; n = 3)
end

@testset "f(bin_covariate(x), ...) in a formula: R-INLA's fit bit for bit" begin
    g = load_golden("inla_group")
    o = g.output
    d = g.inputs.data
    df = DataFrame(x = gvec(d.x), y = gvec(d.y))
    rw2, iid = String.(o.names_random)
    @test rw2 == "inla.group(x, n = 10)" && iid == "inla.group(x, n = 6, method = \"quantile\")"
    formula = @inlaformula(y ~ 1 + f(bin_covariate(x; n = 10), RW2(; scale_model = true); name = rw2) +
                               f(bin_covariate(x; n = 6, method = :quantile), IID(); name = iid))
    r = inla(formula, df; family = Poisson(), numerics = INLACompat(), cmin = 0)
    test_bit_for_bit(r, o)
    # named after the expression by default; the binned values are the term's IDs
    r2 = inla(@inlaformula(y ~ 1 + f(bin_covariate(x; n = 10), RW2(; scale_model = true))), df; family = Poisson())
    @test only(keys(r2.summary_random)) == "bin_covariate(x; n = 10)"
    @test r2.summary_random["bin_covariate(x; n = 10)"].ID == sort(unique(bin_covariate(df.x; n = 10)))
end
