using Aqua
using IntegratedNestedLaplaceApproximation
using Test

@testset "Aqua.jl" begin
    Aqua.test_all(
        IntegratedNestedLaplaceApproximation;
        ambiguities = false,
        deps_compat = false,
        stale_deps = false,
    )
end
