# One opt-in test group (`julia group.jl <group> <files...>`), run by
# test/optional/runtests.jl in the group's environment, with the default
# suite's setup: INLACompatGPL unless INLA_TEST_GPL=false, and the golden
# files' helpers.
using IntegratedNestedLaplaceApproximation
include(joinpath(dirname(@__DIR__), "public_names.jl"))
const TEST_GPL = get(ENV, "INLA_TEST_GPL", "true") != "false"
if TEST_GPL
    using INLACompatGPL: INLACompatGPL
end
using LinearAlgebra
using Random
using SparseArrays
using Statistics
using Test

TEST_GPL || IntegratedNestedLaplaceApproximation.inlacompat_fallbacks!(true)

include(joinpath(dirname(@__DIR__), "golden.jl"))

@testset "IntegratedNestedLaplaceApproximation.jl, opt-in group $(ARGS[1]) ($(TEST_GPL ? "INLACompatGPL" : "standalone"))" begin
    for file in ARGS[2:end]
        include(file)
    end
end
