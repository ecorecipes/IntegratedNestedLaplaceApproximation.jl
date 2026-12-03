# The opt-in test groups (test/optional/runtests.jl): Makie's and Rasters.jl's
# tests run in environments of their own, as their precompilation takes tens
# of minutes. Without those packages, the functions that need them say so;
# with INLA_TEST_PLOTS=true or INLA_TEST_RASTERS=true the groups run here too.

@testset "Makie and Rasters.jl not loaded" begin
    if !IntegratedNestedLaplaceApproximation.MAKIE_LOADED[]
        @test_throws r"needs Makie" predictionband([1.0, 2.0], (mean = [1.0, 2.0],))
    end
    if !IntegratedNestedLaplaceApproximation.RASTERS_LOADED[]
        mesh = TriangleMesh([0.0 0; 1 0; 0 1], [1 2 3])
        @test_throws r"needs Rasters" pixels(mesh; dims = (2, 2), format = :raster)
    end
end

for (group, variable) in ("plots" => "INLA_TEST_PLOTS", "rasters" => "INLA_TEST_RASTERS")
    get(ENV, variable, "false") == "true" || continue
    isdefined(Main, :OptionalGroups) || include(joinpath(@__DIR__, "runtests.jl"))
    @testset "opt-in group $group ($variable)" begin
        @test Main.OptionalGroups.run_group(group)
    end
end
