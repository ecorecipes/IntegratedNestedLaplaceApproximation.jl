using IntegratedNestedLaplaceApproximation
using JET
using Test

@testset "JET static analysis" begin
    rep = JET.report_package(
        IntegratedNestedLaplaceApproximation;
        target_modules = (IntegratedNestedLaplaceApproximation,),
        toplevel_logger = nothing,
    )
    reports = JET.get_reports(rep)
    # Non-regression ratchet against the December 2026 baseline (167 standalone /
    # 292 with INLAGPLExt loaded); lower this ceiling as union-split reports are resolved.
    @test length(reports) <= 300
    @test_broken isempty(reports)
end
