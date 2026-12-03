# The former names of renamed functions with the group's extension loaded: a
# function of the package whose methods are deprecations
# (src/frontend/deprecated_names.jl, and the deprecated macros) gains none from
# an extension, so that no extension adds a method to a former name
# (dev/api_rename/rename.jl --check, at run time).

@testset "The former names with the extensions loaded" begin
    M = IntegratedNestedLaplaceApproximation
    deprecation(m) = basename(string(m.file)) in ("deprecated.jl", "deprecated_names.jl")
    extension(m) = m.module !== M
    own = filter(n -> Base.binding_module(M, n) === M && getfield(M, n) isa Function, names(M))
    former = filter(own) do n
        ms = methods(getfield(M, n))
        return any(deprecation, ms) && all(m -> deprecation(m) || extension(m), ms)
    end
    @test length(former) >= 50
    @test isempty(filter(n -> any(extension, methods(getfield(M, n))), former))
end
