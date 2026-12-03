# The test suite's helpers for diagnosis scripts, with goldens read from
# GSRC[] (the committed ones by default; NEWDIR holds other versions, e.g. the
# refresh's: ENV["INLA_NEW_GOLDENS"]). Run with the package's test
# environment (its [extras] and GSL.jl, Rmath.jl), as probe_tests.jl is.
using IntegratedNestedLaplaceApproximation
using GSL: GSL
using Rmath: Rmath
using LinearAlgebra, Random, SparseArrays, Statistics, Printf
using DataFrames, JSON
using Test
const TESTDIR = normpath(joinpath(@__DIR__, "..", "..", ".."))
include(joinpath(TESTDIR, "golden.jl"))
const GSRC = Ref(GOLDEN_DIR)
# The refreshed goldens: INLA_NEW_GOLDENS, else golden_refresh.md's directory
# in INLA_REFERENCE_DIR, the reference builds' directory.
const NEWDIR = get(() -> joinpath(ENV["INLA_REFERENCE_DIR"], "build-inla", "refresh", "sel", "new"), ENV,
                   "INLA_NEW_GOLDENS")
function load_golden(name::AbstractString)
    p = joinpath(GSRC[], name * ".json")
    isfile(p) || (p = joinpath(GOLDEN_DIR, name * ".json"))
    return JSON.parse(read(p, String); dicttype = JSON.Object{Symbol, Any})
end
withgolden(f, dir) = (old = GSRC[]; GSRC[] = dir; try f() finally GSRC[] = old end)
