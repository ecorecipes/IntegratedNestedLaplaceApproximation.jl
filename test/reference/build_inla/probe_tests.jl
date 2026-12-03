# Runs the package's test suite, or chosen test files, keeping every test
# result: for each comparison the tolerance it allowed and the difference it
# found, and for each test set the goldens it loaded. golden_refresh.py turns
# two such runs (old and new goldens) into golden_refresh.md.
#
#   julia --project=<test environment> --check-bounds=yes \
#       test/reference/build_inla/probe_tests.jl <outdir> [test file ...]
#
# Run from a package root whose test/ holds the goldens to try (a copy of the
# tree with other goldens swapped in, for instance). Without test files it
# runs test/runtests.jl as Pkg.test does; with them, the preamble of
# runtests.jl, Rmath.jl (which runtests.jl's first test set loads) and the
# files in order. Writes <outdir>/results.tsv, testsets.tsv and goldens.tsv.
using Test
import Test: record, finish
using DataFrames: DataFrame

const TESTDIR = joinpath(pwd(), "test")
const OUTDIR = abspath(ARGS[1])
mkpath(OUTDIR)

mutable struct ProbeTestSet <: Test.AbstractTestSet
    description::String
    id::Int
    parent::Int
    results::Vector{Any}
end
const PROBE_SETS = ProbeTestSet[]
function ProbeTestSet(desc::AbstractString; kwargs...)
    cur = Test.get_testset_depth() > 0 ? Test.get_testset() : nothing
    ts = ProbeTestSet(String(desc), length(PROBE_SETS) + 1, cur isa ProbeTestSet ? cur.id : 0, Any[])
    push!(PROBE_SETS, ts)
    return ts
end
# Results, golden loads and helper measurements are numbered in the order
# they happen, which attributes a result to the golden loaded last before it.
const SEQ = Ref(0)
record(ts::ProbeTestSet, t) = (push!(ts.results, (SEQ[] += 1, t)); t)
function finish(ts::ProbeTestSet)
    Test.get_testset_depth() > 0 && record(Test.get_testset(), ts)
    return ts
end
current_set() = (ts = Test.get_testset_depth() > 0 ? Test.get_testset() : nothing; ts isa ProbeTestSet ? ts.id : 0)

# The test file and line that called (directly or not) the current function.
function caller_line()
    for fr in stacktrace()
        f = string(fr.file)
        r = startswith(f, TESTDIR) ? relpath(f, TESTDIR) : ""
        (isempty(r) || r == "golden.jl" || startswith(r, "reference")) && continue
        return string(r, ":", fr.line)
    end
    return "?"
end

# Goldens loaded, by test set.
const GOLDEN_LOG = Tuple{String, Int, String, Int}[]
function install_golden_hook()
    @eval Main function load_golden(name::String)
        push!(GOLDEN_LOG, (name, current_set(), caller_line(), SEQ[] += 1))
        return invoke(load_golden, Tuple{AbstractString}, name)
    end
end

# Comparisons made by the suite's helper functions, which return a Bool and so
# leave no values in the test result: the tolerance each needed.
const MEASURES = Tuple{Int, String, String, Float64, Float64, Bool, Int}[]   # set, line, kind, tol, needed, ok, seq
measure!(kind, tol, need, ok) = (push!(MEASURES, (current_set(), caller_line(), kind, Float64(tol), Float64(need), ok, SEQ[] += 1)); ok)
gv(v) = Main.gvec(v)
function need_rel(ours, golden; scale)
    m = 0.0
    for (o, g, s) in zip(ours, golden, scale)
        (isnan(o) && isnan(g)) && continue
        d = abs(o - g)
        d == 0 && continue
        m = max(m, s == 0 ? Inf : d / s)
    end
    return m
end
const PATCHED = Set{Symbol}()
function patch_helpers()
    if isdefined(Main, :summary_agrees) && !(:summary_agrees in PATCHED)
        push!(PATCHED, :summary_agrees)
        @eval Main function summary_agrees(ours::DataFrame, golden::AbstractDict; tol = 5e-4,
                                           columns = ("mean", "sd", "0.025quant", "0.5quant", "0.975quant", "mode"))
            ok = invoke(summary_agrees, Tuple{DataFrame, Any}, ours, golden; tol = tol, columns = columns)
            sd = gvec(golden.data[:sd])
            need = maximum(c -> (g = gvec(golden.data[Symbol(c)]); need_rel(Float64.(ours[!, c]), g; scale = abs.(g) .+ sd)),
                           columns; init = 0.0)
            return measure!("summary_agrees tol", tol, need, ok)
        end
    end
    if isdefined(Main, :bru_summary_agrees) && !(:bru_summary_agrees in PATCHED)
        push!(PATCHED, :bru_summary_agrees)
        @eval Main function bru_summary_agrees(ours::DataFrame, golden::AbstractDict; tol)
            ok = invoke(bru_summary_agrees, Tuple{Any, Any}, ours, golden; tol = tol)
            sd = gvec(golden.data[:sd])
            need = maximum(c -> need_rel(Float64.(ours[!, c]), gvec(golden.data[Symbol(c)]); scale = sd),
                           ("mean", "sd", "0.025quant", "0.5quant", "0.975quant"); init = 0.0)
            return measure!("bru_summary_agrees tol", tol, need, ok)
        end
    end
    if isdefined(Main, :agrees) && !(:agrees in PATCHED)
        push!(PATCHED, :agrees)
        @eval Main function agrees(ours::AbstractVector, golden::AbstractVector; rtol, atol = 0.0)
            ok = invoke(agrees, Tuple{Any, Any}, ours, golden; rtol = rtol, atol = atol)
            o, g = numeric(ours), gvec(golden)
            need = need_rel(o, g; scale = max.(abs.(o), abs.(g)))
            return measure!("agrees rtol", rtol, need, ok)
        end
    end
    if isdefined(Main, :golden_ips_agree) && !(:golden_ips_agree in PATCHED)
        push!(PATCHED, :golden_ips_agree)
        @eval Main function golden_ips_agree(ips::DataFrame, ref::AbstractDict; x = :x, y = :y, rtol = 0.0)
            ok = invoke(golden_ips_agree, Tuple{Any, Any}, ips, ref; x = x, y = y, rtol = rtol)
            rn(a, b) = (d = norm(a .- b); d == 0 ? 0.0 : d / max(norm(a), norm(b)))
            need = size(ips, 1) == length(ref.x) ?
                   max(rn(ips[!, x], gvec(ref.x)), rn(ips[!, y], gvec(ref.y)), rn(ips.weight, gvec(ref.weight))) : Inf
            return measure!("golden_ips_agree rtol", rtol, need, ok)
        end
    end
end
# Each top-level expression of a test file is followed by patch_helpers(), so
# that a helper is measured from its definition on, also in its own file.
probe_include(path) = (include(ex -> Expr(:toplevel, ex, :(Main.patch_helpers())), joinpath(TESTDIR, path)); nothing)

# Test results: the comparison's tolerance and the difference it found, in
# the same units: relative for ≈ with rtol only, absolute (against
# max(atol, rtol scale)) for ≈ with atol, the two sides of < and <=.
using LinearAlgebra: norm
function kwargs_of(ex)
    kw = Dict{Symbol, Any}()
    for a in ex.args
        a isa Expr && a.head == :kw && (kw[a.args[1]] = a.args[2])
        if a isa Expr && a.head == :parameters
            for p in a.args
                p isa Expr && p.head == :kw && (kw[p.args[1]] = p.args[2])
            end
        end
    end
    return kw
end
positional(ex) = [a for a in ex.args[2:end] if !(a isa Expr && a.head in (:kw, :parameters))]
isnum(x) = x isa Number || (x isa AbstractArray && eltype(x) <: Number)
function analyse(d)
    d isa Expr || return ("other", NaN, NaN)
    if d.head == :call && d.args[1] in (:≈, :isapprox)
        kw, p = kwargs_of(d), positional(d)
        (length(p) == 2 && isnum(p[1]) && isnum(p[2])) || return ("other", NaN, NaN)
        a, b = p
        atol = Float64(get(kw, :atol, 0.0))
        rtol = Float64(get(kw, :rtol, atol > 0 ? 0.0 : sqrt(eps())))
        absd, scale = a isa Number && b isa Number ? (abs(a - b), max(abs(a), abs(b))) :
                      (norm(a .- b), max(norm(a), norm(b)))
        a == b && (absd = 0.0)
        atol == 0 && return ("≈ rtol", absd == 0 ? 0.0 : Float64(absd / scale), rtol)
        return (rtol == 0 ? "≈ atol" : "≈ atol+rtol", Float64(absd), max(atol, rtol * scale))
    elseif d.head == :call && d.args[1] in (:<, :<=) && length(d.args) == 3 && d.args[2] isa Real && d.args[3] isa Real
        return ("$(d.args[1])", Float64(d.args[2]), Float64(d.args[3]))
    elseif d.head == :comparison && length(d.args) == 3 && d.args[2] in (:<, :<=) && d.args[1] isa Real && d.args[3] isa Real
        return ("$(d.args[2])", Float64(d.args[1]), Float64(d.args[3]))
    elseif d.head == :call && d.args[1] in (:(==), :(===), :isequal)
        return ("==", 0.0, 0.0)
    end
    return ("other", NaN, NaN)
end
# A failed test keeps its evaluated expression as a string, "a ≈ b (atol=1,
# rtol=0)" for instance: back to an expression of values.
const LITERALS = Module()
function unstring(s::AbstractString)
    kw = Expr[]
    m = match(r"^(.*) \(((?:\w+=[^,()]+(?:, )?)+)\)$"s, s)
    if m !== nothing
        s = m.captures[1]
        for item in split(m.captures[2], ", ")
            k, v = split(item, "="; limit = 2)
            push!(kw, Expr(:kw, Symbol(k), Meta.parse(v)))
        end
    end
    ex = Meta.parse(s; raise = false)
    ex isa Expr && ex.head in (:call, :comparison) || return nothing
    val(x) = x isa Expr || x isa Symbol ? (try Core.eval(LITERALS, x) catch; x end) : x
    if ex.head == :call
        return Expr(:call, ex.args[1], map(val, ex.args[2:end])..., map(k -> Expr(:kw, k.args[1], val(k.args[2])), kw)...)
    end
    return Expr(:comparison, map(x -> x isa Symbol && x in (:<, :<=) ? x : val(x), ex.args)...)
end
clean(s) = replace(string(s), '\t' => ' ', '\n' => " | ")

function write_outputs()
    open(joinpath(OUTDIR, "testsets.tsv"), "w") do io
        for ts in PROBE_SETS
            println(io, ts.id, '\t', ts.parent, '\t', clean(ts.description))
        end
    end
    open(joinpath(OUTDIR, "goldens.tsv"), "w") do io
        for (g, s, l, q) in GOLDEN_LOG
            println(io, g, '\t', s, '\t', l, '\t', q)
        end
    end
    open(joinpath(OUTDIR, "results.tsv"), "w") do io
        # status set line kind difference tolerance message seq
        for ts in PROBE_SETS, (q, t) in ts.results
            t isa ProbeTestSet && continue
            src = t isa Test.Result && hasproperty(t, :source) && t.source !== nothing ?
                  string(relpath(string(t.source.file), TESTDIR), ":", t.source.line) : "?"
            if t isa Test.Pass
                kind, ach, tol = analyse(t.data)
                println(io, "PASS\t", ts.id, '\t', src, '\t', kind, '\t', ach, '\t', tol, "\t\t", q)
            elseif t isa Test.Fail
                kind, ach, tol = analyse(t.data isa Expr ? t.data : t.data isa AbstractString ? unstring(t.data) : nothing)
                println(io, "FAIL\t", ts.id, '\t', src, '\t', kind, '\t', ach, '\t', tol, '\t', first(clean(t.orig_expr), 300), '\t', q)
            elseif t isa Test.Error
                println(io, "ERROR\t", ts.id, '\t', src, '\t', "error", '\t', NaN, '\t', NaN, '\t', first(clean(sprint(show, t)), 300), '\t', q)
            elseif t isa Test.Broken
                println(io, "BROKEN\t", ts.id, '\t', src, '\t', "broken", '\t', NaN, '\t', NaN, "\t\t", q)
            end
        end
        for (s, l, kind, tol, need, ok, q) in MEASURES
            println(io, ok ? "MEASURE" : "MEASUREFAIL", '\t', s, '\t', l, '\t', kind, '\t', need, '\t', tol, "\t\t", q)
        end
    end
end

const RUNTESTS = read(joinpath(TESTDIR, "runtests.jl"), String)
if length(ARGS) == 1
    code = replace(RUNTESTS, r"(?<![\w.])include(?:_test)?\(\"([^\"]+)\"\)" => s"probe_include(\"\1\")")
    code = replace(code, "probe_include(\"golden.jl\")" => "include(joinpath(TESTDIR, \"golden.jl\")); install_golden_hook()",
                   "@testset \"IntegratedNestedLaplaceApproximation.jl\" begin" =>
                       "@testset ProbeTestSet \"IntegratedNestedLaplaceApproximation.jl\" begin")
    include_string(Main, code, joinpath(TESTDIR, "runtests.jl"))
else
    preamble = RUNTESTS[1:(first(findfirst("@testset", RUNTESTS)) - 1)]
    preamble = replace(preamble, r"(?<![\w.])include\(\"([^\"]+)\"\)" => s"include(joinpath(TESTDIR, \"\1\"))")
    include_string(Main, replace(preamble, "include(joinpath(TESTDIR, \"golden.jl\"))" =>
                                               "include(joinpath(TESTDIR, \"golden.jl\")); install_golden_hook()") *
                         "\nusing Rmath: Rmath\n", joinpath(TESTDIR, "runtests.jl"))
    @testset ProbeTestSet "probe" begin
        for f in ARGS[2:end]
            @testset "$f" begin
                probe_include(startswith(f, "test/") ? f[6:end] : f)
            end
        end
    end
end
write_outputs()
println("probe: ", length(PROBE_SETS), " test sets, ", length(GOLDEN_LOG), " golden loads, results in ", OUTDIR)
