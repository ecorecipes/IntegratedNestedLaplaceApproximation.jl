# Derived from METIS 5.2.1 and its GKlib (gk_mkrandom.h, gk_mkpqueue.h,
# libmetis/bucketsort.c), Copyright 1995-2018 Regents of the University of
# Minnesota, licensed under the Apache License, Version 2.0 (see NOTICE).
# Changed: ported to Julia with 1-based indices.
#
# The random numbers, priority queues and sorts of METIS's ordering (GKlib's
# quicksort, from glibc, is INLACompatGPL's: `sort_by_key!`). R-INLA's
# METIS draws its random numbers from the C library's rand() (GKlib built
# without USE_GKRAND); on macOS that is the Park–Miller minimal standard
# generator (Park & Miller 1988, Comm. ACM 31, 1192), which `MacRand`
# reproduces.

"""
    MacRand(seed)

macOS's `srand(seed)`/`rand()`: `xₖ₊₁ = 16807 xₖ mod (2³¹ - 1)` by Schrage's
method, a zero seed replaced by 123459876.
"""
mutable struct MacRand
    state::Int64
end
MacRand(seed::Integer) = MacRand(Int64(UInt32(seed)))

function next!(r::MacRand)
    x = r.state == 0 ? Int64(123459876) : r.state
    hi, lo = divrem(x, Int64(127773))
    t = 16807 * lo - 2836 * hi
    t < 0 && (t += 0x7fffffff)
    r.state = t
    return Int(t)
end

# irandInRange: a random integer in 0:max-1.
rand_in_range(r::MacRand, max::Integer) = next!(r) % max

# irandArrayPermute: shuffle p[1:n] (set to 1:n first if `init`), by n
# random swaps for n < 10 and otherwise by `nshuffles` swaps of blocks of four.
function rand_array_permute!(r::MacRand, p::AbstractVector{Int}, n::Integer, nshuffles::Integer, init::Bool)
    init && for i in 1:n
        p[i] = i
    end
    if n < 10
        for _ in 1:n
            v = rand_in_range(r, n) + 1
            u = rand_in_range(r, n) + 1
            p[v], p[u] = p[u], p[v]
        end
    else
        for _ in 1:nshuffles
            v = rand_in_range(r, n - 3)
            u = rand_in_range(r, n - 3)
            p[v + 1], p[u + 3] = p[u + 3], p[v + 1]
            p[v + 2], p[u + 4] = p[u + 4], p[v + 2]
            p[v + 3], p[u + 1] = p[u + 1], p[v + 3]
            p[v + 4], p[u + 2] = p[u + 2], p[v + 4]
        end
    end
    return p
end

"""
    MaxQueue(n)

GKlib's priority queue (`rpq`) on vertices `1:n`: a binary max-heap of
(key, vertex) with each vertex's heap position, so that keys can be updated
and vertices removed. Its tie-breaking follows from the heap operations, which
are GKlib's. Vertex 0 means none.
"""
mutable struct MaxQueue
    n::Int
    keys::Vector{Int}
    vals::Vector{Int}
    locator::Vector{Int}
end
MaxQueue(n::Integer) = MaxQueue(0, zeros(Int, n), zeros(Int, n), zeros(Int, n))

function reset!(q::MaxQueue)
    for i in q.n:-1:1
        q.locator[q.vals[i]] = 0
    end
    q.n = 0
    return q
end

function place!(q::MaxQueue, i, key, node)
    q.keys[i], q.vals[i] = key, node
    q.locator[node] = i
end

function move!(q::MaxQueue, from, to)
    q.keys[to], q.vals[to] = q.keys[from], q.vals[from]
    q.locator[q.vals[to]] = to
end

function sift_up(q::MaxQueue, i, key)
    while i > 1
        j = i >> 1
        key > q.keys[j] || break
        move!(q, j, i)
        i = j
    end
    return i
end

function sift_down(q::MaxQueue, i, key)
    n = q.n
    while (j = 2i) <= n
        if q.keys[j] > key
            j + 1 <= n && q.keys[j + 1] > q.keys[j] && (j += 1)
        elseif j + 1 <= n && q.keys[j + 1] > key
            j += 1
        else
            break
        end
        move!(q, j, i)
        i = j
    end
    return i
end

function Base.insert!(q::MaxQueue, node::Integer, key::Integer)
    q.n += 1
    place!(q, sift_up(q, q.n, key), key, node)
    return q
end

function Base.delete!(q::MaxQueue, node::Integer)
    i = q.locator[node]
    q.locator[node] = 0
    q.n -= 1
    if q.n > 0 && q.vals[q.n + 1] != node
        last, newkey = q.vals[q.n + 1], q.keys[q.n + 1]
        i = newkey > q.keys[i] ? sift_up(q, i, newkey) : sift_down(q, i, newkey)
        place!(q, i, newkey, last)
    end
    return q
end

function update!(q::MaxQueue, node::Integer, newkey::Integer)
    i = q.locator[node]
    oldkey = q.keys[i]
    newkey == oldkey && return q
    i = newkey > oldkey ? sift_up(q, i, newkey) : sift_down(q, i, newkey)
    place!(q, i, newkey, node)
    return q
end

function pop_top!(q::MaxQueue)
    q.n == 0 && return 0
    q.n -= 1
    top = q.vals[1]
    q.locator[top] = 0
    if q.n > 0
        key, node = q.keys[q.n + 1], q.vals[q.n + 1]
        place!(q, sift_down(q, 1, key), key, node)
    end
    return top
end

top_vertex(q::MaxQueue) = q.n == 0 ? 0 : q.vals[1]

"""
    sort_by_key!(keys, vals, n)

Sort the pairs `(keys[i], vals[i])`, `i ≤ n`, by key, as METIS's `ikvsorti`
does with GKlib's quicksort from glibc, whose partitioning decides the
order of equal keys and so METIS's orderings: from INLACompatGPL (glibc's
qsort is LGPL-2.1+; INLACompatGPL.jl/notes/PLAN.md, decision 4). Without the companion, by key
and then value, so that METIS's orderings differ from R-INLA's where keys
tie. METIS orders for [`INLACompat`](@ref), through the hooks, and for the
GMRF tools' R-INLA orderings under [`ExactNumerics`](@ref)
([`qsolve`](@ref), [`qreordering`](@ref)), which take glibc's order where the
companion is loaded and by value otherwise.
"""
function sort_by_key!(keys::AbstractVector{Int}, vals::AbstractVector{Int}, n::Integer)
    ties = TIE_ORDER[]
    return sort_by_key!(ties === nothing ? gpl_backend() : ties, keys, vals, n)
end

# The order of equal keys in the ordering in progress: `nodend`'s `ties`, a
# backend chosen by its caller, else the hooks' (INLACompat's computations).
const TIE_ORDER = Base.ScopedValues.ScopedValue{Any}(nothing)

function sort_by_key!(::MITBackend, keys::AbstractVector{Int}, vals::AbstractVector{Int}, n::Integer)
    p = sortperm(collect(zip(keys[1:n], vals[1:n])))
    keys[1:n] = keys[p]
    vals[1:n] = vals[p]
    return
end

# BucketSortKeysInc: the vertices in increasing key (0:max), ties in the
# order of `tperm`.
function bucket_sort_increasing!(perm::AbstractVector{Int}, n::Integer, max::Integer, keys::AbstractVector{Int},
                                 tperm::AbstractVector{Int})
    start = zeros(Int, max + 2)
    for i in 1:n
        start[keys[i] + 2] += 1
    end
    for k in 2:(max + 2)
        start[k] += start[k - 1]
    end
    for ii in 1:n
        i = tperm[ii]
        start[keys[i] + 1] += 1
        perm[start[keys[i] + 1]] = i
    end
    return perm
end
