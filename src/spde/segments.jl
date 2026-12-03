# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

# Line segments between points: mesh boundaries and interior constraint
# lines. Follows fmesher's fm_segm (R/segm.R, fmesher 0.8.0.9005, MPL-2.0, with its fork's fixes).
# Docs: docs/src/guide/inlabru_coverage.md.

"""
    Segments(loc; idx = nothing, group = nothing, boundary = true, crs = nothing)

Line segments between points (fmesher's `fm_segm`): mesh boundaries
(`boundary = true`) or interior constraint lines. `loc` is a `k × 2`
matrix of points (`k × 3` on the sphere). `idx` gives the segments, as an
`m × 2` matrix of point indices or as a vector of indices joined in order.
Without `idx`, the points are joined in order, and a boundary is closed
(the last point is joined to the first). `group` labels the segments (one
label, or one per segment, the last repeated as fmesher does), or is
`nothing`. `crs` is the coordinate reference system of the points
([`CRS`](@ref)), or `nothing`.

As in fmesher, points with missing (`NaN`) coordinates and the segments
through them are dropped, and so are the points that no segment uses (the
others are renumbered in order).
"""
struct Segments
    loc::Matrix{Float64}
    idx::Matrix{Int}
    group::Union{Nothing, Vector{Int}}
    boundary::Bool
    crs::Union{Nothing, CRS}
end

function Segments(loc::AbstractMatrix{<:Real}; idx = nothing, group = nothing, boundary::Bool = true,
                  crs::Union{Nothing, CRS} = nothing)
    size(loc, 2) in (2, 3) || throw(DimensionMismatch("segment points need 2 or 3 coordinates"))
    k = size(loc, 1)
    idx = idx === nothing ? (boundary ? vcat(1:k, min(k, 1)) : collect(1:k)) : idx
    pairs = segment_pairs(idx)
    groups = segment_groups(group, size(pairs, 1))
    # Drop the points with missing coordinates, and the segments through them.
    present = [!any(isnan, view(loc, i, :)) for i in 1:k]
    keep = [all(j -> 1 <= j <= k && present[j], view(pairs, s, :)) for s in axes(pairs, 1)]
    pairs = pairs[keep, :]
    groups = groups === nothing ? nothing : groups[keep]
    # Keep the points in use, renumbered in order.
    used = falses(k)
    used[vec(pairs)] .= true
    renumber = cumsum(used)
    return Segments(Matrix{Float64}(loc[used, :]), renumber[pairs], groups, boundary, crs)
end

# Segment index pairs from an m × 2 matrix, or a sequence of indices joined
# in order (fewer than two indices give no segments).
segment_pairs(idx::AbstractMatrix{<:Integer}) =
    size(idx, 2) == 2 ? Matrix{Int}(idx) : throw(DimensionMismatch("segment indices need 2 columns"))
segment_pairs(idx::AbstractVector{<:Integer}) =
    length(idx) < 2 ? zeros(Int, 0, 2) : hcat(idx[1:(end - 1)], idx[2:end])

segment_groups(::Nothing, m) = nothing
segment_groups(group::Integer, m) = fill(Int(group), m)
function segment_groups(group::AbstractVector{<:Integer}, m)
    g = Vector{Int}(group)
    isempty(g) && m > 0 && throw(ArgumentError("give a group label for the segments"))
    return length(g) < m ? vcat(g, fill(g[end], m - length(g))) : g[1:m]
end

nsegments(s::Segments) = size(s.idx, 1)

Base.show(io::IO, s::Segments) =
    print(io, "Segments($(nsegments(s)) $(s.boundary ? "boundary" : "interior") segments, $(size(s.loc, 1)) points)")

"""
    Segments(s::Segments; group = s.group, boundary = s.boundary)

A copy of `s` with other group labels, or as boundary (`true`) or interior
(`false`) segments (fmesher's `fm_is_bnd<-`).
"""
Segments(s::Segments; group = s.group, boundary::Bool = s.boundary) =
    Segments(s.loc, s.idx, segment_groups(group, nsegments(s)), boundary, s.crs)

"""
    join_segments(segments; group = nothing, group_default = 0, boundary = nothing)
    join_segments(s1, s2, ...; kwargs...)

The [`Segments`](@ref) of a list as one (fmesher's `fm_segm_join`): their
points and segments, in order. Inputs without group labels get
`group_default`; `group` relabels every input. Both are one label, or one
per input (the last repeated). Unless `boundary` is given, the result is a
boundary if every input with segments is one, and interior segments if none
is; a mixture gives interior segments, with a warning, as in fmesher. The
inputs' coordinate reference systems must agree (those without one aside).
"""
function join_segments(list::AbstractVector{Segments}; group = nothing, group_default = 0, boundary = nothing)
    pick(v, k) = Int(v isa AbstractVector ? v[min(length(v), k)] : v)
    groups = [group !== nothing ? fill(pick(group, k), nsegments(s)) :
              s.group === nothing ? fill(pick(group_default, k), nsegments(s)) : s.group
              for (k, s) in enumerate(list)]
    dims = maximum((size(s.loc, 2) for s in list); init = 2)
    widen(L) = size(L, 2) == dims ? L : hcat(L, zeros(size(L, 1), dims - size(L, 2)))
    loc = reduce(vcat, (widen(s.loc) for s in list); init = zeros(0, dims))
    offsets = cumsum(vcat(0, [size(s.loc, 1) for s in list]))
    idx = reduce(vcat, (s.idx .+ offsets[k] for (k, s) in enumerate(list)); init = zeros(Int, 0, 2))
    if boundary === nothing
        flags = [s.boundary for s in list if nsegments(s) > 0]
        boundary = all(flags)
        if any(flags) && !boundary
            @warn "Inconsistent boundary flags: the joined segments are interior segments (as fmesher's fm_segm_join)."
        end
    end
    return Segments(loc; idx, group = reduce(vcat, groups; init = Int[]), boundary, crs = common_crs(s.crs for s in list))
end

# The CRS of several objects: the one they have, if any (fmesher's
# fm_segm_join).
function common_crs(crss)
    given = [c for c in crss if c !== nothing]
    isempty(given) && return nothing
    all(==(given[1]), given) || throw(ArgumentError("inconsistent coordinate reference systems"))
    return given[1]
end

join_segments(s::Segments, rest::Segments...; kwargs...) = join_segments(Segments[s, rest...]; kwargs...)

"""
    split_segments(s; groups = nothing, group_default = 0)

The segments of `s` by group label, as a vector of [`Segments`](@ref), one
for each of `groups` (by default every label, in increasing order), each
with only the points it uses (fmesher's `fm_segm_split`). Segments without
labels are in group `group_default`. The parts of boundary segments are
boundary segments, as in fmesher with its fork's fix 020 (official fmesher
makes them interior whenever there is more than one segment).
"""
function split_segments(s::Segments; groups = nothing, group_default = 0)
    labels = something(s.group, fill(Int(group_default), nsegments(s)))
    return [Segments(s.loc; idx = s.idx[labels .== g, :], group = fill(Int(g), count(==(g), labels)), s.boundary,
                     s.crs)
            for g in something(groups, sort(unique(labels)))]
end
