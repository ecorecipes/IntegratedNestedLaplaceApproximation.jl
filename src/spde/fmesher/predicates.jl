# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.
# fmesher's predicates are Jonathan Richard Shewchuk's robust geometric
# predicates, which he placed in the public domain.

# fmesher's geometric predicates (src/predicates.cc, Shewchuk's public-domain
# predicates.c as fmesher 0.8.0.9005 builds them).
#
# fmesher never runs exactinit() (fmesher bug report 006: `exactinit_t
# exactinit_init();` declares a function), so its error bounds and `splitter`
# are zero. orient2d then returns the plain floating-point determinant;
# orient3d and incircle return their determinant (with the multiply-adds the
# reference build, clang on arm64 with -ffp-contract=on, fuses) when it is
# nonzero, and otherwise the first stage of their adaptive evaluation, which,
# with the products' tails fused too, is the exact determinant of the rounded
# coordinate differences, summed by `estimate`. INLACompat reproduces this.
# ExactNumerics takes fmesher's predicates as they are with exactinit() run:
# the same fused determinant beyond Shewchuk's error bound, and otherwise an
# adaptive exact evaluation (AdaptivePredicates.jl, a port of predicates.c).

const PRED_EPSILON = 2.0^-53
const CCWERRBOUNDA = (3.0 + 16.0 * PRED_EPSILON) * PRED_EPSILON
const O3DERRBOUNDA = (7.0 + 56.0 * PRED_EPSILON) * PRED_EPSILON
const ICCERRBOUNDA = (10.0 + 96.0 * PRED_EPSILON) * PRED_EPSILON

# Shewchuk's error-free transformations. The products' tails are what the
# reference build computes with splitter = 0: Two_Product_Tail's four
# multiply-subtracts are fused, which leaves the exact tail.
@inline function two_sum(a::Float64, b::Float64)
    x = a + b
    bvirt = x - a
    avirt = x - bvirt
    bround = b - bvirt
    around = a - avirt
    return x, around + bround
end

@inline function fast_two_sum(a::Float64, b::Float64)
    x = a + b
    bvirt = x - a
    return x, b - bvirt
end

@inline function two_diff(a::Float64, b::Float64)
    x = a - b
    bvirt = a - x
    avirt = x + bvirt
    bround = bvirt - b
    around = a - avirt
    return x, around + bround
end

@inline function two_product(a::Float64, b::Float64)
    x = a * b
    return x, fma(a, b, -x)
end

# Two_Two_Diff(a1, a0, b1, b0): (x3, x2, x1, x0).
@inline function two_two_diff(a1, a0, b1, b0)
    i, x0 = two_diff(a0, b0)
    j, z0 = two_sum(a1, i)
    i, x1 = two_diff(z0, b1)
    x3, x2 = two_sum(j, i)
    return (x0, x1, x2, x3)
end

# h = e·b with zero components eliminated; returns the length of h.
function scale_expansion_zeroelim!(h::Vector{Float64}, e::AbstractVector{Float64}, elen::Int, b::Float64)
    Q, hh = two_product(e[1], b)
    hindex = 0
    hh != 0 && (hindex += 1; h[hindex] = hh)
    for eindex in 2:elen
        product1, product0 = two_product(e[eindex], b)
        s, hh = two_sum(Q, product0)
        hh != 0 && (hindex += 1; h[hindex] = hh)
        Q, hh = fast_two_sum(product1, s)
        hh != 0 && (hindex += 1; h[hindex] = hh)
    end
    if Q != 0.0 || hindex == 0
        hindex += 1
        h[hindex] = Q
    end
    return hindex
end

# h = e + f with zero components eliminated; returns the length of h.
function fast_expansion_sum_zeroelim!(h::Vector{Float64}, e::AbstractVector{Float64}, elen::Int,
                                      f::AbstractVector{Float64}, flen::Int)
    at(v, i, n) = i < n ? v[i + 1] : 0.0       # the C code reads one past the end, unused
    enow, fnow = e[1], f[1]
    eindex = findex = 0
    if (fnow > enow) == (fnow > -enow)
        Q = enow
        eindex += 1; enow = at(e, eindex, elen)
    else
        Q = fnow
        findex += 1; fnow = at(f, findex, flen)
    end
    hindex = 0
    if eindex < elen && findex < flen
        if (fnow > enow) == (fnow > -enow)
            Qnew, hh = fast_two_sum(enow, Q)
            eindex += 1; enow = at(e, eindex, elen)
        else
            Qnew, hh = fast_two_sum(fnow, Q)
            findex += 1; fnow = at(f, findex, flen)
        end
        Q = Qnew
        hh != 0.0 && (hindex += 1; h[hindex] = hh)
        while eindex < elen && findex < flen
            if (fnow > enow) == (fnow > -enow)
                Qnew, hh = two_sum(Q, enow)
                eindex += 1; enow = at(e, eindex, elen)
            else
                Qnew, hh = two_sum(Q, fnow)
                findex += 1; fnow = at(f, findex, flen)
            end
            Q = Qnew
            hh != 0.0 && (hindex += 1; h[hindex] = hh)
        end
    end
    while eindex < elen
        Qnew, hh = two_sum(Q, enow)
        eindex += 1; enow = at(e, eindex, elen)
        Q = Qnew
        hh != 0.0 && (hindex += 1; h[hindex] = hh)
    end
    while findex < flen
        Qnew, hh = two_sum(Q, fnow)
        findex += 1; fnow = at(f, findex, flen)
        Q = Qnew
        hh != 0.0 && (hindex += 1; h[hindex] = hh)
    end
    if Q != 0.0 || hindex == 0
        hindex += 1
        h[hindex] = Q
    end
    return hindex
end

function estimate(e::Vector{Float64}, elen::Int)
    Q = e[1]
    for i in 2:elen
        Q += e[i]
    end
    return Q
end

# The 2×2 determinant ad - bc as an expansion of four components.
function two_by_two(a, d, b, c)
    ad1, ad0 = two_product(a, d)
    bc1, bc0 = two_product(b, c)
    return two_two_diff(ad1, ad0, bc1, bc0)
end

# The first stage of orient3dadapt: the exact determinant of the rounded
# differences, summed by `estimate`.
function orient3d_stage1(adx, bdx, cdx, ady, bdy, cdy, adz, bdz, cdz)
    bc = collect(two_by_two(bdx, cdy, cdx, bdy))
    ca = collect(two_by_two(cdx, ady, adx, cdy))
    ab = collect(two_by_two(adx, bdy, bdx, ady))
    adet, bdet, cdet = zeros(8), zeros(8), zeros(8)
    alen = scale_expansion_zeroelim!(adet, bc, 4, adz)
    blen = scale_expansion_zeroelim!(bdet, ca, 4, bdz)
    clen = scale_expansion_zeroelim!(cdet, ab, 4, cdz)
    abdet = zeros(16)
    ablen = fast_expansion_sum_zeroelim!(abdet, adet, alen, bdet, blen)
    fin = zeros(192)
    finlength = fast_expansion_sum_zeroelim!(fin, abdet, ablen, cdet, clen)
    return estimate(fin, finlength)
end

# The first stage of incircleadapt.
function incircle_stage1(adx, bdx, cdx, ady, bdy, cdy)
    function lifted(m, x, y)
        mx, mxx, my, myy = zeros(8), zeros(16), zeros(8), zeros(16)
        mxlen = scale_expansion_zeroelim!(mx, m, 4, x)
        mxxlen = scale_expansion_zeroelim!(mxx, mx, mxlen, x)
        mylen = scale_expansion_zeroelim!(my, m, 4, y)
        myylen = scale_expansion_zeroelim!(myy, my, mylen, y)
        det = zeros(32)
        return det, fast_expansion_sum_zeroelim!(det, mxx, mxxlen, myy, myylen)
    end
    adet, alen = lifted(collect(two_by_two(bdx, cdy, cdx, bdy)), adx, ady)
    bdet, blen = lifted(collect(two_by_two(cdx, ady, adx, cdy)), bdx, bdy)
    cdet, clen = lifted(collect(two_by_two(adx, bdy, bdx, ady)), cdx, cdy)
    abdet = zeros(64)
    ablen = fast_expansion_sum_zeroelim!(abdet, adet, alen, bdet, blen)
    fin = zeros(1152)
    finlength = fast_expansion_sum_zeroelim!(fin, abdet, ablen, cdet, clen)
    return estimate(fin, finlength)
end

"""
    orient2d(compat, a, b, c)

Positive when `(a, b, c)` is counter-clockwise (fmesher's
`predicates::orient2d`).
"""
function orient2d(compat::Bool, a, b, c)
    if compat
        detleft = (a[1] - c[1]) * (b[2] - c[2])
        detright = (a[2] - c[2]) * (b[1] - c[1])
        return detleft - detright
    end
    return AdaptivePredicates.orient2((a[1], a[2]), (b[1], b[2]), (c[1], c[2]))
end

"""
    orient3d(compat, a, b, c, d)

Positive when `d` lies below the plane through `a`, `b`, `c` (seen from
above, counter-clockwise) (fmesher's `predicates::orient3d`).
"""
function orient3d(compat::Bool, a, b, c, d)
    adx, bdx, cdx = a[1] - d[1], b[1] - d[1], c[1] - d[1]
    ady, bdy, cdy = a[2] - d[2], b[2] - d[2], c[2] - d[2]
    adz, bdz, cdz = a[3] - d[3], b[3] - d[3], c[3] - d[3]
    bdxcdy, cdxbdy = bdx * cdy, cdx * bdy
    cdxady, adxcdy = cdx * ady, adx * cdy
    adxbdy, bdxady = adx * bdy, bdx * ady
    det = fma(cdz, adxbdy - bdxady, fma(adz, bdxcdy - cdxbdy, bdz * (cdxady - adxcdy)))
    permanent = fma(abs(adxbdy) + abs(bdxady), abs(cdz),
                    fma(abs(bdxcdy) + abs(cdxbdy), abs(adz), (abs(cdxady) + abs(adxcdy)) * abs(bdz)))
    errbound = (compat ? 0.0 : O3DERRBOUNDA) * permanent
    (det > errbound || -det > errbound) && return det
    compat && return orient3d_stage1(adx, bdx, cdx, ady, bdy, cdy, adz, bdz, cdz)
    return AdaptivePredicates.orient3((a[1], a[2], a[3]), (b[1], b[2], b[3]), (c[1], c[2], c[3]), (d[1], d[2], d[3]))
end

"""
    incircle(compat, a, b, c, d)

Positive when `d` lies inside the circle through the counter-clockwise
`a`, `b`, `c` (fmesher's `predicates::incircle`).
"""
function incircle(compat::Bool, a, b, c, d)
    adx, bdx, cdx = a[1] - d[1], b[1] - d[1], c[1] - d[1]
    ady, bdy, cdy = a[2] - d[2], b[2] - d[2], c[2] - d[2]
    bdxcdy, cdxbdy = bdx * cdy, cdx * bdy
    alift = fma(adx, adx, ady * ady)
    cdxady, adxcdy = cdx * ady, adx * cdy
    blift = fma(bdx, bdx, bdy * bdy)
    adxbdy, bdxady = adx * bdy, bdx * ady
    clift = fma(cdx, cdx, cdy * cdy)
    det = fma(clift, adxbdy - bdxady, fma(alift, bdxcdy - cdxbdy, blift * (cdxady - adxcdy)))
    permanent = fma(abs(adxbdy) + abs(bdxady), clift,
                    fma(abs(bdxcdy) + abs(cdxbdy), alift, (abs(cdxady) + abs(adxcdy)) * blift))
    errbound = (compat ? 0.0 : ICCERRBOUNDA) * permanent
    (det > errbound || -det > errbound) && return det
    compat && return incircle_stage1(adx, bdx, cdx, ady, bdy, cdy)
    return AdaptivePredicates.incircle((a[1], a[2]), (b[1], b[2]), (c[1], c[2]), (d[1], d[2]))
end
