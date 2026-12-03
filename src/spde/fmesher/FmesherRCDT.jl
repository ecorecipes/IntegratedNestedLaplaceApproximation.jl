# This Source Code Form is subject to the terms of the Mozilla Public License,
# v. 2.0. If a copy of the MPL was not distributed with this file, You can
# obtain one at https://mozilla.org/MPL/2.0/.
#
# Derived from fmesher (https://github.com/inlabru-org/fmesher),
# Copyright (c) Finn Lindgren; ported to Julia by the
# IntegratedNestedLaplaceApproximation.jl contributors.

"""
    FmesherRCDT

A port of fmesher's 2-D mesh generator, the refined constrained Delaunay
triangulation behind `fm_rcdt_2d_inla` and `fm_mesh_2d_inla`: fmesher
0.8.0.9005's `src/mesh.cc`, `src/meshc.cc`, `src/predicates.cc`,
`src/fmesher_helpers.cc` and the `fmesher_rcdt` entry point of
`src/Rcpp_interface.cc`. fmesher is Copyright Finn Lindgren (2010-2024) and
licensed under the Mozilla Public License 2.0; Shewchuk's predicates are in
the public domain. These files are derived from fmesher's (ported to Julia,
reduced to the code paths of `fmesher_rcdt`).
"""
module FmesherRCDT

using DataStructures: SortedDict, SortedMultiDict, SortedSet, searchsortedafter, pastendsemitoken, deref,
    deref_key, advance, regress
import AdaptivePredicates
using ..IntegratedNestedLaplaceApproximation: libm_sin, libm_cos, libm_sincos, libm_atan2, libm_asin,
    libm_acos, libm_exp, libm_log

include("predicates.jl")
include("mesh.jl")
include("meshc.jl")
include("rcdt.jl")

end
