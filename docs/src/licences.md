# Licences

IntegratedNestedLaplaceApproximation.jl is distributed under the MIT
License, except the files derived from
[fmesher](https://github.com/inlabru-org/fmesher), which stay under fmesher's
licence, the Mozilla Public License 2.0. The repository's `LICENSE`,
[`NOTICE`](https://github.com/ecorecipes/IntegratedNestedLaplaceApproximation.jl/blob/main/NOTICE)
and `LICENSES/` hold the licences and the upstream notices.

## fmesher's files (MPL-2.0)

The ports of fmesher (meshes on intervals, in the plane, on the sphere and
in 3-D and their generator, finite element matrices, bases and B-splines,
barycentric coordinates and point location, segments, hulls, lattices,
coordinate reference systems and fmesher's integration rules) are derived
from fmesher, Copyright (c) Finn Lindgren. Each of these files, which
`NOTICE` lists, is subject to the Mozilla Public License, v. 2.0
(<https://mozilla.org/MPL/2.0/>), as its header says. MPL-2.0 applies file
by file: it covers those files and changes to them, not code that uses
them, and the package's other files are MIT-licensed. fmesher's geometric
predicates are Jonathan Richard Shewchuk's, which he placed in the public
domain.

## Other code the package ports

* R-INLA (MIT): the algorithms, and the tables in `data/`.
* Arm Optimized Routines (MIT): the exponential, logarithms, power and error
  function of `INLACompat`.
* LAPACK and the reference BLAS (modified BSD): the dense kernels that
  follow the orders of R's and R-INLA's builds.
* METIS and GKlib (Apache-2.0): R-INLA's fill-reducing ordering.
* TAUCS: the sparse Cholesky factorisation of `INLACompat` (below).

The inlabru layer is the package's own code, written to inlabru's
behaviour.

## TAUCS

The sparse Cholesky factorisation of `INLACompat` is derived from TAUCS
(version 2.2 as bundled with R-INLA's GMRFLib), used under the TAUCS
License:

```text
TAUCS Version 1.0, November 29, 2001. Copyright (c) 2001 by Sivan Toledo,
Tel-Aviv Univesity, stoledo@tau.ac.il. All Rights Reserved.

TAUCS License:

Your use or distribution of TAUCS or any derivative code implies that you
agree to this License OR to the GNU LGPL.

THIS MATERIAL IS PROVIDED AS IS, WITH ABSOLUTELY NO WARRANTY EXPRESSED OR
IMPLIED. ANY USE IS AT YOUR OWN RISK.

Permission is hereby granted to use or copy this program, provided that the
Copyright, this License, and the Availability of the original version is
retained on all copies. User documentation of any code that uses this code
or any derivative code must cite the Copyright, this License, the
Availability note, and "Used by permission." If this code or any derivative
code is accessible from within MATLAB, then typing "help taucs" must cite
the Copyright, and "type taucs" must also cite this License and the
Availability note. Permission to modify the code and to distribute modified
code is granted, provided the Copyright, this License, and the Availability
note are retained, and a notice that the code was modified is included. This
software is provided to you free of charge.

Availability: http://www.tau.ac.il/~stoledo/taucs/ (the version this code is
derived from: gmrflib/taucs of https://github.com/hrue/r-inla).

Used by permission. Modified: translated to Julia and reduced to the
supernodal multifrontal LLᵀ factorisation, its symbolic analysis and the
solves that GMRFLib uses, with GMRFLib's changes to them.
```

## The companion INLACompatGPL

The code with which `INLACompat` reproduces R-INLA bit for bit and which is
derived from GPL-licensed software (GSL, R and its Rmath, inlabru) is in
the companion package INLACompatGPL, under GPL-3.0-or-later. It is a
separate package: this one never loads it unless you do, and
`ExactNumerics` never needs it (see [Numerics and parity](@ref)).
