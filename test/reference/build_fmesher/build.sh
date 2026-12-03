#!/usr/bin/env bash
## Install the fixed builds of fmesher and inlabru that the goldens use
## (golden_io.R's FMESHER_REFERENCE = "fixes", the default) into
## $INLA_REFERENCE_DIR/Rlib-fmesher-fixes:
##
##   test/reference/build_fmesher/build.sh
##
## fmesher from the `reference` branch of https://github.com/ecorecipes/fmesher
## (its `fixes` without 006 and 016, which change the geometric predicates),
## inlabru from the `fixes` branch of https://github.com/ecorecipes/inlabru.
##
## Two more builds of fmesher alone, each in a library of its own, give the
## goldens of the predicates' fixes (golden_io.R's FMESHER_FIXES_BUILD names
## the library; the scripts choose it):
##
##   FMESHER_REF=fixes INLABRU_REF=none LIB_NAME=Rlib-fmesher-fixes-all \
##       test/reference/build_fmesher/build.sh
##       (all of fmesher's fixes: fm_mesh_2d_exact_predicates, the reference
##       for exact_predicates = true)
##   FMESHER_PICK=fix/006-predicates-exactinit-never-called INLABRU_REF=none \
##       LIB_NAME=Rlib-fmesher-exactinit test/reference/build_fmesher/build.sh
##       (`reference` with 006's exactinit(): fmesher_rcdt_exactinit, the
##       reference for ExactNumerics' predicates)
##
## Other refs with FMESHER_REF and INLABRU_REF (`none`: no inlabru), a
## branch to apply on top with FMESHER_PICK, other clones with FMESHER_REPO
## and INLABRU_REPO (checked out at their refs in BUILD_DIR, by default
## $INLA_REFERENCE_DIR/build-<library>). The packages they import come from
## $INLA_REFERENCE_DIR/Rlib. MAKEFLAGS defaults to -j1. Writes BUILDS.txt
## beside the packages, and a line for the other builds in
## Rlib-fmesher-fixes/BUILDS.txt.
set -euo pipefail
ref=${INLA_REFERENCE_DIR:?set INLA_REFERENCE_DIR to the directory of the reference builds}
name=${LIB_NAME:-Rlib-fmesher-fixes}
lib=$ref/$name
work=${BUILD_DIR:-$ref/build-$name}
fmesher_ref=${FMESHER_REF:-reference}
inlabru_ref=${INLABRU_REF:-fixes}
pick=${FMESHER_PICK:-}
mkdir -p "$lib" "$work/tmp"
export TMPDIR=$work/tmp MAKEFLAGS=${MAKEFLAGS:--j1} R_LIBS=$lib:$ref/Rlib

checkout() {   # checkout <name> <repo url or clone> <ref>
    local dir=$work/$1
    [ -d "$dir/.git" ] || git clone --quiet "$2" "$dir"
    git -C "$dir" fetch --quiet origin
    git -C "$dir" reset --quiet --hard
    git -C "$dir" checkout --quiet --detach "origin/$3" 2>/dev/null || git -C "$dir" checkout --quiet --detach "$3"
    git -C "$dir" rev-parse --short=8 HEAD
}
fm=$(checkout fmesher "${FMESHER_REPO:-https://github.com/ecorecipes/fmesher}" "$fmesher_ref")
desc="ecorecipes/fmesher $fmesher_ref $fm"
if [ -n "$pick" ]; then
    git -C "$work/fmesher" cherry-pick --no-commit "origin/$pick" > /dev/null
    desc="$desc with $pick $(git -C "$work/fmesher" rev-parse --short=8 "origin/$pick")"
fi
R CMD INSTALL --no-multiarch --library="$lib" "$work/fmesher" > "$work/install-fmesher.log" 2>&1
lines="fmesher  $desc"
if [ "$inlabru_ref" != none ]; then
    ib=$(checkout inlabru "${INLABRU_REPO:-https://github.com/ecorecipes/inlabru}" "$inlabru_ref")
    R CMD INSTALL --no-multiarch --library="$lib" "$work/inlabru" > "$work/install-inlabru.log" 2>&1
    lines="$lines
inlabru  ecorecipes/inlabru $inlabru_ref $ib"
fi
main=$ref/Rlib-fmesher-fixes/BUILDS.txt
also=$( { [ "$name" = Rlib-fmesher-fixes ] && [ -f "$main" ] && grep "^also " "$main"; } || true)
cat > "$lib/BUILDS.txt" <<TXT
Builds of fmesher and inlabru for IntegratedNestedLaplaceApproximation.jl's goldens
(golden_io.R, FMESHER_REFERENCE = "fixes"; test/reference/build_fmesher/NOTES.md):
$lines
Built $(date +%Y-%m-%d) with the system toolchain (R CMD INSTALL, MAKEFLAGS=$MAKEFLAGS).
TXT
[ -z "$also" ] || echo "$also" >> "$lib/BUILDS.txt"
if [ "$name" != Rlib-fmesher-fixes ] && [ -f "$main" ]; then
    { grep -v "^also $name:" "$main" || true; echo "also $name: fmesher $desc"; } > "$main.new"
    mv "$main.new" "$main"
fi
cat "$lib/BUILDS.txt"
