#!/usr/bin/env bash
## Build R-INLA's inla program (tag Version_26.11.21) for macOS arm64 the way
## the official 26.11.21 binary was built, but with Rmath linked dynamically
## from Julia's Rmath_jll instead of statically from R's nmath. See NOTES.md.
## With RMATH=static it links R 4.5.3's nmath statically, as the official
## build does, and SOURCE_REF builds another commit (e.g. the `fixes` branch
## of ecorecipes/r-inla, "R-INLA 26.11.21 with the fixes"; NOTES.md).
##
##   test/reference/build_inla/build.sh [stage ...]
##
## Stages, run in this order by default (each one can be rerun on its own):
##   toolchain  GCC 16.2.0, Homebrew's arm64_tahoe bottle, unpacked and relocated
##              into $TOOLCHAIN_ROOT (nothing outside it changes)
##   sources    git archive of $SOURCE_REF into $BUILD_ROOT/src
##   deps       upstream headers (GSL 2.8, muParser 2.3.5, libltdl of libtool
##              2.6.2, SIMDE 0.8.2, ArmPL 26.07, stiles.h of sTiles
##              Version_2026.11.16, Eigen 5.0.1, Rmath.h of Rmath-julia 0.5.2,
##              or of R 4.5.3 with RMATH=static)
##   rmath      with RMATH=static: R 4.5.3's nmath as $DEPS/lib/libRmath.a, as
##              ci/deps-macos.sh builds it (nothing to do otherwise)
##   metis      METIS 5.2.1.4 + GKlib (scivision's CMake mirror at the commits
##              of the build day), static, with Apple clang as ci/deps-macos.sh
##   extpkgs    the seven external model packages at the commits of the build day
##   gmrflib    GMRFLib with the vendored TAUCS/AMD
##   inla       the inla program, linked against the official bundle's dylibs
##              and Rmath_jll's libRmath-julia (or the static libRmath.a)
##   install    $DEST/{bin/inla,bin/inla.run,lib/*,BUILDINFO}
##   check      inla -ping, load commands and imports against the official binary
##   rnmath     (not run by default) R 4.5.3's nmath as a dylib, the official
##              binary's Rmath, to install in place of Rmath_jll's for checks,
##              and the same for Julia (an Rmath_jll override; see NOTES.md)
##
## Environment (defaults in brackets):
##   INLA_REFERENCE_DIR  the directory of the reference builds and R-INLA's
##                bundles, for the defaults below that use it
##   BUILD_ROOT   [$INLA_REFERENCE_DIR/build-inla]
##   RINLA_REPO   R-INLA git repository holding SOURCE_REF, a clone of
##                https://github.com/hrue/r-inla or of the fork
##                https://github.com/ecorecipes/r-inla [$INLA_REFERENCE_DIR/../code/r-inla]
##   SOURCE_REF   the commit to build [Version_26.11.21]
##   RMATH        rmathjl (Rmath_jll, dynamic) or static (R 4.5.3's nmath,
##                static, as the official binary) [rmathjl]
##   INLA_BUILD_TAG  the build tag compiled in (INLA_TAG, printed by -V and in
##                verbose runs) [26.11.21+5972dd5, the official one]
##   OFFICIAL     the official 26.11.21 bundle [$INLA_REFERENCE_DIR/inla-bin/Version_26.11.21]
##   DEST         install prefix [$INLA_REFERENCE_DIR/inla-bin/Version_26.11.21-rmathjl,
##                or ...-static with RMATH=static]
##   TOOLCHAIN_ROOT  where the toolchain stage puts GCC 16.2.0
##                [$BUILD_ROOT/toolchain]; another build root can share it
##   JULIA_PROJECT_DIR  project whose Manifest pins Rmath_jll [the checkout of this script]
##   RMATH_JLL_VERSION  required Rmath_jll version [0.5.2+0]
##   JOBS         parallel make jobs [4]
##   DL           download cache [$BUILD_ROOT/downloads]
##   GCC_BIN_DIR  use another GCC 16 (gcc-16, g++-16, gfortran-16) instead of
##                the official 16.2.0, for experiments only
##   RMATH_LIB    install with this library as libRmath-julia.dylib instead of
##                Rmath_jll's (e.g. the rnmath stage's), for checks only
##
## Needs Xcode's command line tools, git, curl, cmake, gsed, 7z (to unpack
## ArmPL's disk image), R (its headers) and julia (to find Rmath_jll), and
## the official bundle (its lib/ is linked against). Downloads are checked
## against pinned SHA-256 sums. Two builds give the same machine code; their
## bytes differ only in the LTO bytecode GCC leaves in the program (its
## section names carry a random seed) and hence in its UUID and signature.
set -euo pipefail

REF_DIR() { printf '%s' "${INLA_REFERENCE_DIR:?set INLA_REFERENCE_DIR to the directory of the reference builds}"; }
BUILD_ROOT=${BUILD_ROOT:-$(REF_DIR)/build-inla}
RINLA_REPO=${RINLA_REPO:-$(REF_DIR)/../code/r-inla}
SOURCE_REF=${SOURCE_REF:-Version_26.11.21}
RMATH=${RMATH:-rmathjl}
case "$RMATH" in
    rmathjl|static) ;;
    *) printf 'ERROR: RMATH is rmathjl or static, not %s\n' "$RMATH" >&2; exit 1 ;;
esac
INLA_BUILD_TAG=${INLA_BUILD_TAG:-26.11.21+5972dd5}
OFFICIAL=${OFFICIAL:-$(REF_DIR)/inla-bin/Version_26.11.21}
DEST=${DEST:-$(REF_DIR)/inla-bin/Version_26.11.21-$RMATH}
JULIA_PROJECT_DIR=${JULIA_PROJECT_DIR:-$(cd "$(dirname "$0")/../../.." && pwd)}
RMATH_JLL_VERSION=${RMATH_JLL_VERSION:-0.5.2+0}
JOBS=${JOBS:-4}
## R's nmath of the official binary (NOTES.md, "The official Rmath in Julia")
RNMATH_R=${RNMATH_R:-4.5.3}

DL=${DL:-$BUILD_ROOT/downloads}
TOOLCHAIN_ROOT=${TOOLCHAIN_ROOT:-$BUILD_ROOT/toolchain}
TC=$TOOLCHAIN_ROOT/gcc/16.2.0
SRC=$BUILD_ROOT/src
DEPS=$BUILD_ROOT/deps
LOGS=$BUILD_ROOT/logs
## the official build's PREFIX was $ROOT/local inside the checkout
PREFIX=$SRC/local
EPATH=$SRC/external-packages
LINKLIBS=$DEPS/linklibs
ARMPL_DIR=$DEPS/armpl/armpl_26.07_flang-22
STILES_DIR=$DEPS/stiles

## Nothing from the calling environment reaches the compilers (a CPPFLAGS or
## LDFLAGS pointing at another toolchain would otherwise leak into the
## makefiles' implicit rules). Compilers write their intermediate files under
## $BUILD_ROOT, not the system temporary directory.
unset CPPFLAGS CFLAGS CXXFLAGS FFLAGS FCFLAGS LDFLAGS LIBS CPATH C_INCLUDE_PATH \
      CPLUS_INCLUDE_PATH OBJC_INCLUDE_PATH LIBRARY_PATH GCC_EXEC_PREFIX COMPILER_PATH \
      SDKROOT MAKEFLAGS MFLAGS MAKELEVEL
export TMPDIR=$BUILD_ROOT/tmp
## as ci/build-macos.sh exports it (GCC's -mmacosx-version-min comes from it)
export MACOSX_DEPLOYMENT_TARGET=11.0
mkdir -p "$DL" "$LOGS" "$TMPDIR" "$DEPS/include" "$DEPS/lib"

## GCC_BIN_DIR: another GCC 16 for experiments (e.g. /opt/homebrew/bin, 16.1.0)
GCC_BIN_DIR=${GCC_BIN_DIR:-$TC/bin}
CC=$GCC_BIN_DIR/gcc-16
CXX=$GCC_BIN_DIR/g++-16
FC=$GCC_BIN_DIR/gfortran-16

log() { printf '== %s\n' "$*"; }
die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

## fetch <file> <sha256> <url> [curl args...]
fetch() {
    local f=$DL/$1 sum=$2 url=$3
    shift 3
    if [ ! -f "$f" ] || [ "$(shasum -a 256 "$f" | cut -d' ' -f1)" != "$sum" ]; then
        log "downloading $(basename "$f")"
        curl -fL --retry 5 --retry-delay 10 -s "$@" -o "$f.part" "$url"
        mv "$f.part" "$f"
    fi
    [ "$(shasum -a 256 "$f" | cut -d' ' -f1)" = "$sum" ] || die "checksum mismatch: $f"
}

## ---------------------------------------------------------------------------
## toolchain: the compiler of the official build ("gcc-16 (Homebrew GCC 16.2.0)
## 16.2.0" in its BUILDINFO). The macos-latest runner was macOS 26.7.2, so
## Homebrew poured the arm64_tahoe bottle; rebuild 1 (2026-09-03) was current on
## the build day. Unpacked here and relocated: the GCC runtime libraries point
## into this directory, the compiler proper at Homebrew's gmp/mpfr/libmpc/isl/zstd.
stage_toolchain() {
    if [ "$GCC_BIN_DIR" != "$TC/bin" ]; then
        log "toolchain: $("$CC" --version | head -1) from GCC_BIN_DIR (not the official compiler)"
        return
    fi
    local bottle=gcc-16.2.0.arm64_tahoe.bottle.1.tar.gz
    local sum=add0ca0614da1d0047af8a71be683be40957096851f4c98ccd89e95b0c4f4fde
    fetch "$bottle" "$sum" "https://ghcr.io/v2/homebrew/core/gcc/blobs/sha256:$sum" \
          -H "Authorization: Bearer QQ=="
    if [ ! -f "$TC/.relocated" ]; then
        rm -rf "$TOOLCHAIN_ROOT/gcc"
        mkdir -p "$TOOLCHAIN_ROOT"
        tar -xzf "$DL/$bottle" -C "$TOOLCHAIN_ROOT"
        local f dep new id changed
        while IFS= read -r f; do
            file "$f" | grep -q 'Mach-O' || continue
            changed=0
            chmod u+w "$f"
            for dep in $(otool -L "$f" | tail -n +2 | awk '{print $1}' | grep '^@@HOMEBREW' || true); do
                case "$dep" in
                    @@HOMEBREW_PREFIX@@/opt/gcc/*) new=$TC/${dep#@@HOMEBREW_PREFIX@@/opt/gcc/} ;;
                    @@HOMEBREW_PREFIX@@/*)         new=/opt/homebrew/${dep#@@HOMEBREW_PREFIX@@/} ;;
                    *) die "unhandled load command $dep in $f" ;;
                esac
                install_name_tool -change "$dep" "$new" "$f" 2>/dev/null
                changed=1
            done
            id=$(otool -D "$f" | tail -n +2)
            case "$id" in
                @@HOMEBREW_PREFIX@@/opt/gcc/*)
                    install_name_tool -id "$TC/${id#@@HOMEBREW_PREFIX@@/opt/gcc/}" "$f" 2>/dev/null
                    changed=1 ;;
            esac
            [ $changed = 1 ] && codesign -f -s - "$f" 2>/dev/null
        done < <(find "$TC" -type f \( -perm -u+x -o -name '*.dylib' -o -name '*.so' \))
        touch "$TC/.relocated"
    fi
    "$CC" --version | head -1 | grep -qx 'gcc-16 (Homebrew GCC 16.2.0) 16.2.0' \
        || die "unexpected compiler: $("$CC" --version | head -1)"
    ## the configured prefix is /opt/homebrew/opt/gcc, which on this machine is
    ## another GCC; nothing may be found there
    if "$CC" -print-search-dirs | grep -q '/opt/homebrew/opt/gcc'; then
        die "the relocated GCC still searches /opt/homebrew/opt/gcc"
    fi
    log "toolchain: $("$CC" --version | head -1)"
}

## ---------------------------------------------------------------------------
stage_sources() {
    rm -rf "$SRC"
    mkdir -p "$SRC"
    git -C "$RINLA_REPO" archive "$SOURCE_REF" | tar -x -C "$SRC"
    ## .gitattributes keeps every symlink out of archives (export-ignore), among
    ## them four the C build needs (gmrflib/GMRFLib, gmrflib/cores.[ch],
    ## external-packages/cgeneric.h); the CI builds from a clone, which has them
    local mode type blob path
    git -C "$RINLA_REPO" ls-tree -r "$SOURCE_REF" -- gmrflib inlaprog external-packages \
        | while read -r mode type blob path; do
        [ "$mode" = 120000 ] || continue
        [ -e "$SRC/$path" ] || [ -L "$SRC/$path" ] && continue
        ln -s "$(git -C "$RINLA_REPO" cat-file -p "$blob")" "$SRC/$path"
    done
    [ -f "$SRC/gmrflib/cores.c" ] || die "gmrflib/cores.c missing"
    log "sources: $SOURCE_REF ($(git -C "$RINLA_REPO" rev-parse "$SOURCE_REF^{commit}"))"
}

## ---------------------------------------------------------------------------
## Headers of the libraries the official bundle carries, from upstream sources
## of the bundled versions (the checksums are Homebrew's for the same tarballs).
stage_deps() {
    local x=$BUILD_ROOT/deps-src
    rm -rf "$x"
    mkdir -p "$x"

    ## GSL 2.8: libgsl.28 / libgslcblas.0 in the bundle
    fetch gsl-2.8.tar.gz 6a99eeed15632c6354895b1dd542ed5a855c0f15d9ad1326c6fe2b2c9e423190 \
          https://ftp.gnu.org/gnu/gsl/gsl-2.8.tar.gz
    tar -xzf "$DL/gsl-2.8.tar.gz" -C "$x"
    rm -rf "$DEPS/include/gsl"
    mkdir -p "$DEPS/include/gsl"
    ## gsl/Makefile.am's header-links: gsl*.h of the top and first-level
    ## directories (the same 266 files as an installed GSL 2.8)
    ( cd "$x/gsl-2.8"
      for h in gsl*.h */gsl*.h; do
          [ -e "$DEPS/include/gsl/$(basename "$h")" ] || cp "$h" "$DEPS/include/gsl/"
      done )
    sed -e 's/@VERSION@/2.8/' -e 's/@GSL_MAJOR_VERSION@/2/' -e 's/@GSL_MINOR_VERSION@/8/' \
        "$x/gsl-2.8/gsl_version.h.in" > "$DEPS/include/gsl/gsl_version.h"
    [ -f "$DEPS/include/gsl/gsl_cdf.h" ] && [ -f "$DEPS/include/gsl/gsl_types.h" ] \
        || die "GSL headers incomplete"

    ## muParser 2.3.5: libmuparser.2.3.5
    fetch muparser-2.3.5.tar.gz 20b43cc68c655665db83711906f01b20c51909368973116dfc8d7b3c4ddb5dd4 \
          https://github.com/beltoforion/muparser/archive/refs/tags/v2.3.5.tar.gz
    tar -xzf "$DL/muparser-2.3.5.tar.gz" -C "$x"
    cp "$x"/muparser-2.3.5/include/*.h "$DEPS/include/"

    ## libltdl of libtool 2.6.2 (-version-info 10:6:3, i.e. libltdl.7 11.6.0 as bundled)
    fetch libtool-2.6.2.tar.xz 2ef1067c16c97db930fd740cc9bc3d3ba9a583804ae5ac42cc3e8719e49e191e \
          https://ftp.gnu.org/gnu/libtool/libtool-2.6.2.tar.xz
    tar -xJf "$DL/libtool-2.6.2.tar.xz" -C "$x"
    grep -q 'version-info 10:6:3' "$x/libtool-2.6.2/libltdl/Makefile.am" || die "unexpected libltdl version"
    ## in $DEPS/include as Homebrew links it into its include directory, and
    ## separately for the external packages, which get -I$BREW/opt/libtool/include
    local i
    for i in "$DEPS/include" "$DEPS/libtool/include"; do
        rm -rf "$i/libltdl"
        mkdir -p "$i/libltdl"
        cp "$x/libtool-2.6.2/libltdl/ltdl.h" "$i/"
        cp "$x"/libtool-2.6.2/libltdl/libltdl/lt_*.h "$i/libltdl/"
    done

    ## SIMDE 0.8.2 (header only; Homebrew's simde of the build day)
    fetch simde-0.8.2.tar.gz ed2a3268658f2f2a9b5367628a85ccd4cf9516460ed8604eed369653d49b25fb \
          https://github.com/simd-everywhere/simde/archive/refs/tags/v0.8.2.tar.gz
    tar -xzf "$DL/simde-0.8.2.tar.gz" -C "$x"
    rm -rf "$DEPS/include/simde"
    cp -R "$x/simde-0.8.2/simde" "$DEPS/include/simde"

    ## Eigen 5.0.1 (header only; only the external packages use it, as
    ## -I$BREW/include/eigen3)
    fetch eigen-5.0.1.tar.gz e9c326dc8c05cd1e044c71f30f1b2e34a6161a3b6ecf445d56b53ff1669e3dec \
          https://gitlab.com/libeigen/eigen/-/archive/5.0.1/eigen-5.0.1.tar.gz
    tar -xzf "$DL/eigen-5.0.1.tar.gz" -C "$x"
    rm -rf "$DEPS/include/eigen3" "$DEPS/eigen"
    mkdir -p "$DEPS/eigen/include/eigen3"
    cp -R "$x/eigen-5.0.1/Eigen" "$x/eigen-5.0.1/unsupported" "$DEPS/eigen/include/eigen3/"

    ## ArmPL 26.07 (flang-22 build, as the official BUILDINFO): Arm's public
    ## macOS package. Only include/ is used; the dylibs are the bundled ones.
    fetch arm-performance-libraries_26.07_macOS.tgz \
          9aa4e969a560d726507841c73e89d29098bfc1b226d9d32a2d6c87181bb24218 \
          https://developer.arm.com/-/cdn-downloads/permalink/Arm-Performance-Libraries/Version_26.07/arm-performance-libraries_26.07_macOS.tgz
    if [ ! -f "$ARMPL_DIR/include/armpl.h" ]; then
        command -v 7z >/dev/null || die "7z is needed to unpack ArmPL's dmg"
        tar -xzf "$DL/arm-performance-libraries_26.07_macOS.tgz" -C "$x"
        7z x -y -o"$x/armpl-dmg" "$x/armpl_26.07_flang-22.dmg" >/dev/null
        local inst=$x/armpl-dmg/armpl_26.07_flang-22_installer/armpl_26.07_flang-22_install.sh
        local line
        line=$(awk '/^__PAYLOAD_BELOW__/ {print NR + 1; exit 0}' "$inst")
        rm -rf "$DEPS/armpl"
        mkdir -p "$DEPS/armpl"
        tail -n +"$line" "$inst" | tar -xz -C "$DEPS/armpl" \
            armpl_26.07_flang-22/include armpl_26.07_flang-22/license_terms
    fi

    ## sTiles: the header of the Version_2026.11.16 release the official binary
    ## was linked against (its BUILDINFO), from the public release asset. Only
    ## stiles.h is used; the library is the bundled libstiles.dylib.
    fetch libstiles-macos-arm64-gcc-armpl-Version_2026.11.16.zip \
          f35d7cab0edd41c3c4a39a8e8db9b14a36361c1ed6b99bedf74d64b80c745b97 \
          https://github.com/esmail-abdulfattah/sTiles/releases/download/Version_2026.11.16/libstiles-macos-arm64-gcc-armpl.zip
    rm -rf "$x/stiles" "$STILES_DIR"
    mkdir -p "$x/stiles" "$STILES_DIR/include" "$STILES_DIR/lib"
    ( cd "$x/stiles" && unzip -q "$DL/libstiles-macos-arm64-gcc-armpl-Version_2026.11.16.zip" )
    cp "$(find "$x/stiles" -name stiles.h | head -1)" "$STILES_DIR/include/stiles.h"

    ## Rmath.h for the library linked, generated from its template exactly as
    ## ci/deps-macos.sh generates the standalone header from R's: with
    ## RMATH=static R 4.5.3's own (the official build's), otherwise
    ## Rmath-julia 0.5.2's (R 4.4.1's nmath), the source of Rmath_jll 0.5.2.
    fetch Rmath-julia-0.5.2.tar.gz 02c807a241c99fbeb45076609ba751cbf64a014106cc884a64d565da3e27eb0b \
          https://github.com/JuliaStats/Rmath-julia/archive/refs/tags/v0.5.2.tar.gz
    local rver tpl
    if [ "$RMATH" = static ]; then
        fetch_rsource
        tar -xzf "$DL/R-$RNMATH_R.tar.gz" -C "$x" "R-$RNMATH_R/src/include/Rmath.h0.in"
        rver=$RNMATH_R
        tpl=$x/R-$RNMATH_R/src/include/Rmath.h0.in
    else
        tar -xzf "$DL/Rmath-julia-0.5.2.tar.gz" -C "$x"
        rver=$(cat "$x/Rmath-julia-0.5.2/RVERSION")
        tpl=$x/Rmath-julia-0.5.2/include/Rmath.h
    fi
    sed -e "s/@PACKAGE_VERSION@/$rver/g" \
        -e 's|@RMATH_HAVE_WORKING_LOG1P@|#define HAVE_WORKING_LOG1P 1|' \
        -e 's|^#undef MATHLIB_STANDALONE|#define MATHLIB_STANDALONE 1|' \
        -e 's|^/\* #undef MATHLIB_STANDALONE \*/|#define MATHLIB_STANDALONE 1|' \
        -e 's/@[A-Za-z0-9_]*@//g' \
        "$tpl" > "$DEPS/include/Rmath.h"
    grep -q '@[A-Za-z0-9_]*@' "$DEPS/include/Rmath.h" && die "unsubstituted tokens in Rmath.h"
    grep -q 'double.*lbeta' "$DEPS/include/Rmath.h" || die "Rmath.h lacks lbeta"

    ## Rmath_jll's library, resolved through the package's Manifest
    local lib=""
    if [ "$RMATH" = rmathjl ]; then
        lib=$(julia --startup-file=no --project="$JULIA_PROJECT_DIR" -e '
            id = Base.PkgId(Base.UUID("f50d1b31-88e8-58de-be2c-1cc44531875f"), "Rmath_jll")
            m = Base.require(id)
            print(pkgversion(m), " ", m.libRmath_path)' 2>/dev/null | tail -1)
        [ "${lib%% *}" = "$RMATH_JLL_VERSION" ] \
            || die "Rmath_jll in $JULIA_PROJECT_DIR is '${lib%% *}', not $RMATH_JLL_VERSION"
        lib=${lib#* }
        [ -f "$lib" ] || die "no Rmath_jll library at $lib"
        echo "$lib" > "$DEPS/rmath_jll_path"
    fi

    ## Link-time view of the official bundle: the names -l<name> resolves to.
    ## Linking against the bundled files records their install names
    ## (@loader_path/../lib/...), as the official load commands have.
    rm -rf "$LINKLIBS"
    mkdir -p "$LINKLIBS"
    local L=$OFFICIAL/lib
    ln -s "$L/libgsl.28.dylib"         "$LINKLIBS/libgsl.dylib"
    ln -s "$L/libgslcblas.0.dylib"     "$LINKLIBS/libgslcblas.dylib"
    ln -s "$L/libarmpl_lp64.dylib"     "$LINKLIBS/libarmpl.dylib"
    ln -s "$L/libamath.dylib"          "$LINKLIBS/libamath.dylib"
    ln -s "$L/libmuparser.2.3.5.dylib" "$LINKLIBS/libmuparser.dylib"
    ln -s "$L/libltdl.7.dylib"         "$LINKLIBS/libltdl.dylib"
    ln -s "$L/libcrypto.4.dylib"       "$LINKLIBS/libcrypto.dylib"
    ln -s "$L/libstiles.dylib"         "$STILES_DIR/lib/libstiles.dylib"
    if [ "$RMATH" = rmathjl ]; then
        ln -s "$lib" "$LINKLIBS/libRmath-julia.dylib"
        log "deps: headers in $DEPS/include, Rmath_jll $RMATH_JLL_VERSION at $lib"
    else
        log "deps: headers in $DEPS/include, Rmath.h of R $RNMATH_R (static Rmath: stage rmath)"
    fi
}

## R's sources, for its nmath (stages rmath and rnmath)
fetch_rsource() {
    local sum
    case "$RNMATH_R" in
        4.5.3) sum=aa5c1ed4293c7271ac513d654670356ac0e8a6ad5e42be014365d11150b5b8f2 ;;
        *) die "no checksum for R $RNMATH_R" ;;
    esac
    fetch "R-$RNMATH_R.tar.gz" "$sum" "https://cran.r-project.org/src/base/R-4/R-$RNMATH_R.tar.gz"
}

## ---------------------------------------------------------------------------
## RMATH=static: the official build's Rmath. ci/deps-macos.sh compiles every
## file of R's src/nmath and standalone/ but the test with the runner's newest
## Homebrew gcc, -O2 -DMATHLIB_STANDALONE and the R framework's headers, and
## archives them as libRmath.a, which the inla program links statically
## (RLIB_LIB="-L$DEPS/lib -lRmath"). R 4.5.3 was the runner's R (NOTES.md);
## the deps step ran without MACOSX_DEPLOYMENT_TARGET, hence GCC's default for
## the macOS 26 runner.
stage_rmath() {
    [ "$RMATH" = static ] || { log "rmath: nothing to do (RMATH=$RMATH)"; return; }
    fetch_rsource
    local x=$BUILD_ROOT/rmath-src/R-$RNMATH_R
    rm -rf "$x"
    mkdir -p "$x"
    tar -xzf "$DL/R-$RNMATH_R.tar.gz" -C "$x" --strip-components 1 \
        "R-$RNMATH_R/src/nmath" "R-$RNMATH_R/src/include"
    rm -f "$DEPS/lib/libRmath.a"
    ( cd "$x/src/nmath"
      printf '#define HAVE_EXPM1 1\n#define HAVE_HYPOT 1\n#define HAVE_LOG1P 1\n#define HAVE_WORKING_LOG1P 1\n' > config.h
      for f in *.c $(ls standalone/*.c | grep -v test); do
          MACOSX_DEPLOYMENT_TARGET=26.0 "$CC" -O2 -DMATHLIB_STANDALONE -I. -I"$RHOME/include" \
              -c "$f" -o "$(basename "$f" .c).o"
      done
      ar rcs "$DEPS/lib/libRmath.a" ./*.o ) > "$LOGS/rmath.log" 2>&1 \
        || { tail -20 "$LOGS/rmath.log"; die "nmath failed"; }
    log "rmath: $DEPS/lib/libRmath.a (R $RNMATH_R's nmath, $(ar t "$DEPS/lib/libRmath.a" | wc -l | tr -d ' ') objects)"
}

## ---------------------------------------------------------------------------
## ci/deps-macos.sh: `git clone --depth 1 https://github.com/scivision/METIS`
## (HEAD on 2026-11-21 was 456244e, 2026-04-21) with the GKlib commit its
## CMakeLists.txt names, configured by CMake with its default compiler (Apple
## clang), Release, static. This machine's Apple clang is newer than the
## runner's (Xcode 26), and unrolls 47 METIS/GKlib functions differently
## (NOTES.md); the orderings agree.
stage_metis() {
    fetch METIS-456244e.tar.gz c4ec016a6161330b2ccf0b85be6d8dbdf45370be4b985ebcb2950e0d8cdbf722 \
          https://github.com/scivision/METIS/archive/456244e99d7f0027706033d18bc1b3424d3507cc.tar.gz
    fetch GKlib-b4c45d1.tar.gz 053c5d49137345d16256046190916c7aeaff3e80510e7a998625c4af4ecabe6b \
          https://github.com/scivision/GKlib/archive/b4c45d104d421d3adb85fb900ca240eba781c95f.tar.gz
    local x=$BUILD_ROOT/metis-src
    rm -rf "$x"
    mkdir -p "$x"
    tar -xzf "$DL/METIS-456244e.tar.gz" -C "$x"
    tar -xzf "$DL/GKlib-b4c45d1.tar.gz" -C "$x"
    local m=$x/METIS-456244e99d7f0027706033d18bc1b3424d3507cc
    grep -q 'GKlib/archive/b4c45d104d421d3adb85fb900ca240eba781c95f' "$m/CMakeLists.txt" \
        || die "METIS names another GKlib commit"
    ( unset CC CXX FC
      cmake -S "$m" -B "$m/build" \
            -DFETCHCONTENT_SOURCE_DIR_GKLIB="$x/GKlib-b4c45d104d421d3adb85fb900ca240eba781c95f" \
            -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
            -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
            -DCMAKE_INSTALL_PREFIX="$DEPS"
      cmake --build "$m/build" -j"$JOBS"
      cmake --install "$m/build" ) > "$LOGS/metis.log" 2>&1 || { tail -30 "$LOGS/metis.log"; die "METIS failed"; }
    [ -f "$DEPS/lib/libmetis.a" ] && [ -f "$DEPS/lib/libGKlib.a" ] || die "METIS/GKlib archives missing"
    log "metis: $(grep -m1 'METIS 5' "$LOGS/metis.log" || true)"
}

## ---------------------------------------------------------------------------
## The external model packages: ci/build-macos.sh clones each one's default
## (or inla) branch; these are the heads on 2026-11-21 before 09:45 UTC.
EXTPKGS=(
    "fbesag        https://github.com/esmail-abdulfattah/fbesag       7e58a0b81de94be277ca284b6728aed137c36fd5"
    "gmrfs         https://github.com/esmail-abdulfattah/gmrfs        09c3dc9d8e16dbc564c5ac75e295c08384f7bd9c"
    "graphpcor     https://github.com/eliaskrainski/graphpcor        8cc383850922d77adfb40e8bad95f298ee4a21a3"
    "INLAcircular  https://github.com/XiangYEstats/INLAcircular      b5badc3f6e3309593a7a0f6127446c94506442d1"
    "INLAspacetime https://github.com/eliaskrainski/INLAspacetime    69a119bc63e894aa72fd13e3cefc117597906fc6"
    "INLAtools     https://github.com/eliaskrainski/INLAtools        8cba79f8008aaae44338bfb68d2bfaed224fac76"
    "rSPDE         https://github.com/davidbolin/rSPDE               e385568f29e5ed968cdee1e01446a9c3e826027a"
)
stage_extpkgs() {
    local spec p url sha
    for spec in "${EXTPKGS[@]}"; do
        read -r p url sha <<< "$spec"
        local d=$EPATH/$p/$p
        if [ ! -d "$d/.git" ] || [ "$(git -C "$d" rev-parse HEAD)" != "$sha" ]; then
            rm -rf "$d"
            git init -q "$d"
            git -C "$d" fetch -q --depth 1 "$url" "$sha"
            git -C "$d" checkout -q FETCH_HEAD
        fi
    done
    ## ci/build-macos.sh step 1, with the clones in place (so `make download`
    ## finds its target directory and does nothing; the rewrite only keeps git
    ## from trying ssh if it ever got that far)
    rm -f "$EPATH"/lib*.a
    ( cd "$EPATH" && \
      GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=url.https://github.com/.insteadOf \
      GIT_CONFIG_VALUE_0=git@github.com: ./build \
          CC="$CC" CXX="$CXX" FC="$FC" \
          FLAGS="" \
          INC="-DINLA_WITH_EXTERNAL_PACKAGES -I$DEPS/eigen/include/eigen3 \
               -I$DEPS/libtool/include \
               -I$RHOME/include -I$EPATH -I$SRC/inlaprog/src" ) > "$LOGS/extpkgs.log" 2>&1
    local n
    n=$(ls "$EPATH"/lib*.a 2>/dev/null | wc -l | tr -d ' ')
    [ "$n" = 7 ] || { tail -40 "$LOGS/extpkgs.log"; die "expected 7 external-package archives, got $n"; }
    log "extpkgs: $(cd "$EPATH" && ls lib*.a | tr '\n' ' ')"
}

## ---------------------------------------------------------------------------
## The official flags, from its BUILDINFO (= ci/build-macos.sh with OPT=fast,
## LTO=1, WITH_LIBR=2, WITH_STILES=1, ARMPL found), with this build's include
## directories in place of the runner's. -I/opt/homebrew/include is replaced by
## $DEPS/include, which holds exactly the headers of the bundled libraries.
RHOME=$(R RHOME 2>/dev/null || echo /Library/Frameworks/R.framework/Resources)
FLAGS="-O3 -ftree-vectorize -funroll-loops -fvariable-expansion-in-unroller -fno-optimize-sibling-calls -ftracer -flto=auto -ffat-lto-objects -mcpu=apple-m1 -pipe -pthread \
 -fopenmp -fopenmp-simd -flax-vector-conversions \
 -DINLA_WITH_SIMDE -DINLA_WITH_DEVEL -DINLA_WITH_CLONE_TARGETS \
 -DINLA_WITH_EXTERNAL_PACKAGES -DINLA_WITH_MUPARSER \
 -DGITCOMMIT=26.11.21 -DINLA_TAG='\"$INLA_BUILD_TAG\"' \
 -I$DEPS/include -I$PREFIX/include.boot \
 -DINLA_WITH_ARMPL -I$ARMPL_DIR/include \
 -DINLA_WITH_STILES -I$STILES_DIR/include"
RLIB_INC="-DINLA_WITH_LIBR -DINLA_WITH_LIBR_DLOPEN -I$RHOME/include"
## Rmath: Rmath_jll's libRmath-julia instead of the standalone static
## libRmath.a, or with RMATH=static the latter, as ci/build-macos.sh links it
if [ "$RMATH" = static ]; then
    RLIB_LIB="-L$DEPS/lib -lRmath"
else
    RLIB_LIB="-L$LINKLIBS -lRmath-julia"
fi

stage_gmrflib() {
    mkdir -p "$PREFIX"/bin "$PREFIX"/lib "$PREFIX"/include "$PREFIX/include.boot"
    ln -sfn "$SRC/gmrflib" "$PREFIX/include.boot/GMRFLib"
    local SED
    SED=$(command -v gsed) || die "GNU sed (gsed) is needed"
    ( make -C "$SRC/gmrflib" -j"$JOBS" PREFIX="$PREFIX" FLAGS="$FLAGS" \
           CC="$CC" CXX="$CXX" FC="$FC" ARFLAGS=rv SED="$SED"
      make -C "$SRC/gmrflib"           PREFIX="$PREFIX" FLAGS="$FLAGS" \
           CC="$CC" CXX="$CXX" FC="$FC" ARFLAGS=rv SED="$SED" install ) \
        > "$LOGS/gmrflib.log" 2>&1 || { grep -nE 'error|Error' "$LOGS/gmrflib.log" | head -30; die "GMRFLib failed"; }
    log "gmrflib: $PREFIX/lib/libGMRFLib.a"
}

stage_inla() {
    local EXTOBJ="" a
    for a in "$EPATH"/lib*.a; do
        EXTOBJ="$EXTOBJ -Wl,-force_load,$a"
    done
    ## the link line of ci/build-macos.sh; the -L directories hold the official
    ## bundle's dylibs (LINKLIBS), METIS/GKlib (DEPS/lib) and sTiles
    ( make -C "$SRC/inlaprog" -j"$JOBS" PREFIX="$PREFIX" \
           CC="$CC" CXX="$CXX" FC="$FC" \
           FLAGS="$FLAGS -I$EPATH" \
           RLIB_INC="$RLIB_INC" RLIB_LIB="$RLIB_LIB" \
           EXTLIBS2="$EXTOBJ \
                     -L$LINKLIBS -L$DEPS/lib \
                     -lgsl -lgslcblas -L$LINKLIBS -larmpl -lamath \
                     -lmuparser -lz -lmetis -lGKlib \
                     -lltdl -lcrypto -lgfortran -lquadmath \
                     -static-libstdc++ -static-libgcc -lm -ldl \
                     -L$STILES_DIR/lib -lstiles" \
           EXTLIBS3="-lm" \
           inla
      make -C "$SRC/inlaprog" PREFIX="$PREFIX" \
           CC="$CC" CXX="$CXX" FC="$FC" \
           FLAGS="$FLAGS -I$EPATH" \
           RLIB_INC="$RLIB_INC" RLIB_LIB="$RLIB_LIB" install ) \
        > "$LOGS/inla.log" 2>&1 || { grep -nE 'error|Error|Undefined|ld: ' "$LOGS/inla.log" | head -30; die "inla failed"; }
    log "inla: $PREFIX/bin/inla"
}

## ---------------------------------------------------------------------------
## The bundle layout of ci/package-macos.sh: every dependency as
## @loader_path/../lib/<name>, the official binary's one rpath, ad-hoc
## signature. lib/ holds links to the official bundle's dylibs and to
## Rmath_jll's library (none with RMATH=static, as in the official bundle).
stage_install() {
    local rmath=""
    [ "$RMATH" = static ] || rmath=${RMATH_LIB:-$(cat "$DEPS/rmath_jll_path")}
    rm -rf "$DEST"
    mkdir -p "$DEST/bin" "$DEST/lib"
    cp "$PREFIX/bin/inla" "$DEST/bin/inla"
    cp "$OFFICIAL/bin/inla.run" "$DEST/bin/inla.run"
    chmod 0755 "$DEST/bin/inla" "$DEST/bin/inla.run"
    local f
    for f in "$OFFICIAL"/lib/*.dylib; do
        ln -s "$f" "$DEST/lib/$(basename "$f")"
    done
    if [ "$RMATH" = static ]; then
        :
    elif [ -n "${RMATH_LIB:-}" ]; then
        cp "$rmath" "$DEST/lib/libRmath-julia.dylib"    # its libamath is @loader_path/../lib's
    else
        ln -s "$rmath" "$DEST/lib/libRmath-julia.dylib"
    fi
    local dep
    for dep in $(otool -L "$DEST/bin/inla" | tail -n +2 | awk '{print $1}' | grep '^@rpath/' || true); do
        install_name_tool -change "$dep" "@loader_path/../lib/${dep#@rpath/}" "$DEST/bin/inla"
    done
    local r
    for r in $(otool -l "$DEST/bin/inla" | awk '/cmd LC_RPATH/{getline; getline; print $2}' | sort -u); do
        while install_name_tool -delete_rpath "$r" "$DEST/bin/inla" 2>/dev/null; do :; done
    done
    ## the official binary's only rpath (several times over)
    install_name_tool -add_rpath "@loader_path/../lib/" "$DEST/bin/inla"
    codesign -f -s - "$DEST/bin/inla" >/dev/null 2>&1
    {
        if [ "$RMATH" = static ]; then
            echo "== inla build (Rmath: R $RNMATH_R's nmath, static, as the official build) =="
        else
            echo "== inla build (Rmath from Rmath_jll) =="
        fi
        echo "date:       $(date -u +%Y-%m-%dT%H:%M:%SZ)"
        echo "source:     $SOURCE_REF ($(git -C "$RINLA_REPO" rev-parse "$SOURCE_REF^{commit}"), $RINLA_REPO)"
        echo "compiler:   $("$CC" --version | head -1) [$GCC_BIN_DIR]"
        echo "flags:      $FLAGS"
        if [ "$RMATH" = static ]; then
            echo "rmath:      R $RNMATH_R's src/nmath, static ($DEPS/lib/libRmath.a)"
            echo "            sha256 $(shasum -a 256 "$DEPS/lib/libRmath.a" | cut -d' ' -f1)"
        else
            if [ -n "${RMATH_LIB:-}" ]; then
                echo "rmath:      $rmath (RMATH_LIB, not Rmath_jll)"
            else
                echo "rmath:      Rmath_jll $RMATH_JLL_VERSION $rmath"
            fi
            echo "            sha256 $(shasum -a 256 "$rmath" | cut -d' ' -f1)"
        fi
        echo "build tag:  $INLA_BUILD_TAG"
        echo "libs:       the official bundle's, $OFFICIAL/lib"
        echo "script:     test/reference/build_inla/build.sh (IntegratedNestedLaplaceApproximation.jl)"
    } > "$DEST/BUILDINFO"
    log "install: $DEST"
}

## ---------------------------------------------------------------------------
## For verification only: the official binary's Rmath as a dylib in place of
## Rmath_jll's. ci/deps-macos.sh compiles R's nmath with the runner's newest
## Homebrew gcc, -O2 -DMATHLIB_STANDALONE and the R framework's headers; the
## official binary's 87 Rmath functions are instruction for instruction those
## of R 4.5.3's nmath compiled so (R 4.6.0 changed bessel_i.c, 4.6.2
## bessel_k.c). Linked against the bundled libamath, as the static Rmath
## was, so that its exp, log, pow, ... are libamath's. Install it with
##   RMATH_LIB=$BUILD_ROOT/rnmath/R-4.5.3/libRmath-julia.dylib DEST=<dir> build.sh install
stage_rnmath() {
    fetch_rsource
    local x=$BUILD_ROOT/rnmath/R-$RNMATH_R
    rm -rf "$x"
    mkdir -p "$x"
    tar -xzf "$DL/R-$RNMATH_R.tar.gz" -C "$x" --strip-components 1 \
        "R-$RNMATH_R/src/nmath" "R-$RNMATH_R/src/include"
    ( cd "$x/src/nmath"
      printf '#define HAVE_EXPM1 1\n#define HAVE_HYPOT 1\n#define HAVE_LOG1P 1\n#define HAVE_WORKING_LOG1P 1\n' > config.h
      ## the deps step ran without MACOSX_DEPLOYMENT_TARGET: GCC's default for
      ## the macOS 26 runner
      for f in *.c standalone/sunif.c; do
          MACOSX_DEPLOYMENT_TARGET=26.0 "$CC" -O2 -DMATHLIB_STANDALONE -I. -I"$RHOME/include" \
              -c "$f" -o "$(basename "$f" .c).o"
      done
      MACOSX_DEPLOYMENT_TARGET=26.0 "$CC" -dynamiclib -o "$x/libRmath-julia.dylib" ./*.o \
          -L"$LINKLIBS" -lamath -install_name @rpath/libRmath-julia.dylib
      ## The same objects for Julia, as $x/julia/lib/libRmath-julia.dylib (an
      ## artifact's layout, libamath beside it): Rmath.jl's __init__ sets the
      ## RNG callbacks of Rmath-julia, so its callback.c and sunif.c replace
      ## R's snorm.c, sexp.c and standalone/sunif.c (none of which the inla
      ## program uses). See NOTES.md, "The official Rmath in Julia".
      mkdir -p "$x/rmath-julia" "$x/julia/lib"
      tar -xzf "$DL/Rmath-julia-0.5.2.tar.gz" -C "$x/rmath-julia" --strip-components 2 \
          Rmath-julia-0.5.2/src/callback.c Rmath-julia-0.5.2/src/sunif.c
      for f in callback sunif; do
          MACOSX_DEPLOYMENT_TARGET=26.0 "$CC" -O2 -DMATHLIB_STANDALONE \
              -c "$x/rmath-julia/$f.c" -o "$x/rmath-julia/$f.o"
      done
      cp "$LINKLIBS/libamath.dylib" "$x/julia/lib/libamath.dylib"
      MACOSX_DEPLOYMENT_TARGET=26.0 "$CC" -dynamiclib -o "$x/julia/lib/libRmath-julia.dylib" \
          $(ls ./*.o | grep -v -E '^\./(snorm|sexp|sunif)\.o$') "$x"/rmath-julia/*.o \
          -L"$LINKLIBS" -lamath -install_name @rpath/libRmath-julia.dylib ) \
        > "$LOGS/rnmath.log" 2>&1 || { tail -20 "$LOGS/rnmath.log"; die "nmath failed"; }
    log "rnmath: $x/libRmath-julia.dylib (R $RNMATH_R's nmath), and for Julia $x/julia/lib/libRmath-julia.dylib"
}

## ---------------------------------------------------------------------------
stage_check() {
    "$DEST/bin/inla" -ping
    "$DEST/bin/inla.run" -ping
    local want got
    ## same load commands as the official binary, plus Rmath_jll's library
    want=$(otool -L "$OFFICIAL/bin/inla" | tail -n +2 | awk '{print $1}' | sort)
    got=$(otool -L "$DEST/bin/inla" | tail -n +2 | awk '{print $1}' | grep -v libRmath-julia | sort)
    [ "$want" = "$got" ] || { diff <(echo "$want") <(echo "$got") || true; die "load commands differ"; }
    if [ "$RMATH" = rmathjl ]; then
        otool -L "$DEST/bin/inla" | grep -q '@loader_path/../lib/libRmath-julia.dylib' || die "libRmath-julia is not linked"
    else
        otool -L "$DEST/bin/inla" | grep -q 'libRmath' && die "an Rmath library is linked (RMATH=static)"
    fi
    ## every import comes from the same library as in the official binary,
    ## except the Rmath functions, which with RMATH=rmathjl come from
    ## libRmath-julia. A source other than the tag's may import functions the
    ## official binary does not (listed, from whichever library).
    xcrun dyld_info -imports "$OFFICIAL/bin/inla" | tail -n +3 | sed -E 's/^ +//' | sort > "$LOGS/imports.official"
    xcrun dyld_info -imports "$DEST/bin/inla" | tail -n +3 | sed -E 's/^ +//' | sort > "$LOGS/imports.$RMATH"
    local moved new
    moved=$(comm -13 "$LOGS/imports.official" "$LOGS/imports.$RMATH" | grep -v 'from libRmath-julia' \
                | awk '{print $1}' | grep -Fx -f - <(awk '{print $1}' "$LOGS/imports.official") || true)
    [ -z "$moved" ] || { echo "$moved"; die "imports bound to other libraries than in the official binary"; }
    new=$(comm -13 "$LOGS/imports.official" "$LOGS/imports.$RMATH" | grep -v 'from libRmath-julia' || true)
    [ -z "$new" ] || log "check: imports the official binary does not have: $(echo "$new" | tr -s ' ' | paste -sd ';' -)"
    if [ "$RMATH" = rmathjl ]; then
        log "check: $(grep -c 'from libRmath-julia' "$LOGS/imports.$RMATH") imports from libRmath-julia; all others as in the official binary"
    else
        log "check: all imports the official binary has bound to the same libraries"
    fi
}

STAGES=("$@")
[ ${#STAGES[@]} -gt 0 ] || STAGES=(toolchain sources deps rmath metis extpkgs gmrflib inla install check)
for s in "${STAGES[@]}"; do
    declare -F "stage_$s" >/dev/null || die "unknown stage $s"
    "stage_$s"
done
