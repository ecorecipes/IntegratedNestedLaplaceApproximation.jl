#!/usr/bin/env bash
## An instrumented R-INLA for parity diagnosis: the build of build.sh (its
## build tree, compiler and libraries) with trace hooks that write, to the
## file named by INLA_DIAG_TRACE, every optimiser evaluation of log π(θ | y)
## and its parts (EVAL, MH lines), the start (X0) and the steps (NEWTON) of
## each Laplace approximation's Newton iterations, and, with
## INLA_DIAG_LL_IDX=<0-based observation>, the abscissae and values of the
## bgev and zeroinflatedbetabinomial0 log-likelihoods for that observation
## (LL lines). The hooks only write values already computed, from
## out-of-line functions; the program reproduces the official binary's
## deterministic goldens bit for bit (checked on family_pom, family_bgev,
## family_zeroinflatedbetabinomial0, latent_fgn, spde_fractional_gaussian,
## bru_weights_marginal and bru_nonlinear_m3).
##
##   test/reference/build_inla/diagnosis/build_trace.sh
##
## Needs a completed build.sh build (BUILD_ROOT). Writes TRACE_ROOT (a clone
## of BUILD_ROOT/src, cp -c, with the hooks) and installs TRACE_DEST, with
## the official binary's Rmath (the rnmath stage's library), so that its
## results are the official binary's. For a build of the fork's `fixes`
## (NOTES.md), set RMATH=static, which links R's nmath as that build does,
## and TOOLCHAIN_ROOT and DL as for it; all-Gaussian data's MH line is then
## fix/131's evaluation at the mode.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
REF_DIR() { printf '%s' "${INLA_REFERENCE_DIR:?set INLA_REFERENCE_DIR to the directory of the reference builds}"; }
BUILD_ROOT=${BUILD_ROOT:-$(REF_DIR)/build-inla}
TRACE_ROOT=${TRACE_ROOT:-$BUILD_ROOT/diag/trace-root}
TRACE_DEST=${TRACE_DEST:-$(REF_DIR)/inla-bin/Version_26.11.21-trace}
RMATH=${RMATH:-rmathjl}
RMATH_LIB=${RMATH_LIB:-$BUILD_ROOT/rnmath/R-4.5.3/libRmath-julia.dylib}
[ "$RMATH" = static ] || [ -f "$RMATH_LIB" ] || { echo "run build.sh rnmath first ($RMATH_LIB)" >&2; exit 1; }

rm -rf "$TRACE_ROOT"
mkdir -p "$TRACE_ROOT/logs" "$TRACE_ROOT/tmp"
for d in toolchain deps downloads; do ln -s "$BUILD_ROOT/$d" "$TRACE_ROOT/$d"; done
cp -Rc "$BUILD_ROOT/src" "$TRACE_ROOT/src"
cp "$HERE/diag-trace.h" "$TRACE_ROOT/src/gmrflib/"
cp "$HERE/diag-ll.h" "$TRACE_ROOT/src/inlaprog/src/"

python3 - "$TRACE_ROOT/src" <<'EOF'
import sys
src = sys.argv[1]
def patch(path, edits, include=None, top=False, optional=()):
    s = open(path).read()
    if include:
        s = include + s if top else s.replace('#include "GMRFLib/GMRFLib.h"\n', '#include "GMRFLib/GMRFLib.h"\n' + include, 1)
    for edit in edits:                         # (old, new), or a list of alternatives of which one is there
        old, new = next((e for e in edit if s.count(e[0]) == 1), edit[0]) if isinstance(edit, list) else edit
        assert s.count(old) == 1, (path, old)
        s = s.replace(old, new)
    for old, new in optional:                  # only in some sources (the fork's fixes)
        assert s.count(old) <= 1, (path, old)
        s = s.replace(old, new)
    open(path, 'w').write(s)
patch(src + '/gmrflib/approx-inference.c', [
    ('\tMemcpy(mode_initial, mode, n * sizeof(double));\t       /* store the starting value */\n',
     '\tMemcpy(mode_initial, mode, n * sizeof(double));\t       /* store the starting value */\n\tdiag_x0(mode, n);\n'),
    [('\t\tif (optpar && optpar->fp)\n\t\t\tfprintf(optpar->fp, "[%1d] iteration %d error %.4g\\n", thread_id, iter, err);\n',
      '\t\tif (optpar && optpar->fp)\n\t\t\tfprintf(optpar->fp, "[%1d] iteration %d error %.4g\\n", thread_id, iter, err);\n\t\tdiag_newton(iter, err);\n'),
     ('\t\tif (optpar && optpar->fp) {\n\t\t\tfprintf(optpar->fp, "[%1d] iteration %d error %.4g\\n", thread_id, iter, err);\n',
      '\t\tdiag_newton(iter, err);\n\t\tif (optpar && optpar->fp) {\n\t\t\tfprintf(optpar->fp, "[%1d] iteration %d error %.4g\\n", thread_id, iter, err);\n')],
    ('\t\tdouble A = GMRFLib_dsum(Npred, ai_store->aa);\n\n\t\t*logdens = A - problem->sub_logdens;\n',
     '\t\tdouble A = GMRFLib_dsum(Npred, ai_store->aa);\n\n\t\t*logdens = A - problem->sub_logdens;\n'
     '\t\tdiag_mh("MH", A, problem->sub_logdens, *logdens, problem->mean_constr, n);\n'),
    ('\t\t*logdens = ldens - problem->sub_logdens;\n\t}\n',
     '\t\t*logdens = ldens - problem->sub_logdens;\n\t\tdiag_mh("MH2", ldens, problem->sub_logdens, *logdens, problem->mean_constr, n);\n\t}\n'),
], include='#include "diag-trace.h"\n', optional=[
    ('\t\t*logdens = F - problem->sub_logdens;\n',
     '\t\t*logdens = F - problem->sub_logdens;\n\t\tdiag_mh("MH", F, problem->sub_logdens, *logdens, problem->mean_constr, n);\n'),
])
patch(src + '/gmrflib/domin-interface.c', [
    ('\t*fx *= -1.0;\t\t\t\t\t       /* opt() do minimisation */\n\tfx_local = *fx;\n',
     '\t*fx *= -1.0;\t\t\t\t\t       /* opt() do minimisation */\n\tfx_local = *fx;\n\tdiag_eval(x, G.nhyper, fx_local, con, ffx);\n'),
], include='#include "diag-trace.h"\n')
s = open(src + '/inlaprog/src/inla-likelihood.c').read()
k = s.index('int loglikelihood_zeroinflated_betabinomial0(')
e = s.index('\tLINK_END;\n#undef _LOGGAMMA_INT\n\treturn GMRFLib_SUCCESS;\n}', k)
s = s[:e] + '\tdiag_ll("zibb0", idx, x, logll, m, rho, pzero);\n' + s[e:]
old = '#undef g\n#undef log_g\n\n\tLINK_END;\n\treturn GMRFLib_SUCCESS;\n}'
assert s.count(old) == 1
s = s.replace(old, '#undef g\n#undef log_g\n\n\tdiag_ll("bgev", idx, x, logll, m, spread, xi);\n\tLINK_END;\n\treturn GMRFLib_SUCCESS;\n}')
open(src + '/inlaprog/src/inla-likelihood.c', 'w').write('#include "diag-ll.h"\n' + s)
EOF

## inla.c includes inla-likelihood.c; the program is relinked from scratch.
rm -f "$TRACE_ROOT/src/inlaprog/inla"
BUILD_ROOT=$TRACE_ROOT DEST=$TRACE_DEST RMATH=$RMATH RMATH_LIB=$RMATH_LIB \
    bash "$HERE/../build.sh" gmrflib inla install
"$TRACE_DEST/bin/inla" -ping
