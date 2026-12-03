/* Instrumentation of R-INLA's inla binary for parity work (macOS, inserted
 * with DYLD_INSERT_LIBRARIES after libfakeclock.dylib; see ../README.md). It
 * prints values R-INLA computes but does not report, and calls the
 * originals unchanged, so that the run is R-INLA's:
 *
 *  - LSF lines: f and theta of every line-search evaluation of the theta
 *    optimiser (free() of theta right after GMRFLib_gsl_f's evaluation;
 *    HOOK_NHYPER = number of hyperparameters);
 *  - QUAD lines: arguments and roots of gsl_poly_solve_quadratic as called
 *    by the line search's cubic interpolation;
 *  - DDOT lines: gsl_blas_ddot results in vector_bfgs3_iterate (slopes);
 *  - Newton iteration errors (control.inla(verbose = TRUE)) and the Hessian
 *    stencil (INLA_DEBUG=opt_estimate_hessian) at full precision, the error
 *    lines numbered;
 *  - with HOOK_TRACE_FILE, HOOK_TRACE_FROM and HOOK_TRACE_TO, a binary dump
 *    of the inputs and outputs of ArmPL's dpotrf, dtrsm, dsyrk, dgemm, dgemv
 *    and dpotrs and of libamath's exp, while the number of error lines
 *    printed is in [FROM, TO) (one Newton iteration of one evaluation).
 *
 * The addresses below are those of the reference build (INLA 26.11.21,
 * macOS arm64): `nm` gives them for inla (GMRFLib_gsl_f's free call,
 * vector_bfgs3_iterate, interpolate) and the offsets of the libraries'
 * functions. Build with libamath linked, so that exp() binds to it, and a
 * `lib` link to the reference lib/ directory beside this directory:
 *
 *   cc -O1 -dynamiclib -undefined dynamic_lookup -o libtracehook.dylib \
 *       tracehook.c $INLA_LIB/libamath.dylib
 */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <stdarg.h>
#include <math.h>
#include <mach-o/dyld.h>

/* inla */
#define GSL_F_AFTER_FREE 0x10027fc4cUL	/* return address after free(x) in GMRFLib_gsl_f */
#define BFGS3_ITERATE_LO 0x100297f44UL	/* vector_bfgs3_iterate */
#define BFGS3_ITERATE_HI 0x100298f80UL
#define INTERPOLATE_LO 0x100297584UL	/* interpolate (bfgs3.c) */
#define INTERPOLATE_HI 0x1002979a4UL
/* libgsl.28.dylib */
#define GSL_QUADRATIC 0xc31ccUL
#define GSL_DDOT 0x6a38UL
/* libarmpl_lp64.dylib */
#define ARMPL_DPOTRF 0x225eb60UL
#define ARMPL_DTRSM 0x27cfea0UL
#define ARMPL_DSYRK 0x2669300UL
#define ARMPL_DGEMM 0x16de270UL
#define ARMPL_DGEMV 0x172c920UL
#define ARMPL_DPOTRS 0x3043c8UL
/* libamath.dylib */
#define AMATH_EXP 0x5360UL

typedef struct { size_t size; size_t stride; double *data; void *block; int owner; } gvec;
typedef int (*quad_t)(double, double, double, double *, double *);
typedef int (*ddot_t)(const gvec *, const gvec *, double *);
typedef void (*potrf_t)(const char *, const int *, double *, const int *, int *, size_t);
typedef void (*trsm_t)(const char *, const char *, const char *, const char *, const int *, const int *, const double *,
		       const double *, const int *, double *, const int *, size_t, size_t, size_t, size_t);
typedef void (*syrk_t)(const char *, const char *, const int *, const int *, const double *, const double *, const int *,
		       const double *, double *, const int *, size_t, size_t);
typedef void (*gemm_t)(const char *, const char *, const int *, const int *, const int *, const double *, const double *,
		       const int *, const double *, const int *, const double *, double *, const int *, size_t, size_t);
typedef void (*gemv_t)(const char *, const int *, const int *, const double *, const double *, const int *, const double *,
		       const int *, const double *, double *, const int *, size_t);
typedef void (*potrs_t)(const char *, const int *, const int *, const double *, const int *, double *, const int *, int *,
			size_t);
typedef double (*exp_t)(double);

static uintptr_t slide_inla = 0;
static quad_t o_quad;
static ddot_t o_ddot;
static potrf_t o_potrf;
static trsm_t o_trsm;
static syrk_t o_syrk;
static gemm_t o_gemm;
static gemv_t o_gemv;
static potrs_t o_potrs;
static exp_t o_exp;
static int inited = 0, initing = 0, found_inla = 0, nhyper = 0, depth = 0;
static long lines = 0, from = -1, to = -1;
static FILE *out = NULL;

static void init(void)
{
	if (inited || initing)
		return;
	initing = 1;
	for (uint32_t i = 0; i < _dyld_image_count(); i++) {
		const char *name = _dyld_get_image_name(i);
		size_t n = strlen(name);
		uintptr_t base = (uintptr_t) _dyld_get_image_header(i);

		if (n >= 5 && strcmp(name + n - 5, "/inla") == 0) {
			slide_inla = (uintptr_t) _dyld_get_image_vmaddr_slide(i);
			found_inla = 1;
		}
		if (strstr(name, "/libgsl.28.dylib")) {
			o_quad = (quad_t) (base + GSL_QUADRATIC);
			o_ddot = (ddot_t) (base + GSL_DDOT);
		}
		if (strstr(name, "/libarmpl_lp64.dylib")) {
			o_potrf = (potrf_t) (base + ARMPL_DPOTRF);
			o_trsm = (trsm_t) (base + ARMPL_DTRSM);
			o_syrk = (syrk_t) (base + ARMPL_DSYRK);
			o_gemm = (gemm_t) (base + ARMPL_DGEMM);
			o_gemv = (gemv_t) (base + ARMPL_DGEMV);
			o_potrs = (potrs_t) (base + ARMPL_DPOTRS);
		}
		if (strstr(name, "/libamath.dylib"))
			o_exp = (exp_t) (base + AMATH_EXP);
	}
	const char *e;
	nhyper = (e = getenv("HOOK_NHYPER")) ? atoi(e) : 0;
	from = (e = getenv("HOOK_TRACE_FROM")) ? atol(e) : -1;
	to = (e = getenv("HOOK_TRACE_TO")) ? atol(e) : -1;
	if ((e = getenv("HOOK_TRACE_FILE")))
		out = fopen(e, "wb");
	inited = 1;
	initing = 0;
}

static int active(void)
{
	return out && depth == 0 && lines >= from && lines < to;
}

static void wi(int v)
{
	fwrite(&v, sizeof v, 1, out);
}

static void wd(double v)
{
	fwrite(&v, sizeof v, 1, out);
}

static void wm(const double *A, int m, int n, int ld)
{
	for (int j = 0; j < n; j++)
		fwrite(A + (size_t) j * ld, sizeof(double), m, out);
}

static void h_free(void *p)
{
	init();
	uintptr_t ra = (uintptr_t) __builtin_return_address(0);
	if (found_inla && ra == GSL_F_AFTER_FREE + slide_inla && p && nhyper > 0) {
		uintptr_t fp = *(uintptr_t *) __builtin_frame_address(0);
		double *theta = (double *) p;
		fprintf(stderr, "LSF f %.17g", *(double *) (fp + 0x48));
		for (int i = 0; i < nhyper; i++)
			fprintf(stderr, " %.17g", theta[i]);
		fprintf(stderr, "\n");
	}
	free(p);
}

static int h_quad(double a, double b, double c, double *x0, double *x1)
{
	init();
	int n = o_quad(a, b, c, x0, x1);
	uintptr_t ra = (uintptr_t) __builtin_return_address(0) - slide_inla;
	if (ra >= INTERPOLATE_LO && ra < INTERPOLATE_HI)
		fprintf(stderr, "QUAD %a %a %a -> %d %a %a\n", a, b, c, n, n > 0 ? *x0 : 0.0, n > 1 ? *x1 : 0.0);
	return n;
}

static int h_ddot(const gvec *x, const gvec *y, double *r)
{
	init();
	int s = o_ddot(x, y, r);
	uintptr_t ra = (uintptr_t) __builtin_return_address(0) - slide_inla;
	if (ra >= BFGS3_ITERATE_LO && ra < BFGS3_ITERATE_HI)
		fprintf(stderr, "DDOT %lx %a\n", (unsigned long) (ra - BFGS3_ITERATE_LO), *r);
	return s;
}

/* Records: 0 error line, 1 dpotrf, 2 dtrsm, 3 dsyrk, 4 dgemm, 5 dgemv,
 * 6 dpotrs, 7 exp; inputs, then outputs, columns of ld. */
static void h_potrf(const char *uplo, const int *n, double *A, const int *lda, int *info, size_t l)
{
	init();
	int act = active();
	if (act) {
		wi(1); wi(*n); wm(A, *n, *n, *lda);
	}
	depth++;
	o_potrf(uplo, n, A, lda, info, l);
	depth--;
	if (act)
		wm(A, *n, *n, *lda);
}

static void h_trsm(const char *side, const char *uplo, const char *ta, const char *diag, const int *m, const int *n,
		   const double *alpha, const double *A, const int *lda, double *B, const int *ldb, size_t l1, size_t l2,
		   size_t l3, size_t l4)
{
	init();
	int act = active();
	int k = (*side == 'L' || *side == 'l') ? *m : *n;
	if (act) {
		wi(2); wi(side[0]); wi(uplo[0]); wi(ta[0]); wi(diag[0]); wi(*m); wi(*n); wd(*alpha);
		wm(A, k, k, *lda); wm(B, *m, *n, *ldb);
	}
	depth++;
	o_trsm(side, uplo, ta, diag, m, n, alpha, A, lda, B, ldb, l1, l2, l3, l4);
	depth--;
	if (act)
		wm(B, *m, *n, *ldb);
}

static void h_syrk(const char *uplo, const char *trans, const int *n, const int *k, const double *alpha, const double *A,
		   const int *lda, const double *beta, double *C, const int *ldc, size_t l1, size_t l2)
{
	init();
	int act = active();
	int tr = (*trans == 'N' || *trans == 'n');
	if (act) {
		wi(3); wi(uplo[0]); wi(trans[0]); wi(*n); wi(*k); wd(*alpha); wd(*beta);
		wm(A, tr ? *n : *k, tr ? *k : *n, *lda); wm(C, *n, *n, *ldc);
	}
	depth++;
	o_syrk(uplo, trans, n, k, alpha, A, lda, beta, C, ldc, l1, l2);
	depth--;
	if (act)
		wm(C, *n, *n, *ldc);
}

static void h_gemm(const char *ta, const char *tb, const int *m, const int *n, const int *k, const double *alpha,
		   const double *A, const int *lda, const double *B, const int *ldb, const double *beta, double *C,
		   const int *ldc, size_t l1, size_t l2)
{
	init();
	int act = active();
	int na = (*ta == 'N' || *ta == 'n'), nb = (*tb == 'N' || *tb == 'n');
	if (act) {
		wi(4); wi(ta[0]); wi(tb[0]); wi(*m); wi(*n); wi(*k); wd(*alpha); wd(*beta);
		wm(A, na ? *m : *k, na ? *k : *m, *lda); wm(B, nb ? *k : *n, nb ? *n : *k, *ldb); wm(C, *m, *n, *ldc);
	}
	depth++;
	o_gemm(ta, tb, m, n, k, alpha, A, lda, B, ldb, beta, C, ldc, l1, l2);
	depth--;
	if (act)
		wm(C, *m, *n, *ldc);
}

static void h_gemv(const char *ta, const int *m, const int *n, const double *alpha, const double *A, const int *lda,
		   const double *x, const int *incx, const double *beta, double *y, const int *incy, size_t l1)
{
	init();
	int act = active() && *incx == 1 && *incy == 1;
	int na = (*ta == 'N' || *ta == 'n');
	if (act) {
		wi(5); wi(ta[0]); wi(*m); wi(*n); wd(*alpha); wd(*beta);
		wm(A, *m, *n, *lda); wm(x, na ? *n : *m, 1, 1); wm(y, na ? *m : *n, 1, 1);
	}
	depth++;
	o_gemv(ta, m, n, alpha, A, lda, x, incx, beta, y, incy, l1);
	depth--;
	if (act)
		wm(y, na ? *m : *n, 1, 1);
}

static void h_potrs(const char *uplo, const int *n, const int *nrhs, const double *A, const int *lda, double *B,
		    const int *ldb, int *info, size_t l)
{
	init();
	int act = active();
	if (act) {
		wi(6); wi(*n); wi(*nrhs); wm(A, *n, *n, *lda); wm(B, *n, *nrhs, *ldb);
	}
	depth++;
	o_potrs(uplo, n, nrhs, A, lda, B, ldb, info, l);
	depth--;
	if (act)
		wm(B, *n, *nrhs, *ldb);
}

static double h_exp(double x)
{
	init();
	double y = o_exp(x);
	if (active()) {
		wi(7); wd(x); wd(y);
	}
	return y;
}

static int h_printf(const char *fmt, ...)
{
	va_list ap;
	va_start(ap, fmt);
	int r;
	if (fmt && strcmp(fmt, " %.4f") == 0) {
		r = fprintf(stdout, " %.17g", va_arg(ap, double));
	} else if (fmt && strcmp(fmt, "] idx=%d step=%.4f F1 = %.8f\n") == 0) {
		int idx = va_arg(ap, int);
		double step = va_arg(ap, double);
		double f = va_arg(ap, double);
		r = fprintf(stdout, "] idx=%d step=%.17g F1 = %.17g\n", idx, step, f);
	} else if (fmt && strcmp(fmt, "] idx=%d %d step=%.4f %.4f F2 = %.8f\n") == 0) {
		int i1 = va_arg(ap, int);
		int i2 = va_arg(ap, int);
		double s1 = va_arg(ap, double);
		double s2 = va_arg(ap, double);
		double f = va_arg(ap, double);
		r = fprintf(stdout, "] idx=%d %d step=%.17g %.17g F2 = %.17g\n", i1, i2, s1, s2, f);
	} else {
		r = vfprintf(stdout, fmt, ap);
	}
	va_end(ap);
	return r;
}

static int h_fprintf(FILE *fp, const char *fmt, ...)
{
	init();
	va_list ap;
	va_start(ap, fmt);
	int r;
	if (fmt && strcmp(fmt, "[%1d] iteration %d error %.4g\n") == 0) {
		int t = va_arg(ap, int);
		int it = va_arg(ap, int);
		double err = va_arg(ap, double);
		r = fprintf(fp, "[%1d] iteration %d error %.4g (%.17g) #%ld\n", t, it, err, err, lines + 1);
		lines++;
		if (out && lines >= from && lines < to) {
			wi(0); wi((int) lines); wd(err);
			fflush(out);
		}
	} else {
		r = vfprintf(fp, fmt, ap);
	}
	va_end(ap);
	return r;
}

int gsl_poly_solve_quadratic(double, double, double, double *, double *);
int gsl_blas_ddot(const void *, const void *, double *);
void dpotrf_(const char *, const int *, double *, const int *, int *, size_t);
void dtrsm_(const char *, const char *, const char *, const char *, const int *, const int *, const double *, const double *,
	    const int *, double *, const int *, size_t, size_t, size_t, size_t);
void dsyrk_(const char *, const char *, const int *, const int *, const double *, const double *, const int *, const double *,
	    double *, const int *, size_t, size_t);
void dgemm_(const char *, const char *, const int *, const int *, const int *, const double *, const double *, const int *,
	    const double *, const int *, const double *, double *, const int *, size_t, size_t);
void dgemv_(const char *, const int *, const int *, const double *, const double *, const int *, const double *, const int *,
	    const double *, double *, const int *, size_t);
void dpotrs_(const char *, const int *, const int *, const double *, const int *, double *, const int *, int *, size_t);

typedef struct {
	const void *replacement;
	const void *replacee;
} interpose_t;

__attribute__((used)) static const interpose_t interposers[] __attribute__((section("__DATA,__interpose"))) = {
	{(const void *) h_free, (const void *) free},
	{(const void *) h_quad, (const void *) gsl_poly_solve_quadratic},
	{(const void *) h_ddot, (const void *) gsl_blas_ddot},
	{(const void *) h_potrf, (const void *) dpotrf_},
	{(const void *) h_trsm, (const void *) dtrsm_},
	{(const void *) h_syrk, (const void *) dsyrk_},
	{(const void *) h_gemm, (const void *) dgemm_},
	{(const void *) h_gemv, (const void *) dgemv_},
	{(const void *) h_potrs, (const void *) dpotrs_},
	{(const void *) h_exp, (const void *) exp},
	{(const void *) h_printf, (const void *) printf},
	{(const void *) h_fprintf, (const void *) fprintf},
};
