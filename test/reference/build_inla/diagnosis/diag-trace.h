/* Diagnosis traces (not part of R-INLA): with INLA_DIAG_TRACE=<file>, every
 * evaluation of log pi(theta | y) in the optimiser, its parts, and the Newton
 * iterations are appended to <file> in hex floats. Only values already
 * computed are written, by out-of-line functions, so the arithmetic is
 * unchanged. */
#ifndef DIAG_TRACE_H
#define DIAG_TRACE_H
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

static FILE *diag_trace_fp(void) __attribute__((noinline, unused));
static FILE *diag_trace_fp(void)
{
	static FILE *fp = NULL;
	static int init = 0;
	if (!init) {
		char *e = getenv("INLA_DIAG_TRACE");
		fp = (e && *e) ? fopen(e, "a") : NULL;
		init = 1;
	}
	return fp;
}

static uint64_t diag_hash(const double *v, int n) __attribute__((noinline, unused));
static uint64_t diag_hash(const double *v, int n)
{
	uint64_t h = 14695981039346656037ULL;
	for (int i = 0; i < n; i++) {
		uint64_t x;
		memcpy(&x, v + i, 8);
		for (int b = 0; b < 8; b++) {
			h ^= (x >> (8 * b)) & 0xff;
			h *= 1099511628211ULL;
		}
	}
	return h;
}

static void diag_newton(int iter, double err) __attribute__((noinline, unused));
static void diag_newton(int iter, double err)
{
	FILE *fp = diag_trace_fp();
	if (fp) {
		fprintf(fp, "NEWTON %d %a\n", iter, err);
		fflush(fp);
	}
}

static void diag_mh(const char *tag, double A, double sub, double logdens, const double *mode, int n) __attribute__((noinline, unused));
static void diag_mh(const char *tag, double A, double sub, double logdens, const double *mode, int n)
{
	FILE *fp = diag_trace_fp();
	if (fp) {
		fprintf(fp, "%s A %a sub %a logdens %a mode %016llx n %d\n", tag, A, sub, logdens, (unsigned long long) diag_hash(mode, n), n);
		fflush(fp);
	}
}

static void diag_eval(const double *x, int nhyper, double f, double con, double extra) __attribute__((noinline, unused));
static void diag_eval(const double *x, int nhyper, double f, double con, double extra)
{
	FILE *fp = diag_trace_fp();
	if (fp) {
		fprintf(fp, "EVAL f %a con %a extra %a theta", f, con, extra);
		for (int i = 0; i < nhyper; i++)
			fprintf(fp, " %a", x[i]);
		fprintf(fp, "\n");
		fflush(fp);
	}
}
static void diag_x0(const double *x, int n) __attribute__((noinline, unused));
static void diag_x0(const double *x, int n)
{
	FILE *fp = diag_trace_fp();
	if (fp) {
		fprintf(fp, "X0 %016llx n %d", (unsigned long long) diag_hash(x, n), n);
		for (int i = 0; i < (n < 4 ? n : 4); i++)
			fprintf(fp, " %a", x[i]);
		fprintf(fp, "\n");
		fflush(fp);
	}
}
#endif
