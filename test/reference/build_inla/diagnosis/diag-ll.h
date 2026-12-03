/* Diagnosis traces (not part of R-INLA): with INLA_DIAG_LL_IDX=<idx> and
 * INLA_DIAG_TRACE=<file>, the abscissae and log-likelihood values of every
 * call of an instrumented likelihood for observation idx (0-based), in hex. */
#ifndef DIAG_LL_H
#define DIAG_LL_H
#include <stdio.h>
#include <stdlib.h>
static void diag_ll(const char *fam, int idx, const double *x, const double *logll, int m, double p1, double p2) __attribute__((noinline, unused));
static void diag_ll(const char *fam, int idx, const double *x, const double *logll, int m, double p1, double p2)
{
	static FILE *fp = NULL;
	static int init = 0, want = -1;
	if (!init) {
		char *e = getenv("INLA_DIAG_TRACE"), *i = getenv("INLA_DIAG_LL_IDX");
		fp = (e && *e && i && *i) ? fopen(e, "a") : NULL;
		want = (i && *i) ? atoi(i) : -1;
		init = 1;
	}
	if (fp && idx == want && m > 0) {
		fprintf(fp, "LL %s %d %d p %a %a x", fam, idx, m, p1, p2);
		for (int i = 0; i < m; i++)
			fprintf(fp, " %a", x[i]);
		fprintf(fp, " ll");
		for (int i = 0; i < m; i++)
			fprintf(fp, " %a", logll[i]);
		fprintf(fp, "\n");
		fflush(fp);
	}
}
#endif
