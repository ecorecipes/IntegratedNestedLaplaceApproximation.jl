/*
 * The Conway-Maxwell-Poisson (COM-Poisson) likelihood for R-INLA's cloglike
 * (inla.cloglike.define), for the R vignette of 77_custom_likelihood:
 *
 *     P(Y = y) = (mu^y / y!)^nu / Z(mu, nu),   Z(mu, nu) = sum_j (mu^j / j!)^nu,
 *
 * with log(mu) = eta, the linear predictor, and theta = log(nu): nu < 1 for
 * overdispersed counts, nu > 1 for underdispersed ones, nu = 1 the Poisson.
 * R-INLA passes eta itself (cloglike has the identity link), so the log link
 * is applied here, and the hyperparameter's prior is computed here too.
 *
 * Compiled at render time with R CMD SHLIB against R-INLA's cgeneric.h.
 */
#include <math.h>
#include <stdlib.h>

#include "cgeneric.h"

/*
 * log Z(mu, nu): the terms nu (j log(mu) - log j!) rise until j is about mu
 * and then fall faster than geometrically; they are summed relative to the
 * largest until they are below exp(-40) of it.
 */
static double com_log_normaliser(double log_mu, double nu)
{
	int jmax = 0;
	while (log(jmax + 1.0) < log_mu) {
		jmax++;
	}
	double tmax = nu * (jmax * log_mu - lgamma(jmax + 1.0));
	double sum = 0.0;
	for (int k = 0;; k++) {
		double t = nu * (k * log_mu - lgamma(k + 1.0)) - tmax;
		sum += exp(t);
		if (k > jmax && t < -40.0) {
			break;
		}
	}
	return tmax + log(sum);
}

static double com_logpmf(double y, double log_mu, double nu, double log_z)
{
	return nu * (y * log_mu - lgamma(y + 1.0)) - log_z;
}

double *inla_cloglike_compoisson(inla_cloglike_cmd_tp cmd, double *theta,
				 inla_cgeneric_data_tp *data, int ny, double *y, int nx, double *x,
				 double *result)
{
	double *ret = NULL;
	double nu = theta ? exp(theta[0]) : NAN;

	switch (cmd) {
	case INLA_CLOGLIKE_INITIAL:
		/* the number of hyperparameters, then their initial values */
		ret = malloc(2 * sizeof(double));
		ret[0] = 1;
		ret[1] = 0.0;
		break;

	case INLA_CLOGLIKE_LOG_PRIOR:
		/* a N(0, 1) prior on log(nu) */
		ret = malloc(sizeof(double));
		ret[0] = -0.91893853320467274178 - 0.5 * theta[0] * theta[0];
		break;

	case INLA_CLOGLIKE_LOGLIKE:
		/* log P(Y = y[0]) at each linear predictor x[i] */
		for (int i = 0; i < nx; i++) {
			result[i] = com_logpmf(y[0], x[i], nu, com_log_normaliser(x[i], nu));
		}
		break;

	case INLA_CLOGLIKE_CDF:
		/* P(Y <= y[0]), for PIT values */
		for (int i = 0; i < nx; i++) {
			double log_z = com_log_normaliser(x[i], nu), p = 0.0;
			for (int k = 0; k <= (int) y[0]; k++) {
				p += exp(com_logpmf(k, x[i], nu, log_z));
			}
			result[i] = p;
		}
		break;

	case INLA_CLOGLIKE_QUIT:
		break;
	}
	return ret;
}
