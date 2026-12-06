/*
 * R-INLA's negative binomial likelihood (nbinomial) re-expressed for
 * R-INLA's cloglike (inla.cloglike.define), for the R vignette of
 * 77_custom_likelihood:
 *
 *     P(Y = y) = Gamma(y + n) / (Gamma(n) y!) (n / (n + mu))^n (mu / (n + mu))^y,
 *
 * with log(mu) = eta and theta = log(n), the log size, starting at log(10)
 * as R-INLA's nbinomial does, with a N(0, precision 0.1) prior.
 *
 * Compiled at render time with R CMD SHLIB against R-INLA's cgeneric.h.
 */
#include <math.h>
#include <stdlib.h>

#include "cgeneric.h"

static double nb_logpmf(double y, double eta, double size)
{
	double log_sum = log(size + exp(eta));
	return lgamma(y + size) - lgamma(size) - lgamma(y + 1.0) + size * (log(size) - log_sum)
		+ y * (eta - log_sum);
}

double *inla_cloglike_nbinomial(inla_cloglike_cmd_tp cmd, double *theta,
				inla_cgeneric_data_tp *data, int ny, double *y, int nx, double *x,
				double *result)
{
	double *ret = NULL;
	double size = theta ? exp(theta[0]) : NAN;

	switch (cmd) {
	case INLA_CLOGLIKE_INITIAL:
		/* the number of hyperparameters, then their initial values */
		ret = malloc(2 * sizeof(double));
		ret[0] = 1;
		ret[1] = log(10.0);
		break;

	case INLA_CLOGLIKE_LOG_PRIOR:
		/* a N(0, precision 0.1) prior on log(size) */
		ret = malloc(sizeof(double));
		ret[0] = 0.5 * log(0.1 / (2.0 * M_PI)) - 0.05 * theta[0] * theta[0];
		break;

	case INLA_CLOGLIKE_LOGLIKE:
		/* log P(Y = y[0]) at each linear predictor x[i] */
		for (int i = 0; i < nx; i++) {
			result[i] = nb_logpmf(y[0], x[i], size);
		}
		break;

	case INLA_CLOGLIKE_CDF:
		/* P(Y <= y[0]), for PIT values */
		for (int i = 0; i < nx; i++) {
			double p = 0.0;
			for (int k = 0; k <= (int) y[0]; k++) {
				p += exp(nb_logpmf(k, x[i], size));
			}
			result[i] = p;
		}
		break;

	case INLA_CLOGLIKE_QUIT:
		break;
	}
	return ret;
}
