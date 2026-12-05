/*
 * The proper CAR model of Gómez-Rubio (2020, ch. 11) for R-INLA's cgeneric
 * (inla.cgeneric.define), for the R vignette of 76_user_latent_models:
 *
 *     Q = tau (I - rho W),
 *
 * with W the neighbours' adjacency matrix divided by its largest eigenvalue,
 * theta = (log tau, logit rho), tau ~ Gamma(1, 5e-5) and rho ~ Uniform(0, 1).
 *
 * The data are n and the sparse matrix G = I + W, its upper triangle
 * (i <= j, 0-based) row by row: the graph of Q and, off the diagonal, the
 * entries of W. The log normalising constant is left to R-INLA.
 *
 * Compiled at render time with R CMD SHLIB against R-INLA's cgeneric.h.
 */
#include <math.h>
#include <stdlib.h>

#include "cgeneric.h"

double *inla_cgeneric_car(inla_cgeneric_cmd_tp cmd, double *theta, inla_cgeneric_data_tp *data)
{
	double *ret = NULL;
	int n = data->ints[0]->ints[0];
	inla_cgeneric_smat_tp *G = data->smats[0];
	int m = G->n;
	double tau = theta ? exp(theta[0]) : NAN;
	double rho = theta ? 1.0 / (1.0 + exp(-theta[1])) : NAN;

	switch (cmd) {
	case INLA_CGENERIC_GRAPH:
		/* n, the number of entries i <= j, their rows, their columns */
		ret = malloc((2 + 2 * m) * sizeof(double));
		ret[0] = n;
		ret[1] = m;
		for (int k = 0; k < m; k++) {
			ret[2 + k] = G->i[k];
			ret[2 + m + k] = G->j[k];
		}
		break;

	case INLA_CGENERIC_Q:
		/* -1, the number of entries, their values in the graph's order */
		ret = malloc((2 + m) * sizeof(double));
		ret[0] = -1;
		ret[1] = m;
		for (int k = 0; k < m; k++) {
			ret[2 + k] = G->i[k] == G->j[k] ? tau : -tau * rho * G->x[k];
		}
		break;

	case INLA_CGENERIC_MU:
		/* a zero mean */
		ret = malloc(sizeof(double));
		ret[0] = 0;
		break;

	case INLA_CGENERIC_INITIAL:
		/* the number of hyperparameters, then their initial values */
		ret = malloc(3 * sizeof(double));
		ret[0] = 2;
		ret[1] = 0.0;
		ret[2] = 0.0;
		break;

	case INLA_CGENERIC_LOG_PRIOR:
		/* the log densities of log tau and logit rho */
		ret = malloc(sizeof(double));
		ret[0] = log(5e-5) - 5e-5 * tau + theta[0] + log(rho) + log(1.0 - rho);
		break;

	case INLA_CGENERIC_LOG_NORM_CONST:
	case INLA_CGENERIC_VOID:
	case INLA_CGENERIC_QUIT:
	default:
		break;
	}

	return ret;
}
