/* Orderings of METIS_NodeND, called inside an inla program, for many graphs.
 *
 *   cc -O2 -dynamiclib -I$BUILD_ROOT/deps/include -o libmetisprobe.dylib metisprobe.c
 *   METISPROBE=<number of graphs> DYLD_INSERT_LIBRARIES=$PWD/libmetisprobe.dylib <bundle>/bin/inla
 *
 * Before inla's main(), generates the graphs (seeded, so the same in every
 * run), orders each with the METIS inside the program (both programs export
 * METIS_NodeND), with the options of GMRFLib's TAUCS reordering
 * (gmrflib/smtp-taucs.c), and prints one line per graph: its family and
 * size, and a hash of the permutation and its inverse; then a hash of all.
 * Two programs whose outputs agree order these graphs identically. The
 * families: 4- and 24-neighbour lattices (rw2d-like), bands with random
 * extra edges, k-nearest-neighbour graphs of random points, Erdős–Rényi
 * graphs, space-time Kronecker products, a predictor and a latent field with
 * dense fixed effects (METIS's pruning of dense rows), replicated blocks
 * (its compression of identical rows), and disconnected unions. */
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include "metis.h"

typedef int (*nodend_t)(idx_t *, idx_t *, idx_t *, idx_t *, idx_t *, idx_t *, idx_t *);

static uint64_t rng = 88172645463325252ULL;
static uint64_t next(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }
static int unif(int n) { return (int) (next() % (uint64_t) n); }
static double unif01(void) { return (next() >> 11) * 0x1.0p-53; }

/* Edge list -> symmetric CSR without self-loops or duplicates. */
typedef struct { int n, m, cap; int *a, *b; } edges_t;
static void add(edges_t *e, int i, int j)
{
	if (i == j) return;
	if (e->m == e->cap) {
		e->cap = e->cap ? 2 * e->cap : 1024;
		e->a = realloc(e->a, e->cap * sizeof(int));
		e->b = realloc(e->b, e->cap * sizeof(int));
	}
	e->a[e->m] = i; e->b[e->m] = j; e->m++;
}
static int cmpint(const void *x, const void *y) { int a = *(const int *) x, b = *(const int *) y; return (a > b) - (a < b); }
static void csr(edges_t *e, idx_t **xadj, idx_t **adj)
{
	int n = e->n;
	int *deg = calloc(n + 1, sizeof(int));
	for (int k = 0; k < e->m; k++) { deg[e->a[k]]++; deg[e->b[k]]++; }
	idx_t *x = calloc(n + 1, sizeof(idx_t));
	for (int i = 0; i < n; i++) x[i + 1] = x[i] + deg[i];
	idx_t *ad = malloc((x[n] + 1) * sizeof(idx_t));
	int *pos = malloc(n * sizeof(int));
	for (int i = 0; i < n; i++) pos[i] = x[i];
	for (int k = 0; k < e->m; k++) { ad[pos[e->a[k]]++] = e->b[k]; ad[pos[e->b[k]]++] = e->a[k]; }
	/* sort and deduplicate each row */
	idx_t *y = calloc(n + 1, sizeof(idx_t));
	int w = 0;
	for (int i = 0; i < n; i++) {
		qsort(ad + x[i], x[i + 1] - x[i], sizeof(idx_t), cmpint);
		for (int p = x[i]; p < x[i + 1]; p++)
			if (p == x[i] || ad[p] != ad[p - 1]) ad[w++] = ad[p];
		y[i + 1] = w;
	}
	free(deg); free(pos); free(x);
	*xadj = y; *adj = ad;
}

static void lattice(edges_t *e, int r, int c, int order)
{
	e->n = r * c;
	for (int i = 0; i < r; i++)
		for (int j = 0; j < c; j++)
			for (int di = -order; di <= order; di++)
				for (int dj = -order; dj <= order; dj++) {
					int ii = i + di, jj = j + dj;
					if ((di || dj) && ii >= 0 && jj >= 0 && ii < r && jj < c && abs(di) + abs(dj) <= order + (order > 1))
						add(e, i * c + j, ii * c + jj);
				}
}
static void band(edges_t *e, int off, int n, int width) { for (int i = 0; i < n; i++) for (int k = 1; k <= width && i + k < n; k++) add(e, off + i, off + i + k); }
static void knn(edges_t *e, int off, int n, int k)
{
	double *px = malloc(n * sizeof(double)), *py = malloc(n * sizeof(double));
	for (int i = 0; i < n; i++) { px[i] = unif01(); py[i] = unif01(); }
	/* grid buckets for the neighbour search */
	int g = 1; while (g * g * 4 < n) g++;
	int *head = malloc(g * g * sizeof(int)), *nxt = malloc(n * sizeof(int));
	for (int i = 0; i < g * g; i++) head[i] = -1;
	for (int i = 0; i < n; i++) { int b = (int) (px[i] * g) * g + (int) (py[i] * g); if (b >= g * g) b = g * g - 1; nxt[i] = head[b]; head[b] = i; }
	int *best = malloc(k * sizeof(int)); double *bd = malloc(k * sizeof(double));
	for (int i = 0; i < n; i++) {
		int nb = 0; int bx = (int) (px[i] * g), by = (int) (py[i] * g);
		for (int rad = 1; nb < k && rad <= g; rad++) {
			nb = 0;
			for (int a = bx - rad; a <= bx + rad; a++) for (int b = by - rad; b <= by + rad; b++) {
				if (a < 0 || b < 0 || a >= g || b >= g) continue;
				for (int j = head[a * g + b]; j >= 0; j = nxt[j]) {
					if (j == i) continue;
					double d = (px[i] - px[j]) * (px[i] - px[j]) + (py[i] - py[j]) * (py[i] - py[j]);
					if (nb < k) { best[nb] = j; bd[nb] = d; nb++; }
					else { int w = 0; for (int q = 1; q < k; q++) if (bd[q] > bd[w]) w = q; if (d < bd[w]) { best[w] = j; bd[w] = d; } }
				}
			}
		}
		for (int q = 0; q < nb; q++) add(e, off + i, off + best[q]);
	}
	free(px); free(py); free(head); free(nxt); free(best); free(bd);
}
static void erdos(edges_t *e, int off, int n, double avgdeg) { long m = (long) (avgdeg * n / 2); for (long k = 0; k < m; k++) add(e, off + unif(n), off + unif(n)); }

/* One graph of family f with about `size` vertices. */
static const char *make(edges_t *e, int f, int size)
{
	memset(e, 0, sizeof(*e));
	switch (f) {
	case 0: { int r = 2 + unif(1 + (int) (size / 40.0)), c = size / r + 1; lattice(e, r, c, 1); return "lattice4"; }
	case 1: { int r = 2 + unif(1 + (int) (size / 40.0)), c = size / r + 1; lattice(e, r, c, 2); return "lattice-rw2d"; }
	case 2: e->n = size; band(e, 0, size, 1 + unif(3)); erdos(e, 0, size, 0.05 * unif(4)); return "band";
	case 3: e->n = size; knn(e, 0, size, 3 + unif(6)); return "knn";
	case 4: e->n = size; erdos(e, 0, size, 1.5 + 8 * unif01()); return "erdos";
	case 5: { /* space-time: (I + A_t) (x) (I + A_s) */
		int t = 2 + unif(20), s = size / t + 2;
		edges_t sp; memset(&sp, 0, sizeof(sp)); sp.n = s; knn(&sp, 0, s, 3 + unif(4));
		e->n = s * t;
		for (int a = 0; a < t; a++) for (int b = 0; b < t; b++) {
			if (abs(a - b) > 1) continue;
			for (int i = 0; i < s; i++) if (a != b) add(e, a * s + i, b * s + i);
			for (int k = 0; k < sp.m; k++) add(e, a * s + sp.a[k], b * s + sp.b[k]);
		}
		free(sp.a); free(sp.b); return "spacetime";
	}
	case 6: { /* predictor + latent + dense fixed effects (pruning) */
		int nlat = size / 3 + 2, nobs = size - nlat - 3; if (nobs < 2) nobs = 2;
		int nfix = 1 + unif(3);
		e->n = nobs + nlat + nfix;
		band(e, nobs, nlat, 1);
		for (int i = 0; i < nobs; i++) {
			int na = 1 + unif(3);
			for (int q = 0; q < na; q++) add(e, i, nobs + unif(nlat));
			for (int q = 0; q < nfix; q++) add(e, i, nobs + nlat + q);
		}
		/* the fixed effects are dense among themselves and with the latent nodes they reach */
		for (int q = 0; q < nfix; q++) for (int p = q + 1; p < nfix; p++) add(e, nobs + nlat + q, nobs + nlat + p);
		return "latent-dense";
	}
	case 7: { /* replicated identical blocks (compression) */
		int nb = 2 + unif(6), bs = size / nb + 2;
		edges_t blk; memset(&blk, 0, sizeof(blk)); blk.n = bs; knn(&blk, 0, bs, 3 + unif(3));
		e->n = nb * bs;
		for (int r = 0; r < nb; r++) for (int k = 0; k < blk.m; k++) add(e, r * bs + blk.a[k], r * bs + blk.b[k]);
		/* replicates share a node set: copies of each vertex adjacent to the same neighbours */
		for (int r = 1; r < nb; r++) for (int k = 0; k < blk.m; k++) { add(e, blk.a[k], r * bs + blk.b[k]); add(e, r * bs + blk.a[k], blk.b[k]); }
		free(blk.a); free(blk.b); return "replicates";
	}
	default: { /* disconnected union */
		int parts = 2 + unif(4), off = 0; e->n = size + parts * 2;
		for (int p = 0; p < parts; p++) { int s = (size / parts) + 2; if (off + s > e->n) s = e->n - off; if (s < 2) break; knn(e, off, s, 3 + unif(4)); off += s; }
		return "components";
	}
	}
}

static uint64_t fnv(const idx_t *v, int n, uint64_t h)
{
	for (int i = 0; i < n; i++) { uint32_t x = (uint32_t) v[i]; for (int b = 0; b < 4; b++) { h ^= (x >> (8 * b)) & 0xff; h *= 1099511628211ULL; } }
	return h;
}

__attribute__((constructor)) static void probe(void)
{
	const char *spec = getenv("METISPROBE");
	if (!spec) return;
	nodend_t nodend = (nodend_t) dlsym(RTLD_MAIN_ONLY, "METIS_NodeND");
	if (!nodend) { fprintf(stderr, "metisprobe: no METIS_NodeND in the main program\n"); exit(2); }
	int ngraphs = atoi(spec);
	uint64_t all = 14695981039346656037ULL;
	for (int g = 0; g < ngraphs; g++) {
		int f = g % 9;
		int size = (g % 5 == 0) ? 5 + unif(150) : (g % 5 == 1) ? 150 + unif(1500) : (g % 5 == 2) ? 1500 + unif(8000) : (g % 5 == 3) ? 50 + unif(600) : 8000 + unif(22000);
		edges_t e;
		const char *name = make(&e, f, size);
		idx_t *xadj, *adj, n = e.n;
		csr(&e, &xadj, &adj);
		idx_t options[METIS_NOPTIONS];
		for (int i = 0; i < METIS_NOPTIONS; i++) options[i] = -1;
		options[METIS_OPTION_PTYPE] = METIS_PTYPE_KWAY;
		options[METIS_OPTION_CTYPE] = METIS_CTYPE_SHEM;
		options[METIS_OPTION_IPTYPE] = METIS_IPTYPE_NODE;
		options[METIS_OPTION_RTYPE] = METIS_RTYPE_SEP2SIDED;
		options[METIS_OPTION_NCUTS] = 4;
		options[METIS_OPTION_NSEPS] = 4;
		options[METIS_OPTION_NUMBERING] = 0;
		options[METIS_OPTION_SEED] = 2704;
		options[METIS_OPTION_MINCONN] = 1;
		options[METIS_OPTION_NO2HOP] = 0;
		options[METIS_OPTION_COMPRESS] = 1;
		options[METIS_OPTION_PFACTOR] = 200;
		idx_t *perm = malloc(n * sizeof(idx_t)), *iperm = malloc(n * sizeof(idx_t));
		int ret = nodend(&n, xadj, adj, NULL, options, perm, iperm);
		uint64_t h = ret == METIS_OK ? fnv(iperm, n, fnv(perm, n, 14695981039346656037ULL)) : 0;
		all = fnv((idx_t *) &h, 2, all);
		printf("%d %s n=%d nnz=%d ret=%d %016llx\n", g, name, (int) n, (int) xadj[n], ret, (unsigned long long) h);
		free(perm); free(iperm); free(xadj); free(adj); free(e.a); free(e.b);
	}
	printf("all %016llx\n", (unsigned long long) all);
	fflush(stdout);
	_exit(0);
}
