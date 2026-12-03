## R-INLA's sparse-matrix tools on TAUCS (inla.setOption(smtp = "taucs"),
## constant clock): inla.qinv, inla.qsolve, inla.qsample (the log-densities
## of given samples and the constrained mean), inla.qreordering and
## inla.scale.model (with inla.scale.model.internal's variances).
##
## Q is a 5 x 8 lattice with four neighbours and three long-range edges,
## values multiples of 1/8 (exact in binary): Q[i, j] = -(1 + (i + j) %% 3)/4
## for neighbours, the diagonal the row's absolute off-diagonal sum plus 1/8.
## The constraints: a row of ones, a row 2((i %% 3) - 1) (scaled by GMRFLib to
## a largest entry of one) and ones on nodes 5 to 12.
source(file.path("test", "reference", "R", "golden_io.R"))
suppressPackageStartupMessages(library(Matrix))
inla.setOption(num.threads = "1:1", smtp = "taucs", safe = FALSE)

nr <- 5; nc <- 8; n <- nr * nc
node <- function(r, c) (c - 1) * nr + r
pairs <- rbind(
    do.call(rbind, lapply(1:nc, function(c) cbind(node(1:(nr - 1), c), node(2:nr, c)))),
    do.call(rbind, lapply(1:(nc - 1), function(c) cbind(node(1:nr, c), node(1:nr, c + 1)))),
    cbind(c(1, 7, 3), c(33, 40, 26)))
off <- -(1 + (pairs[, 1] + pairs[, 2]) %% 3) / 4
Q <- sparseMatrix(i = pairs[, 1], j = pairs[, 2], x = off, dims = c(n, n), symmetric = TRUE)
diag(Q) <- rowSums(abs(Q)) + 1 / 8
Q <- inla.as.sparse(Q)

A <- rbind(rep(1, n), 2 * ((seq_len(n) %% 3) - 1), as.numeric(seq_len(n) %in% 5:12))
e <- c(0, 1, -0.5)
constr <- function(k) list(A = A[seq_len(k), , drop = FALSE], e = e[seq_len(k)])

B1 <- matrix(((seq_len(n) * 5) %% 9 - 4) / 4, n, 1)
B3 <- outer(seq_len(n), 1:3, function(i, k) ((i * k) %% 7 - 3) / 4)
X <- outer(seq_len(n), 1:3, function(i, k) ((i * (k + 2)) %% 11 - 5) / 8)
b <- ((seq_len(n) * 3) %% 5 - 2) / 2
mu <- ((seq_len(n) * 7) %% 13 - 6) / 4

triplets <- function(S) golden_sparse(S)
sample_out <- function(s) list(logdens = golden_vec(s$logdens), mean = golden_vec(s$mean))

qinv <- list(
    none = triplets(inla.qinv(Q)),
    identity = triplets(inla.qinv(Q, reordering = "identity")),
    constr = lapply(1:3, function(k) triplets(inla.qinv(Q, constr = constr(k)))))

qsolve <- list()
for (r in c("auto", "metis", "identity", "reverseidentity")) {
    for (m in c("solve", "forward", "backward")) {
        qsolve[[paste(r, m, "1", sep = "_")]] <- golden_matrix(inla.qsolve(Q, B1, reordering = r, method = m))
        qsolve[[paste(r, m, "3", sep = "_")]] <- golden_matrix(inla.qsolve(Q, B3, reordering = r, method = m))
    }
}

qreordering <- lapply(c(auto = "auto", metis = "metis", identity = "identity", reverseidentity = "reverseidentity"),
                      function(r) {
                          o <- inla.qreordering(Q, reordering = r)
                          list(name = o$name, code = o$code, reordering = o$reordering, ireordering = o$ireordering)
                      })

qsample <- list(
    plain = sample_out(inla.qsample(Q = Q, sample = X)),
    b = sample_out(inla.qsample(Q = Q, sample = X, b = b)),
    mu = sample_out(inla.qsample(Q = Q, sample = X, mu = mu)),
    b_mu = sample_out(inla.qsample(Q = Q, sample = X, b = b, mu = mu)),
    constr = lapply(1:3, function(k) sample_out(inla.qsample(Q = Q, sample = X, b = b, mu = mu, constr = constr(k)))))

## inla.scale.model: a Laplacian with a path (1-6), a cycle (7-12), an isolated
## node (13) and a star (14-20) under one sum-to-zero row (applied to each
## component); a second-order random walk with its two constraints; a proper
## matrix with two components and no constraints; and the Laplacian with a
## second constraint row on nodes 1-3 of the path only (zero on the other
## components, where it is dropped).
laplacian <- function(n, edges) {
    W <- sparseMatrix(i = edges[, 1], j = edges[, 2], x = 1, dims = c(n, n), symmetric = TRUE)
    W <- as(W, "generalMatrix")
    inla.as.sparse(Diagonal(n, rowSums(W)) - W)
}
edges <- rbind(cbind(1:5, 2:6), cbind(7:11, 8:12), c(7, 12), cbind(14, 15:20))
L <- laplacian(20, edges)
m <- 15
D2 <- diff(diag(m), differences = 2)
R2 <- inla.as.sparse(t(D2) %*% D2)
P <- inla.as.sparse(Q[1:12, 1:12])
P[7:12, 1:6] <- 0; P[1:6, 7:12] <- 0
P <- inla.as.sparse(drop0(P))

scaled <- function(Q, constr = NULL) {
    s <- INLA::inla.scale.model.internal(Q, constr = constr)
    list(Q = triplets(s$Q), var = golden_vec(s$var))
}
scale_model <- list(
    laplacian = scaled(L, list(A = matrix(1, 1, 20), e = 0)),
    rw2 = scaled(R2, list(A = rbind(rep(1, m), seq_len(m)), e = c(0, 0))),
    proper = scaled(P),
    partial = scaled(L, list(A = rbind(rep(1, 20), as.numeric(1:20 <= 3)), e = c(0, 0))))

write_golden("qtools",
             inputs = list(Q = triplets(Q), A = golden_matrix(A), e = e, B1 = golden_matrix(B1), B3 = golden_matrix(B3),
                           X = golden_matrix(X), b = b, mu = mu, laplacian = triplets(L), rw2 = triplets(R2),
                           proper = triplets(P)),
             output = list(qinv = qinv, qsolve = qsolve, qreordering = qreordering, qsample = qsample,
                           scale_model = scale_model),
             description = "inla.qinv, inla.qsolve, inla.qsample (given samples), inla.qreordering, inla.scale.model on TAUCS")
