# control.compute's graph and q: the graph of the latent field's posterior
# precision, R-INLA's preopt graph (pre-opt.c: the terms' graphs and the
# likelihood's AᵀA joined).

"""
    latent_graph(fit)
    latent_graph(model)

The graph of the latent field's posterior precision, as a symmetric
`SparseMatrixCSC{Bool}` adjacency matrix without its diagonal: the nodes of
the [`LatentGaussianModel`](@ref) (the terms', then the fixed effects', as
R-INLA numbers them in compact mode) are neighbours if a term's prior
precision links them, or if a row of the predictor takes both (every row of
`A`, those without a response included, or of `pA A` with a predictor matrix
`pA`). It is R-INLA's `control.compute = list(graph = TRUE)`, the fit's
`graph` (its neighbours `nbs[i]` are `findall(latent_graph(fit)[:, i])`);
`control.compute = list(q = TRUE)` draws its pattern with the diagonal as an
image.
"""
latent_graph(fit::INLAResult) = latent_graph(fit.compiled.model)

function latent_graph(m::LatentGaussianModel)
    s = m.structure
    P = s.pattern
    N = size(P, 1)
    column = zeros(Int, nnz(P))
    for j in 1:N, p in nzrange(P, j)
        column[p] = j
    end
    I, J = Int[], Int[]
    for positions in s.term_positions, p in positions
        push!(I, rowvals(P)[p])
        push!(J, column[p])
    end
    rows = m.n_apredictor > 0 ? (1:m.n_apredictor) : axes(m.A, 1)
    At = sparse(m.A[rows, :]')
    for r in axes(At, 2)
        nodes = [rowvals(At)[p] for p in nzrange(At, r) if !iszero(nonzeros(At)[p])]
        for j in nodes, k in nodes
            push!(I, j)
            push!(J, k)
        end
    end
    keep = I .!= J
    return sparse(I[keep], J[keep], trues(count(keep)), N, N, |)
end
