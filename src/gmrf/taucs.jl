# A port of the sparse Cholesky factorisation R-INLA uses under
# smtp = "taucs": TAUCS's supernodal multifrontal LLᵀ (taucs_sn_llt.c, TAUCS
# 2.2 as bundled with GMRFLib), driven as GMRFLib does (smtp-taucs.c), and
# GMRFLib's own solves and log-determinant on the factor in compressed
# column storage. Every floating-point operation is done in R-INLA's order,
# with the dense kernels of the arm64 build (ArmPL, see armpl_kernels.jl), so
# that the factor agrees with R-INLA's bit for bit.

# A factorisation's working storage: the frontal matrices by supernode, each
# matrix that a factorisation has finished with kept by its size for the next
# (so that factorisations with one analysis allocate their fronts once), and
# the positions of a front's rows.
struct TaucsWorkspace
    fronts::Vector{Union{Nothing, Matrix{Float64}}}
    free::Dict{Int, Vector{Matrix{Float64}}}
    position::Vector{Int}
end
TaucsWorkspace(n::Int, nsn::Int) =
    TaucsWorkspace(Vector{Union{Nothing, Matrix{Float64}}}(nothing, nsn + 1), Dict{Int, Vector{Matrix{Float64}}}(),
                   zeros(Int, n))

# The workspaces of an analysis, one for each factorisation that runs at the
# same time (as the latent marginals' threads do).
struct TaucsWorkspaces
    idle::Vector{TaucsWorkspace}
    lock::ReentrantLock
end
TaucsWorkspaces() = TaucsWorkspaces(TaucsWorkspace[], ReentrantLock())

"""
    TaucsSymbolic(Q, remap)

The symbolic factorisation of the symmetric matrix `Q` (its upper triangle,
stored entries define the graph) in the ordering `remap` (`remap[i]` is the
position of node `i`, GMRFLib's remap): TAUCS's elimination tree,
supernodes and the pattern of the factor, as `taucs_ccs_factor_llt_symbolic`
and `my_taucs_dsupernodal_factor_to_ccs` compute them.
"""
struct TaucsSymbolic
    n::Int
    remap::Vector{Int}
    # The permuted lower triangle PQPᵀ in TAUCS's storage, and for each of its
    # entries the index of the value in nonzeros(Q).
    Acolptr::Vector{Int}
    Arowind::Vector{Int}
    Asource::Vector{Int}
    # Supernodes in TAUCS's numbering (postorder); the columns of supernode s
    # are struct[s][1:size[s]], the rows below them struct[s][size[s]+1:end].
    sn_size::Vector{Int}
    sn_struct::Vector{Vector{Int}}
    # The supernodal tree: children of s (s = nsn + 1 is the root) as a list
    # starting at first_child[s] and continued by next_child, 0 ending it.
    sn_first_child::Vector{Int}
    sn_next_child::Vector{Int}
    # The order in which supernodes are factorised and their parents.
    sn_order::Vector{Int}
    sn_parent::Vector{Int}
    # The factor in compressed columns: each column's diagonal first, then the
    # rows of its supernode, in TAUCS's order (not sorted).
    Lcolptr::Vector{Int}
    Lrowind::Vector{Int}
    # The factorisations' frontal matrices, kept for the next (taucs_factor).
    workspaces::TaucsWorkspaces
end

nsupernodes(S::TaucsSymbolic) = length(S.sn_size)

# GMRFLib's lower-triangular storage of Q before the reordering
# (GMRFLib_build_sparse_matrix_TAUCS): column i holds Q[i, i], then Q[i, j]
# for the neighbours j > i in increasing order. Returns, per column, the rows
# and the indices of the values in nonzeros(Q), whose upper triangle is read.
function gmrflib_lower_columns(Q::SparseMatrixCSC)
    n = size(Q, 1)
    rows = [Int[] for _ in 1:n]
    source = [Int[] for _ in 1:n]
    rv = rowvals(Q)
    for j in 1:n, k in nzrange(Q, j)
        i = rv[k]
        i <= j || continue
        push!(rows[i], j)
        push!(source[i], k)
    end
    for i in 1:n
        isempty(rows[i]) || rows[i][1] == i || error("Q[$i, $i] is not stored")
        issorted(rows[i]) || error("the rows of Q must be sorted")
    end
    return rows, source
end

function TaucsSymbolic(Q::SparseMatrixCSC, remap::AbstractVector{<:Integer})
    n = size(Q, 1)
    rows, source = gmrflib_lower_columns(Q)
    # taucs_ccs_permute_symmetrically_NEW: entry (i, j) of old column j goes to
    # column min(remap[i], remap[j]), appended in the order of the old columns.
    len = zeros(Int, n)
    for j in 1:n, i in rows[j]
        len[min(remap[i], remap[j])] += 1
    end
    Acolptr = cumsum([1; len])
    next = Acolptr[1:n]
    Arowind = Vector{Int}(undef, Acolptr[end] - 1)
    Asource = similar(Arowind)
    for j in 1:n
        for (i, k) in zip(rows[j], source[j])
            a, b = remap[i], remap[j]
            c = min(a, b)
            Arowind[next[c]] = max(a, b)
            Asource[next[c]] = k
            next[c] += 1
        end
    end
    parent = taucs_etree(n, Acolptr, Arowind)
    sn_size, sn_struct, first_child, next_child = taucs_supernodes(n, Acolptr, Arowind, parent)
    order, sn_parent = supernode_postorder(first_child, next_child)
    Lcolptr, Lrowind = factor_pattern(n, sn_size, sn_struct)
    return TaucsSymbolic(n, collect(Int, remap), Acolptr, Arowind, Asource, sn_size, sn_struct, first_child,
                         next_child, order, sn_parent, Lcolptr, Lrowind, TaucsWorkspaces())
end

# taucs_ccs_etree: the elimination tree of the lower-triangular A by Liu's
# algorithm with path compression; parent n + 1 marks a root.
function taucs_etree(n::Int, Acolptr::Vector{Int}, Arowind::Vector{Int})
    # the rows of A: for each i, the columns j < i with A[i, j] stored
    count = zeros(Int, n)
    for j in 1:n, p in Acolptr[j]:(Acolptr[j + 1] - 1)
        i = Arowind[p]
        j < i && (count[i] += 1)
    end
    rowptr = cumsum([1; count])
    fill = rowptr[1:n]
    colind = Vector{Int}(undef, rowptr[end] - 1)
    for j in 1:n, p in Acolptr[j]:(Acolptr[j + 1] - 1)
        i = Arowind[p]
        i == j && continue
        colind[fill[i]] = j
        fill[i] += 1
    end
    uf = collect(1:n)
    function find(i)
        root = i
        while uf[root] != root
            root = uf[root]
        end
        while uf[i] != root
            uf[i], i = root, uf[i]
        end
        return root
    end
    realroot = collect(1:n)
    parent = fill!(Vector{Int}(undef, n), n + 1)
    for i in 1:n
        vroot = i
        for p in rowptr[i]:(rowptr[i + 1] - 1)
            u = find(colind[p])
            t = realroot[u]
            if parent[t] == n + 1 && t != i
                parent[t] = i
                # uf_union(vroot, u): the root of vroot's set joins u's
                uf[find(vroot)] = find(u)
                vroot = find(u)
                realroot[vroot] = i
            end
        end
    end
    return parent
end

# recursive_symbolic_elimination (TAUCS), without recursion: fundamental
# supernodes in postorder of the elimination tree (children in increasing
# order), each a column merged into its only child's supernode when its
# rows in A are all in that supernode's structure.
function taucs_supernodes(n::Int, Acolptr::Vector{Int}, Arowind::Vector{Int}, parent::Vector{Int})
    first_child = zeros(Int, n + 1)
    next_child = zeros(Int, n + 1)
    for j in n:-1:1
        p = parent[j]
        next_child[j] = first_child[p]
        first_child[p] = j
    end
    sn_size = Int[]
    sn_up = Int[]
    sn_struct = Vector{Int}[]
    sn_first_child = zeros(Int, n + 1)
    sn_next_child = zeros(Int, n + 1)
    column_sn = zeros(Int, n)
    map = zeros(Int, n)                       # 0 for TAUCS's -1
    rowind = Vector{Int}(undef, n)
    # postorder traversal of the elimination tree from the virtual root n + 1
    stack = [(n + 1, first_child[n + 1])]
    while !isempty(stack)
        j, c = stack[end]
        if c != 0
            stack[end] = (j, next_child[c])
            push!(stack, (c, first_child[c]))
            continue
        end
        pop!(stack)
        merged = false
        if j <= n && first_child[j] != 0 && next_child[first_child[j]] == 0
            c = first_child[j]
            merged = all(p -> map[Arowind[p]] == c, Acolptr[j]:(Acolptr[j + 1] - 1))
        end
        if merged
            c = first_child[j]
            s = column_sn[c]
            column_sn[j] = s
            st = sn_struct[s]
            k = findfirst(==(j), view(st, (sn_size[s] + 1):sn_up[s]))
            k === nothing && error("TAUCS symbolic elimination: column $j not in its child's structure")
            k += sn_size[s]
            st[k] = st[sn_size[s] + 1]
            st[sn_size[s] + 1] = j
            for p in (sn_size[s] + 1):sn_up[s]
                map[st[p]] = j
            end
            sn_size[s] += 1
            continue
        end
        nnz = 0
        if j <= n
            nnz = 1
            rowind[1] = j
            map[j] = j
            c = first_child[j]
            while c != 0
                s = column_sn[c]
                st = sn_struct[s]
                for p in (sn_size[s] + 1):sn_up[s]
                    i = st[p]
                    if i > j && map[i] != j
                        map[i] = j
                        nnz += 1
                        rowind[nnz] = i
                    end
                end
                c = next_child[c]
            end
            for p in Acolptr[j]:(Acolptr[j + 1] - 1)
                i = Arowind[p]
                if map[i] != j
                    map[i] = j
                    nnz += 1
                    rowind[nnz] = i
                end
            end
        end
        # the children's supernodes, the first child's last in the list
        snew = length(sn_size) + 1
        c = first_child[j]
        while c != 0
            s = column_sn[c]
            if c == first_child[j]
                sn_first_child[snew] = s
            else
                sn_next_child[s] = sn_first_child[snew]
                sn_first_child[snew] = s
            end
            c = next_child[c]
        end
        if j <= n
            column_sn[j] = snew
            push!(sn_size, 1)
            push!(sn_up, nnz)
            push!(sn_struct, rowind[1:nnz])
        end
    end
    nsn = length(sn_size)
    # the root's children were recorded at index nsn + 1
    resize!(sn_first_child, nsn + 1)
    resize!(sn_next_child, nsn + 1)
    return sn_size, sn_struct, sn_first_child, sn_next_child
end

# The order of recursive_multifrontal_supernodal_factor_llt: a postorder of
# the supernodal tree with children in list order; and each supernode's
# parent (nsn + 1 for the root's children).
function supernode_postorder(first_child::Vector{Int}, next_child::Vector{Int})
    nsn = length(first_child) - 1
    order = Int[]
    parent = zeros(Int, nsn)
    stack = [(nsn + 1, first_child[nsn + 1])]
    while !isempty(stack)
        s, c = stack[end]
        if c != 0
            parent[c] = s
            stack[end] = (s, next_child[c])
            push!(stack, (c, first_child[c]))
            continue
        end
        pop!(stack)
        s <= nsn && push!(order, s)
    end
    return order, parent
end

# my_taucs_dsupernodal_factor_to_ccs: column j of L holds the rows of its
# supernode from j on, then the rows below the supernode.
function factor_pattern(n::Int, sn_size::Vector{Int}, sn_struct::Vector{Vector{Int}})
    len = zeros(Int, n)
    for (size, st) in zip(sn_size, sn_struct), jp in 1:size
        len[st[jp]] = length(st) - jp + 1
    end
    colptr = cumsum([1; len])
    rowind = Vector{Int}(undef, colptr[end] - 1)
    for (size, st) in zip(sn_size, sn_struct), jp in 1:size
        j = st[jp]
        copyto!(rowind, colptr[j], st, jp, length(st) - jp + 1)
    end
    return colptr, rowind
end

"""
    TaucsFactor

A numeric factorisation `PQPᵀ = LLᵀ` by [`taucs_factor`](@ref): the
[`TaucsSymbolic`](@ref) analysis and the values of `L` in its compressed
columns.
"""
struct TaucsFactor
    symbolic::TaucsSymbolic
    values::Vector{Float64}
end

"""
    taucs_factor(S::TaucsSymbolic, Q) -> TaucsFactor

TAUCS's multifrontal supernodal factorisation
(`recursive_multifrontal_supernodal_factor_llt`) of `Q`, whose stored
entries must be those `S` was analysed with: each supernode's frontal
matrix sums its children's update matrices, in TAUCS's order of the
children, and then its columns of `PQPᵀ`; the dense Cholesky factor of its
diagonal block, the triangular solve for the rows below it and the update
matrix are ArmPL's `dpotrf`, `dtrsm` and `dsyrk`. Throws a
`PosDefException` if a diagonal block is not positive definite.
"""
function taucs_factor(S::TaucsSymbolic, Q::SparseMatrixCSC{Float64})
    ws = acquire_workspace(S)
    try
        return taucs_factor!(ws, S, Q)
    finally
        release_workspace(S, ws)
    end
end

function taucs_factor!(ws::TaucsWorkspace, S::TaucsSymbolic, Q::SparseMatrixCSC{Float64})
    nzQ = nonzeros(Q)
    nsn = nsupernodes(S)
    values = zeros(length(S.Lrowind))
    fronts = ws.fronts
    for (s, F) in enumerate(fronts)                 # those of a factorisation that failed
        F === nothing || (release_front!(ws, F); fronts[s] = nothing)
    end
    position = ws.position                          # TAUCS's bitmap: a row's position in a front
    for s in S.sn_order
        st = S.sn_struct[s]
        m = length(st)
        k = S.sn_size[s]
        F = fronts[s]
        F === nothing && (F = zero_front!(ws, m))
        fronts[s] = nothing
        for (p, i) in enumerate(st)
            position[i] = p
        end
        # the columns of PQPᵀ, added to the children's sums
        for jp in 1:k
            j = st[jp]
            for q in S.Acolptr[j]:(S.Acolptr[j + 1] - 1)
                F[position[S.Arowind[q]], jp] += nzQ[S.Asource[q]]
            end
        end
        F1 = view(F, 1:k, 1:k)
        armpl_dpotrf_lower!(F1) || throw(PosDefException(st[1]))
        if m > k
            F2 = view(F, (k + 1):m, 1:k)
            armpl_dtrsm_right_lower_trans!(F2, F1)
            armpl_dsyrk_lower_minus!(view(F, (k + 1):m, (k + 1):m), F2)
        end
        # the supernode's columns of L
        for jp in 1:k
            j = st[jp]
            copyto!(values, S.Lcolptr[j], view(F, jp:m, jp), 1, m - jp + 1)
        end
        parent = S.sn_parent[s]
        if m > k && parent <= nsn
            fronts[parent] = extend_add!(fronts[parent], S, parent, F, st, k, position, ws)
        end
        release_front!(ws, F)
    end
    return TaucsFactor(S, values)
end

# A workspace of S's for one factorisation, and its return.
function acquire_workspace(S::TaucsSymbolic)
    pool = S.workspaces
    ws = @lock pool.lock isempty(pool.idle) ? nothing : pop!(pool.idle)
    return something(ws, TaucsWorkspace(S.n, nsupernodes(S)))
end
release_workspace(S::TaucsSymbolic, ws::TaucsWorkspace) = @lock S.workspaces.lock push!(S.workspaces.idle, ws)

# An m × m frontal matrix of zeros, one of the workspace's if it has one.
function zero_front!(ws::TaucsWorkspace, m::Int)
    free = get(ws.free, m, nothing)
    (free === nothing || isempty(free)) && return zeros(m, m)
    return fill!(pop!(free), 0.0)
end
release_front!(ws::TaucsWorkspace, F::Matrix{Float64}) = push!(get!(Vector{Matrix{Float64}}, ws.free, size(F, 1)), F)

# multifrontal_supernodal_front_extend_add: add a child's update matrix (the
# lower triangle of F[k+1:end, k+1:end], rows st[k+1:end]) to its parent's
# frontal matrix, created with zeros by the first child.
function extend_add!(P::Union{Nothing, Matrix{Float64}}, S::TaucsSymbolic, parent::Int, F::Matrix{Float64},
                     st::Vector{Int}, k::Int, position::Vector{Int}, ws::TaucsWorkspace)
    pst = S.sn_struct[parent]
    P === nothing && (P = zero_front!(ws, length(pst)))
    for (p, i) in enumerate(pst)
        position[i] = p
    end
    m = length(st)
    checkbounds(F, m, m)
    # The update's rows are among the parent's, whose positions fill `position`.
    @inbounds for jj in (k + 1):m
        pj = position[st[jj]]
        for ii in jj:m
            pi = position[st[ii]]
            if pj > pi
                P[pj, pi] += F[ii, jj]
            else
                P[pi, pj] += F[ii, jj]
            end
        end
    end
    return P
end

"""
    taucs_logdet(F::TaucsFactor)

`log|Q|` as `GMRFLib_log_determinant_TAUCS` computes it: twice the sum of the
logarithms of the diagonal of `L`, in blocks of 64 summed by GMRFLib's
`dsum`.
"""
function taucs_logdet(F::TaucsFactor)
    S = F.symbolic
    n = S.n
    d = [F.values[S.Lcolptr[j]] for j in 1:n]
    limit = n & ~63
    s = 0.0
    for b in 1:64:limit
        s += gmrflib_dsum(amath_log.(view(d, b:(b + 63))))
    end
    for j in (limit + 1):n
        s += amath_log(d[j])
    end
    return 2s
end

# GMRFLib_my_taucs_dccs_solve_l: L y = x in the permuted order.
function taucs_solve_l!(x::AbstractVector{Float64}, F::TaucsFactor)
    S = F.symbolic
    L = F.values
    y = similar(x)
    for j in 1:S.n
        p = S.Lcolptr[j]
        y[j] = x[j] / L[p]
        yj = -y[j]
        for q in (p + 1):(S.Lcolptr[j + 1] - 1)
            i = S.Lrowind[q]
            x[i] = fma(yj, L[q], x[i])
        end
    end
    return copyto!(x, y)
end

# GMRFLib_my_taucs_dccs_solve_l_special: L y = x in the permuted order for
# the columns from:to only, a right-hand side zero before `from` (the linear
# combinations, GMRFLib_ai_compute_lincomb); y[from:to] overwrites x[from:to].
function taucs_solve_l_range!(x::AbstractVector{Float64}, F::TaucsFactor, from::Integer, to::Integer)
    S = F.symbolic
    L = F.values
    b = zeros(length(x))
    b[from:to] .= view(x, from:to)
    for j in from:to
        p = S.Lcolptr[j]
        x[j] = b[j] / L[p]
        xj = -x[j]
        for q in (p + 1):(S.Lcolptr[j + 1] - 1)
            i = S.Lrowind[q]
            b[i] = fma(xj, L[q], b[i])
        end
    end
    return x
end

# GMRFLib_my_taucs_dccs_solve_lt: Lᵀ x = b in the permuted order.
function taucs_solve_lt!(x::AbstractVector{Float64}, F::TaucsFactor)
    S = F.symbolic
    L = F.values
    b = copy(x)
    fill!(x, 0.0)
    for i in S.n:-1:1
        p = S.Lcolptr[i]
        b[i] -= gmrflib_sparse_ddot(L, p + 1, S.Lcolptr[i + 1] - 1, x, S.Lrowind)
        x[i] = b[i] / L[p]
    end
    return x
end

# GMRFLib_my_taucs_dccs_solve_llt: LLᵀ x = b in the permuted order, dividing
# by the diagonal going forward and multiplying by its reciprocal going back.
function taucs_solve_llt!(x::AbstractVector{Float64}, F::TaucsFactor)
    S = F.symbolic
    L = F.values
    n = S.n
    jfirst = findfirst(!iszero, x)
    jfirst === nothing && return fill!(x, 0.0)
    y = zeros(n)
    for j in jfirst:n
        p = S.Lcolptr[j]
        y[j] = x[j] / L[p]
        yj = -y[j]
        for q in (p + 1):(S.Lcolptr[j + 1] - 1)
            i = S.Lrowind[q]
            x[i] = fma(yj, L[q], x[i])
        end
    end
    for i in n:-1:1
        p = S.Lcolptr[i]
        inv = 1.0 / L[p]
        y[i] -= gmrflib_sparse_ddot(L, p + 1, S.Lcolptr[i + 1] - 1, x, S.Lrowind)
        x[i] = y[i] * inv
    end
    return x
end

# GMRFLib_my_taucs_dccs_solve_llt2, for several right-hand sides (columns of
# X, permuted order): unlike the solve for one, it multiplies by the
# reciprocal of the diagonal going forward too, and sums the products of each
# row in order going back.
function taucs_solve_llt_multi!(X::AbstractMatrix{Float64}, F::TaucsFactor)
    S = F.symbolic
    L = F.values
    n = S.n
    for x in eachcol(X)
        y = zeros(n)
        for j in 1:n
            p = S.Lcolptr[j]
            y[j] = x[j] * (1.0 / L[p])
            for q in (p + 1):(S.Lcolptr[j + 1] - 1)
                i = S.Lrowind[q]
                x[i] = fma(-L[q], y[j], x[i])
            end
        end
        for i in n:-1:1
            p = S.Lcolptr[i]
            s = 0.0
            for q in (p + 1):(S.Lcolptr[i + 1] - 1)
                s = fma(L[q], x[S.Lrowind[q]], s)
            end
            y[i] -= s
            x[i] = y[i] * (1.0 / L[p])
        end
    end
    return X
end

function taucs_solve_llt(F::TaucsFactor, B::AbstractMatrix{<:Real})
    r = F.symbolic.remap
    X = zeros(size(B))
    X[r, :] = B
    taucs_solve_llt_multi!(X, F)
    return X[r, :]
end

"""
    taucs_qinv(F::TaucsFactor) -> SparseMatrixCSC

`Q⁻¹` on the pattern of `L + Lᵀ` in the permuted order, by the recursions
of `GMRFLib_compute_Qinv_TAUCS_compute`: for the columns j from the last,
`Σᵢⱼ = (δᵢⱼ/Lᵢᵢ - Σₖ Lₖᵢ Σₖⱼ) / Lᵢᵢ` for the rows i of row j of `L`, from
the diagonal up, with GMRFLib's vectorised sparse dot product.
"""
function taucs_qinv(F::TaucsFactor)
    S = F.symbolic
    L = F.values
    n = S.n
    # the columns of each row of L, diagonal included, in increasing order
    rows = [Int[] for _ in 1:n]
    for j in 1:n, q in S.Lcolptr[j]:(S.Lcolptr[j + 1] - 1)
        push!(rows[S.Lrowind[q]], j)
    end
    Σ = [Dict{Int, Float64}() for _ in 1:n]    # Σ[i][j] for i ≤ j
    Z = zeros(n)
    for j in n:-1:1
        for (k, v) in Σ[j]
            Z[k] = v
        end
        for i in Iterators.reverse(rows[j])
            p = S.Lcolptr[i]
            dot = gmrflib_sparse_ddot(L, p + 1, S.Lcolptr[i + 1] - 1, Z, S.Lrowind)
            value = ((i == j ? 1.0 / L[p] : 0.0) - dot) / L[p]
            Z[i] = value
            Σ[i][j] = value
        end
    end
    I = Int[]
    J = Int[]
    V = Float64[]
    for i in 1:n, (j, v) in Σ[i]
        push!(I, i); push!(J, j); push!(V, v)
        i == j && continue
        push!(I, j); push!(J, i); push!(V, v)
    end
    return sparse(I, J, V, n, n)
end

# Solves in the original order (GMRFLib_solve_*_sparse_matrix_TAUCS map the
# right-hand side to the permuted order and back).
for (f, g) in ((:taucs_solve_l, :taucs_solve_l!), (:taucs_solve_lt, :taucs_solve_lt!),
               (:taucs_solve_llt, :taucs_solve_llt!))
    @eval function $f(F::TaucsFactor, b::AbstractVector{<:Real})
        r = F.symbolic.remap
        x = zeros(length(b))
        x[r] = b
        $g(x, F)
        return x[r]
    end
end

# GMRFLib_sparse_ddot_INLINE, the sum of L[p] x[rowind[p]] for p in from:to,
# as R-INLA's build vectorises it: from four terms on, four fused partial
# sums of every fourth term, the terms after the last multiple of four added
# to the first, and the partial sums added in order.
function gmrflib_sparse_ddot(L::Vector{Float64}, from::Int, to::Int, x::AbstractVector{Float64}, rowind::Vector{Int})
    n = to - from + 1
    n > 0 && (checkbounds(L, from:to); checkbounds(rowind, from:to))
    a0 = a1 = a2 = a3 = 0.0
    nv = n >= 4 ? n & ~3 : 0
    # rowind holds rows of the factor, which index x
    @inbounds for p in from:4:(from + nv - 1)
        a0 = fma(L[p], x[rowind[p]], a0)
        a1 = fma(L[p + 1], x[rowind[p + 1]], a1)
        a2 = fma(L[p + 2], x[rowind[p + 2]], a2)
        a3 = fma(L[p + 3], x[rowind[p + 3]], a3)
    end
    @inbounds for p in (from + nv):to
        a0 = fma(L[p], x[rowind[p]], a0)
    end
    return (((0.0 + a0) + a1) + a2) + a3
end
