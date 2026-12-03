# Derived from METIS 5.2.1 (libmetis/initpart.c, refine.c, balance.c, fm.c,
# mcutil.c), Copyright 1995-2013 Regents of the University of Minnesota,
# licensed under the Apache License, Version 2.0 (see NOTICE). Changed:
# ported to Julia with 1-based indices; only the single-constraint paths that
# the ordering uses. Single-precision quantities (METIS's real_t) are
# Float32, and the fused multiply-add of R-INLA's build is kept.

# InitSeparator with METIS_IPTYPE_NODE (R-INLA's choice): GrowBisectionNode.
function init_separator!(ctrl, g::Graph, niparts::Integer)
    ctrl.pijbm = g.invtvwgt / 0.5f0                 # Setup2WayBalMultipliers
    grow_bisection_node!(ctrl, g, niparts)
end

# GrowBisectionNode: `niparts` times, grow part 0 by breadth-first search from
# a random vertex until it holds about half the weight, balance and refine
# the edge bisection, take its boundary as the separator and refine that;
# keep the smallest separator.
function grow_bisection_node!(ctrl, g::Graph, niparts::Integer)
    n = g.nvtxs
    onemaxpwgt = trunc(Int, Float64(ctrl.ubfactor * Float32(g.tvwgt)) * 0.5)
    oneminpwgt = trunc(Int, (1.0 / Float64(ctrl.ubfactor)) * g.tvwgt * 0.5)
    allocate_partition!(g; edge = true)
    where = g.where
    bestwhere, queue, touched = zeros(Int, n), zeros(Int, n), falses(n)
    bestcut = 0
    for inbfs in 0:(niparts - 1)
        fill!(where, 1)
        fill!(touched, false)
        pwgt0, pwgt1 = 0, g.tvwgt
        queue[1] = rand_in_range(ctrl.rng, n) + 1
        touched[queue[1]] = true
        first, last = 1, 2
        nleft = n - 1
        drain = false
        while true
            if first == last                          # disconnected graph
                (nleft == 0 || drain) && break
                k = rand_in_range(ctrl.rng, nleft)
                i = 0
                for v in 1:n
                    touched[v] && continue
                    k == 0 && (i = v; break)
                    k -= 1
                end
                queue[1] = i
                touched[i] = true
                first, last = 1, 2
                nleft -= 1
            end
            i = queue[first]
            first += 1
            if pwgt1 - g.vwgt[i] < oneminpwgt
                drain = true
                continue
            end
            where[i] = 0
            pwgt0 += g.vwgt[i]
            pwgt1 -= g.vwgt[i]
            pwgt1 <= onemaxpwgt && break
            drain = false
            for j in neighbours(g, i)
                k = g.adjncy[j]
                touched[k] && continue
                queue[last] = k
                last += 1
                touched[k] = true
                nleft -= 1
            end
        end
        compute_2way_params!(g)
        balance_2way!(ctrl, g)
        fm_2way_cut_refine!(ctrl, g, 4)
        for i in 1:g.nbnd
            j = g.bndind[i]
            degree(g, j) > 0 && (where[j] = 2)
        end
        compute_2way_node_params!(g)
        fm_2way_node_refine_2sided!(ctrl, g, 1)
        fm_2way_node_refine_1sided!(ctrl, g, 4)
        if inbfs == 0 || bestcut > g.mincut
            bestcut = g.mincut
            copyto!(bestwhere, where)
        end
    end
    g.mincut = bestcut
    copyto!(where, bestwhere)
    return g
end

# Compute2WayPartitionParams: part weights, internal and external degrees, the
# boundary (vertices with external edges, and isolated vertices) and the cut.
function compute_2way_params!(g::Graph)
    g.pwgts[1] = g.pwgts[2] = 0
    fill!(g.bndptr, 0)
    g.nbnd = 0
    for i in 1:g.nvtxs
        g.pwgts[g.where[i] + 1] += g.vwgt[i]
    end
    cut = 0
    for i in 1:g.nvtxs
        me = g.where[i]
        tid = ted = 0
        for j in neighbours(g, i)
            me == g.where[g.adjncy[j]] ? (tid += g.adjwgt[j]) : (ted += g.adjwgt[j])
        end
        g.id[i], g.ed[i] = tid, ted
        if ted > 0 || degree(g, i) == 0
            boundary_insert!(g, i)
            cut += ted
        end
    end
    g.mincut = cut ÷ 2
    return g
end

# Balance2Way: when a part exceeds its share by more than ubfactor
# (ComputeLoadImbalanceDiff, in single precision) and by at least three
# average vertex weights, move vertices to the lighter part.
function balance_2way!(ctrl, g::Graph)
    imbalance = -1.0f0
    for j in 1:2
        cur = fma(Float32(g.pwgts[j]), ctrl.pijbm, -ctrl.ubfactor)
        cur > imbalance && (imbalance = cur)
    end
    imbalance <= 0 && return g
    abs(0.5f0 * Float32(g.tvwgt) - Float32(g.pwgts[1])) < Float32(3 * g.tvwgt ÷ g.nvtxs) && return g
    return g.nbnd > 0 ? balance_boundary!(ctrl, g) : balance_general!(ctrl, g)
end

# The target weights of the two parts and the direction of the moves.
function balance_targets(g::Graph)
    tp0 = trunc(Int, Float32(g.tvwgt) * 0.5f0)
    from = g.pwgts[1] < tp0 ? 1 : 0
    return (tp0, g.tvwgt - tp0), abs(tp0 - g.pwgts[1]), from, 1 - from
end

# Move v to part `to`, updating degrees, the boundary and the queue (the
# vertices of part `from` light enough to move, not yet moved).
function move_for_balance!(g::Graph, queue, v, to, from, moved, mindiff, general::Bool)
    g.where[v] = to
    g.id[v], g.ed[v] = g.ed[v], g.id[v]
    if general
        g.ed[v] == 0 && g.bndptr[v] != 0 && degree(g, v) > 0 && boundary_delete!(g, v)
        g.ed[v] > 0 && g.bndptr[v] == 0 && boundary_insert!(g, v)
    else
        g.ed[v] == 0 && degree(g, v) > 0 && boundary_delete!(g, v)
    end
    for j in neighbours(g, v)
        k = g.adjncy[j]
        kwgt = to == g.where[k] ? g.adjwgt[j] : -g.adjwgt[j]
        g.id[k] += kwgt
        g.ed[k] -= kwgt
        candidate = moved[k] == -1 && g.where[k] == from && g.vwgt[k] <= mindiff
        if general
            candidate && update!(queue, k, g.ed[k] - g.id[k])
            if g.ed[k] == 0 && g.bndptr[k] != 0
                boundary_delete!(g, k)
            elseif g.ed[k] > 0 && g.bndptr[k] == 0
                boundary_insert!(g, k)
            end
        elseif g.bndptr[k] != 0
            if g.ed[k] == 0
                boundary_delete!(g, k)
                candidate && delete!(queue, k)
            else
                candidate && update!(queue, k, g.ed[k] - g.id[k])
            end
        elseif g.ed[k] > 0
            boundary_insert!(g, k)
            candidate && insert!(queue, k, g.ed[k] - g.id[k])
        end
    end
end

# Bnd2WayBalance (boundary vertices only) and General2WayBalance (all
# vertices, for a partition without a boundary): move the highest-gain light
# vertices of the heavier part until the lighter one would exceed its target.
balance_boundary!(ctrl, g::Graph) = balance_moves!(ctrl, g, false)
balance_general!(ctrl, g::Graph) = balance_moves!(ctrl, g, true)

function balance_moves!(ctrl, g::Graph, general::Bool)
    n = g.nvtxs
    tpwgts, mindiff, from, to = balance_targets(g)
    queue = MaxQueue(n)
    moved = fill(-1, n)
    if general
        perm = rand_array_permute!(ctrl.rng, zeros(Int, n), n, n ÷ 5, true)
        for ii in 1:n
            i = perm[ii]
            g.where[i] == from && g.vwgt[i] <= mindiff && insert!(queue, i, g.ed[i] - g.id[i])
        end
    else
        nbnd = g.nbnd
        perm = rand_array_permute!(ctrl.rng, zeros(Int, nbnd), nbnd, nbnd ÷ 5, true)
        for ii in 1:nbnd
            v = g.bndind[perm[ii]]
            g.where[v] == from && g.vwgt[v] <= mindiff && insert!(queue, v, g.ed[v] - g.id[v])
        end
    end
    cut = g.mincut
    for nswaps in 0:(n - 1)
        higain = pop_top!(queue)
        higain == 0 && break
        g.pwgts[to + 1] + g.vwgt[higain] > tpwgts[to + 1] && break
        cut -= g.ed[higain] - g.id[higain]
        g.pwgts[to + 1] += g.vwgt[higain]
        g.pwgts[from + 1] -= g.vwgt[higain]
        moved[higain] = nswaps
        move_for_balance!(g, queue, higain, to, from, moved, mindiff, general)
    end
    g.mincut = cut
    return g
end

# FM_2WayCutRefine: passes of Fiduccia–Mattheyses moves of boundary vertices
# from the part further above its target, rolled back to the smallest cut
# within the balance tolerance; a pass ends after `limit` moves without
# improvement.
function fm_2way_cut_refine!(ctrl, g::Graph, niter::Integer)
    n = g.nvtxs
    pw = g.pwgts
    tp0 = trunc(Int, Float32(g.tvwgt) * 0.5f0)
    tpwgts = (tp0, g.tvwgt - tp0)
    limit = trunc(Int, min(max(0.01 * n, 15.0), 100.0))
    avgvwgt = min((pw[1] + pw[2]) ÷ 20, 2 * (pw[1] + pw[2]) ÷ n)
    queues = (MaxQueue(n), MaxQueue(n))
    origdiff = abs(tpwgts[1] - pw[1])
    moved, swaps = fill(-1, n), zeros(Int, n)
    perm = zeros(Int, n)
    for pass in 0:(niter - 1)
        reset!(queues[1])
        reset!(queues[2])
        mincutorder = -1
        newcut = mincut = initcut = g.mincut
        mindiff = abs(tpwgts[1] - pw[1])
        nbnd = g.nbnd
        rand_array_permute!(ctrl.rng, perm, nbnd, nbnd, true)
        for ii in 1:nbnd
            v = g.bndind[perm[ii]]
            insert!(queues[g.where[v] + 1], v, g.ed[v] - g.id[v])
        end
        nswaps = 0
        while nswaps < n
            from = tpwgts[1] - pw[1] < tpwgts[2] - pw[2] ? 0 : 1
            to = 1 - from
            higain = pop_top!(queues[from + 1])
            higain == 0 && break
            newcut -= g.ed[higain] - g.id[higain]
            pw[to + 1] += g.vwgt[higain]
            pw[from + 1] -= g.vwgt[higain]
            diff = abs(tpwgts[1] - pw[1])
            if (newcut < mincut && diff <= origdiff + avgvwgt) || (newcut == mincut && diff < mindiff)
                mincut, mindiff, mincutorder = newcut, diff, nswaps
            elseif nswaps - mincutorder > limit
                newcut += g.ed[higain] - g.id[higain]
                pw[from + 1] += g.vwgt[higain]
                pw[to + 1] -= g.vwgt[higain]
                break
            end
            g.where[higain] = to
            moved[higain] = nswaps
            swaps[nswaps + 1] = higain
            g.id[higain], g.ed[higain] = g.ed[higain], g.id[higain]
            g.ed[higain] == 0 && degree(g, higain) > 0 && boundary_delete!(g, higain)
            for j in neighbours(g, higain)
                k = g.adjncy[j]
                kwgt = to == g.where[k] ? g.adjwgt[j] : -g.adjwgt[j]
                g.id[k] += kwgt
                g.ed[k] -= kwgt
                if g.bndptr[k] != 0
                    if g.ed[k] == 0
                        boundary_delete!(g, k)
                        moved[k] == -1 && delete!(queues[g.where[k] + 1], k)
                    elseif moved[k] == -1
                        update!(queues[g.where[k] + 1], k, g.ed[k] - g.id[k])
                    end
                elseif g.ed[k] > 0
                    boundary_insert!(g, k)
                    moved[k] == -1 && insert!(queues[g.where[k] + 1], k, g.ed[k] - g.id[k])
                end
            end
            nswaps += 1
        end
        for i in 1:nswaps
            moved[swaps[i]] = -1
        end
        nswaps -= 1
        while nswaps > mincutorder
            higain = swaps[nswaps + 1]
            to = g.where[higain] = 1 - g.where[higain]
            g.id[higain], g.ed[higain] = g.ed[higain], g.id[higain]
            if g.ed[higain] == 0 && g.bndptr[higain] != 0 && degree(g, higain) > 0
                boundary_delete!(g, higain)
            elseif g.ed[higain] > 0 && g.bndptr[higain] == 0
                boundary_insert!(g, higain)
            end
            pw[to + 1] += g.vwgt[higain]
            pw[2 - to] -= g.vwgt[higain]
            for j in neighbours(g, higain)
                k = g.adjncy[j]
                kwgt = to == g.where[k] ? g.adjwgt[j] : -g.adjwgt[j]
                g.id[k] += kwgt
                g.ed[k] -= kwgt
                g.bndptr[k] != 0 && g.ed[k] == 0 && boundary_delete!(g, k)
                g.bndptr[k] == 0 && g.ed[k] > 0 && boundary_insert!(g, k)
            end
            nswaps -= 1
        end
        g.mincut = mincut
        (mincutorder <= 0 || mincut == initcut) && break
    end
    return g
end
