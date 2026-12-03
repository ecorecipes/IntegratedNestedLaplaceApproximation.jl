# Derived from METIS 5.2.1 (libmetis/srefine.c, sfm.c), Copyright 1995-2013
# Regents of the University of Minnesota, licensed under the Apache License,
# Version 2.0 (see NOTICE). Changed: ported to Julia with 1-based indices.

# Compute2WayNodePartitionParams: part weights, the separator (part 2) as the
# boundary, and for each separator vertex the weights of its neighbours in
# parts 0 and 1 (`edegrees`).
function compute_2way_node_params!(g::Graph)
    fill!(g.pwgts, 0)
    fill!(g.bndptr, 0)
    g.nbnd = 0
    for i in 1:g.nvtxs
        me = g.where[i]
        g.pwgts[me + 1] += g.vwgt[i]
        me == 2 || continue
        boundary_insert!(g, i)
        g.edegrees[1, i] = g.edegrees[2, i] = 0
        for j in neighbours(g, i)
            other = g.where[g.adjncy[j]]
            other != 2 && (g.edegrees[other + 1, i] += g.vwgt[g.adjncy[j]])
        end
    end
    g.mincut = g.pwgts[3]
    return g
end

# Project2WayNodePartition.
function project_2way_node_partition!(g::Graph)
    cg = g.coarser
    allocate_partition!(g)
    for i in 1:g.nvtxs
        g.where[i] = cg.where[g.cmap[i]]
    end
    g.coarser = nothing
    return compute_2way_node_params!(g)
end

# Refine2WayNode: project the separator of `g` up to `orggraph`, balancing
# and refining it (two-sided FM) at each level.
function refine_2way_node!(ctrl, orggraph::Graph, g::Graph)
    g === orggraph && return compute_2way_node_params!(g)
    while true
        g = g.finer
        project_2way_node_partition!(g)
        fm_2way_node_balance!(ctrl, g)
        fm_2way_node_refine_2sided!(ctrl, g, ctrl.niter)
        g === orggraph && return g
    end
end

# The largest weight of part 0 or 1 within the balance tolerance: half of
# ubfactor times the weight, in single precision.
balance_limit(ctrl, total) = trunc(Int, Float32(0.5 * Float64(ctrl.ubfactor)) * Float32(total))

# Move separator vertex `v` to part `to`, pulling its neighbours in the other
# part into the separator. `pulled(k)` records a vertex pulled in; the queue
# updates differ between the FM variants (`update`, `insert`).
function move_from_separator!(g::Graph, v, to, update, pulled)
    other = 1 - to
    vw, ed = g.vwgt, g.edegrees
    boundary_delete!(g, v)
    g.pwgts[to + 1] += vw[v]
    g.where[v] = to
    for j in neighbours(g, v)
        k = g.adjncy[j]
        if g.where[k] == 2
            oldgain = vw[k] - ed[to + 1, k]
            ed[to + 1, k] += vw[v]
            update(other, k, oldgain - vw[v], vw[k] - ed[to + 1, k])
        elseif g.where[k] == other
            boundary_insert!(g, k)
            g.where[k] = 2
            g.pwgts[other + 1] -= vw[k]
            ed[1, k] = ed[2, k] = 0
            for jj in neighbours(g, k)
                kk = g.adjncy[jj]
                if g.where[kk] != 2
                    ed[g.where[kk] + 1, k] += vw[kk]
                else
                    oldgain = vw[kk] - ed[other + 1, kk]
                    ed[other + 1, kk] -= vw[k]
                    update(to, kk, oldgain + vw[k], vw[kk] - ed[other + 1, kk])
                end
            end
            pulled(k, vw[k] - ed[other + 1, k])
        end
    end
end

# Undo the move of `v` back into the separator, pushing the vertices it pulled
# in (`mind[first:last]`) back to `other`.
function undo_separator_move!(g::Graph, v, to, mind, first, last)
    other = 1 - to
    vw, ed = g.vwgt, g.edegrees
    g.pwgts[3] += vw[v]
    g.pwgts[to + 1] -= vw[v]
    g.where[v] = 2
    boundary_insert!(g, v)
    ed[1, v] = ed[2, v] = 0
    for j in neighbours(g, v)
        k = g.adjncy[j]
        g.where[k] == 2 ? (ed[to + 1, k] -= vw[v]) : (ed[g.where[k] + 1, v] += vw[k])
    end
    for j in first:last
        k = mind[j]
        g.where[k] = other
        g.pwgts[other + 1] += vw[k]
        g.pwgts[3] -= vw[k]
        boundary_delete!(g, k)
        for jj in neighbours(g, k)
            kk = g.adjncy[jj]
            g.where[kk] == 2 && (ed[other + 1, kk] += vw[k])
        end
    end
end

# FM_2WayNodeRefine2Sided: passes of FM moves of separator vertices to either
# part, by the larger gain (ties alternate between passes), within the balance
# limit, rolled back to the smallest separator.
function fm_2way_node_refine_2sided!(ctrl, g::Graph, niter::Integer)
    n = g.nvtxs
    pw, vw, ed = g.pwgts, g.vwgt, g.edegrees
    queues = (MaxQueue(n), MaxQueue(n))
    moved, swaps, mptr, mind = zeros(Int, n), zeros(Int, n), zeros(Int, n + 1), zeros(Int, 2n)
    badmaxpwgt = balance_limit(ctrl, pw[1] + pw[2] + pw[3])
    for pass in 0:(niter - 1)
        fill!(moved, -1)
        reset!(queues[1])
        reset!(queues[2])
        mincutorder = -1
        initcut = mincut = g.mincut
        nbnd = g.nbnd
        rand_array_permute!(ctrl.rng, swaps, nbnd, nbnd, true)
        for ii in 1:nbnd
            i = g.bndind[swaps[ii]]
            insert!(queues[1], i, vw[i] - ed[2, i])
            insert!(queues[2], i, vw[i] - ed[1, i])
        end
        limit = ctrl.compress ? min(5nbnd, 400) : min(2nbnd, 300)
        mptr[1] = nmind = 0
        mindiff = abs(pw[1] - pw[2])
        to = pw[1] < pw[2] ? 0 : 1
        nswaps = 0
        while nswaps < n
            u0, u1 = top_vertex(queues[1]), top_vertex(queues[2])
            if u0 != 0 && u1 != 0
                g0, g1 = vw[u0] - ed[2, u0], vw[u1] - ed[1, u1]
                to = g0 > g1 ? 0 : (g0 < g1 ? 1 : pass % 2)
                pw[to + 1] + vw[to == 0 ? u0 : u1] > badmaxpwgt && (to = 1 - to)
            elseif u0 == 0 && u1 == 0
                break
            elseif u0 != 0 && pw[1] + vw[u0] <= badmaxpwgt
                to = 0
            elseif u1 != 0 && pw[2] + vw[u1] <= badmaxpwgt
                to = 1
            else
                break
            end
            other = 1 - to
            higain = pop_top!(queues[to + 1])
            moved[higain] == -1 && delete!(queues[other + 1], higain)
            nmind + degree(g, higain) >= 2n - 1 && break
            pw[3] -= vw[higain] - ed[other + 1, higain]
            newdiff = abs(pw[to + 1] + vw[higain] - (pw[other + 1] - ed[other + 1, higain]))
            if pw[3] < mincut || (pw[3] == mincut && newdiff < mindiff)
                mincut, mincutorder, mindiff = pw[3], nswaps, newdiff
            elseif nswaps - mincutorder > 2limit || (nswaps - mincutorder > limit && pw[3] > 1.10 * mincut)
                pw[3] += vw[higain] - ed[other + 1, higain]
                break
            end
            moved[higain] = nswaps
            swaps[nswaps + 1] = higain
            update(side, k, gain, _) = (moved[k] == -1 || moved[k] == -(2 + side)) && update!(queues[side + 1], k, gain)
            function pulled(k, gain)
                nmind += 1
                mind[nmind] = k
                if moved[k] == -1
                    insert!(queues[to + 1], k, gain)
                    moved[k] = -(2 + to)
                end
            end
            move_from_separator!(g, higain, to, update, pulled)
            mptr[nswaps + 2] = nmind
            nswaps += 1
        end
        nswaps -= 1
        while nswaps > mincutorder
            higain = swaps[nswaps + 1]
            undo_separator_move!(g, higain, g.where[higain], mind, mptr[nswaps + 1] + 1, mptr[nswaps + 2])
            nswaps -= 1
        end
        g.mincut = mincut
        (mincutorder == -1 || mincut >= initcut) && break
    end
    return g
end

# FM_2WayNodeRefine1Sided: as the two-sided version, but each pass moves
# vertices to one part only, alternating.
function fm_2way_node_refine_1sided!(ctrl, g::Graph, niter::Integer)
    n = g.nvtxs
    pw, vw, ed = g.pwgts, g.vwgt, g.edegrees
    queue = MaxQueue(n)
    swaps, mptr, mind = zeros(Int, n), zeros(Int, n + 1), zeros(Int, 2n)
    badmaxpwgt = balance_limit(ctrl, pw[1] + pw[2] + pw[3])
    to = pw[1] < pw[2] ? 1 : 0
    for pass in 0:(2niter - 1)
        other = to
        to = 1 - to
        reset!(queue)
        mincutorder = -1
        initcut = mincut = g.mincut
        nbnd = g.nbnd
        rand_array_permute!(ctrl.rng, swaps, nbnd, nbnd, true)
        for ii in 1:nbnd
            i = g.bndind[swaps[ii]]
            insert!(queue, i, vw[i] - ed[other + 1, i])
        end
        limit = ctrl.compress ? min(5nbnd, 500) : min(3nbnd, 300)
        mptr[1] = nmind = 0
        mindiff = abs(pw[1] - pw[2])
        nswaps = 0
        while nswaps < n
            higain = pop_top!(queue)
            higain == 0 && break
            nmind + degree(g, higain) >= 2n - 1 && break
            pw[to + 1] + vw[higain] > badmaxpwgt && break
            pw[3] -= vw[higain] - ed[other + 1, higain]
            newdiff = abs(pw[to + 1] + vw[higain] - (pw[other + 1] - ed[other + 1, higain]))
            if pw[3] < mincut || (pw[3] == mincut && newdiff < mindiff)
                mincut, mincutorder, mindiff = pw[3], nswaps, newdiff
            elseif nswaps - mincutorder > 3limit || (nswaps - mincutorder > limit && pw[3] > 1.10 * mincut)
                pw[3] += vw[higain] - ed[other + 1, higain]
                break
            end
            swaps[nswaps + 1] = higain
            # One-sided: separator vertices on this side have not moved yet, so
            # they are in the queue.
            update(side, k, _, gain) = side == to && update!(queue, k, gain)
            function pulled(k, gain)
                nmind += 1
                mind[nmind] = k
                insert!(queue, k, gain)
            end
            move_from_separator!(g, higain, to, update, pulled)
            mptr[nswaps + 2] = nmind
            nswaps += 1
        end
        nswaps -= 1
        while nswaps > mincutorder
            higain = swaps[nswaps + 1]
            undo_separator_move!(g, higain, to, mind, mptr[nswaps + 1] + 1, mptr[nswaps + 2])
            nswaps -= 1
        end
        g.mincut = mincut
        pass % 2 == 1 && (mincutorder == -1 || mincut >= initcut) && break
    end
    return g
end

# FM_2WayNodeBalance: if a part is above the balance limit and the parts
# differ by at least three average vertex weights, move separator vertices
# to the lighter part.
function fm_2way_node_balance!(ctrl, g::Graph)
    n = g.nvtxs
    pw, vw, ed = g.pwgts, g.vwgt, g.edegrees
    badmaxpwgt = balance_limit(ctrl, pw[1] + pw[2])
    max(pw[1], pw[2]) < badmaxpwgt && return g
    abs(pw[1] - pw[2]) < 3 * g.tvwgt ÷ n && return g
    to = pw[1] < pw[2] ? 0 : 1
    other = 1 - to
    queue = MaxQueue(n)
    moved = fill(-1, n)
    nbnd = g.nbnd
    perm = rand_array_permute!(ctrl.rng, zeros(Int, n), nbnd, nbnd, true)
    for ii in 1:nbnd
        i = g.bndind[perm[ii]]
        insert!(queue, i, vw[i] - ed[other + 1, i])
    end
    for _ in 1:n
        higain = pop_top!(queue)
        higain == 0 && break
        moved[higain] = 1
        gain = vw[higain] - ed[other + 1, higain]
        badmaxpwgt = balance_limit(ctrl, pw[1] + pw[2])
        pw[to + 1] > pw[other + 1] && break
        gain < 0 && pw[other + 1] < badmaxpwgt && break
        pw[to + 1] + vw[higain] > badmaxpwgt && continue
        pw[3] -= gain
        update(side, k, gain, _) = side == to && moved[k] == -1 && update!(queue, k, gain)
        move_from_separator!(g, higain, to, update, (k, gain) -> insert!(queue, k, gain))
    end
    g.mincut = pw[3]
    return g
end
