# Derived from METIS 5.2.1 (libmetis/mmd.c, itself from SPARSPAK's GENMMD by
# E. Chu, A. George, J. Liu and E. Ng, translated to C by C. Sun),
# Copyright 1995-2013 Regents of the University of Minnesota, licensed under
# the Apache License, Version 2.0 (see NOTICE). Changed: ported to Julia,
# its jumps written as loops.
#
# Liu's multiple minimum degree ordering (Liu 1985, ACM TOMS 11, 141) on the
# quotient graph, with indistinguishable nodes merged into supernodes. The
# arrays are 1-based, as in the Fortran original: the adjacency list of node
# v is adjncy[xadj[v]:xadj[v+1]-1], and is overwritten.

"""
    genmmd!(n, xadj, adjncy; delta = 1, maxint = typemax(Int32))

METIS's genmmd: returns `invp`, where `invp[v]` is node v's position in the
minimum degree ordering. `delta` is the tolerance of multiple elimination.
"""
function genmmd!(n::Integer, xadj::AbstractVector{Int}, adjncy::AbstractVector{Int};
                 delta::Integer = 1, maxint::Integer = typemax(Int32))
    len = n + 5
    invp, perm, head, qsize, list, marker = (zeros(Int, len) for _ in 1:6)
    n <= 0 && return invp
    forward, backward = invp, perm                 # the degree lists, in place
    for v in 1:n
        qsize[v] = 1
    end
    for v in 1:n                                   # mmdint
        ndeg = xadj[v + 1] - xadj[v] + 1
        fnode = head[ndeg]
        forward[v] = fnode
        head[ndeg] = v
        fnode > 0 && (backward[fnode] = v)
        backward[v] = -ndeg
    end
    num = 1
    nextmd = head[1]                               # isolated nodes first
    while nextmd > 0
        node = nextmd
        nextmd = invp[node]
        marker[node] = maxint
        invp[node] = -num
        num += 1
    end
    if num <= n
        tag = 1
        head[1] = 0
        mdeg = 2
        while true
            while head[mdeg] <= 0
                mdeg += 1
            end
            mdlmt = min(n, mdeg + delta)
            ehead = 0
            finished = false
            while true
                node = head[mdeg]
                while node <= 0
                    mdeg += 1
                    mdeg > mdlmt && break
                    node = head[mdeg]
                end
                node <= 0 && break                 # to the degree update
                nextmd = invp[node]
                head[mdeg] = nextmd
                nextmd > 0 && (perm[nextmd] = -mdeg)
                invp[node] = -num
                if num + qsize[node] > n
                    finished = true
                    break
                end
                tag += 1
                if tag >= maxint
                    tag = 1
                    for i in 1:n
                        marker[i] < maxint && (marker[i] = 0)
                    end
                end
                mmd_eliminate!(node, xadj, adjncy, head, forward, backward, qsize, list, marker, maxint, tag)
                num += qsize[node]
                list[node] = ehead
                ehead = node
                delta >= 0 || break
            end
            (finished || num > n) && break
            mdeg, tag = mmd_update!(ehead, n, xadj, adjncy, delta, mdeg, head, forward, backward, qsize, list, marker,
                                    maxint, tag)
        end
    end
    mmd_number!(n, perm, invp, qsize)
    return invp
end

# mmdelm: eliminate `mdeg_node`, forming its element in the quotient graph.
function mmd_eliminate!(mdeg_node, xadj, adjncy, head, forward, backward, qsize, list, marker, maxint, tag)
    marker[mdeg_node] = tag
    istart, istop = xadj[mdeg_node], xadj[mdeg_node + 1] - 1
    element = 0
    rloc, rlmt = istart, istop
    for i in istart:istop
        nabor = adjncy[i]
        nabor == 0 && break
        marker[nabor] < tag || continue
        marker[nabor] = tag
        if forward[nabor] < 0
            list[nabor] = element
            element = nabor
        else
            adjncy[rloc] = nabor
            rloc += 1
        end
    end
    while element > 0                              # merge the reachable sets of eliminated neighbours
        adjncy[rlmt] = -element
        link = element
        while true
            restart = false
            for j in xadj[link]:(xadj[link + 1] - 1)
                node = adjncy[j]
                link = -node
                node < 0 && (restart = true; break)
                node == 0 && break
                if marker[node] < tag && forward[node] >= 0
                    marker[node] = tag
                    while rloc >= rlmt             # use storage of eliminated nodes
                        link = -adjncy[rlmt]
                        rloc, rlmt = xadj[link], xadj[link + 1] - 1
                    end
                    adjncy[rloc] = node
                    rloc += 1
                end
            end
            restart || break
        end
        element = list[element]
    end
    rloc <= rlmt && (adjncy[rloc] = 0)
    link = mdeg_node
    while true                                     # each node of the reachable set
        restart = false
        for i in xadj[link]:(xadj[link + 1] - 1)
            rnode = adjncy[i]
            link = -rnode
            rnode < 0 && (restart = true; break)
            rnode == 0 && return
            pvnode = backward[rnode]
            if pvnode != 0 && pvnode != -maxint    # take it out of its degree list
                nxnode = forward[rnode]
                nxnode > 0 && (backward[nxnode] = pvnode)
                pvnode > 0 && (forward[pvnode] = nxnode)
                pvnode < 0 && (head[-pvnode] = nxnode)
            end
            jstart, jstop = xadj[rnode], xadj[rnode + 1] - 1
            xqnbr = jstart
            for j in jstart:jstop                  # purge inactive neighbours
                nabor = adjncy[j]
                nabor == 0 && break
                if marker[nabor] < tag
                    adjncy[xqnbr] = nabor
                    xqnbr += 1
                end
            end
            nqnbrs = xqnbr - jstart
            if nqnbrs <= 0                         # merge rnode into mdeg_node
                qsize[mdeg_node] += qsize[rnode]
                qsize[rnode] = 0
                marker[rnode] = maxint
                forward[rnode] = -mdeg_node
                backward[rnode] = -maxint
            else
                forward[rnode] = nqnbrs + 1
                backward[rnode] = 0
                adjncy[xqnbr] = mdeg_node
                xqnbr += 1
                xqnbr <= jstop && (adjncy[xqnbr] = 0)
            end
        end
        restart || return
    end
end

# mmdupd: update the degrees of the nodes adjacent to the new elements, first
# those with two neighbours in the quotient graph (merging indistinguishable
# ones), then the others. Returns the new minimum degree and tag.
function mmd_update!(ehead, n, xadj, adjncy, delta, mdeg, head, forward, backward, qsize, list, marker, maxint, tag)
    mdeg0 = mdeg + delta
    element = ehead
    while element > 0
        mtag = tag + mdeg0
        if mtag >= maxint
            tag = 1
            for i in 1:n
                marker[i] < maxint && (marker[i] = 0)
            end
            mtag = tag + mdeg0
        end
        q2head = qxhead = deg0 = 0
        link = element
        while true
            restart = false
            for i in xadj[link]:(xadj[link + 1] - 1)
                enode = adjncy[i]
                link = -enode
                enode < 0 && (restart = true; break)
                enode == 0 && break
                qsize[enode] != 0 || continue
                deg0 += qsize[enode]
                marker[enode] = mtag
                if backward[enode] == 0
                    if forward[enode] != 2
                        list[enode] = qxhead
                        qxhead = enode
                    else
                        list[enode] = q2head
                        q2head = enode
                    end
                end
            end
            restart || break
        end
        enode, iq2 = q2head, true
        while true
            if enode <= 0
                iq2 || break
                enode, iq2 = qxhead, false
                continue
            end
            if backward[enode] != 0
                enode = list[enode]
                continue
            end
            tag += 1
            deg = deg0
            if iq2
                istart = xadj[enode]
                nabor = adjncy[istart]
                nabor == element && (nabor = adjncy[istart + 1])
                link = nabor
                if forward[nabor] >= 0
                    deg += qsize[nabor]
                else
                    done = false
                    while !done
                        restart = false
                        for i in xadj[link]:(xadj[link + 1] - 1)
                            node = adjncy[i]
                            link = -node
                            node == enode && continue
                            node < 0 && (restart = true; break)
                            node == 0 && break
                            qsize[node] != 0 || continue
                            if marker[node] < tag
                                marker[node] = tag
                                deg += qsize[node]
                            elseif backward[node] == 0
                                if forward[node] == 2      # indistinguishable from enode: merge
                                    qsize[enode] += qsize[node]
                                    qsize[node] = 0
                                    marker[node] = maxint
                                    forward[node] = -enode
                                    backward[node] = -maxint
                                else                       # outmatched by enode
                                    backward[node] = -maxint
                                end
                            end
                        end
                        done = !restart
                    end
                end
            else
                for i in xadj[enode]:(xadj[enode + 1] - 1)
                    nabor = adjncy[i]
                    nabor == 0 && break
                    marker[nabor] < tag || continue
                    marker[nabor] = tag
                    link = nabor
                    if forward[nabor] >= 0
                        deg += qsize[nabor]
                    else
                        while true
                            restart = false
                            for j in xadj[link]:(xadj[link + 1] - 1)
                                node = adjncy[j]
                                link = -node
                                node < 0 && (restart = true; break)
                                node == 0 && break
                                if marker[node] < tag
                                    marker[node] = tag
                                    deg += qsize[node]
                                end
                            end
                            restart || break
                        end
                    end
                end
            end
            deg = deg - qsize[enode] + 1                   # the new external degree
            fnode = head[deg]
            forward[enode] = fnode
            backward[enode] = -deg
            fnode > 0 && (backward[fnode] = enode)
            head[deg] = enode
            deg < mdeg && (mdeg = deg)
            enode = list[enode]
        end
        tag = mtag
        element = list[element]
    end
    return mdeg, tag
end

# mmdnum: number the merged nodes after their representatives; `invp` becomes
# the inverse permutation.
function mmd_number!(n, perm, invp, qsize)
    for v in 1:n
        perm[v] = qsize[v] <= 0 ? invp[v] : -invp[v]
    end
    for v in 1:n
        perm[v] <= 0 || continue
        father = v
        while perm[father] <= 0
            father = -perm[father]
        end
        root = father
        num = perm[root] + 1
        invp[v] = -num
        perm[root] = num
        father = v
        nextf = -perm[father]
        while nextf > 0
            perm[father] = -root
            father = nextf
            nextf = -perm[father]
        end
    end
    for v in 1:n
        num = -invp[v]
        invp[v] = num
        perm[num] = v
    end
end
