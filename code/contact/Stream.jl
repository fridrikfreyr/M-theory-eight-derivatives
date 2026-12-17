# Stream.jl -- the orbits of the Bose group on the labelled contact patterns of a class, without storing the patterns.
#
# Contact.enumerate_patterns keeps every labelled pattern and Contact.orbit_representatives every image of every orbit,
# about 1.5 kB per labelled pattern (5.9 GB for hCCCCC with nd = 1 and epsilon, more than 100 GB for CCCCCCC with
# epsilon).  Here the labelled patterns are generated one at a time, in the order of Contact.enumerate_patterns (the k-th
# pattern of the stream is the k-th pattern of enumerate_patterns), and a pattern is kept iff it is the largest element of
# its orbit in a fixed total order.  Memory is one small record per orbit; time is (labelled patterns) x (a few group
# elements, on average) comparisons.
#
# The order.  A labelled pattern is the word
#     w = ( m_1, ..., m_P  |  insertions, decreasing  |  Mandelstam factors, decreasing )
# with m_i the multiplicity of the i-th node pair (pairs of nodes on different legs, in lexicographic order), the
# momentum insertions as indices into the list of candidates (node x, leg j), and the factors (k_i + k_j)^2 as indices
# into the list of leg pairs.  The Bose group acts on words by permuting each of the three segments; all words of an
# orbit have the same segment lengths, and the representative is the lexicographically largest word.  The stabilizer
# order is the number of group elements that fix the word, so that sum over orbits of |G| / |Stab| = labelled patterns
# (a check of every run).  For nd <= 1 this is the order used by the prototype that wrote the first seven- and
# eight-field orbit files (multiplicities first, then the larger insertion index).
module Stream

using ..Contact
using ..Contact: ClassSpec, Pattern, nodes_of, group_of, subsets, multisets
using Random: MersenneTwister, randperm

export StreamSetup, stream_setup, stream_patterns, stream_orbits, encode, canonical_word, to_pattern

struct StreamSetup
    c::ClassSpec
    nn::Int; n::Int
    deg::Vector{Int}                       # degree of each form node
    pairs::Vector{Tuple{Int,Int}}          # node pairs on different legs, lexicographic (the order of Contact)
    pairidx::Matrix{Int}                   # (x, y) -> index into pairs, 0 if not allowed
    last::Vector{Int}                      # index of the last pair that contains each node
    cand::Vector{Tuple{Int,Int}}           # momentum insertions (node x, leg j), j not the leg of x (the order of Contact)
    candidx::Matrix{Int}
    legpairs::Vector{Tuple{Int,Int}}       # leg pairs (i < j) for the Mandelstam factors
    lpidx::Matrix{Int}
    grp::Vector{Tuple{Vector{Int},Vector{Int}}}   # Contact.group_of(c), in its own order
    # the group again, as permutations of the word segments, in a fixed random order (a non-identity element usually
    # decides that a word is not maximal after a few comparisons):  (g w)_k = w[pinv[g][k]] on the multiplicities,
    # insertion i -> insmap[g][i], Mandelstam factor i -> mandmap[g][i]
    pinv::Vector{Vector{Int32}}
    insmap::Vector{Vector{Int32}}
    mandmap::Vector{Vector{Int32}}
end

"the setup of a class; `grp` (default Contact.group_of(c)) may be replaced by a subgroup, for controls"
function stream_setup(c::ClassSpec; grp = group_of(c))
    nodes = nodes_of(c); nn = length(nodes); n = length(c.legs)
    pairs = [(x, y) for x in 1:nn for y in x+1:nn if nodes[x][1] != nodes[y][1]]
    pairidx = zeros(Int, nn, nn); last = zeros(Int, nn)
    for (i, (x, y)) in enumerate(pairs)
        pairidx[x, y] = i; pairidx[y, x] = i; last[x] = i; last[y] = i
    end
    all(>(0), last) || error("a node with no possible contraction")
    cand = [(x, j) for x in 1:nn for j in 1:n if nodes[x][1] != j]
    candidx = zeros(Int, nn, n)
    for (i, (x, j)) in enumerate(cand); candidx[x, j] = i; end
    legpairs = [(i, j) for i in 1:n for j in i+1:n]
    lpidx = zeros(Int, n, n)
    for (q, (i, j)) in enumerate(legpairs); lpidx[i, j] = q; lpidx[j, i] = q; end
    pinv = Vector{Int32}[]; insmap = Vector{Int32}[]; mandmap = Vector{Int32}[]
    for gi in randperm(MersenneTwister(7), length(grp))
        lm, nm = grp[gi]
        v = zeros(Int32, length(pairs))
        for (i, (a, b)) in enumerate(pairs); v[pairidx[nm[a], nm[b]]] = i; end
        push!(pinv, v)
        push!(insmap, Int32[candidx[nm[x], lm[j]] for (x, j) in cand])
        push!(mandmap, Int32[lpidx[lm[i], lm[j]] for (i, j) in legpairs])
    end
    return StreamSetup(c, nn, n, [nd[2] for nd in nodes], pairs, pairidx, last, cand, candidx, legpairs, lpidx, grp,
                       pinv, insmap, mandmap)
end

"""
    stream_patterns(f, S::StreamSetup)

call `f(m, ins, mand)` for every labelled pattern of the class, in the order of `Contact.enumerate_patterns`:
`m::Vector{Int8}` the pair multiplicities, `ins` the insertion indices (increasing), `mand` the Mandelstam factor indices
(non-decreasing).  The arrays are reused between calls: copy what is kept.
"""
function stream_patterns(f, S::StreamSetup)
    c = S.c; m = zeros(Int8, length(S.pairs)); rem = copy(S.deg)
    for q in c.nd:-2:0
        mands = [[S.lpidx[i, j] for (i, j) in md] for md in multisets(S.legpairs, (c.nd - q) ÷ 2)]
        for ins in subsets(collect(1:length(S.cand)), q)
            copyto!(rem, S.deg)
            for i in ins; rem[S.cand[i][1]] -= 1; end
            any(<(0), rem) && continue
            fill_pairs!(f, S.pairs, S.last, m, rem, 1, ins, mands)
        end
    end
end

# the multiplicities pair by pair, in increasing order at each pair (the order of Contact.fill_edges!); at the last pair
# of a node its remaining degree is forced.  (The arrays are passed separately, not as fields of the setup: 4x faster.)
function fill_pairs!(f, pairs::Vector{Tuple{Int,Int}}, last::Vector{Int}, m::Vector{Int8}, rem::Vector{Int}, ip::Int, ins,
                     mands)
    if ip > length(pairs)
        for md in mands
            f(m, ins, md)
        end
        return
    end
    @inbounds begin
        x, y = pairs[ip]
        hi = min(rem[x], rem[y]); lx = last[x] == ip; ly = last[y] == ip
        lo = 0
        if lx || ly
            k = lx ? rem[x] : rem[y]
            (lx && ly && rem[x] != rem[y]) && return
            k > hi && return
            lo = hi = k
        end
        for k in lo:hi
            rem[x] -= k; rem[y] -= k; m[ip] = k
            fill_pairs!(f, pairs, last, m, rem, ip + 1, ins, mands)
            rem[x] += k; rem[y] += k; m[ip] = 0
        end
    end
end

# compare the image of a decreasingly sorted index list (segment of the word) with the list itself: +1, 0, -1
function cmp_segment(map::Vector{Int32}, w::Vector{Int}, buf::Vector{Int})
    q = length(w)
    q == 0 && return 0
    @inbounds for i in 1:q; buf[i] = map[w[i]]; end
    sort!(view(buf, 1:q); rev = true)
    @inbounds for i in 1:q
        buf[i] != w[i] && return buf[i] > w[i] ? 1 : -1
    end
    return 0
end

"""
(true, |Stab|) if the word (m, ins, mand) is the largest in its orbit, else (false, 0); `insd`, `mandd` are the index
lists sorted decreasingly, `buf` scratch space
"""
function is_canonical(S::StreamSetup, m::Vector{Int8}, insd::Vector{Int}, mandd::Vector{Int}, buf::Vector{Int})
    stab = 0; np = length(m)
    @inbounds for g in eachindex(S.pinv)
        pv = S.pinv[g]; c = 0
        for i in 1:np
            a = m[pv[i]]; b = m[i]
            if a != b
                c = a > b ? 1 : -1
                break
            end
        end
        c == 0 && (c = cmp_segment(S.insmap[g], insd, buf))
        c == 0 && (c = cmp_segment(S.mandmap[g], mandd, buf))
        c == 1 && return false, 0
        c == 0 && (stab += 1)
    end
    return true, stab
end

"""
    stream_orbits(c::ClassSpec; countonly = false) -> (S, reps, stab, nlab)

the orbit representatives of the class (lexicographically largest word of each orbit) as `Pattern`s, in stream order,
their stabilizer orders, and the number of labelled patterns.  Checks that the orbit sizes add up to the labelled count.
"""
function stream_orbits(c::ClassSpec; countonly::Bool = false, grp = group_of(c))
    S = stream_setup(c; grp = grp)
    reps = Pattern[]; stab = Int[]; nlab = Ref(0); sumorb = Ref(0)
    G = length(S.pinv); insd = Int[]; mandd = Int[]; buf = zeros(Int, max(c.nd, 1))
    stream_patterns(S) do m, ins, mand
        nlab[] += 1
        countonly && return
        resize!(insd, length(ins)); resize!(mandd, length(mand))
        for i in eachindex(ins); insd[i] = ins[end+1-i]; end
        for i in eachindex(mand); mandd[i] = mand[end+1-i]; end
        ok, st = is_canonical(S, m, insd, mandd, buf)
        if ok
            push!(reps, to_pattern(S, m, ins, mand)); push!(stab, st); sumorb[] += G ÷ st
        end
    end
    countonly || sumorb[] == nlab[] || error("orbit sizes add up to $(sumorb[]), not to the $(nlab[]) labelled patterns")
    return S, reps, stab, nlab[]
end

"the Pattern of a word (edges in pair order, insertions and Mandelstam factors in index order: as enumerate_patterns)"
to_pattern(S::StreamSetup, m::Vector{Int8}, ins, mand) =
    Pattern([S.cand[i] for i in ins], [S.legpairs[i] for i in mand],
            [(S.pairs[i][1], S.pairs[i][2], Int(m[i])) for i in eachindex(m) if m[i] > 0])

"the word of a Pattern (any order of its lists), as one vector: multiplicities, insertions and factors decreasing"
function encode(S::StreamSetup, p::Pattern)
    w = zeros(Int16, length(S.pairs))
    for (a, b, k) in p.edges
        i = S.pairidx[a, b]; (i == 0 || w[i] != 0) && error("not a pattern of this class: edge ($a, $b)")
        w[i] = k
    end
    ins = sort([S.candidx[x, j] for (x, j) in p.ins]; rev = true)
    mand = sort([S.lpidx[i, j] for (i, j) in p.mand]; rev = true)
    (any(iszero, ins) || any(iszero, mand)) && error("not a pattern of this class: insertion or factor")
    return vcat(w, Int16.(ins), Int16.(mand))
end

"the largest word in the orbit of p: equal for two patterns iff they lie in the same orbit"
function canonical_word(S::StreamSetup, p::Pattern)
    w = encode(S, p); P = length(S.pairs); q = length(p.ins)
    best = copy(w); img = similar(w)
    for g in eachindex(S.pinv)
        pv = S.pinv[g]
        for k in 1:P; img[k] = w[pv[k]]; end
        for i in 1:q; img[P+i] = S.insmap[g][w[P+i]]; end
        for i in 1:length(w)-P-q; img[P+q+i] = S.mandmap[g][w[P+q+i]]; end
        sort!(view(img, P+1:P+q); rev = true); sort!(view(img, P+q+1:length(w)); rev = true)
        img > best && copyto!(best, img)
    end
    return best
end

end # module
