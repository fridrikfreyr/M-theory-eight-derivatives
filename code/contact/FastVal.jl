# FastVal.jl -- a faster evaluator of Contact.value and Contact.orbit_sum, with identical results.
#
# Contact.value sums over the ways of distributing the vectors of each form node among its contractions as a recursion
# over steps, memoized on the set of vectors still unused.  Here the same sum is carried forward, step by step, over the
# states (the unused vectors of every node, 4 bits per node in one UInt64), with these changes:
#   (i)   the steps not touching epsilon_11 are taken in an order chosen once per pattern by a greedy rule (fewest states
#         after the step, then fewest transitions), not in the listed order; the contraction with epsilon_11 is, as in
#         Contact, one 11 x 11 determinant per final state;
#   (ii)  the states live in an open-addressing hash table (UInt64 keys, linear probing, generation stamps instead of
#         clearing);
#   (iii) all minors of the Gram matrix between two nodes and all momentum insertions are tabulated once per point; the
#         11 x 11 determinants of the epsilon node are kept in a dense table indexed by the colex rank of the column set
#         (filled lazily; for CCCCCCC, 28 vectors, binomial(28, 11) = 21 474 180 entries of 4 bytes = 86 MB);
#   (iv)  an orbit sum is |Stab| x (one image per coset of the stabilizer), and is zero when the stabilizer acts with a
#         sign (see orbit sums below).
# The sign.  Each step takes vectors from the nodes it touches, with the sign of the shuffle that moves them to the front
# of the unused ones; the product of these signs is, node by node, the sign of the permutation that lists the vectors in
# the order of the steps.  Taking the steps in another order therefore multiplies every term by the same sign: the product
# over nodes of (-1)^(sum of m_i m_j over pairs of steps at the node whose order is exchanged), m_i the number of vectors
# step i takes from the node.  The epsilon steps come last in both orders and the column order of the determinant is
# the same.  This sign is computed with the plan, so fast_value == Contact.value exactly (checked in test_fast.jl).
#
# Memory per point: minors nodes^2 x 256 Int64 (at most 0.5 MB), insertions, the determinant table (above; reused between
# points through `detbuf`), two hash tables of the states (at most a few 10^5 entries).  Per orbit: the plan (a few
# steps), the coset representatives (|G| / |Stab| indices of UInt16 when |G| < 2^16, in all one per labelled pattern: 159 MB
# for CCCCCCC with epsilon, 1.1 GB peak per process with the determinant table) and the stabilizer.  Single-threaded (the hash tables are module globals).
module FastVal

using ..Contact
using ..Contact: Fp, PRIME, Pattern, PointData, det_modp, act, key

export FastTables, fast_tables, FastPlan, fast_plan, fast_value, OrbitPlan, orbit_plan, fast_orbit_sum

# SUBS[u+1][k+1]: the k-subsets of the 4-bit mask u;  SSIGN[u+1, s+1]: sign of the shuffle moving subset s of u to the
# front (the sign of Contact.signed_subsets)
const SUBS = [[Int[] for m in 0:4] for u in 0:15]
const SSIGN = zeros(Int8, 16, 16)
function __init__()
    for u in 0:15
        foreach(empty!, SUBS[u+1])
        bits = [b for b in 0:3 if (u >> b) & 1 == 1]
        for s in 0:15
            (s & ~u) != 0 && continue
            m = count_ones(s)
            push!(SUBS[u+1][m+1], s)
            pos = [findfirst(==(b), bits) for b in 0:3 if (s >> b) & 1 == 1]
            SSIGN[u+1, s+1] = iseven(sum(pos; init = 0) - (m * (m + 1)) ÷ 2) ? 1 : -1
        end
    end
end

# ------------------------------------------------------------------------------------------------------------------------
# hash table of states: keys UInt64, values Int64 mod p, iteration in insertion order
# ------------------------------------------------------------------------------------------------------------------------
mutable struct HT
    keys::Vector{UInt64}
    vals::Vector{Int64}
    gen::Vector{UInt32}
    cur::UInt32
    mask::Int
    n::Int
    order::Vector{Int}               # occupied slots, in insertion order
end
HT(logsize::Int = 12) = HT(zeros(UInt64, 1 << logsize), zeros(Int64, 1 << logsize), zeros(UInt32, 1 << logsize), UInt32(1),
                           (1 << logsize) - 1, 0, Int[])
function reset!(h::HT)
    h.cur += UInt32(1); h.n = 0; empty!(h.order)
    if h.cur == typemax(UInt32)
        fill!(h.gen, 0); h.cur = UInt32(1)
    end
end
@inline hsh(k::UInt64) = (k * 0x9E3779B97F4A7C15) >> 20
function grow!(h::HT)
    oldk = [h.keys[i] for i in h.order]; oldv = [h.vals[i] for i in h.order]
    sz = 2 * length(h.keys)
    h.keys = zeros(UInt64, sz); h.vals = zeros(Int64, sz); h.gen = zeros(UInt32, sz); h.cur = UInt32(1); h.mask = sz - 1
    h.n = 0; empty!(h.order)
    for (k, v) in zip(oldk, oldv); add!(h, k, v); end
end
"h[k] += v mod p"
@inline function add!(h::HT, k::UInt64, v::Int64)
    2 * (h.n + 1) > length(h.keys) && grow!(h)
    i = Int(hsh(k) & h.mask) + 1
    @inbounds while true
        if h.gen[i] != h.cur
            h.gen[i] = h.cur; h.keys[i] = k; h.vals[i] = v; h.n += 1; push!(h.order, i)
            return
        elseif h.keys[i] == k
            s = h.vals[i] + v; h.vals[i] = s >= PRIME ? s - PRIME : s
            return
        end
        i = (i & h.mask) + 1
    end
end
const HA = HT(); const HB = HT()

# ------------------------------------------------------------------------------------------------------------------------
# tables per kinematic point
# ------------------------------------------------------------------------------------------------------------------------
struct FastTables
    pd::PointData
    nnodes::Int                      # form nodes other than epsilon
    minors::Array{Int64,4}           # [X, Y, sa+1, sb+1]: minor of the Gram matrix, rows subset sa of node X, columns sb of Y
    insg::Array{Int64,3}             # [X, p, j]: (p-th vector of node X) . k_j
    ne::Int                          # the epsilon node (data index), 0 if none
    det::Vector{UInt32}              # 11 x 11 determinants by colex rank of the column set; typemax = not yet computed
    nvec::Int                        # vectors other than the coordinate basis of the epsilon node
end
const BINOM = [binomial(n, k) for n in 0:63, k in 0:11]
"colex rank (from 1) of the 11-subset given by the bit mask (bit c = vector c, vectors numbered from 1)"
@inline function colex(key::UInt64)
    r = 0; i = 1
    while key != 0
        c = trailing_zeros(key) - 1; key &= key - 1
        r += @inbounds BINOM[c+1, i+1]; i += 1
    end
    return r + 1
end

"""
    fast_tables(pd::PointData; detbuf = nothing)

the tables of a kinematic point; `detbuf`, a Vector{UInt32} from an earlier point of the same class, is reused for the
determinant table (it is reset here).
"""
function fast_tables(pd::PointData; detbuf::Union{Nothing,Vector{UInt32}} = nothing)
    nv = length(pd.nodevecs)
    ne = something(findfirst(x -> length(pd.nodevecs[x]) == 11, 1:nv), 0)
    ne == 0 || ne == nv || error("the epsilon node must be the last node")
    nn = ne == 0 ? nv : nv - 1
    nn <= 16 || error("at most 16 form nodes (4 bits each in a UInt64 state)")
    nl = length(pd.kidx)
    minors = zeros(Int64, nn, nn, 16, 16); insg = zeros(Int64, nn, 4, nl)
    for X in 1:nn
        vX = pd.nodevecs[X]
        length(vX) <= 4 || error("form nodes have at most 4 vectors")
        for p in eachindex(vX), j in 1:nl
            insg[X, p, j] = pd.gram[vX[p], pd.kidx[j]].v
        end
        for Y in 1:nn
            X == Y && continue
            vY = pd.nodevecs[Y]
            for sa in 1:(1<<length(vX))-1, sb in 1:(1<<length(vY))-1
                count_ones(sa) == count_ones(sb) || continue
                ia = [vX[b+1] for b in 0:3 if (sa >> b) & 1 == 1]
                ib = [vY[b+1] for b in 0:3 if (sb >> b) & 1 == 1]
                minors[X, Y, sa+1, sb+1] = det_modp(Fp[pd.gram[a, b] for a in ia, b in ib]).v
            end
        end
    end
    nvec = ne == 0 ? 0 : pd.nodevecs[ne][1] - 1
    nvec + 11 <= 63 || error("too many vectors for 64-bit column masks")
    ndet = ne == 0 ? 0 : binomial(nvec, 11)
    det = detbuf === nothing ? Vector{UInt32}(undef, ndet) : resize!(detbuf, ndet)
    fill!(det, typemax(UInt32))
    return FastTables(pd, nn, minors, insg, ne, det, nvec)
end

# ------------------------------------------------------------------------------------------------------------------------
# plans: the order of the steps, and the sign relative to Contact.value
# ------------------------------------------------------------------------------------------------------------------------
struct FastPlan
    mand::Vector{Tuple{Int,Int}}           # Mandelstam factors of the pattern
    steps::Vector{Tuple{Int,Int,Int,Int}}  # (kind, a, b, m): kind 1 insertion of k_b into node a; kind 2 edge (a, b, m)
    epsins::Vector{Int}                    # legs whose momentum goes into epsilon, in the listed order
    epsnbrs::Vector{Tuple{Int,Int}}        # (node, m) contracted with epsilon, in the listed order
    haseps::Bool
    sign::Int                              # fast_value = sign x (the sum in this order) equals Contact.value
    maxstates::Float64; work::Float64      # cost model: largest number of states, total transitions (upper bounds)
end

# vectors that step s takes from each node it touches
touches(s::Tuple{Int,Int,Int,Int}) = s[1] == 1 ? ((s[2], 1),) : ((s[2], s[4]), (s[3], s[4]))

"""
    fast_plan(p::Pattern, nodedeg::Vector{Int}, ne::Int)

the order of the steps of p (greedy), `nodedeg` the degrees of the form nodes of the class, `ne` the epsilon node (0 if
none).  Contact.value takes the non-epsilon insertions, then the non-epsilon edges, in the listed order.
"""
function fast_plan(p::Pattern, nodedeg::Vector{Int}, ne::Int)
    nn = length(nodedeg) - (ne == 0 ? 0 : 1)
    listed = Tuple{Int,Int,Int,Int}[]
    for (x, j) in p.ins; x != ne && push!(listed, (1, x, j, 1)); end
    for (a, b, m) in p.edges; b != ne && push!(listed, (2, a, b, m)); end
    epsins = [j for (x, j) in p.ins if x == ne]
    epsnbrs = [(a, m) for (a, b, m) in p.edges if b == ne]
    rem = copy(nodedeg[1:nn]); nvec = copy(nodedeg[1:nn])
    nstates() = prod(Float64(binomial(nvec[x], rem[x])) for x in 1:nn)
    pending = collect(1:length(listed)); order = Int[]; maxst = 1.0; work = 0.0
    while !isempty(pending)
        best = 0; bs = Inf; bw = Inf; cur = nstates()
        for (i, q) in enumerate(pending)
            kind, a, b, m = listed[q]
            if kind == 1
                w = cur * rem[a]; rem[a] -= 1; ns = nstates(); rem[a] += 1
            else
                w = cur * binomial(rem[a], m) * binomial(rem[b], m)
                rem[a] -= m; rem[b] -= m; ns = nstates(); rem[a] += m; rem[b] += m
            end
            if (ns, w) < (bs, bw); best = i; bs = ns; bw = w; end
        end
        q = pending[best]; deleteat!(pending, best); push!(order, q)
        kind, a, b, m = listed[q]
        kind == 1 ? (rem[a] -= 1) : (rem[a] -= m; rem[b] -= m)
        maxst = max(maxst, bs); work += bw
    end
    # sign of the reordering: for each pair of steps exchanged, (-1)^(m_i m_j) at every node both touch
    pos = zeros(Int, length(listed)); for (k, q) in enumerate(order); pos[q] = k; end
    par = 0
    for i in 1:length(listed), j in i+1:length(listed)
        pos[i] > pos[j] || continue
        for (x, mi) in touches(listed[i]), (y, mj) in touches(listed[j])
            x == y && (par += mi * mj)
        end
    end
    return FastPlan(copy(p.mand), listed[order], epsins, epsnbrs, ne != 0, iseven(par) ? 1 : -1, maxst, work)
end

@inline mulp(a::Int64, b::Int64) = (a * b) % PRIME
@inline negp(a::Int64) = a == 0 ? Int64(0) : PRIME - a
@inline getmask(st::UInt64, x::Int) = Int((st >> (4 * (x - 1))) & 0xf)
@inline setmask(st::UInt64, x::Int, u::Int) = (st & ~(UInt64(0xf) << (4 * (x - 1)))) | (UInt64(u) << (4 * (x - 1)))

"""
    fast_value(pl::FastPlan, T::FastTables, lm, nm) -> Fp

the value of the pattern planned in `pl` with the data of node x taken from node nm[x] and of leg j from leg lm[j]:
equal to Contact.value(p, T.pd, lm, nm).
"""
function fast_value(pl::FastPlan, T::FastTables, lm::Vector{Int}, nm::Vector{Int})
    pd = T.pd
    pre = Int64(1)
    for (i, j) in pl.mand
        pre = mulp(pre, pd.mand[lm[i], lm[j]].v)
    end
    pre == 0 && return zero(Fp)
    cur = HA; nxt = HB; reset!(cur)
    st0 = UInt64(0)
    for x in 1:T.nnodes
        st0 = setmask(st0, x, (1 << length(pd.nodevecs[nm[x]])) - 1)
    end
    add!(cur, st0, Int64(1))
    for (kind, a, b, m) in pl.steps
        reset!(nxt)
        if kind == 1
            X = nm[a]; J = lm[b]
            for i in cur.order
                st = cur.keys[i]; v = cur.vals[i]
                u = getmask(st, a)
                for t in SUBS[u+1][2]
                    g = @inbounds T.insg[X, trailing_zeros(t)+1, J]
                    g == 0 && continue
                    w = mulp(v, g); SSIGN[u+1, t+1] < 0 && (w = negp(w))
                    add!(nxt, setmask(st, a, u ⊻ t), w)
                end
            end
        else
            A = nm[a]; B = nm[b]
            for i in cur.order
                st = cur.keys[i]; v = cur.vals[i]
                ua = getmask(st, a); ub = getmask(st, b)
                for sa in SUBS[ua+1][m+1]
                    sga = SSIGN[ua+1, sa+1]
                    st1 = setmask(st, a, ua ⊻ sa)
                    for sb in SUBS[ub+1][m+1]
                        d = @inbounds T.minors[A, B, sa+1, sb+1]
                        d == 0 && continue
                        w = mulp(v, d); (sga * SSIGN[ub+1, sb+1]) < 0 && (w = negp(w))
                        add!(nxt, setmask(st1, b, ub ⊻ sb), w)
                    end
                end
            end
        end
        cur, nxt = nxt, cur
    end
    tot = Int64(0)
    if !pl.haseps
        for i in cur.order
            s = tot + cur.vals[i]; tot = s >= PRIME ? s - PRIME : s
        end
    else
        # columns in the order of Contact.eps_tail: the momenta inserted into epsilon, then the remaining vectors of each
        # neighbour (in edge order, each in its own vector order); the sign of sorting them is the parity of the
        # inversions, counted as the columns are added to the bit mask
        base = UInt64(0); inv0 = 0
        for j in pl.epsins
            c = pd.kidx[lm[j]]
            (base >> c) & 1 == 1 && return zero(Fp)
            inv0 += count_ones(base >> (c + 1)); base |= UInt64(1) << c
        end
        for i in cur.order
            st = cur.keys[i]; v = cur.vals[i]
            v == 0 && continue
            key = base; inv = inv0; rep = false
            for (a, m) in pl.epsnbrs
                u = getmask(st, a); va = pd.nodevecs[nm[a]]
                while u != 0
                    b = trailing_zeros(u); u &= u - 1
                    c = @inbounds va[b+1]
                    (key >> c) & 1 == 1 && (rep = true; break)        # a repeated vector: the determinant vanishes
                    inv += count_ones(key >> (c + 1)); key |= UInt64(1) << c
                end
                rep && break
            end
            rep && continue
            count_ones(key) == 11 || error("epsilon: $(count_ones(key)) columns")
            ix = colex(key)
            d0 = @inbounds T.det[ix]
            if d0 == typemax(UInt32)
                d = epsdet(T, key); T.det[ix] = UInt32(d)
            else
                d = Int64(d0)
            end
            w = mulp(v, d); isodd(inv) && (w = negp(w))
            s = tot + w; tot = s >= PRIME ? s - PRIME : s
        end
    end
    r = mulp(pre, tot)
    return Fp(pl.sign < 0 ? negp(r) : r, Val(:raw))
end

function epsdet(T::FastTables, key::UInt64)
    pd = T.pd; basis = pd.nodevecs[T.ne]
    cols = [c for c in 0:63 if (key >> c) & 1 == 1]
    M = Fp[pd.gram[basis[r], cols[c]] for r in 1:11, c in 1:11]
    return det_modp(M).v
end

# ------------------------------------------------------------------------------------------------------------------------
# orbit sums
# ------------------------------------------------------------------------------------------------------------------------
# With V(g) = Contact.value(p, pd, lm_g, nm_g) and (gs) the composite (lm_g o lm_s, nm_g o nm_s), the data seen through
# g s are the data seen through g, relabelled by s.  For s in the stabilizer of p the relabelled contraction is p itself
# with its steps permuted, so V(g s) = chi(s) V(g) at every point, with chi(s) = +-1 a character of the stabilizer.  The
# images act(g, p) are equal exactly on the cosets g Stab.  Hence
#     orbit_sum(p) = sum over cosets of V(g) x sum over s of chi(s) = |Stab| x sum over cosets of V(g)  if chi = 1,  0 else.
# chi is read off at the first point where V(identity) != 0, as V(s) / V(identity) (an error if that is not +-1), and kept
# for the later points; until then the orbit sum is taken over the whole group.
mutable struct OrbitPlan{TI<:Integer}
    plan::FastPlan
    cosets::Vector{TI}         # one group index per coset of the stabilizer
    stab::Vector{TI}           # group indices of the stabilizer
    chi::Int8                  # 0 not yet known, 1 trivial character, -1 non-trivial (orbit sum identically zero)
end

"""
    orbit_plan(p::Pattern, grp, nodedeg, ne)

the plan of p and its cosets; `grp` as Contact.group_of.  Costs |G| applications of Contact.act.
"""
function orbit_plan(p::Pattern, grp, nodedeg::Vector{Int}, ne::Int)
    TI = length(grp) < typemax(UInt16) ? UInt16 : Int32
    k0 = key(p); seen = Set{typeof(k0)}(); cos = TI[]; stab = TI[]
    for (i, g) in enumerate(grp)
        k = act(g, p)
        k == k0 && push!(stab, i)
        k in seen && continue
        push!(seen, k); push!(cos, i)
    end
    length(cos) * length(stab) == length(grp) || error("orbit-stabilizer count fails")
    return OrbitPlan{TI}(fast_plan(p, nodedeg, ne), cos, stab, Int8(0))
end

identity_index(grp) = findfirst(g -> g[1] == 1:length(g[1]) && g[2] == 1:length(g[2]), grp)

"""
    fast_orbit_sum(op::OrbitPlan, T::FastTables, grp; ide = identity_index(grp)) -> Fp

equal to Contact.orbit_sum(p, T.pd, grp) for the pattern p of `op`.
"""
function fast_orbit_sum(op::OrbitPlan, T::FastTables, grp; ide::Int = identity_index(grp))
    pl = op.plan
    if op.chi == 0
        v1 = fast_value(pl, T, grp[ide][1], grp[ide][2])
        if iszero(v1)                                      # chi cannot be read here: the whole group
            tot = zero(Fp)
            for (lm, nm) in grp; tot += fast_value(pl, T, lm, nm); end
            return tot
        end
        chi = Int8(1)
        for s in op.stab
            vs = fast_value(pl, T, grp[s][1], grp[s][2])
            if vs == -v1
                chi = Int8(-1)
            elseif vs != v1
                error("V(s) / V(1) is not +-1 on the stabilizer")
            end
        end
        op.chi = chi
    end
    op.chi < 0 && return zero(Fp)
    tot = zero(Fp)
    for g in op.cosets
        tot += fast_value(pl, T, grp[g][1], grp[g][2])
    end
    return tot * Fp(length(op.stab))
end

end # module
