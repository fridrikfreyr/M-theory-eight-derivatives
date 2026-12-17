# The eight-derivative action evaluated on the classical solution of the two-derivative theory: tree amplitudes with
# one insertion of a four-field operator, including exchange and covariantization.  Exact (prime field).
#
#   A_n[O] = multilinear part of  int sqrt(-g) O[g, C]  on  phi_cl = sum of the currents of ../sugra  (all n legs as
#   sources, currents of at most n - 3 particles).
#
# An operator is a sum of monomials of four factors, "R:abcd" = R_{abcd} and "D:abcde" = nabla_a G_{bcde}, every letter
# contracted once with the inverse metric.  At n = 5 one leg more than fields is distributed in three ways:
#   (A) one factor carries a two-particle current: the full Riemann tensor or nabla G of that current (linear part of
#       the two-particle field plus the part quadratic in the one-particle fields);
#   (B) one inverse metric carries a graviton, g^{ab} -> -h^{ab};
#   (C) sqrt(-g) carries a graviton: zero for traceless polarizations.
# One-particle factors are sums of products of vectors (8 terms for R, 24 for nabla G; product polarizations
# e = e1 e2 + e2 e1, c = u1 ^ u2 ^ u3), so that their contractions are products of scalar products.  The two-particle
# tensors are stored packed over ordered index pairs (R: 55 x 55; nabla G: 11 matrices 55 x 55) and are only ever
# evaluated on vectors, through bivectors; no array over all index values is formed.
module Eight

using ..Sugra
using ..Contact: Fp, PRIME
import ..Contact
Contact_det(M) = Contact.det_modp(M)
permsign(p) = Sugra.permsign(p)
using Random

export Point, make_point8, point_from, amplitude8_eps, classical, riemann_packed, nablaG_packed, amplitude8, x8_amplitude, t8t8_monomials, gauge_leg

mdot(a, b) = -a[1] * b[1] + sum(a[i] * b[i] for i in 2:length(a))
rvec(rng, n) = Fp.(rand(rng, 1:PRIME-1, n))
const D = 11

struct Point
    kinds::String
    ks::Vector{Vector{Fp}}
    vecs::Vector{Vector{Fp}}                 # all vectors (lower indices)
    kid::Vector{Int}                         # index of k_i in vecs
    pol::Vector{Vector{Int}}                 # polarization vectors of leg i: (e1, e2) or (u1, u2, u3)
    es::Vector{Matrix{Fp}}
    cs::Vector{Array{Fp,3}}
end

"polarization tensors of a leg from its vectors"
function leg_tensors(kind::Char, v::Vector{Vector{Fp}})
    e = zeros(Fp, D, D); c = zeros(Fp, D, D, D)
    if kind == 'h'
        for a in 1:D, b in 1:D
            e[a, b] = v[1][a] * v[2][b] + v[2][a] * v[1][b]
        end
    else
        u = v
        for a in 1:D, b in 1:D, d in 1:D
            c[a, b, d] = u[1][a] * (u[2][b] * u[3][d] - u[2][d] * u[3][b]) - u[1][b] * (u[2][a] * u[3][d] - u[2][d] * u[3][a]) +
                         u[1][d] * (u[2][a] * u[3][b] - u[2][b] * u[3][a])
        end
    end
    return e, c
end

"random point: momenta from Sugra (dk-dimensional), random product polarizations in the prime field"
function make_point8(rng, kinds::String; dk::Int = D)
    n = length(kinds)
    ks = [Fp.(k) for k in random_kinematics(rng, n, D; dk = dk)]
    vecs = Vector{Vector{Fp}}(); kid = Int[]; pol = Vector{Int}[]; es = Matrix{Fp}[]; cs = Array{Fp,3}[]
    for i in 1:n
        k = ks[i]; push!(vecs, k); push!(kid, length(vecs))
        q = rvec(rng, D)
        while iszero(mdot(q, k)); q = rvec(rng, D); end                       # q.k = 0 happens with small random entries
        tr(v) = v .- (mdot(v, k) / mdot(q, k)) .* q
        if kinds[i] == 'h'
            e1 = tr(rvec(rng, D))
            while iszero(mdot(e1, e1)); e1 = tr(rvec(rng, D)); end
            e2 = tr(rvec(rng, D)); e2 = e2 .- (mdot(e2, e1) / mdot(e1, e1)) .* e1
            v = [e1, e2]
        else
            v = [tr(rvec(rng, D)) for _ in 1:3]
        end
        e, c = leg_tensors(kinds[i], v); push!(es, e); push!(cs, c)
        push!(pol, collect(length(vecs)+1:length(vecs)+length(v))); append!(vecs, v)
    end
    return Point(kinds, ks, vecs, kid, pol, es, cs)
end

"point from given momenta and polarization vectors (two per graviton: e = e1 e2 + e2 e1; three per three-form)"
function point_from(kinds::String, ks::Vector{Vector{Fp}}, pols::Vector{Vector{Vector{Fp}}})
    vecs = Vector{Vector{Fp}}(); kid = Int[]; pol = Vector{Int}[]; es = Matrix{Fp}[]; cs = Array{Fp,3}[]
    for i in eachindex(ks)
        push!(vecs, ks[i]); push!(kid, length(vecs))
        e, c = leg_tensors(kinds[i], pols[i]); push!(es, e); push!(cs, c)
        push!(pol, collect(length(vecs)+1:length(vecs)+length(pols[i]))); append!(vecs, pols[i])
    end
    return Point(kinds, ks, vecs, kid, pol, es, cs)
end

"the same point with leg i replaced by a pure-gauge polarization (e1 = k, or u1 = k)"
function gauge_leg(pt::Point, i::Int)
    vecs = copy(pt.vecs); es = copy(pt.es); cs = copy(pt.cs)
    vecs[pt.pol[i][1]] = pt.ks[i]
    e, c = leg_tensors(pt.kinds[i], [vecs[j] for j in pt.pol[i]]); es[i] = e; cs[i] = c
    return Point(pt.kinds, pt.ks, vecs, pt.kid, pt.pol, es, cs)
end

"currents of at most n - 3 particles with all legs as sources"
classical(pt::Point; kw...) = perturbiner(pt.ks, pt.es, pt.cs; maxsize = max(1, length(pt.ks) - 3), kw...)

"""
R_{lm sn} of the current P (all indices lower), packed: rows (l < m), columns (s < n).
R_{lmsn} = k_s Gamma_{l|mn} - k_n Gamma_{l|ms} + g^{kr} ( Gamma_{r|ms} Gamma_{k|nl} - Gamma_{r|mn} Gamma_{k|sl} ),
with Gamma_{l|mn} the Christoffel symbol of the first kind (linear in h) and the products summed over the splits of P.
"""
function riemann_packed(st::Pert{Fp}, P::Int; connection::Bool = true)
    prs = st.prs; np = length(prs); k = st.k[P+1]; Gl = st.Gl[P+1]
    R = zeros(Fp, np, np)
    @inbounds for (q, (s, n)) in enumerate(prs), (p, (l, m)) in enumerate(prs)
        R[p, q] = k[s] * Gl[l, m, n] - k[n] * Gl[l, m, s]
    end
    for Q2 in Sugra.submasks(P)
        (connection && Q2 != 0 && Q2 != P) || continue
        for Q3 in Sugra.submasks(P ⊻ Q2)
            Q3 == 0 && continue
            Q1 = P ⊻ Q2 ⊻ Q3
            (count_ones(Q1) > 0 && all(iszero, st.ginv[Q1+1])) && continue
            W = reshape(st.ginv[Q1+1] * reshape(st.Gl[Q3+1], D, D * D), D, D, D)        # W[r, a, b] = g^{rk} Gamma_{k|ab}
            A = st.Gl[Q2+1]
            @inbounds for (q, (s, n)) in enumerate(prs), (p, (l, m)) in enumerate(prs)
                x = zero(Fp)
                for r in 1:D
                    x += A[r, m, s] * W[r, n, l] - A[r, m, n] * W[r, s, l]
                end
                R[p, q] += x
            end
        end
    end
    return R
end

"nabla_a G_{bc de} of the current P, packed: 11 matrices over (b < c), (d < e)"
function nablaG_packed(st::Pert{Fp}, P::Int; connection::Bool = true)
    prs = st.prs; np = length(prs); pr = st.pr; sg = st.sg; k = st.k[P+1]
    out = [zeros(Fp, np, np) for _ in 1:D]
    st.hasC || return out
    GP = st.G[P+1]
    if size(GP, 1) == np
        for a in 1:D
            out[a] .= k[a] .* GP
        end
    end
    for Q in Sugra.submasks(P)
        (connection && Q != 0 && Q != P) || continue
        Rm = P ⊻ Q; G = st.G[Rm+1]; Gam = st.Gam[Q+1]
        (size(G, 1) == np && !all(iszero, G) && !all(iszero, Gam)) || continue
        g4(b, c, d, e) = (b == c || d == e) ? zero(Fp) : sg[b, c] * sg[d, e] * G[pr[b, c], pr[d, e]]
        @inbounds for a in 1:D, (q, (d, e)) in enumerate(prs), (p, (b, c)) in enumerate(prs)
            x = zero(Fp)
            for r in 1:D
                x += Gam[r, a, b] * g4(r, c, d, e) + Gam[r, a, c] * g4(b, r, d, e) + Gam[r, a, d] * g4(b, c, r, e) + Gam[r, a, e] * g4(b, c, d, r)
            end
            out[a][p, q] -= x
        end
    end
    return out
end

# ---------------------------------------------------------------------------------------------------------------

"terms (coefficient, vector index per slot) of a one-particle factor: 'R' for a graviton leg, 'D' for a three-form leg"
function field_terms(pt::Point, leg::Int)
    out = Tuple{Fp,Vector{Int}}[]; k = pt.kid[leg]
    if pt.kinds[leg] == 'h'
        e1, e2 = pt.pol[leg]; mh = -Fp(1) / Fp(2)
        for (x, y) in ((e1, e2), (e2, e1))
            push!(out, (mh, [k, x, k, y])); push!(out, (-mh, [x, k, k, y]))
            push!(out, (-mh, [k, x, y, k])); push!(out, (mh, [x, k, y, k]))
        end
    else
        v = vcat(k, pt.pol[leg])
        for p in allperms4()
            push!(out, (Fp(Sugra.permsign(p)), vcat(k, v[p])))
        end
    end
    return out
end
function allperms4()
    out = Vector{Int}[]
    for a in 1:4, b in 1:4, c in 1:4, d in 1:4
        length(unique((a, b, c, d))) == 4 && push!(out, [a, b, c, d])
    end
    return out
end

"switch for the controls of the tests: 1 merge (default), 0 do not merge, -1 merge without the sign (wrong)"
const MERGE_EPS = Ref(1)

"""
The terms of a one-particle factor with the vectors in its slots `es` (those contracted with epsilon) sorted: terms that
differ only by their order there are one term up to the sign of the permutation, and repeated vectors give zero.  Exact
for a contraction with epsilon, and saves up to |es|! in the contraction.
"""
function merge_eps_terms(terms, es::Vector{Int})
    (length(es) < 2 || MERGE_EPS[] == 0) && return terms
    acc = Dict{Vector{Int},Fp}()
    for (c, sl) in terms
        v = sl[es]; p = sortperm(v); w = v[p]
        any(w[i] == w[i+1] for i in 1:length(w)-1) && continue
        s = copy(sl); s[es] = w
        acc[s] = get(acc, s, zero(Fp)) + (permsign(p) == 1 || MERGE_EPS[] == -1 ? c : -c)
    end
    return [(c, s) for (s, c) in acc if !iszero(c)]
end

"letter pairs of a monomial: ((factor, slot), (factor, slot)) in the order of the letters' first appearance"
function letter_pairs(facs::Vector{String})
    pos = Dict{Char,Vector{Tuple{Int,Int}}}(); order = Char[]
    for (f, s) in enumerate(facs), (j, ch) in enumerate(s[3:end])
        haskey(pos, ch) || push!(order, ch)
        push!(get!(pos, ch, Tuple{Int,Int}[]), (f, j))
    end
    return [(pos[ch][1], pos[ch][2]) for ch in order]
end

"""
sum over the terms of the one-particle factors.  `terms[f]` is `nothing` for the factor that carries the dense
tensor; `grams[q]` is the matrix of scalar products used for letter pair q; `dense(args)` evaluates the dense tensor on
the vectors `args` (one per slot); an index pair inside the dense factor is summed over the unit vectors `unit0 + a`.
"""
function contract(terms, pairs, grams, nslots::Vector{Int}, dense; unit0::Int = 0)
    nf = length(terms); fd = findfirst(isnothing, terms)
    selfp = fd === nothing ? Tuple{Int,Int}[] : [(a[2], b[2]) for (a, b) in pairs if a[1] == fd && b[1] == fd]
    order = [f for f in 1:nf if f != fd]
    lastf = [maximum(findfirst(==(x[1]), order) === nothing ? 0 : findfirst(==(x[1]), order) for x in pr) for pr in pairs]
    sel = [Int[] for _ in 1:nf]; args = fd === nothing ? Int[] : zeros(Int, nslots[fd]); tot = Ref(zero(Fp))
    function rec(io::Int, acc::Fp)
        if io > length(order)
            if fd === nothing
                tot[] += acc
            else
                for (a, b) in pairs
                    (a[1] == fd && b[1] == fd) && continue
                    a[1] == fd && (args[a[2]] = sel[b[1]][b[2]])
                    b[1] == fd && (args[b[2]] = sel[a[1]][a[2]])
                end
                if isempty(selfp)
                    tot[] += acc * dense(args)
                else                                           # index pairs inside the dense factor: sum over unit vectors
                    x = zero(Fp)
                    for idx in Iterators.product(ntuple(_ -> 1:D, length(selfp))...)
                        sg = 1
                        for (q, (s1, s2)) in enumerate(selfp)
                            args[s1] = unit0 + idx[q]; args[s2] = unit0 + idx[q]; idx[q] == 1 && (sg = -sg)
                        end
                        x += sg * dense(args)
                    end
                    tot[] += acc * x
                end
            end
            return
        end
        f = order[io]
        for (cf, sl) in terms[f]
            sel[f] = sl; x = acc * cf
            for (q, (a, b)) in enumerate(pairs)
                (lastf[q] == io && a[1] != fd && b[1] != fd) || continue
                x *= grams[q][sel[a[1]][a[2]], sel[b[1]][b[2]]]
                iszero(x) && break
            end
            iszero(x) || rec(io + 1, x)
        end
    end
    rec(1, one(Fp))
    return tot[]
end

"""
contact value of a monomial with every factor on one leg: sum over the terms t_f of the factors of
prod_f c_f(t_f) prod_{f < g} M_fg[t_f, t_g], where M_fg is the product of the scalar products of the letters shared
by f and g.  The matrices M_fg are formed once; the last factor is summed innermost.
"""
function contact_value(terms, pairs, G0::Matrix{Fp})
    nf = length(terms); nt = [length(t) for t in terms]
    M = Dict{Tuple{Int,Int},Matrix{Fp}}()
    for (a, b) in pairs
        f, g = minmax(a[1], b[1]); f == g && error("contact_value: index pair inside one factor")
        sa, sb = a[1] == f ? (a[2], b[2]) : (b[2], a[2])
        X = get!(() -> ones(Fp, nt[f], nt[g]), M, (f, g))
        for t in 1:nt[f], u in 1:nt[g]
            X[t, u] *= G0[terms[f][t][2][sa], terms[g][u][2][sb]]
        end
    end
    links = [[(f, M[(f, g)]) for f in 1:g-1 if haskey(M, (f, g))] for g in 1:nf]
    coef = [Fp[c for (c, _) in terms[f]] for f in 1:nf]; sel = zeros(Int, nf)
    function rec(g::Int, acc::Fp)
        if g == nf
            x = zero(Fp)
            @inbounds for u in 1:nt[g]
                y = coef[g][u]
                for (f, X) in links[g]
                    y *= X[sel[f], u]
                end
                x += y
            end
            return acc * x
        end
        tot = zero(Fp)
        @inbounds for u in 1:nt[g]
            y = acc * coef[g][u]
            for (f, X) in links[g]
                y *= X[sel[f], u]
            end
            iszero(y) && continue
            sel[g] = u; tot += rec(g + 1, y)
        end
        return tot
    end
    return rec(1, one(Fp))
end

"""
`contact_value` with one graviton on an inverse metric: the sum over the pairs q of the contact value with the scalar
product of pair q taken from `Gi`.  Every M_fg is carried with its part of order one in Gi.
"""
function contact_value_insert(terms, pairs, G0::Matrix{Fp}, Gi::Matrix{Fp})
    nf = length(terms); nt = [length(t) for t in terms]
    M0 = Dict{Tuple{Int,Int},Matrix{Fp}}(); M1 = Dict{Tuple{Int,Int},Matrix{Fp}}()
    for (a, b) in pairs
        f, g = minmax(a[1], b[1]); f == g && error("contact_value_insert: index pair inside one factor")
        sa, sb = a[1] == f ? (a[2], b[2]) : (b[2], a[2])
        X0 = get!(() -> ones(Fp, nt[f], nt[g]), M0, (f, g)); X1 = get!(() -> zeros(Fp, nt[f], nt[g]), M1, (f, g))
        for t in 1:nt[f], u in 1:nt[g]
            i = terms[f][t][2][sa]; j = terms[g][u][2][sb]
            X1[t, u] = X1[t, u] * G0[i, j] + X0[t, u] * Gi[i, j]; X0[t, u] *= G0[i, j]
        end
    end
    links = [[(f, M0[(f, g)], M1[(f, g)]) for f in 1:g-1 if haskey(M0, (f, g))] for g in 1:nf]
    coef = [Fp[c for (c, _) in terms[f]] for f in 1:nf]; sel = zeros(Int, nf)
    function rec(g::Int, a0::Fp, a1::Fp)
        tot = zero(Fp)
        @inbounds for u in 1:nt[g]
            y0 = coef[g][u]; y1 = zero(Fp)
            for (f, X0, X1) in links[g]
                x0 = X0[sel[f], u]; x1 = X1[sel[f], u]
                y1 = y1 * x0 + y0 * x1; y0 *= x0
            end
            z0 = a0 * y0; z1 = a1 * y0 + a0 * y1
            (iszero(z0) && iszero(z1)) && continue
            if g == nf
                tot += z1
            else
                sel[g] = u; tot += rec(g + 1, z0, z1)
            end
        end
        return tot
    end
    return rec(1, one(Fp), zero(Fp))
end

"""
the sum over the pairs q of `contract` with the scalar products of pair q taken from `Gi` and all others from `G0`
(no dense factor), in one pass: every partial product carries its part of order zero and of order one in `Gi`.
"""
function contract_insert(terms, pairs, G0::Matrix{Fp}, Gi::Matrix{Fp})
    nf = length(terms)
    lastf = [max(pr[1][1], pr[2][1]) for pr in pairs]; sel = [Int[] for _ in 1:nf]; tot = Ref(zero(Fp))
    byf = [[q for q in eachindex(pairs) if lastf[q] == f] for f in 1:nf]
    function rec(f::Int, a0::Fp, a1::Fp)
        if f > nf
            tot[] += a1; return
        end
        for (cf, sl) in terms[f]
            sel[f] = sl; x0 = a0 * cf; x1 = a1 * cf
            for q in byf[f]
                (a, b) = pairs[q]; i = sel[a[1]][a[2]]; j = sel[b[1]][b[2]]
                g = G0[i, j]; x1 = x1 * g + x0 * Gi[i, j]; x0 *= g
                (iszero(x0) && iszero(x1)) && break
            end
            (iszero(x0) && iszero(x1)) || rec(f + 1, x0, x1)
        end
    end
    rec(1, one(Fp), zero(Fp))
    return tot[]
end

"evaluator of a packed Riemann-type tensor on four vectors, memoized on the second bivector"
function dense_R(Rp::Matrix{Fp}, ups, prs)
    bcache = Dict{Tuple{Int,Int},Vector{Fp}}(); wcache = Dict{Tuple{Int,Int},Vector{Fp}}()
    bv(i, j) = get!(() -> Fp[ups[i][a] * ups[j][b] - ups[i][b] * ups[j][a] for (a, b) in prs], bcache, (i, j))
    return function (args)
        w = get!(() -> Rp * bv(args[3], args[4]), wcache, (args[3], args[4]))
        b = bv(args[1], args[2]); x = zero(Fp)
        @inbounds for p in eachindex(b)
            x += b[p] * w[p]
        end
        return x
    end
end

"evaluator of packed nabla G on five vectors"
function dense_D(DG::Vector{Matrix{Fp}}, ups, prs)
    bcache = Dict{Tuple{Int,Int},Vector{Fp}}(); wcache = Dict{Tuple{Int,Int,Int},Vector{Fp}}()
    bv(i, j) = get!(() -> Fp[ups[i][a] * ups[j][b] - ups[i][b] * ups[j][a] for (a, b) in prs], bcache, (i, j))
    return function (args)
        w = get!(wcache, (args[1], args[4], args[5])) do
            b = bv(args[4], args[5]); acc = zeros(Fp, length(prs))
            for a in 1:D
                iszero(ups[args[1]][a]) || (acc .+= ups[args[1]][a] .* (DG[a] * b))
            end
            acc
        end
        b = bv(args[2], args[3]); x = zero(Fp)
        @inbounds for p in eachindex(b)
            x += b[p] * w[p]
        end
        return x
    end
end

function perms(v::Vector{Int})
    length(v) <= 1 && return [copy(v)]
    out = Vector{Int}[]
    for i in eachindex(v), p in perms(vcat(v[1:i-1], v[i+1:end]))
        push!(out, vcat(v[i], p))
    end
    return out
end

"""
    amplitude8(pt, st, monomials)

`monomials`: list of (coefficient, factors).  The n-point amplitude (n = 4 or 5; a monomial with n factors, which
may include "G:abcd" = G_{abcd}, gives its contact amplitude) of the operator on the classical
solution `st = classical(pt)`.  The keywords switch off parts of the answer and exist for the controls of the tests:
`insertion = false` drops the gravitons carried by the inverse metrics, `connection = false` the terms of the
two-particle tensors that are quadratic in the fields.
"""
function amplitude8(pt::Point, st, monomials; insertion::Bool = true, connection::Bool = true)
    n = length(pt.ks); nv = length(pt.vecs)
    G0 = Fp[mdot(a, b) for a in pt.vecs, b in pt.vecs]
    ups = [Fp[(a == 1 ? -v[a] : v[a]) for a in 1:D] for v in pt.vecs]
    for a in 1:D                                         # unit vectors, for index pairs inside a two-particle tensor
        push!(ups, Fp[b == a ? 1 : 0 for b in 1:D])
    end
    ft = [field_terms(pt, i) for i in 1:n]
    gt = [pt.kinds[i] == 'C' ? [(c, sl[2:end]) for (c, sl) in ft[i]] : nothing for i in 1:n]      # G_{bcde}: drop the momentum slot
    kindof(f) = f[1] == 'R' ? 'h' : 'C'
    termsof(f, leg) = f[1] == 'G' ? gt[leg] : ft[leg]
    tot = zero(Fp)
    # (B) data: g^{ab} -> -h_i^{ab}:  v.w -> -[(v.e1)(e2.w) + (v.e2)(e1.w)]
    Gi = Dict{Int,Matrix{Fp}}()
    if n == 5
        for i in 1:n
            pt.kinds[i] == 'h' || continue
            e1, e2 = pt.pol[i]
            Gi[i] = Fp[-(G0[v, e1] * G0[e2, w] + G0[v, e2] * G0[e1, w]) for v in 1:nv, w in 1:nv]
        end
    end
    # (A) data: two-particle tensors, with their evaluators
    dR = Dict{Int,Any}(); dD = Dict{Int,Any}()
    if n == 5 && any(m -> length(m[2]) == 4, monomials)
        for i in 1:n, j in i+1:n
            P = (1 << (i - 1)) | (1 << (j - 1))
            Rp = riemann_packed(st, P; connection = connection); all(iszero, Rp) || (dR[P] = dense_R(Rp, ups, st.prs))
            DG = nablaG_packed(st, P; connection = connection); all(x -> all(iszero, x), DG) || (dD[P] = dense_D(DG, ups, st.prs))
        end
    end
    # epsilon^{m1 ... m11} (numerical symbol, eps^{0 1 ... 10} = +1) on eleven vectors with lower indices: their determinant,
    # cached by the sorted set of vectors
    epscache = Dict{Vector{Int},Fp}()
    function epsdense(args)
        p = sortperm(args); key = args[p]
        any(key[i] == key[i+1] for i in 1:length(key)-1) && return zero(Fp)
        d = get!(epscache, key) do
            Contact_det(Fp[pt.vecs[v][a] for v in key, a in 1:D])
        end
        return Fp(permsign(p)) * d
    end
    for (cf, facs) in monomials
        pairs = letter_pairs(facs); nsl = [length(f) - 2 for f in facs]; g0 = [G0 for _ in pairs]
        val = zero(Fp)
        ie = findfirst(f -> f[1] == 'E', facs); lf = [f for f in eachindex(facs) if f != ie]
        eslots = [sort([a[1] == ie ? b[2] : a[2] for (a, b) in pairs if (a[1] == ie && b[1] == f) || (b[1] == ie && a[1] == f)]) for f in eachindex(facs)]
        if length(lf) == n                                                   # contact: every factor but epsilon on one leg
            for p in perms(collect(1:n))
                all(kindof(facs[lf[x]]) == pt.kinds[p[x]] for x in 1:n) || continue
                if ie === nothing
                    val += contact_value([termsof(facs[lf[x]], p[x]) for x in 1:n], pairs, G0)
                else
                    terms = Any[nothing for _ in facs]
                    for x in 1:n
                        terms[lf[x]] = merge_eps_terms(termsof(facs[lf[x]], p[x]), eslots[lf[x]])
                    end
                    val += contract(terms, pairs, g0, nsl, epsdense)
                end
            end
        elseif ie !== nothing
            error("amplitude8: a monomial with epsilon is evaluated only as a contact term (one factor per leg)")
        elseif n == 4 || length(facs) != 4 || any(f -> f[1] == 'G', facs)
            error("amplitude8: monomials of four factors R, D (any n <= 5), or of n factors R, D, G (contact)")
        else
            for fd in 1:4, i in 1:n, j in i+1:n                                   # (A)
                P = (1 << (i - 1)) | (1 << (j - 1))
                ev = get(facs[fd][1] == 'R' ? dR : dD, P, nothing)
                ev === nothing && continue
                rest = [l for l in 1:n if l != i && l != j]; others = [f for f in 1:4 if f != fd]
                for p in perms(rest)
                    all(kindof(facs[others[x]]) == pt.kinds[p[x]] for x in 1:3) || continue
                    terms = Any[nothing for _ in 1:4]
                    for x in 1:3
                        terms[others[x]] = ft[p[x]]
                    end
                    val += contract(terms, pairs, g0, nsl, ev; unit0 = nv)
                end
            end
            selfpair = any(a[1] == b[1] for (a, b) in pairs)                   # Ricci terms: the general contraction
            for (i, gi) in Gi                                                     # (B)
                insertion || break
                rest = [l for l in 1:n if l != i]
                for p in perms(rest)
                    all(kindof(facs[f]) == pt.kinds[p[f]] for f in 1:4) || continue
                    terms = Any[ft[p[f]] for f in 1:4]
                    val += selfpair ? contract_insert(terms, pairs, G0, gi) : contact_value_insert(terms, pairs, G0, gi)
                end
            end
        end
        tot += cf * val
    end
    return tot
end

"""
    x8_amplitude(pt)

Contact amplitude of  eps^{a1 a2 a3 b1 ... b8} C_{a1 a2 a3} [ tr R^4 - (1/4) (tr R^2)^2 ]_{b1 ... b8}  on one three-form
leg and four graviton legs (linearized curvatures), with (tr R^4)_{b1...b8} = R_{b1 b2}{}^m{}_n R_{b3 b4}{}^n{}_p
R_{b5 b6}{}^p{}_q R_{b7 b8}{}^q{}_m and the numerical symbol eps^{0 1 ... 10} = +1.  Returns the two traces separately.
"""
function x8_amplitude(pt::Point)
    n = length(pt.ks); ic = findfirst(==('C'), pt.kinds); hs = [i for i in 1:n if i != ic]
    (n == 5 && length(hs) == 4) || error("x8_amplitude: one three-form and four gravitons")
    G0 = Fp[mdot(a, b) for a in pt.vecs, b in pt.vecs]
    ft = [field_terms(pt, i) for i in hs]; M = zeros(Fp, D, D)
    for (j, v) in enumerate(pt.pol[ic])
        M[j, :] = pt.vecs[v]
    end
    t4 = zero(Fp); t22 = zero(Fp)
    for a in ft[1], b in ft[2], c in ft[3], d in ft[4]
        T = (a, b, c, d); cf = a[1] * b[1] * c[1] * d[1]
        for f in 1:4
            M[2*f+2, :] = pt.vecs[T[f][2][1]]; M[2*f+3, :] = pt.vecs[T[f][2][2]]
        end
        dt = cf * Contact_det(copy(M)); iszero(dt) && continue
        g(x, y) = G0[T[x][2][4], T[y][2][3]]                       # (M_x M_y): second trace index of x with the first of y
        for p in perms([2, 3, 4])                                  # the form part is symmetric in the factors: sum over the trace orders
            t4 += dt * g(1, p[1]) * g(p[1], p[2]) * g(p[2], p[3]) * g(p[3], 1)
        end
        t22 += Fp(2) * dt * (g(1, 2) * g(2, 1) * g(3, 4) * g(4, 3) + g(1, 3) * g(3, 1) * g(2, 4) * g(4, 2) + g(1, 4) * g(4, 1) * g(2, 3) * g(3, 2))
    end
    return Fp(24) * t4, Fp(24) * t22                      # 4: assignments per trace order; 3!: eps C_{abc} = 3! det(u1, u2, u3, ...)
end

"""
    amplitude8_eps(pt, st, monomials; insertion = true, connection = true)

Five-point amplitude of monomials with one epsilon factor "E:(11 letters)" and four factors R, D, on the classical
solution.  (A) one of the four factors carries a two-particle current; epsilon and that tensor T share k indices,
summed as  sum_A omega_A T~_A  over increasing index sets A, with omega_A the epsilon with its other slots filled
(determinants, cached by those vectors) and T~_A the tensor antisymmetrized over its linked slots (cached by the vectors
on its other slots).  (B) a graviton on one inverse metric of a pair not attached to epsilon.  Epsilon is the
numerical symbol (a density), so there is no graviton on sqrt(-g).
"""
function amplitude8_eps(pt::Point, st, monomials; insertion::Bool = true, connection::Bool = true)
    n = length(pt.ks); n == 5 || error("amplitude8_eps: five points")
    nv = length(pt.vecs)
    G0 = Fp[mdot(a, b) for a in pt.vecs, b in pt.vecs]
    ups = [Fp[(a == 1 ? -v[a] : v[a]) for a in 1:D] for v in pt.vecs]
    for a in 1:D
        push!(ups, Fp[b == a ? 1 : 0 for b in 1:D])                  # unit vectors nv + a (lower components delta)
    end
    low = vcat([pt.vecs[v] for v in 1:nv], [Fp[b == a ? 1 : 0 for b in 1:D] for a in 1:D])
    ft = [field_terms(pt, i) for i in 1:n]; kindof(f) = f[1] == 'R' ? 'h' : 'C'
    epscache = Dict{Vector{Int},Fp}()
    function epsval(args)
        p = sortperm(args); key = args[p]
        any(key[i] == key[i+1] for i in 1:length(key)-1) && return zero(Fp)
        return Fp(permsign(p)) * get!(() -> Contact_det(Fp[low[v][a] for v in key, a in 1:D]), epscache, key)
    end
    Gi = Dict{Int,Matrix{Fp}}()
    for i in 1:n
        pt.kinds[i] == 'h' || continue
        e1, e2 = pt.pol[i]
        Gi[i] = Fp[-(G0[v, e1] * G0[e2, w] + G0[v, e2] * G0[e1, w]) for v in 1:nv, w in 1:nv]
    end
    dR = Dict{Int,Any}(); dD = Dict{Int,Any}()
    for i in 1:n, j in i+1:n
        P = (1 << (i - 1)) | (1 << (j - 1))
        Rp = riemann_packed(st, P; connection = connection); all(iszero, Rp) || (dR[P] = dense_R(Rp, ups, st.prs))
        DG = nablaG_packed(st, P; connection = connection); all(x -> all(iszero, x), DG) || (dD[P] = dense_D(DG, ups, st.prs))
    end
    subsets = Dict(k => collect_subsets(D, k) for k in 0:5)
    tot = zero(Fp)
    for (cf, facs) in monomials
        ie = findfirst(f -> f[1] == 'E', facs); lf = [f for f in eachindex(facs) if f != ie]; length(lf) == 4 || error("amplitude8_eps: E and four factors")
        pairs = letter_pairs(facs); nsl = [length(f) - 2 for f in facs]
        val = zero(Fp)
        # (A): factor fd on the pair P, epsilon and fd dense
        for fd in lf, i in 1:n, j in i+1:n
            P = (1 << (i - 1)) | (1 << (j - 1)); ev = get(facs[fd][1] == 'R' ? dR : dD, P, nothing); ev === nothing && continue
            links = [(a[1] == ie ? (a[2], b[2]) : (b[2], a[2])) for (a, b) in pairs if (a[1] == ie && b[1] == fd) || (a[1] == fd && b[1] == ie)]
            k = length(links); omcache = Dict{Vector{Int},Vector{Fp}}(); ptcache = Dict{Vector{Int},Vector{Fp}}()
            function leaf(ea::Vector{Int}, ta::Vector{Int})
                k == 0 && return epsval(ea) * ev(ta)
                om = get!(omcache, copy(ea)) do
                    x = copy(ea)
                    [begin
                        for (q, (se, _)) in enumerate(links); x[se] = nv + A[q]; end
                        epsval(x)
                     end for A in subsets[k]]
                end
                tt = get!(ptcache, copy(ta)) do
                    y = copy(ta)
                    [begin
                        s = zero(Fp)
                        for sg in perms(collect(1:k))
                            for (q, (_, st_)) in enumerate(links); y[st_] = nv + A[sg[q]]; end
                            s += Fp(permsign(sg)) * ev(y)
                        end
                        s
                     end for A in subsets[k]]
                end
                x = zero(Fp)
                @inbounds for q in eachindex(om)
                    x += om[q] * tt[q]
                end
                return x
            end
            rest = [l for l in 1:n if l != i && l != j]; others = [f for f in lf if f != fd]
            for p in perms(rest)
                all(kindof(facs[others[x]]) == pt.kinds[p[x]] for x in 1:3) || continue
                terms = Any[nothing for _ in facs]
                for x in 1:3
                    terms[others[x]] = ft[p[x]]
                end
                val += contract2(terms, pairs, G0, nsl, ie, fd, leaf)
            end
        end
        # (B): a graviton on the inverse metric of a pair not attached to epsilon
        if insertion
            for (i, gi) in Gi
                rest = [l for l in 1:n if l != i]
                for p in perms(rest)
                    all(kindof(facs[lf[x]]) == pt.kinds[p[x]] for x in 1:4) || continue
                    terms = Any[nothing for _ in facs]
                    for x in 1:4
                        terms[lf[x]] = ft[p[x]]
                    end
                    for (q, (a, b)) in enumerate(pairs)
                        (a[1] == ie || b[1] == ie) && continue
                        gr = [G0 for _ in pairs]; gr[q] = gi
                        val += contract(terms, pairs, gr, nsl, epsval)
                    end
                end
            end
        end
        tot += cf * val
    end
    return tot
end

"increasing k-subsets of 1:m"
function collect_subsets(m::Int, k::Int)
    out = Vector{Int}[]
    function rec(start, cur)
        length(cur) == k && (push!(out, copy(cur)); return)
        for a in start:m
            push!(cur, a); rec(a + 1, cur); pop!(cur)
        end
    end
    rec(1, Int[])
    return out
end

"""
sum over the terms of the one-particle factors with two dense factors fe (epsilon) and fd (a two-particle tensor);
pairs between fe and fd are left to `leaf(eargs, targs)` (their slots hold 0).
"""
function contract2(terms, pairs, G0::Matrix{Fp}, nslots::Vector{Int}, fe::Int, fd::Int, leaf)
    nf = length(terms); order = [f for f in 1:nf if f != fe && f != fd]
    pos = Dict(f => i for (i, f) in enumerate(order))
    lastf = [(a[1] in (fe, fd) || b[1] in (fe, fd)) ? 0 : max(pos[a[1]], pos[b[1]]) for (a, b) in pairs]
    sel = [Int[] for _ in 1:nf]; ea = zeros(Int, nslots[fe]); ta = zeros(Int, nslots[fd]); tot = Ref(zero(Fp))
    function rec(io::Int, acc::Fp)
        if io > length(order)
            fill!(ea, 0); fill!(ta, 0)
            for (a, b) in pairs
                for (x, y) in ((a, b), (b, a))
                    x[1] == fe && !(y[1] in (fe, fd)) && (ea[x[2]] = sel[y[1]][y[2]])
                    x[1] == fd && !(y[1] in (fe, fd)) && (ta[x[2]] = sel[y[1]][y[2]])
                end
            end
            tot[] += acc * leaf(ea, ta)
            return
        end
        f = order[io]
        for (cf, sl) in terms[f]
            sel[f] = sl; x = acc * cf
            for (q, (a, b)) in enumerate(pairs)
                lastf[q] == io || continue
                x *= G0[sel[a[1]][a[2]], sel[b[1]][b[2]]]
                iszero(x) && break
            end
            iszero(x) || rec(io + 1, x)
        end
    end
    rec(1, one(Fp))
    return tot[]
end

"t8 t8 R^4 with t8 = 8 [tr(1234) + tr(1324) + tr(1342)] - 2 [tr12 tr34 + tr13 tr24 + tr14 tr23] as 36 monomials"
function t8t8_monomials()
    structs = Tuple{Int,Vector{Tuple{Int,Int}}}[]                 # coefficient, index labels (first, second) of factor 1..4
    for ord in ([1, 2, 3, 4], [1, 3, 2, 4], [1, 3, 4, 2])
        lab = Vector{Tuple{Int,Int}}(undef, 4)
        for (pos, f) in enumerate(ord)
            lab[f] = (pos, pos % 4 + 1)                           # F_{ord1, pq} F_{ord2, qr} F_{ord3, rs} F_{ord4, sp}
        end
        push!(structs, (8, lab))
    end
    for (a, b, c, d) in ((1, 2, 3, 4), (1, 3, 2, 4), (1, 4, 2, 3))
        lab = Vector{Tuple{Int,Int}}(undef, 4)
        lab[a] = (1, 2); lab[b] = (2, 1); lab[c] = (3, 4); lab[d] = (4, 3)
        push!(structs, (-2, lab))
    end
    out = Tuple{Fp,Vector{String}}[]
    L1 = "abcd"; L2 = "efgh"
    for (c1, l1) in structs, (c2, l2) in structs
        push!(out, (Fp(c1 * c2), ["R:" * L1[l1[f][1]] * L1[l1[f][2]] * L2[l2[f][1]] * L2[l2[f][2]] for f in 1:4]))
    end
    return out
end

end # module
