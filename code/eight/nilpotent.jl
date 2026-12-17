# nilpotent.jl -- the amplitude of an eight-derivative operator on the classical solution by graded tensor products.
# Same quantity as amplitude8n (amplitude_n.jl): the multilinear part, in all n legs, of int sqrt(-g) O on the classical
# solution.  Instead of enumerating the ways of giving the legs to the factors, every field is a graded tensor: for each
# subset P of the legs (a bit mask) the dense P-component, i.e. a polynomial in nilpotent variables x_1..x_n (x_i^2 = 0).
# A product of two graded tensors is the convolution over disjoint subsets; the amplitude is the coefficient of the full
# subset.  A monomial is evaluated as a tensor network:
#   1. every factor (R_{abcd}, nabla_a G_{bcde}, G_{abcd}, C_{abc}) as a graded dense lower tensor (riemann_packed etc.);
#   2. for every index pair one slot is raised with the graded inverse metric (eta^{-1} + st.ginv[T]); a pair inside one
#      factor is then a trace;
#   3. the factors are contracted pairwise (greedy order), each contraction one exact modular matrix product per subset
#      of the first factor (Float64 BLAS on 16-bit halves, exact for inner dimension up to 2^20);
#   4. the scalar is multiplied by the graded sqrt(-g) and the full subset read off.
# Subsets that leave too few legs for the factors still to come are dropped as they arise.
# Memory: one graded tensor of rank r holds at most (number of subsets) x 11^r numbers (nabla G at six points: 41 x
# 161 051, 53 MB); intermediates are freed after each contraction.
#   amplitude_nil(pt, st, monomials)     monomials as for amplitude8n, with or without epsilon
# A monomial with the numerical epsilon (a density: no sqrt(-g), no metric on its slots): the epsilon slots of each factor
# are antisymmetrized into a packed index over sorted sets (at most C(11, 5) = 462 values), carried as the last dimension
# of the tensor; joining two tensors contracts their common ordinary slots and wedges their packed indices,
# e_J ^ e_I = (-1)^#{(j, i): j in J, i in I, j > i} e_{J u I}; the order in which the epsilon letters were absorbed gives
# one overall permutation sign.
isdefined(Main, :Eight) || (include(joinpath(@__DIR__, "../sugra/Sugra.jl")); include(joinpath(@__DIR__, "../contact/Contact.jl")); include(joinpath(@__DIR__, "Eight.jl")))
using .Sugra, .Contact, .Eight, Random, Printf, LinearAlgebra

const NDIM = 11
const GT = Dict{Int,Array{Fp}}

"exact product of matrices over F_p: four Float64 products of the 16-bit halves"
function mm_modp(A::AbstractMatrix{Fp}, B::AbstractMatrix{Fp})
    size(A, 2) <= 2^20 || error("mm_modp: inner dimension above 2^20")
    hv(M) = (V = map(x -> x.v, M); (Float64.(V .>> 16), Float64.(V .& 0xffff)))
    Ah, Al = hv(A); Bh, Bl = hv(B)
    return mm_halves(Ah, Al, Bh, Bl)
end

# Float64 work arrays of mm_halves, reused between calls (grown, never shrunk; one process is one thread)
const MM_BUF = [Float64[] for _ in 1:3]
mm_work(i::Int, m::Int, n::Int) = (v = MM_BUF[i]; length(v) < m * n && resize!(v, m * n); reshape(view(v, 1:m*n), m, n))
const R32 = Int64(2)^32 % PRIME

"permute slots `ia` of A to the end and reshape to a matrix (free x contracted)"
function as_rows(A::Array{Fp}, ia::Vector{Int})
    fa = setdiff(1:ndims(A), ia)
    Ap = isempty(ia) || ia == collect(ndims(A)-length(ia)+1:ndims(A)) ? A : permutedims(A, vcat(fa, ia))
    return reshape(Ap, prod(size(A)[fa]; init = 1), NDIM^length(ia)), size(A)[fa]
end
function as_cols(B::Array{Fp}, ib::Vector{Int})
    fb = setdiff(1:ndims(B), ib)
    Bp = isempty(ib) || ib == collect(1:length(ib)) ? B : permutedims(B, vcat(ib, fb))
    return reshape(Bp, NDIM^length(ib), prod(size(B)[fb]; init = 1)), size(B)[fb]
end

"""
graded contraction: for disjoint subsets P of A and Q of B with keep(P | Q), sum of A_P (slots ia) contracted with B_Q
(slots ib); free slots of A first, then of B.  One matrix product per subset of A, against all compatible B_Q at once.
"""
function gcontract(A::GT, ia::Vector{Int}, B::GT, ib::Vector{Int}, keep)
    out = GT(); isempty(A) && return out; isempty(B) && return out
    Bm = Dict(Q => as_cols(b, ib) for (Q, b) in B)
    for (P, a) in A
        Qs = [Q for Q in keys(B) if P & Q == 0 && keep(P | Q)]
        isempty(Qs) && continue
        Ar, fsa = as_rows(a, ia)
        Bc = reduce(hcat, [Bm[Q][1] for Q in Qs]); fsb = Bm[Qs[1]][2]; w = prod(fsb; init = 1)
        M = mm_modp(Ar, Bc)
        for (j, Q) in enumerate(Qs)
            blk = reshape(M[:, (j-1)*w+1:j*w], (fsa..., fsb...))
            R = P | Q
            haskey(out, R) ? (out[R] .+= blk) : (out[R] = copy(blk))
        end
    end
    return out
end

"trace over slots i and j of every component"
function gtrace(A::GT, i::Int, j::Int)
    out = GT()
    for (P, a) in A
        r = ndims(a); rest = setdiff(1:r, [i, j])
        ap = reshape(permutedims(a, vcat([i, j], rest)), NDIM, NDIM, :)
        t = sum(ap[x, x, :] for x in 1:NDIM)
        out[P] = reshape(t, size(a)[rest])
    end
    return out
end

"the factors of the classical solution as graded dense lower tensors (cached per kind)"
function nil_factors(pt, st)
    n = length(pt.ks); maxs = n - 3; prs = st.prs; np = length(prs); pr = st.pr; sg = st.sg
    masks = [P for P in 1:(1<<n)-1 if count_ones(P) <= maxs]
    cache = Dict{Char,GT}()
    unpack4(M) = (T = zeros(Fp, NDIM, NDIM, NDIM, NDIM);
                  for a in 1:NDIM, b in 1:NDIM, c in 1:NDIM, d in 1:NDIM
                      (a == b || c == d) && continue
                      T[a, b, c, d] = Fp(sg[a, b] * sg[c, d]) * M[pr[a, b], pr[c, d]]
                  end; T)
    function fac(kind::Char)
        get!(cache, kind) do
            F = GT()
            for P in masks
                if kind == 'R'
                    Rp = riemann_packed(st, P); all(iszero, Rp) || (F[P] = unpack4(Rp))
                elseif kind == 'D'
                    DG = nablaG_packed(st, P); all(x -> all(iszero, x), DG) && continue
                    T = zeros(Fp, NDIM, NDIM, NDIM, NDIM, NDIM)
                    for a in 1:NDIM
                        T[a, :, :, :, :] = unpack4(DG[a])
                    end
                    F[P] = T
                elseif kind == 'G'
                    (st.hasC && size(st.G[P+1], 1) == np && !all(iszero, st.G[P+1])) && (F[P] = unpack4(st.G[P+1]))
                elseif kind == 'C'
                    all(iszero, st.C[P+1]) || (F[P] = copy(st.C[P+1]))
                else
                    error("nil_factors: factor $kind")
                end
            end
            F
        end
    end
    etainv = Fp[a == b ? (a == 1 ? -1 : 1) : 0 for a in 1:NDIM, b in 1:NDIM]
    ginv = GT(0 => etainv); sq = GT(0 => fill(one(Fp)))
    for T in 1:(1<<n)-1
        count_ones(T) <= maxs || continue
        all(iszero, st.ginv[T+1]) || (ginv[T] = copy(st.ginv[T+1]))
        iszero(st.s[T+1]) || (sq[T] = fill(st.s[T+1]))
    end
    cmask = sum((1 << (i - 1) for i in 1:n if any(!iszero, pt.cs[i])); init = 0)   # legs with a three-form polarization
    return (fac = fac, ginv = ginv, sqrtg = sq, n = n, prep = Dict{Any,GT}(), cmask = cmask)
end

"""
the multilinear part of int sqrt(-g) sum_m c_m O_m on the classical solution (int O for epsilon monomials), as
amplitude8n; `nf` = nil_factors(pt, st) may be passed to share the graded factors (and the prepared ones) between calls
"""
function amplitude_nil(pt, st, monomials; sqrtg::Bool = true, nf = nil_factors(pt, st))
    tot = zero(Fp)
    for (cf, facs) in monomials
        tot += cf * monomial_nil(facs, nf; sqrtg = sqrtg)
    end
    return tot
end

"""
a factor prepared for one monomial: slots `raised` raised with the graded inverse metric, the pairs `tr` (original slot
positions) traced, the epsilon slots `es` (original positions, in epsilon order) antisymmetrized; cached in nf.prep
"""
function prep_factor(nf, kind::Char, raised::Vector{Int}, tr::Vector{Tuple{Int,Int}}, es::Vector{Int}, nfac::Int)
    key = (kind, raised, tr, es, nfac); haskey(nf.prep, key) && return nf.prep[key]
    g = prep_factor_compute(nf, kind, raised, tr, es, nfac)
    gb(x) = sum((sizeof(a) for a in values(x)); init = 0)
    sum((gb(x) for x in values(nf.prep)); init = 0) + gb(g) > PREP_BUDGET[] && empty!(nf.prep)
    nf.prep[key] = g
    return g
end

"bytes the cache of prepared factors may hold before it is emptied (the factors are recomputed when needed again)"
const PREP_BUDGET = Ref(1_000_000_000)

function prep_factor_compute(nf, kind::Char, raised::Vector{Int}, tr::Vector{Tuple{Int,Int}}, es::Vector{Int}, nfac::Int)
    let
        n = nf.n; keep1(M) = count_ones(M) <= n - (nfac - 1)
        g = nf.fac(kind); isempty(g) && return g
        for j in raised
            R = gcontract(nf.ginv, [2], g, [j], keep1)
            r = ndims(first(values(g))); perm = vcat(collect(2:j), [1], collect(j+1:r))
            g = GT(P => permutedims(a, perm) for (P, a) in R)
            isempty(g) && return g
        end
        cur = collect(1:ndims(first(values(g))))
        for (i, j) in tr
            g = gtrace(g, findfirst(==(i), cur), findfirst(==(j), cur)); filter!(x -> x != i && x != j, cur)
        end
        isempty(es) ? g : antisym(g, [findfirst(==(e), cur) for e in es])
    end
end

"one monomial on the classical solution: the multilinear part in all legs"
function monomial_nil(facs::Vector{String}, nf; sqrtg::Bool = true)
    n = nf.n; full = (1 << n) - 1
    ie = findfirst(f -> f[1] == 'E', facs); elab = ie === nothing ? Char[] : collect(facs[ie][3:end])
    fl = [f for f in eachindex(facs) if f != ie]; nfac = length(fl)
    seen = Set{Char}(); ts = NilT[]
    # a factor G, D (nabla G) or C is non-zero only on subsets with a three-form leg: gk counts them per tensor, fk the factors
    gk = [facs[f][1] in "GDC" ? 1 : 0 for f in fl]; fk = ones(Int, nfac)
    sum(gk) > count_ones(nf.cmask) && return zero(Fp)
    for f in fl
        lab = collect(facs[f][3:end])
        raised = Int[]
        for (j, c) in enumerate(lab)
            c in elab && continue
            c in seen ? push!(raised, j) : push!(seen, c)
        end
        tr = Tuple{Int,Int}[]
        for c in unique(lab)
            q = findall(==(c), lab); length(q) == 2 && push!(tr, (q[1], q[2]))
        end
        ep = sort([(findfirst(==(c), elab), j) for (j, c) in enumerate(lab) if c in elab])
        es = [j for (_, j) in ep]
        g = prep_factor(nf, facs[f][1], raised, tr, es, nfac)
        isempty(g) && return zero(Fp)
        trpos = Set(vcat([i for (i, _) in tr], [j for (_, j) in tr]))
        open = [lab[j] for j in eachindex(lab) if !(j in trpos) && !(lab[j] in elab)]
        push!(ts, NilT(g, open, length(es), [p for (p, _) in ep]))
    end
    order = ie === nothing ? nothing : get!(() -> eps_order([t.lab for t in ts], [t.k for t in ts])[2], EPS_ORDER, facs)
    step = 0
    while length(ts) > 1
        best = (0, 0, -1, typemax(Int))
        if order === nothing
            for x in eachindex(ts), y in eachindex(ts)
                x < y || continue
                c = length(intersect(ts[x].lab, ts[y].lab)); sz = NDIM^(length(ts[x].lab) + length(ts[y].lab) - 2c) * length(LAM[ts[x].k+ts[y].k+1])
                (c > best[3] || (c == best[3] && sz < best[4])) && (best = (x, y, c, sz))
            end
        else
            step += 1; best = (order[step]..., 0, 0)
        end
        x, y = best[1], best[2]
        og = sum(gk) - gk[x] - gk[y]; of = sum(fk) - fk[x] - fk[y]          # what the other tensors still need
        keep(M) = count_ones(M) <= n - of && count_ones(nf.cmask & (full ⊻ M)) >= og
        J = nil_join(ts[x], ts[y], keep)
        deleteat!(ts, y); ts[x] = J; gk[x] += gk[y]; fk[x] += fk[y]; deleteat!(gk, y); deleteat!(fk, y)
        isempty(J.g) && return zero(Fp)
    end
    S = ts[1]; isempty(S.lab) || error("monomial_nil: open slots left")
    if ie !== nothing
        S.k == NDIM || error("monomial_nil: epsilon not saturated")
        return haskey(S.g, full) ? Fp(Sugra.permsign(S.seq)) * S.g[full][1] : zero(Fp)
    end
    val = zero(Fp)
    for (M, a) in S.g
        if sqrtg
            U = full ⊻ M; haskey(nf.sqrtg, U) && (val += a[1] * nf.sqrtg[U][])
        else
            M == full && (val += a[1])
        end
    end
    return val
end

# ---------------------------------------------------------------------------------------------------------------
# epsilon monomials

"sorted k-subsets of 1:11 in lexicographic order, and their positions"
function lam_sets(k::Int)
    out = Vector{Int}[]
    rec(start, cur) = length(cur) == k ? push!(out, copy(cur)) : for a in start:NDIM; push!(cur, a); rec(a + 1, cur); pop!(cur); end
    rec(1, Int[]); return out
end
const LAM = [lam_sets(k) for k in 0:NDIM]
const LAMIDX = [Dict(c => i for (i, c) in enumerate(LAM[k+1])) for k in 0:NDIM]
const WEDGE = Dict{Tuple{Int,Int},Vector{NTuple{4,Int}}}()
"table of e_J ^ e_I: (index of J, index of I, index of J u I, sign) for disjoint J (size kx), I (size ky)"
wedge_table(kx::Int, ky::Int) = get!(WEDGE, (kx, ky)) do
    t = NTuple{4,Int}[]
    for (jx, J) in enumerate(LAM[kx+1]), (iy, I) in enumerate(LAM[ky+1])
        isempty(intersect(J, I)) || continue
        inv = count(j > i for j in J for i in I)
        push!(t, (jx, iy, LAMIDX[kx+ky+1][sort(vcat(J, I))], iseven(inv) ? 1 : -1))
    end
    t
end

"a graded tensor of a monomial: open slot letters (dimension order), then a packed epsilon index if k > 0"
mutable struct NilT
    g::GT
    lab::Vector{Char}
    k::Int
    seq::Vector{Int}                      # epsilon positions absorbed, in order
end

"""
join order of an epsilon monomial (pairs (x, y), x < y, on the shrinking list of tensors: y is joined into x): the
exhaustive minimum of the numbers written, sum over the joins of 11^(open letters after) * C(11, kx) * C(11 - kx, ky)
(the disjoint pairs of packed sets); five factors have 180 orders
"""
function eps_order(labs::Vector{Vector{Char}}, ks::Vector{Int})
    length(labs) == 1 && return (0.0, Tuple{Int,Int}[])
    bst = (Inf, Tuple{Int,Int}[])
    for x in eachindex(labs), y in eachindex(labs)
        x < y || continue
        c = intersect(labs[x], labs[y]); nl = vcat(setdiff(labs[x], c), setdiff(labs[y], c))
        cost = Float64(NDIM)^(length(nl) + length(c)) * binomial(NDIM, ks[x]) * binomial(NDIM - ks[x], ks[y])
        l2 = copy(labs); k2 = copy(ks); l2[x] = nl; k2[x] = ks[x] + ks[y]; deleteat!(l2, y); deleteat!(k2, y)
        c2, s2 = eps_order(l2, k2)
        cost + c2 < bst[1] && (bst = (cost + c2, vcat([(x, y)], s2)))
    end
    return bst
end
const EPS_ORDER = Dict{Vector{String},Vector{Tuple{Int,Int}}}()

"all permutations of 1:k"
allperms_nil(k::Int) = k == 0 ? [Int[]] : [vcat(p[1:i-1], [k], p[i:end]) for p in allperms_nil(k - 1) for i in 1:k]

"antisymmetrize slots es (in this order) of every component into a packed last dimension"
function antisym(g::GT, es::Vector{Int})
    k = length(es); out = GT()
    ps = allperms_nil(k)
    for (P, a) in g
        r = ndims(a); os = setdiff(1:r, es)
        A = reshape(permutedims(a, vcat(os, es)), prod(size(a)[os]; init = 1), NDIM^k)
        B = zeros(Fp, size(A, 1), length(LAM[k+1]))
        for (t, I) in enumerate(LAM[k+1]), p in ps
            col = 1 + sum((I[p[j]] - 1) * NDIM^(j - 1) for j in 1:k)
            sg = Sugra.permsign(p)
            B[:, t] .+= sg == 1 ? A[:, col] : -A[:, col]
        end
        out[P] = reshape(B, (size(a)[os]..., length(LAM[k+1])))
    end
    return out
end

"""
exact product over F_p from the 16-bit halves (A = 2^16 Ah + Al, entries in [0, p), inner dimension K <= 2^20): the
three Float64 products hh = Ah Bh < 2^50, mid = Ah Bl + Al Bh < 2^52, ll = Al Bl < 2^52 are exact integers, and
(hh mod p) 2^32 + (mid mod p) 2^16 + ll < 2^63 is reduced once (2^32 as R32 = 2^32 mod p).  The work arrays are reused,
the result is a new matrix.
"""
function mm_halves(Ah, Al, Bh, Bl)
    m, n = size(Ah, 1), size(Bh, 2)
    hh = mm_work(1, m, n); mid = mm_work(2, m, n); ll = mm_work(3, m, n)
    mul!(hh, Ah, Bh); mul!(mid, Ah, Bl); mul!(mid, Al, Bh, 1.0, 1.0); mul!(ll, Al, Bl)
    out = Matrix{Fp}(undef, m, n)
    @inbounds @simd for i in 1:m*n
        h = unsafe_trunc(Int64, hh[i]) % PRIME; md = unsafe_trunc(Int64, mid[i]) % PRIME; l = unsafe_trunc(Int64, ll[i])
        out[i] = Fp((h * R32 + md * 65536 + l) % PRIME, Val(:raw))
    end
    return out
end
halves_nil(M) = (V = map(x -> x.v, M); (Float64.(V .>> 16), Float64.(V .& 0xffff)))

"""
join of two tensors that both carry a packed epsilon index: contract the common letters and wedge, forming only the
pairs (J, I) of disjoint sets (the outer product of the two packed indices is never built).  One exact product per
packed set of the side with fewer of them, against the blocks of the other side whose sets are disjoint from it.
Output dimensions: free slots of X, free slots of Y, packed index of size C(11, kx + ky).
"""
function gcontract_wedge(X::NilT, ia::Vector{Int}, Y::NilT, ib::Vector{Int}, keep)
    out = GT(); (isempty(X.g) || isempty(Y.g)) && return out
    tab = wedge_table(X.k, Y.k); cx = length(LAM[X.k+1]); cy = length(LAM[Y.k+1]); cn = length(LAM[X.k+Y.k+1])
    a1 = first(values(X.g)); b1 = first(values(Y.g))
    Rx = prod(size(a1)[setdiff(1:ndims(a1), ia)]; init = 1) ÷ cx; Ry = prod(size(b1)[setdiff(1:ndims(b1), ib)]; init = 1) ÷ cy
    # loop over the packed sets of the side with more free components (a view, no copy); the other side's blocks of
    # the disjoint sets are gathered (contiguous column blocks): copies cost 1/max(Rx, Ry) of the products
    byx = Rx >= Ry
    grp = [NTuple{3,Int}[] for _ in 1:(byx ? cx : cy)]
    for (jx, iy, t, sg) in tab
        byx ? push!(grp[jx], (iy, t, sg)) : push!(grp[iy], (jx, t, sg))
    end
    BH = Dict(Q => halves_nil(as_cols(b, ib)[1]) for (Q, b) in Y.g)          # contracted x (free y, packed y)
    for (P, a) in X.g
        Qs = [Q for Q in keys(Y.g) if P & Q == 0 && keep(P | Q)]
        isempty(Qs) && continue
        Ah, Al = halves_nil(as_rows(a, ia)[1])                                # (free x, packed x) x contracted
        byx || (Ah = permutedims(Ah); Al = permutedims(Al))                   # contracted x (free x, packed x)
        # all compatible Q at once: one product per packed set (not per set and Q)
        Bh = reduce(hcat, [BH[Q][1] for Q in Qs]); Bl = reduce(hcat, [BH[Q][2] for Q in Qs]); wQ = Ry * cy; nQ = length(Qs)
        Os = [get!(() -> zeros(Fp, Rx, Ry, cn), out, P | Q) for Q in Qs]
        for (s, lst) in enumerate(grp)
            isempty(lst) && continue
            if byx
                rws = (s-1)*Rx+1:s*Rx
                cols = [(qi-1)*wQ + (i-1)*Ry + r for qi in 1:nQ for (i, _, _) in lst for r in 1:Ry]
                M = mm_halves(view(Ah, rws, :), view(Al, rws, :), Bh[:, cols], Bl[:, cols])   # Rx x (Q, set, free y)
                for qi in 1:nQ, (q, (_, t, sg)) in enumerate(lst)
                    o = ((qi-1)*length(lst) + q - 1) * Ry
                    acc_block!(Os[qi], M, 0, o, t, Rx, Ry, sg == 1)
                end
            else
                cA = [(j-1)*Rx + r for (j, _, _) in lst for r in 1:Rx]
                cB = [(qi-1)*wQ + (s-1)*Ry + r for qi in 1:nQ for r in 1:Ry]
                M = mm_halves(transpose(Ah[:, cA]), transpose(Al[:, cA]), Bh[:, cB], Bl[:, cB])  # (set, free x) x (Q, free y)
                for qi in 1:nQ, (q, (_, t, sg)) in enumerate(lst)
                    acc_block!(Os[qi], M, (q-1)*Rx, (qi-1)*Ry, t, Rx, Ry, sg == 1)
                end
            end
        end
    end
    fx = size(first(values(X.g)))[setdiff(1:ndims(first(values(X.g))), vcat(ia, [ndims(first(values(X.g)))]))]
    fy = size(first(values(Y.g)))[setdiff(1:ndims(first(values(Y.g))), vcat(ib, [ndims(first(values(Y.g)))]))]
    for (R, O) in out
        out[R] = reshape(O, (fx..., fy..., cn))
    end
    return out
end

"O[:, :, t] += or -= M[r0 .+ (1:Rx), c0 .+ (1:Ry)] (a function barrier: O and M concretely typed)"
function acc_block!(O::Array{Fp,3}, M::AbstractMatrix{Fp}, r0::Int, c0::Int, t::Int, Rx::Int, Ry::Int, plus::Bool)
    if plus
        @inbounds for c in 1:Ry, r in 1:Rx; O[r, c, t] += M[r0+r, c0+c]; end
    else
        @inbounds for c in 1:Ry, r in 1:Rx; O[r, c, t] -= M[r0+r, c0+c]; end
    end
    return O
end

"join two tensors: contract common open letters, wedge the packed indices"
function nil_join(X::NilT, Y::NilT, keep)
    com = intersect(X.lab, Y.lab)
    ia = Int[findfirst(==(c), X.lab) for c in com]; ib = Int[findfirst(==(c), Y.lab) for c in com]
    fx = [c for c in X.lab if !(c in com)]; fy = [c for c in Y.lab if !(c in com)]
    X.k > 0 && Y.k > 0 && return NilT(gcontract_wedge(X, ia, Y, ib, keep), vcat(fx, fy), X.k + Y.k, vcat(X.seq, Y.seq))
    G = gcontract(X.g, ia, Y.g, ib, keep)
    nx = length(fx) + (X.k > 0); ny = length(fy) + (Y.k > 0)
    # dimensions now: X free (packed last if X.k > 0), Y free (packed last if Y.k > 0); move the packed one to the end
    perm = vcat(collect(1:length(fx)), collect(nx+1:nx+length(fy)), X.k > 0 ? [nx] : Int[], Y.k > 0 ? [nx + ny] : Int[])
    if perm != collect(1:length(perm))
        G = GT(P => permutedims(a, perm) for (P, a) in G)
    end
    return NilT(G, vcat(fx, fy), X.k + Y.k, vcat(X.seq, Y.seq))
end
