# amplitude_n.jl -- the amplitude of an eight-derivative operator on the classical solution at any multiplicity (five and
# six points in practice): the multilinear part, in all n legs, of  int sqrt(-g) O[g, C]  (or of int O for an operator with
# the numerical epsilon, a density), on  phi_cl = sum_P phi_P  (currents of ../sugra, at most n - 3 particles).
#
# Every way of giving the legs to the places where fields enter is summed:
#   factors  R_{abcd}, nabla_a G_{bcde} ("D"), G_{abcd}, C_{abc}: each carries a non-empty set P of legs, the P-component
#            of the full tensor (riemann_packed, nablaG_packed: exact at every order through the inverse metric of the
#            perturbiner);
#   inverse metrics g^{ab} of the index pairs not attached to epsilon: a set T, empty (eta) or not (st.ginv[T]);
#   sqrt(-g) (not for epsilon monomials): a set U, empty (1) or not (st.s[U]).
# A factor on one leg is a short sum of products of vectors (8 terms for R, 24 for nabla G, 24 for G, 6 for C); a factor on
# several legs is a packed tensor evaluated on vectors (dense_R, dense_D of Eight.jl).  Index pairs between two vector
# factors are scalar products; between a vector factor and a tensor the tensor is evaluated on the raised vector; between
# two tensors (or inside one) and between a tensor and epsilon the index is summed over a basis.  Epsilon is the
# determinant of its eleven vectors (lower components).  Nothing of size D^4 or more is formed beyond the packed tensors.
#
#   amplitude8n(pt, st, monomials)   with monomials as in Eight.jl: (coefficient, ["R:abcd", "D:abcde", "G:abcd", "C:abc", "E:..."])
isdefined(Main, :Eight) || (include(joinpath(@__DIR__, "../sugra/Sugra.jl")); include(joinpath(@__DIR__, "../contact/Contact.jl")); include(joinpath(@__DIR__, "Eight.jl")))
using .Sugra, .Contact, .Eight, Random, Printf

const DD = 11

"one-particle terms (coefficient, vector index per slot) of a factor of kind f on leg i"
function onept_terms(pt, f::Char, i::Int)
    if f == 'R' || f == 'D'
        return Eight.field_terms(pt, i)
    elseif f == 'G'
        return [(c, sl[2:end]) for (c, sl) in Eight.field_terms(pt, i)]
    else                                                                   # 'C': c = u1 ^ u2 ^ u3
        u = pt.pol[i]
        return [(Fp(Sugra.permsign(p)), u[p]) for p in ([1, 2, 3], [1, 3, 2], [2, 1, 3], [2, 3, 1], [3, 1, 2], [3, 2, 1])]
    end
end
legkind(f::Char) = f == 'R' ? 'h' : 'C'

"evaluator of a three-form potential C_{abc} (lower) on three raised vectors"
function cpot_evaluator(C::Array{Fp,3}, ups)
    return function (args)
        u, v, w = ups[args[1]], ups[args[2]], ups[args[3]]; x = zero(Fp)
        for a in 1:DD, b in 1:DD, c in 1:DD
            x += C[a, b, c] * u[a] * v[b] * w[c]
        end
        return x
    end
end

function amplitude8n(pt::Eight.Point, st, monomials; sqrtg::Bool = true, prof = nothing)
    n = length(pt.ks); nv = length(pt.vecs); prs = st.prs; np = length(prs)
    G0 = Fp[Eight.mdot(a, b) for a in pt.vecs, b in pt.vecs]
    ups = [Fp[(a == 1 ? -v[a] : v[a]) for a in 1:DD] for v in pt.vecs]           # raised vectors; then unit vectors nv + a
    for a in 1:DD
        push!(ups, Fp[b == a ? 1 : 0 for b in 1:DD])
    end
    lows = vcat([pt.vecs[v] for v in 1:nv], [Fp[b == a ? 1 : 0 for b in 1:DD] for a in 1:DD])
    etainv = Fp[a == b ? (a == 1 ? -1 : 1) : 0 for a in 1:DD, b in 1:DD]
    full = (1 << n) - 1
    # inverse metrics g^{ab}_T, their scalar products between vectors, raised vectors and columns (indices into ups)
    Mof(T) = T == 0 ? etainv : st.ginv[T+1]
    gram = Dict{Int,Matrix{Fp}}(0 => G0)
    gramof(T) = get!(() -> (M = Mof(T); Fp[transpose(pt.vecs[v]) * M * pt.vecs[w] for v in 1:nv, w in 1:nv]), gram, T)
    upcache = Dict{Tuple{Int,Int},Int}()
    raise(T, v) = T == 0 ? v : get!(upcache, (T, v)) do
        push!(ups, Mof(T) * pt.vecs[v]); length(ups)
    end
    colcache = Dict{Tuple{Int,Int},Int}()
    column(T, a) = get!(colcache, (T, a)) do
        push!(ups, Mof(T)[a, :]); length(ups)
    end
    nonzero_metric(T) = T == 0 || !all(iszero, st.ginv[T+1])
    # tensors of several legs
    dcache = Dict{Tuple{Char,Int},Any}()
    function dense(f::Char, P::Int)
        get!(dcache, (f, P)) do
            if f == 'R'
                Rp = riemann_packed(st, P); all(iszero, Rp) ? nothing : Eight.dense_R(Rp, ups, prs)
            elseif f == 'D'
                DG = nablaG_packed(st, P); all(x -> all(iszero, x), DG) ? nothing : Eight.dense_D(DG, ups, prs)
            elseif f == 'G'
                (st.hasC && size(st.G[P+1], 1) == np && !all(iszero, st.G[P+1])) ? Eight.dense_R(st.G[P+1], ups, prs) : nothing
            elseif f == 'C'
                C = st.C[P+1]
                all(iszero, C) ? nothing : cpot_evaluator(C, ups)
            else
                error("amplitude8n: unknown factor $f")
            end
        end
    end
    epscache = Dict{Vector{Int},Fp}()
    function epsval(args)
        p = sortperm(args); key = args[p]
        any(key[i] == key[i+1] for i in 1:length(key)-1) && return zero(Fp)
        return Fp(Sugra.permsign(p)) * get!(() -> Contact.det_modp(Fp[lows[v][a] for v in key, a in 1:DD]), epscache, key)
    end
    tot = zero(Fp)
    for (cf, facs) in monomials
        pairs = Eight.letter_pairs(facs); nfac = length(facs)
        ie = findfirst(f -> f[1] == 'E', facs); fl = [f for f in 1:nfac if f != ie]
        eslots = [sort(Int[a[1] == ie ? b[2] : a[2] for (a, b) in pairs if (a[1] == ie && b[1] == f) || (b[1] == ie && a[1] == f)]) for f in 1:nfac]
        mq = [q for (q, (a, b)) in enumerate(pairs) if a[1] != ie && b[1] != ie]          # pairs with an inverse metric
        nsink = length(mq) + (ie === nothing && sqrtg ? 1 : 0)
        owner = zeros(Int, n)
        val = zero(Fp)
        function assign(i::Int)
            if i > n
                Pf = zeros(Int, nfac); Tq = zeros(Int, length(pairs)); U = 0
                for l in 1:n
                    o = owner[l]; bit = 1 << (l - 1)
                    if o <= length(fl)
                        Pf[fl[o]] |= bit
                    elseif o <= length(fl) + length(mq)
                        Tq[mq[o-length(fl)]] |= bit
                    else
                        U |= bit
                    end
                end
                any(f -> Pf[f] == 0, fl) && return
                info = Vector{Any}(undef, nfac)
                for f in fl
                    kind = facs[f][1]; P = Pf[f]
                    if count_ones(P) == 1
                        l = trailing_zeros(P) + 1
                        pt.kinds[l] == legkind(kind) || return
                        info[f] = (:t, Eight.merge_eps_terms(onept_terms(pt, kind, l), eslots[f]))
                    else
                        ev = dense(kind, P); ev === nothing && return
                        info[f] = (:d, ev)
                    end
                end
                ie === nothing || (info[ie] = (:e, nothing))
                all(q -> nonzero_metric(Tq[q]), mq) || return
                sg = U == 0 ? one(Fp) : st.s[U+1]
                iszero(sg) && return
                allt = ie === nothing && all(f -> info[f][1] == :t, fl) && !any(((a, b),) -> a[1] == b[1], pairs)
                if allt && FASTPATH[]
                    val += sg * contact_value_grams([info[f][2] for f in 1:nfac], pairs, [gramof(Tq[q]) for q in eachindex(pairs)])
                elseif prof === nothing
                    val += sg * contract_general(info, pairs, Tq, facs, gramof, raise, column, epsval, nv)
                else
                    key = (count(f -> info[f][1] == :d, fl), count(!iszero, Tq), U != 0)
                    t = time(); val += sg * contract_general(info, pairs, Tq, facs, gramof, raise, column, epsval, nv)
                    c = get!(prof, key, [0.0, 0.0]); c[1] += time() - t; c[2] += 1
                end
                return
            end
            nempty = count(o -> !any(l -> owner[l] == o, 1:i-1), 1:length(fl))
            for o in 1:length(fl)+nsink
                (o > length(fl) || any(l -> owner[l] == o, 1:i-1)) && nempty > n - i && continue     # not enough legs left
                owner[i] = o
                assign(i + 1)
            end
            owner[i] = 0
        end
        assign(1)
        tot += cf * val
    end
    return tot
end

"switch for the controls: false sends every assignment through contract_general"
const FASTPATH = Ref(true)

"""
Contraction of factors that are all sums of products of vectors, no index pair inside a factor, with the scalar products
of pair q from grams[q] (Eight.contact_value with one Gram matrix per pair): the matrices M_fg of the pairs between two
factors are formed once and the last factor is summed innermost.
"""
function contact_value_grams(terms, pairs, grams)
    nf = length(terms); nt = [length(t) for t in terms]
    M = Dict{Tuple{Int,Int},Matrix{Fp}}()
    for (q, (a, b)) in enumerate(pairs)
        f, g = minmax(a[1], b[1])
        sa, sb = a[1] == f ? (a[2], b[2]) : (b[2], a[2])
        X = get!(() -> ones(Fp, nt[f], nt[g]), M, (f, g)); G = grams[q]
        for t in 1:nt[f], u in 1:nt[g]
            X[t, u] *= G[terms[f][t][2][sa], terms[g][u][2][sb]]
        end
    end
    links = [[(f, M[(f, g)]) for f in 1:g-1 if haskey(M, (f, g))] for g in 1:nf]
    coef = [Fp[c for (c, _) in terms[f]] for f in 1:nf]; sel = zeros(Int, nf)
    function rec(g::Int, acc::Fp)
        tot = zero(Fp)
        @inbounds for u in 1:nt[g]
            y = acc * coef[g][u]
            for (f, X) in links[g]
                y *= X[sel[f], u]
            end
            iszero(y) && continue
            if g == nf
                tot += y
            else
                sel[g] = u; tot += rec(g + 1, y)
            end
        end
        return tot
    end
    return rec(1, one(Fp))
end

"""
The contraction for one assignment.  info[f] = (:t, terms) | (:d, evaluator) | (:e, nothing); Tq[q] the set on the inverse
metric of pair q.  Vector factors are summed term by term (scalar products as soon as both ends are chosen); at the leaf
the tensors and epsilon get their vectors, and the pairs between tensors / with epsilon are summed over a basis.
"""
function contract_general(info, pairs, Tq, facs, gramof, raise, column, epsval, nv)
    nfac = length(info)
    tf = [f for f in 1:nfac if info[f][1] == :t]
    pos = zeros(Int, nfac); for (i, f) in enumerate(tf); pos[f] = i; end
    iskind(f, k) = info[f][1] == k
    # pairs between two vector factors: scalar products, applied when the later factor is chosen
    byf = [Tuple{Int,Int,Int,Int,Matrix{Fp}}[] for _ in tf]
    # pairs between a vector factor and a tensor or epsilon: the slot of the latter gets the (raised) vector
    txs = Tuple{Int,Int,Int,Int,Vector{Int}}[]
    # pairs summed over a basis: both ends on tensors or epsilon
    bps = Tuple{Int,Int,Int,Int,Vector{Int}}[]
    for (q, (a, b)) in enumerate(pairs)
        ta, tb = iskind(a[1], :t), iskind(b[1], :t)
        if ta && tb
            i = max(pos[a[1]], pos[b[1]]); push!(byf[i], (a[1], a[2], b[1], b[2], gramof(Tq[q])))
        elseif ta || tb
            (x, y) = ta ? (a, b) : (b, a)
            push!(txs, (x[1], x[2], y[1], y[2], iskind(y[1], :e) ? collect(1:nv) : [raise(Tq[q], v) for v in 1:nv]))
        else
            ise = iskind(a[1], :e) || iskind(b[1], :e)
            push!(bps, (a[1], a[2], b[1], b[2], ise ? [nv + c for c in 1:DD] : [column(Tq[q], c) for c in 1:DD]))
        end
    end
    nsl = [length(f) - 2 for f in facs]
    args = [zeros(Int, nsl[f]) for f in 1:nfac]
    sel = Vector{Vector{Int}}(undef, nfac)
    xf = [f for f in 1:nfac if !iskind(f, :t)]
    evs = Any[iskind(f, :e) ? epsval : info[f][2] for f in xf]
    xargs = [args[f] for f in xf]
    tot = Ref(zero(Fp))
    function value_at_leaf()
        y = one(Fp)
        for j in eachindex(xf)
            y *= evs[j](xargs[j])
            iszero(y) && break
        end
        return y
    end
    function basis_sum(j::Int)
        j > length(bps) && return value_at_leaf()
        (af, as, bf, bs, col) = bps[j]; x = zero(Fp)
        for c in 1:DD
            args[af][as] = nv + c; args[bf][bs] = col[c]
            x += basis_sum(j + 1)
        end
        return x
    end
    function rec(i::Int, acc::Fp)
        if i > length(tf)
            for (xf_, xs, yf, ys, tab) in txs
                args[yf][ys] = tab[sel[xf_][xs]]
            end
            tot[] += acc * basis_sum(1)
            return
        end
        f = tf[i]
        for (c, sl) in info[f][2]
            sel[f] = sl; y = acc * c
            for (af, as, bf, bs, G) in byf[i]
                y *= G[sel[af][as], sel[bf][bs]]
                iszero(y) && break
            end
            iszero(y) || rec(i + 1, y)
        end
    end
    rec(1, one(Fp))
    return tot[]
end

"""
The Chern-Simons density  X = eps^{a1 a2 a3 b1 ... b8} C_{a1 a2 a3} [tr R^4 - (1/4) (tr R^2)^2]_{b1 ... b8}  as monomials, with
(tr R^4)_{b1...b8} = R_{b1 b2}^m_n R_{b3 b4}^n_p R_{b5 b6}^p_q R_{b7 b8}^q_m (as in Eight.x8_amplitude): the two traces
separately, and X.
"""
const X8_TR4 = [(Fp(1), ["E:abcdefghijk", "C:abc", "R:delm", "R:fgmn", "R:hino", "R:jkol"])]
const X8_TR22 = [(Fp(1), ["E:abcdefghijk", "C:abc", "R:delm", "R:fgml", "R:hino", "R:jkon"])]
const X8_X = vcat(X8_TR4, [(-Fp(1) / Fp(4), X8_TR22[1][2])])
