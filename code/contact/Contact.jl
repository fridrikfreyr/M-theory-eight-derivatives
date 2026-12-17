# Contact.jl -- on-shell contact amplitudes of the eight-derivative classes, exactly, modulo a prime.
#
# A contact amplitude of a class is a full contraction of the linearized field strengths of the external particles and of
# extra momenta.  With polarizations of product form every field strength is a decomposable form,
#     graviton  e = eps (x) epsb + epsb (x) eps :   Rhat = F (x) Fb + Fb (x) F,   F = k ^ eps,  Fb = k ^ epsb   (two 2-form nodes)
#     three-form c = u1 ^ u2 ^ u3 :                 G = k ^ u1 ^ u2 ^ u3                                        (one 4-form node)
#     epsilon_11 = e_1 ^ ... ^ e_11                                                                             (one 11-form node)
# so a contraction is fixed, up to a normalization, by multiplicities: m[A,B] index pairs between the form nodes A and B,
# momentum insertions (k_j into node A), and a monomial in the Mandelstam invariants.  Its value is a signed sum of products
# of minors of the Gram matrix of all vectors; no tensor with more than two indices is ever formed.  Product polarizations
# span all polarizations, so ranks computed on them are the ranks of the amplitudes.
#
# All arithmetic is exact in the prime field F_p, p = 2^31 - 1, on rational kinematics reduced mod p: a rank is then a
# rank, not a threshold.  (rank over F_p <= rank over Q, with equality except on a set of points of probability ~ rank/p.)
# Memory: the matrices here are (patterns) x (evaluation points), at most a few thousand by a few tens of Int64, dense by
# nature (every pattern is non-zero at a generic point); nothing else is stored.
module Contact

export Fp, PRIME, solve_modp, rational_reconstruct, Pattern, ClassSpec, enumerate_patterns, orbit_representatives, PointData, random_point,
       orbit_sum, rank_modp!, nodes_of, group_of

"the prime; 2^31 - 1 unless the environment variable CONTACT_PRIME names another prime below 2^31"
const PRIME = parse(Int, get(ENV, "CONTACT_PRIME", "2147483647"))

struct Fp <: Number
    v::Int64
    Fp(v::Integer, ::Val{:raw}) = new(v)
end
Fp(x::Integer) = Fp(mod(x, PRIME), Val(:raw))
Fp(x::BigInt) = Fp(Int64(mod(x, PRIME)), Val(:raw))
Fp(x::Rational) = Fp(numerator(x)) / Fp(denominator(x))
Fp(x::Fp) = x
Base.convert(::Type{Fp}, x::Integer) = Fp(x)
Base.convert(::Type{Fp}, x::Rational) = Fp(x)
Base.promote_rule(::Type{Fp}, ::Type{<:Integer}) = Fp
Base.promote_rule(::Type{Fp}, ::Type{<:Rational}) = Fp
Base.zero(::Type{Fp}) = Fp(0, Val(:raw)); Base.one(::Type{Fp}) = Fp(1, Val(:raw))
Base.zero(::Fp) = zero(Fp); Base.one(::Fp) = one(Fp)
Base.iszero(a::Fp) = a.v == 0
Base.:(==)(a::Fp, b::Fp) = a.v == b.v
Base.:+(a::Fp, b::Fp) = (s = a.v + b.v; Fp(s >= PRIME ? s - PRIME : s, Val(:raw)))
Base.:-(a::Fp, b::Fp) = (s = a.v - b.v; Fp(s < 0 ? s + PRIME : s, Val(:raw)))
Base.:-(a::Fp) = Fp(a.v == 0 ? 0 : PRIME - a.v, Val(:raw))
Base.:*(a::Fp, b::Fp) = Fp((a.v * b.v) % PRIME, Val(:raw))
Base.inv(a::Fp) = (a.v == 0 && throw(DivideError()); Fp(invmod(a.v, PRIME), Val(:raw)))
Base.:/(a::Fp, b::Fp) = a * inv(b)
Base.conj(a::Fp) = a
Base.adjoint(a::Fp) = a
Base.transpose(a::Fp) = a
Base.show(io::IO, a::Fp) = print(io, a.v, "_p")

# ------------------------------------------------------------------------------------------------------------------------
# classes, nodes, patterns
# ------------------------------------------------------------------------------------------------------------------------

"legs: a string of 'h' and 'C'; nd: number of extra momenta; eps: one epsilon_11"
struct ClassSpec
    legs::String
    nd::Int
    eps::Bool
end

"form nodes of a class: (leg, degree, kind) with kind 1 = F, 2 = Fb, 3 = G, 4 = epsilon (leg 0)"
function nodes_of(c::ClassSpec)
    nodes = Tuple{Int,Int,Int}[]
    for (i, t) in enumerate(c.legs)
        if t == 'h'
            push!(nodes, (i, 2, 1)); push!(nodes, (i, 2, 2))
        else
            push!(nodes, (i, 4, 3))
        end
    end
    c.eps && push!(nodes, (0, 11, 4))
    return nodes
end

struct Pattern
    ins::Vector{Tuple{Int,Int}}          # (node, leg j): momentum k_j contracted into the node
    mand::Vector{Tuple{Int,Int}}         # multiset of leg pairs: product of (k_i + k_j)^2
    edges::Vector{Tuple{Int,Int,Int}}    # (A, B, m), A < B
end
key(p::Pattern) = (sort(p.ins), sort(p.mand), sort(p.edges))

function subsets(v::Vector{T}, r::Int) where {T}
    out = Vector{Vector{T}}()
    n = length(v)
    (r > n || r < 0) && return out
    r == 0 && return [T[]]
    idx = collect(1:r)
    while true
        push!(out, v[idx])
        i = r
        while i >= 1 && idx[i] == n - r + i
            i -= 1
        end
        i == 0 && break
        idx[i] += 1
        for j in i+1:r
            idx[j] = idx[j-1] + 1
        end
    end
    return out
end

function multisets(v::Vector{T}, r::Int) where {T}
    r == 0 && return [T[]]
    out = Vector{Vector{T}}()
    for (i, x) in enumerate(v), rest in multisets(v[i:end], r - 1)
        push!(out, vcat([x], rest))
    end
    return out
end

"all labelled patterns of the class (loopless: no contraction inside a leg, no momentum into its own leg)"
function enumerate_patterns(c::ClassSpec)
    nodes = nodes_of(c); nn = length(nodes); n = length(c.legs)
    cand = [(x, j) for x in 1:nn for j in 1:n if nodes[x][1] != j]
    legpairs = [(i, j) for i in 1:n for j in i+1:n]
    pairs = [(x, y) for x in 1:nn for y in x+1:nn if nodes[x][1] != nodes[y][1]]
    out = Pattern[]
    for q in c.nd:-2:0
        mands = multisets(legpairs, (c.nd - q) ÷ 2)
        for ins in subsets(cand, q)
            rem = [nodes[x][2] for x in 1:nn]
            for (x, _) in ins
                rem[x] -= 1
            end
            any(<(0), rem) && continue
            edgesets = Vector{Vector{Tuple{Int,Int,Int}}}()
            fill_edges!(edgesets, Tuple{Int,Int,Int}[], pairs, 1, rem)
            for ed in edgesets, md in mands
                push!(out, Pattern(ins, md, ed))
            end
        end
    end
    return out
end

function fill_edges!(acc, cur, pairs, ip, rem)
    if ip > length(pairs)
        all(iszero, rem) && push!(acc, copy(cur))
        return
    end
    x, y = pairs[ip]
    # node x gets no further edges after its last pair: prune
    lastx = !any(p -> p[1] == x || p[2] == x, @view pairs[ip+1:end])
    lasty = !any(p -> p[1] == y || p[2] == y, @view pairs[ip+1:end])
    for m in 0:min(rem[x], rem[y])
        (lastx && rem[x] != m) && continue
        (lasty && rem[y] != m) && continue
        rem[x] -= m; rem[y] -= m
        m > 0 && push!(cur, (x, y, m))
        fill_edges!(acc, cur, pairs, ip + 1, rem)
        m > 0 && pop!(cur)
        rem[x] += m; rem[y] += m
    end
end

function perms(v::Vector{Int})
    length(v) <= 1 && return [copy(v)]
    out = Vector{Vector{Int}}()
    for i in eachindex(v), p in perms(vcat(v[1:i-1], v[i+1:end]))
        push!(out, vcat([v[i]], p))
    end
    return out
end

"""
Bose group of the class: permutations of legs of the same type, and for each graviton the exchange F <-> Fb.
Each element is (legmap, nodemap).
"""
function group_of(c::ClassSpec)
    nodes = nodes_of(c); n = length(c.legs); nn = length(nodes)
    hl = [i for i in 1:n if c.legs[i] == 'h']; cl = [i for i in 1:n if c.legs[i] == 'C']
    nodeidx = Dict((nd[1], nd[3]) => x for (x, nd) in enumerate(nodes))
    out = Tuple{Vector{Int},Vector{Int}}[]
    for ph in perms(hl), pc in perms(cl), sw in 0:(1<<length(hl))-1
        lm = collect(1:n)
        for (a, b) in zip(hl, ph); lm[a] = b; end
        for (a, b) in zip(cl, pc); lm[a] = b; end
        nm = collect(1:nn)
        for (x, nd) in enumerate(nodes)
            leg, _, kind = nd
            if kind == 3
                nm[x] = nodeidx[(lm[leg], 3)]
            elseif kind == 1 || kind == 2
                flip = (sw >> (findfirst(==(leg), hl) - 1)) & 1 == 1
                nm[x] = nodeidx[(lm[leg], flip ? 3 - kind : kind)]
            end
        end
        push!(out, (lm, nm))
    end
    return out
end

function act(g, p::Pattern)
    lm, nm = g
    ins = [(nm[x], lm[j]) for (x, j) in p.ins]
    mand = [minmax(lm[i], lm[j]) for (i, j) in p.mand]
    edges = [(min(nm[a], nm[b]), max(nm[a], nm[b]), m) for (a, b, m) in p.edges]
    return (sort(ins), sort(mand), sort(edges))
end

"one pattern per orbit of the Bose group"
function orbit_representatives(pats::Vector{Pattern}, grp)
    seen = Set{Any}(); reps = Pattern[]
    for p in pats
        k = key(p)
        k in seen && continue
        push!(reps, p)
        for g in grp
            push!(seen, act(g, p))
        end
    end
    return reps
end

# ------------------------------------------------------------------------------------------------------------------------
# evaluation at a kinematic point
# ------------------------------------------------------------------------------------------------------------------------

struct PointData
    gram::Matrix{Fp}                 # Gram matrix of all vectors (basis vectors of the epsilon node: components)
    nodevecs::Vector{Vector{Int}}    # vectors of each form node
    kidx::Vector{Int}                # index of k_j
    mand::Matrix{Fp}                 # (k_i + k_j)^2
    epscache::Dict{UInt64,Fp}        # 11 x 11 determinants of the epsilon node by the set of vectors (sorted columns)
    minorcache::Dict{UInt64,Fp}      # minors of the Gram matrix by their rows and columns
end
PointData(gram, nodevecs, kidx, mand) = PointData(gram, nodevecs, kidx, mand, Dict{UInt64,Fp}(), Dict{UInt64,Fp}())

function det_modp(M::Matrix{Fp})
    m = size(M, 1)
    m == 1 && return M[1, 1]
    m == 2 && return M[1, 1] * M[2, 2] - M[1, 2] * M[2, 1]
    m == 3 && return M[1, 1] * (M[2, 2] * M[3, 3] - M[2, 3] * M[3, 2]) - M[1, 2] * (M[2, 1] * M[3, 3] - M[2, 3] * M[3, 1]) +
                     M[1, 3] * (M[2, 1] * M[3, 2] - M[2, 2] * M[3, 1])
    A = copy(M); d = one(Fp)
    for c in 1:m
        piv = 0
        for r in c:m
            if !iszero(A[r, c]); piv = r; break; end
        end
        piv == 0 && return zero(Fp)
        if piv != c
            for j in 1:m
                A[c, j], A[piv, j] = A[piv, j], A[c, j]
            end
            d = -d
        end
        d *= A[c, c]
        ic = inv(A[c, c])
        for r in c+1:m
            f = A[r, c] * ic
            iszero(f) && continue
            for j in c:m
                A[r, j] -= f * A[c, j]
            end
        end
    end
    return d
end

const SUBSET_CACHE = Dict{Tuple{Int,Int},Vector{Tuple{Vector{Int},Int,Int}}}()

"m-subsets of the set bits of `mask` with the sign of the shuffle that moves them to the front (cached)"
signed_subsets(mask::Int, m::Int) = get!(() -> signed_subsets_build(mask, m), SUBSET_CACHE, (mask, m))

function signed_subsets_build(mask::Int, m::Int)
    bits = Int[]
    b = 0; x = mask
    while x != 0
        (x & 1 == 1) && push!(bits, b)
        x >>= 1; b += 1
    end
    out = Tuple{Vector{Int},Int,Int}[]            # (positions, submask, sign)
    for pos in subsets(collect(1:length(bits)), m)
        sgn = iseven(sum(pos) - (m * (m + 1)) ÷ 2) ? 1 : -1
        sm = 0
        for q in pos
            sm |= 1 << bits[q]
        end
        push!(out, ([bits[q] + 1 for q in pos], sm, sgn))
    end
    return out
end

"""
value of a pattern at a point, with the data of node x taken from node nm[x] and of leg j from leg lm[j] (a Bose image).
Steps: momentum insertions first (in the listed order), then the edges (in the listed order); the normalization and sign
of a pattern are fixed by these orders and are the same for every image and point.
"""
function value(p::Pattern, pd::PointData, lm::Vector{Int}, nm::Vector{Int})
    pre = one(Fp)
    for (i, j) in p.mand
        pre *= pd.mand[lm[i], lm[j]]
    end
    iszero(pre) && return pre
    unused = [(1 << length(pd.nodevecs[nm[x]])) - 1 for x in 1:length(nm)]
    ne = findfirst(x -> length(pd.nodevecs[x]) == 11, 1:length(pd.nodevecs))       # the epsilon node, if any
    if ne === nothing || length(nm) < ne
        return pre * rec(p, pd, lm, nm, unused, 1, nothing, memo_pool(length(p.ins) + length(p.edges) + 1))
    end
    # steps that touch the epsilon node are taken last: by then the vectors left on its neighbours are exactly those
    # contracted with it, and the whole epsilon contraction is one 11 x 11 determinant
    q = Pattern([t for t in p.ins if t[1] != ne], p.mand, [t for t in p.edges if t[2] != ne])
    tail = (ne, [t[2] for t in p.ins if t[1] == ne], [(t[1], t[3]) for t in p.edges if t[2] == ne])
    return pre * rec(q, pd, lm, nm, unused, 1, tail, memo_pool(length(q.ins) + length(q.edges) + 1))
end

function eps_tail(pd::PointData, lm, nm, unused::Vector{Int}, tail)
    ne, kins, nbrs = tail
    basis = pd.nodevecs[ne]
    cols = Int[]
    for j in kins
        push!(cols, pd.kidx[lm[j]])
    end
    for (a, m) in nbrs
        va = pd.nodevecs[nm[a]]; x = unused[a]; b = 1; cnt = 0
        while x != 0
            if x & 1 == 1
                push!(cols, va[b]); cnt += 1
            end
            x >>= 1; b += 1
        end
        cnt == m || error("epsilon tail: node $a has $cnt free vectors, expected $m")
    end
    length(cols) == 11 || error("epsilon tail: $(length(cols)) vectors")
    # sort the columns (sign of the permutation); the determinant of the sorted set is cached per point
    sgn = 1
    @inbounds for i in 2:11
        x = cols[i]; j = i - 1
        while j >= 1 && cols[j] > x
            cols[j+1] = cols[j]; j -= 1; sgn = -sgn
        end
        cols[j+1] = x
    end
    key = UInt64(0)
    @inbounds for i in 1:11
        i > 1 && cols[i] == cols[i-1] && return zero(Fp)          # a repeated vector
        key |= UInt64(1) << cols[i]
    end
    d = get(pd.epscache, key, nothing)
    if d === nothing
        M = Matrix{Fp}(undef, 11, 11)
        for c in 1:11, r in 1:11
            M[r, c] = pd.gram[basis[r], cols[c]]
        end
        d = det_modp(M); pd.epscache[key] = d
    end
    return sgn == 1 ? d : -d
end

const MEMO_POOL = Dict{UInt64,Fp}[]
"n emptied dictionaries, reused between evaluations (single-threaded)"
function memo_pool(n::Int)
    while length(MEMO_POOL) < n
        push!(MEMO_POOL, Dict{UInt64,Fp}())
    end
    for i in 1:n
        empty!(MEMO_POOL[i])
    end
    return MEMO_POOL
end

"the unused vectors of all nodes but the epsilon node (at most 4 bits each) packed into one key"
function statekey(unused::Vector{Int})
    k = UInt64(0)
    for u in unused
        u > 15 && continue                                # the epsilon node is not touched before the tail
        k = (k << 4) | UInt64(u)
    end
    return k
end

"""
the sum over all ways of carrying out the steps from `step` on, given the vectors still unused.  It depends on the
earlier choices only through `unused`, so it is memoized per step (`memo`), which turns the sum over paths into a sum
over states.
"""
function rec(p::Pattern, pd::PointData, lm, nm, unused::Vector{Int}, step::Int, tail, memo)
    key = statekey(unused)
    r = get(memo[step], key, nothing)
    r === nothing || return r
    r = rec_step(p, pd, lm, nm, unused, step, tail, memo)
    memo[step][key] = r
    return r
end

function rec_step(p::Pattern, pd::PointData, lm, nm, unused::Vector{Int}, step::Int, tail, memo)
    ni = length(p.ins)
    if step <= ni
        x, j = p.ins[step]
        vx = pd.nodevecs[nm[x]]; kj = pd.kidx[lm[j]]
        tot = zero(Fp)
        for (pos, sm, sgn) in signed_subsets(unused[x], 1)
            g = pd.gram[vx[pos[1]], kj]
            iszero(g) && continue
            unused[x] ⊻= sm
            r = rec(p, pd, lm, nm, unused, step + 1, tail, memo)
            unused[x] ⊻= sm
            tot += sgn == 1 ? g * r : -(g * r)
        end
        return tot
    elseif step <= ni + length(p.edges)
        a, b, m = p.edges[step-ni]
        va = pd.nodevecs[nm[a]]; vb = pd.nodevecs[nm[b]]
        tot = zero(Fp)
        sb = signed_subsets(unused[b], m)
        if m == 1
            for (pa, sma, sga) in signed_subsets(unused[a], 1)
                unused[a] ⊻= sma
                for (pb, smb, sgb) in sb
                    d = pd.gram[va[pa[1]], vb[pb[1]]]
                    iszero(d) && continue
                    unused[b] ⊻= smb
                    r = rec(p, pd, lm, nm, unused, step + 1, tail, memo)
                    unused[b] ⊻= smb
                    tot += sga * sgb == 1 ? d * r : -(d * r)
                end
                unused[a] ⊻= sma
            end
            return tot
        end
        M = Matrix{Fp}(undef, m, m)
        for (pa, sma, sga) in signed_subsets(unused[a], m)
            unused[a] ⊻= sma
            for (pb, smb, sgb) in sb
                key = UInt64(m)
                for i in 1:m
                    key = (key << 6) | UInt64(va[pa[i]])
                end
                for j in 1:m
                    key = (key << 6) | UInt64(vb[pb[j]])
                end
                d = get(pd.minorcache, key, nothing)
                if d === nothing
                    for i in 1:m, j in 1:m
                        M[i, j] = pd.gram[va[pa[i]], vb[pb[j]]]
                    end
                    d = det_modp(M); pd.minorcache[key] = d
                end
                iszero(d) && continue
                unused[b] ⊻= smb
                r = rec(p, pd, lm, nm, unused, step + 1, tail, memo)
                unused[b] ⊻= smb
                tot += sga * sgb == 1 ? d * r : -(d * r)
            end
            unused[a] ⊻= sma
        end
        return tot
    else
        return tail === nothing ? one(Fp) : eps_tail(pd, lm, nm, unused, tail)
    end
end

"Bose-symmetrized value: sum over the group of the pattern evaluated on permuted data"
function orbit_sum(p::Pattern, pd::PointData, grp)
    tot = zero(Fp)
    for (lm, nm) in grp
        tot += value(p, pd, lm, nm)
    end
    return tot
end

# ------------------------------------------------------------------------------------------------------------------------
# linear algebra mod p
# ------------------------------------------------------------------------------------------------------------------------

"rank of a matrix over F_p by Gaussian elimination (destroys M); returns (rank, pivot columns)"
function rank_modp!(M::Matrix{Fp})
    nr, nc = size(M); r = 0; pivs = Int[]
    for c in 1:nc
        piv = 0
        for i in r+1:nr
            if !iszero(M[i, c]); piv = i; break; end
        end
        piv == 0 && continue
        r += 1; push!(pivs, c)
        if piv != r
            for j in 1:nc
                M[r, j], M[piv, j] = M[piv, j], M[r, j]
            end
        end
        ic = inv(M[r, c])
        for i in r+1:nr
            f = M[i, c] * ic
            iszero(f) && continue
            for j in c:nc
                M[i, j] -= f * M[r, j]
            end
        end
        r == nr && break
    end
    return r, pivs
end

"solve A x = b over F_p for square invertible A (destroys neither)"
function solve_modp(A::Matrix{Fp}, b::Vector{Fp})
    n = size(A, 1); M = hcat(copy(A), reshape(copy(b), n, 1))
    for c in 1:n
        piv = findfirst(i -> !iszero(M[i, c]), c:n)
        piv === nothing && error("singular system")
        piv += c - 1
        if piv != c
            for j in 1:n+1; M[c, j], M[piv, j] = M[piv, j], M[c, j]; end
        end
        ic = inv(M[c, c])
        for j in c:n+1; M[c, j] *= ic; end
        for i in 1:n
            (i == c || iszero(M[i, c])) && continue
            f = M[i, c]
            for j in c:n+1; M[i, j] -= f * M[c, j]; end
        end
    end
    return M[:, n+1]
end

"the rational a/b with |a|, b <= sqrt(p/2) that reduces to x mod p, or nothing (Wang's algorithm)"
function rational_reconstruct(x::Fp)
    bound = isqrt(PRIME ÷ 2)
    r0, r1 = PRIME, x.v; t0, t1 = 0, 1
    while r1 > bound
        q = r0 ÷ r1
        r0, r1 = r1, r0 - q * r1
        t0, t1 = t1, t0 - q * t1
    end
    (abs(t1) > bound || t1 == 0) && return nothing
    return t1 > 0 ? r1 // t1 : (-r1) // (-t1)
end

# ------------------------------------------------------------------------------------------------------------------------
# pivot files: the independent orbits of a class (written by ranks.jl --merge --save-pivots, read by ../eight)
# ------------------------------------------------------------------------------------------------------------------------

"""
write the pivot file of a class: comment lines `head` (each prefixed with "# "), then `orbits N` (the number of orbit
representatives of the class, in the order of orbits/<class>.txt or of the enumeration) and `pivots i1 i2 ...` (the
independent orbits, increasing)
"""
function write_pivots(file::AbstractString, pivots::Vector{Int}, norbits::Int, head::Vector{String})
    issorted(pivots) && allunique(pivots) && all(i -> 1 <= i <= norbits, pivots) || error("write_pivots: invalid pivot list")
    mkpath(dirname(abspath(file)))
    open(file * ".part", "w") do io
        foreach(h -> println(io, "# ", h), head)
        println(io, "orbits ", norbits); println(io, "pivots ", join(pivots, " "))
    end
    mv(file * ".part", file; force = true)
    return file
end

"the pivot file of a class: (pivots, number of orbits)"
function read_pivots(file::AbstractString)
    isfile(file) || error("no pivot file $file: it is written by ../contact/ranks.jl <legs> <nd> [eps] --merge --save-pivots")
    norb = 0; piv = Int[]
    for l in eachline(file)
        w = split(l); (isempty(w) || startswith(w[1], "#")) && continue
        w[1] == "orbits" ? (norb = parse(Int, w[2])) : w[1] == "pivots" ? (piv = parse.(Int, w[2:end])) : error("$file: unknown line $(w[1])")
    end
    (norb > 0 && !isempty(piv) && issorted(piv) && piv[end] <= norb) || error("$file: invalid pivot file")
    return piv, norb
end

end # module
