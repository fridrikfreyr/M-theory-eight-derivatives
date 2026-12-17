# Characters.jl -- the dimension of the space of supersymmetric closed amplitudes at fixed momenta, exactly, from
# characters of the little group SO(d) (d = dimension of the space orthogonal to all momenta), with no kinematic point.
#
# H = W_1 (x) ... (x) W_n, W = 8_v (gluons) + 8 (gluinos).  With total momentum zero the 16 supercharges anticommute on H
# and H is a free module of their exterior algebra Lambda(Q) (dim Sym = 16^n / 2^16), so as Z/2-graded SO(d)-modules
# H = Lambda(Q) (x) M, M = H / Q H, Sym = M^*.  Super-characters (t = +1, -1 marks the gluino parity):
#     ch_t(M) = ch_t(W)^n / prod_{w in Q} (1 + t x^w),    bosonic invariants = dual of M_even, ch(M_even) = (ch_+ + ch_-)/2.
# SO(d) sits in each leg's little group SO(8):
#     8_v -> vector of SO(d) + (8 - d) singlets;  8_s, 8_c -> (8 / 2^r) x (all spinor weights (+-1/2)^r), r = rank;
#     Q (16) -> 2 x (8 / 2^r) x (all spinor weights).
# Both copies (chiralities + and -) restrict to the same character.  Irrep multiplicities: m_lambda = coefficient of
# x^lambda in ch * prod_{alpha > 0} (1 - x^-alpha), lambda dominant;  dim S = sum_lambda m_lambda m_{lambda*}.
# Weights are stored doubled (integers).  Ported from a prototype of 2026-12-05;
# it reproduces the dimensions built explicitly (1, 5, 322 generic; 2, 24, 640 with momenta in three dimensions).
#   Characters.closed_dim(Characters.so(d), n)  ->  (S = dim, me = irreps of the bosonic invariants, ...)
module Characters

export so, closed_dim, weyl_dim

const Poly{R} = Dict{NTuple{R,Int},Int128}

function addto!(P::Poly{R}, m::NTuple{R,Int}, c) where {R}
    c == 0 && return P
    v = get(P, m, Int128(0)) + c
    v == 0 ? delete!(P, m) : (P[m] = v)
    return P
end

function mul(A::Poly{R}, B::Poly{R}) where {R}
    C = Poly{R}()
    for (a, ca) in A, (b, cb) in B
        addto!(C, a .+ b, ca * cb)
    end
    return C
end

"exact quotient P / (1 + t x^w); error if not divisible"
function divide(P::Poly{R}, w::NTuple{R,Int}, t::Int) where {R}
    # along each line m + Z w:  Q_{m0 + k w} = P_{m0 + k w} - t Q_{m0 + (k-1) w}, and Q vanishes at the top of the line
    g = gcd(collect(w)); prim = w .÷ g          # w itself is the step; lines are cosets of Z w
    lines = Dict{NTuple{R,Int},Vector{Tuple{Int,Int128}}}()
    j = findfirst(!=(0), w)
    for (m, c) in P
        # position along w: k with m = base + k w, base chosen with 0 <= base[j] (mod) ... use floor division on component j
        k = fld(m[j], w[j]); base = m .- k .* w
        push!(get!(lines, base, Tuple{Int,Int128}[]), (k, c))
    end
    Q = Poly{R}()
    for (base, lst) in lines
        sort!(lst); d = Dict(lst); kmin = lst[1][1]; kmax = lst[end][1]
        q = Int128(0)
        for k in kmin:kmax
            q = get(d, k, Int128(0)) - t * q
            if k < kmax
                q != 0 && addto!(Q, base .+ k .* w, q)
            else
                q == 0 || error("not divisible by (1 + $t x^$w)")
            end
        end
    end
    return Q
end

struct Group
    name::String
    d::Int
    r::Int
    vec::Vector{Vector{Int}}     # doubled weights of the vector
    spin::Vector{Vector{Int}}    # doubled weights of all (+-1/2)^r
    pos::Vector{Vector{Int}}     # doubled positive roots
end

function so(d::Int)
    r = d ÷ 2; e(i) = [j == i ? 2 : 0 for j in 1:r]
    vec = vcat([e(i) for i in 1:r], [-e(i) for i in 1:r], isodd(d) ? [zeros(Int, r)] : Vector{Int}[])
    spin = [[(s >> (i - 1)) & 1 == 1 ? -1 : 1 for i in 1:r] for s in 0:(1<<r)-1]
    pos = vcat([e(i) .- e(j) for i in 1:r for j in i+1:r], [e(i) .+ e(j) for i in 1:r for j in i+1:r], isodd(d) ? [e(i) for i in 1:r] : Vector{Int}[])
    return Group("SO($d)", d, r, vec, spin, pos)
end

tup(v) = Tuple(v)

"super-character ch_t of one leg"
function leg_char(G::Group, t::Int)
    R = G.r; P = Poly{R}()
    for w in G.vec; addto!(P, tup(w), 1); end
    addto!(P, ntuple(_ -> 0, R), 8 - G.d)
    mult = 8 ÷ 2^R
    for w in G.spin; addto!(P, tup(w), t * mult); end
    return P
end

"ch_t(M) for n legs"
function m_char(G::Group, n::Int, t::Int)
    L = leg_char(G, t); H = Poly{G.r}(ntuple(_ -> 0, G.r) => Int128(1))
    for _ in 1:n; H = mul(H, L); end
    for w in G.spin, _ in 1:2*(8÷2^G.r)
        H = divide(H, tup(w), t)
    end
    return H
end

isdominant(G::Group, l) = G.d % 2 == 1 ? (all(l[i] >= l[i+1] for i in 1:G.r-1) && l[end] >= 0) :
                                         (all(l[i] >= l[i+1] for i in 1:G.r-1) && (G.r == 1 ? l[1] >= 0 : l[end-1] >= abs(l[end])))
dual(G::Group, l) = (G.d % 2 == 0 && isodd(G.r)) ? (l[1:end-1]..., -l[end]) : l

"irrep multiplicities (dominant doubled weight => multiplicity)"
function multiplicities(G::Group, ch::Poly)
    P = ch
    for a in G.pos
        Q = copy(P)
        for (m, c) in P
            addto!(Q, m .- tup(a), -c)
        end
        P = Q
    end
    return Dict(m => c for (m, c) in P if isdominant(G, m) && c != 0)
end

"Weyl dimension of the irrep with doubled highest weight l"
function weyl_dim(G::Group, l)
    r = G.r; rho2 = G.d % 2 == 1 ? [2 * (r - i) + 1 for i in 1:r] : [2 * (r - i) for i in 1:r]   # doubled rho
    lr = collect(l) .+ rho2
    num = prod(Rational{BigInt}(sum(a .* lr)) / sum(a .* rho2) for a in G.pos; init = Rational{BigInt}(1))
    return num
end

function closed_dim(G::Group, n::Int; verbose = false)
    Mp = m_char(G, n, 1); Mm = m_char(G, n, -1)
    Me = Poly{G.r}(); Mo = Poly{G.r}()
    for k in union(keys(Mp), keys(Mm))
        a = get(Mp, k, Int128(0)); b = get(Mm, k, Int128(0))
        iseven(a + b) || error("parity split")
        addto!(Me, k, (a + b) ÷ 2); addto!(Mo, k, (a - b) ÷ 2)
    end
    dimE = sum(values(Me)); dimO = sum(values(Mo))
    me = multiplicities(G, Me); mo = multiplicities(G, Mo)
    chk = sum(c * weyl_dim(G, l) for (l, c) in me)
    chk == dimE || error("Weyl dimensions do not add up: $chk vs $dimE")
    S = sum(c * get(me, dual(G, l), 0) for (l, c) in me)
    Sodd = sum(c * get(mo, dual(G, l), 0) for (l, c) in mo; init = Int128(0))
    u = sum(c * get(Me, map(-, k), 0) for (k, c) in Me)          # weight-zero pairs (unknowns of closed6.jl's root step)
    nw = length(Me); mw = maximum(values(Me))
    return (u = u, nw = nw, mw = mw, dimE = dimE, dimO = dimO, S = S, Sodd = Sodd, nirr = length(me), me = me, maxmult = maximum(values(me)))
end

end # module
