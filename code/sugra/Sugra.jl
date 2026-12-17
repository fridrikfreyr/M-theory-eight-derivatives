# Sugra.jl -- tree amplitudes of two-derivative D-dimensional gravity coupled to a three-form (11d supergravity for D = 11,
# bosonic sector), numerically, by a perturbiner: the classical field equations are solved order by order on a sum of plane
# waves.  Julia standard library only (Julia 1.12), generic in the number type: Float64, BigFloat or Rational{BigInt} (exact).
#
# Conventions (those of the derivation; ../README.md):
#   signature mostly plus, eta = diag(-1,+1,...,+1); all momenta incoming, stored with lower indices;
#   L = R - (1/48) G_{abcd} G^{abcd},  G = dC,  G_{abcd} = 4 d_[a C_bcd],  plus the Chern-Simons term -(1/6) C^G^G (D = 11);
#   Einstein:  R_{mn} = (1/12) G_{mabc} G_n^{abc} - 1/(16 (D-2)) g_{mn} G^2              (1/144 in D = 11)
#   form:      d_m( sqrt(-g) G^{mnrs} ) = (cs/1152) eps^{nrs a1..a4 b1..b4} G_{a1..a4} G_{b1..b4},   eps^{0 1 ... 10} = +1 (numeric),
#              cs = +1 for the action above with dx^{a1}^...^dx^{a11} = eps^{a1...a11} d^11x.
#   gauges:    de Donder  d^m h_{mn} = (1/2) d_n h  (indices raised with eta, g = eta + h),  Lorenz  d^m C_{mnr} = 0.
# Fields are sums over multi-particle labels P (bit masks over the legs 1..m) of f_P exp(i k_P.x), multilinear in the legs.
# Every term of the equations has two derivatives, so with d -> i k the factors of i combine to an overall sign and the
# arithmetic is real: below Gam, G, R, S denote the quantities with d -> k ("tilde" quantities; R = -Rt, S = -St).
#
# Storage.  Antisymmetric tensors are never held as dense D^4 arrays.  A four-form is a matrix over ordered index pairs
# (a<b | c<d), np x np with np = D(D-1)/2 (55 x 55 in D = 11), so that raising indices is two matrix products with the second
# compound of the inverse metric; sqrt(-g) G is contracted on the fly and not stored.  Per multi-particle label the state
# holds 4 np^2 + 2 D^3 + O(D^2) numbers (about 15 000 in D = 11); all labels are needed until the top one is reached.
module Sugra

using LinearAlgebra

export Pert, perturbiner, amplitude, minkdot, t8, t8t8R4, random_kinematics, random_graviton, random_threeform,
       pure_gauge_graviton, pure_gauge_threeform, mandelstam

# ------------------------------------------------------------------------------------------------------------------------
# small helpers
# ------------------------------------------------------------------------------------------------------------------------

"eta-contraction of two lower-index vectors (eta = diag(-1,1,...,1))"
function minkdot(a::AbstractVector, b::AbstractVector)
    s = -a[1] * b[1]
    @inbounds for i in 2:length(a)
        s += a[i] * b[i]
    end
    return s
end

"all submasks Q of P (including 0 and P)"
function submasks(P::Int)
    out = Int[]
    Q = P
    while true
        push!(out, Q)
        Q == 0 && break
        Q = (Q - 1) & P
    end
    return out
end

function permsign(p)
    n = length(p); s = 1
    @inbounds for i in 1:n-1, j in i+1:n
        p[i] > p[j] && (s = -s)
    end
    return s
end

function combos(v::Vector{Int}, r::Int)
    out = Vector{Vector{Int}}()
    n = length(v)
    r > n && return out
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

"table for eps^{n r s a1..a4 b1..b4} G_a G_b = (4!)^2 sum_{sorted splits} sign G[a] G[b]; entries (n,r,s,a,b,sign), n<r<s"
function eps_table()
    tab = Tuple{NTuple{3,Int},NTuple{4,Int},NTuple{4,Int},Int}[]
    for tri in combos(collect(1:11), 3)
        rest = setdiff(1:11, tri)
        for a in combos(rest, 4)
            b = setdiff(rest, a)
            sg = permsign(vcat(tri, a, b))
            push!(tab, ((tri[1], tri[2], tri[3]), (a[1], a[2], a[3], a[4]), (b[1], b[2], b[3], b[4]), sg))
        end
    end
    return tab
end
const EPS_TABLE = eps_table()

"ordered pairs a<b of 1..D: list, index table pr[a,b] (0 on the diagonal) and sign table sg[a,b]"
function pair_tables(D::Int)
    prs = Tuple{Int,Int}[]; pr = zeros(Int, D, D); sg = zeros(Int, D, D)
    for a in 1:D, b in a+1:D
        push!(prs, (a, b)); pr[a, b] = length(prs); pr[b, a] = length(prs); sg[a, b] = 1; sg[b, a] = -1
    end
    return prs, pr, sg
end

"G = dC with d -> k, as a matrix over ordered pairs:  G[(ab),(cd)] = k_a C_{bcd} - k_b C_{acd} + k_c C_{abd} - k_d C_{abc}"
function dC(k::Vector{T}, C::Array{T,3}, prs) where {T}
    np = length(prs)
    G = zeros(T, np, np)
    @inbounds for (q, (c, d)) in enumerate(prs), (p, (a, b)) in enumerate(prs)
        G[p, q] = k[a] * C[b, c, d] - k[b] * C[a, c, d] + k[c] * C[a, b, d] - k[d] * C[a, b, c]
    end
    return G
end

# ------------------------------------------------------------------------------------------------------------------------
# the perturbiner
# ------------------------------------------------------------------------------------------------------------------------

mutable struct Pert{T}
    D::Int
    m::Int                              # legs in the recursion (the amplitude has m+1)
    eta::Vector{T}
    cs::T                               # Chern-Simons coefficient: the form equation has (cs/2) sum_splits sign G G
    c2::T                               # 1/(16 (D-2))
    c1::T                               # 1/12
    hasC::Bool
    k::Vector{Vector{T}}                # k_P (lower)
    k2::Vector{T}
    h::Vector{Matrix{T}}                # h_P (lower)
    C::Vector{Array{T,3}}               # C_P (lower)
    ginv::Vector{Matrix{T}}             # inverse metric (upper)
    t::Vector{T}                        # tr(g^-1 N g), N = counting operator
    s::Vector{T}                        # sqrt(-g)
    Gl::Vector{Array{T,3}}              # Gamma_{l|mn} (d -> k)
    Gam::Vector{Array{T,3}}             # Gamma^l_{mn}
    V::Vector{Vector{T}}                # Gamma^l_{l r}
    prs::Vector{Tuple{Int,Int}}         # ordered index pairs and their tables
    pr::Matrix{Int}
    sg::Matrix{Int}
    L::Vector{Matrix{T}}                # second compound of the inverse metric, L[(ab),(cd)] = g^ac g^bd - g^ad g^bc
    G::Vector{Matrix{T}}                # G lower, over pairs
    Y::Vector{Matrix{T}}                # first pair raised
    Gup::Vector{Matrix{T}}              # G upper, over pairs
    A::Vector{Matrix{T}}                # A_m^d = G_{mabc} G^{dabc}
    trA::Vector{T}
    Eh::Vector{Matrix{T}}               # Einstein residual (Rt - St)_{mn} at P with the solved h_P, C_P (zero below the top)
    EC::Vector{Array{T,3}}              # form residual (upper indices)
    maxres::T                           # largest |residual| after solving, over the solved masks
    maxgauge::T                         # largest violation of the de Donder and Lorenz conditions on solved currents
end

"derived series at mask P from h and C at the submasks of P"
function derive!(st::Pert{T}, P::Int) where {T}
    D = st.D; eta = st.eta
    subs = submasks(P)
    ip = P + 1
    # inverse metric
    if P == 0
        gi = zeros(T, D, D)
        for a in 1:D
            gi[a, a] = eta[a]
        end
    else
        acc = zeros(T, D, D)
        for Q in subs
            Q == 0 && continue
            acc .+= st.h[Q+1] * st.ginv[(P⊻Q)+1]
        end
        gi = zeros(T, D, D)
        for a in 1:D, b in 1:D
            gi[a, b] = -eta[a] * acc[a, b]
        end
    end
    st.ginv[ip] = gi
    # sqrt(-g):  N s = (1/2) s tr(g^-1 N g)
    tP = zero(T)
    for Q in subs
        Q == 0 && continue
        hq = st.h[Q+1]; gr = st.ginv[(P⊻Q)+1]
        x = zero(T)
        @inbounds for a in 1:D, b in 1:D
            x += gr[a, b] * hq[b, a]
        end
        tP += count_ones(Q) * x
    end
    st.t[ip] = tP
    if P == 0
        st.s[ip] = one(T)
    else
        x = zero(T)
        for Q in subs
            Q == 0 && continue
            x += st.t[Q+1] * st.s[(P⊻Q)+1]
        end
        st.s[ip] = x / (2 * count_ones(P))
    end
    # Christoffel symbols
    k = st.k[ip]; h = st.h[ip]
    Gl = zeros(T, D, D, D)
    @inbounds for n in 1:D, m in 1:D, l in 1:D
        Gl[l, m, n] = (k[m] * h[l, n] + k[n] * h[l, m] - k[l] * h[m, n]) / 2
    end
    st.Gl[ip] = Gl
    Gam = zeros(T, D, D, D)
    for Q in subs
        R = P ⊻ Q
        R == 0 && continue                   # Gl_0 = 0
        Gam .+= reshape(st.ginv[Q+1] * reshape(st.Gl[R+1], D, D * D), D, D, D)
    end
    st.Gam[ip] = Gam
    V = zeros(T, D)
    @inbounds for r in 1:D, l in 1:D
        V[r] += Gam[l, l, r]
    end
    st.V[ip] = V
    # form sector
    if st.hasC
        prs = st.prs; np = length(prs); pr = st.pr; sg = st.sg
        L = zeros(T, np, np)
        for Q in subs
            gq = st.ginv[Q+1]; gr = st.ginv[(P⊻Q)+1]
            @inbounds for (q, (c, d)) in enumerate(prs), (p, (a, b)) in enumerate(prs)
                L[p, q] += gq[a, c] * gr[b, d] - gq[a, d] * gr[b, c]
            end
        end
        st.L[ip] = L
        st.G[ip] = dC(k, st.C[ip], prs)
        Y = zeros(T, np, np)
        for Q in subs
            R = P ⊻ Q
            R == 0 && continue                        # G_0 = 0
            Y .+= st.L[Q+1] * st.G[R+1]
        end
        st.Y[ip] = Y
        Gup = zeros(T, np, np)
        for Q in subs
            Q == 0 && continue                        # Y_0 = 0
            Gup .+= st.Y[Q+1] * st.L[(P⊻Q)+1]
        end
        st.Gup[ip] = Gup
        # A_m^d = G_{mabc} G^{dabc} = 2 sum_a sum_{b<c} G_{ma|bc} G^{da|bc}
        Mx = zeros(T, np, np)
        for Q in subs
            R = P ⊻ Q
            (Q == 0 || R == 0) && continue
            Mx .+= st.G[Q+1] * transpose(st.Gup[R+1])
        end
        A = zeros(T, D, D)
        @inbounds for a in 1:D, d in 1:D, m in 1:D
            (m == a || d == a) && continue
            A[m, d] += 2 * sg[m, a] * sg[d, a] * Mx[pr[m, a], pr[d, a]]
        end
        st.A[ip] = A
        st.trA[ip] = tr(A)
    end
    return nothing
end

"residuals of the field equations at mask P:  Eh = Rt - St (lower indices),  EC = k_m (s G)^{mnrs} - (cs/1152) eps G G"
function residuals(st::Pert{T}, P::Int) where {T}
    D = st.D; eta = st.eta
    subs = submasks(P)
    ip = P + 1
    k = st.k[ip]
    Gam = st.Gam[ip]; V = st.V[ip]
    Eh = zeros(T, D, D)
    @inbounds for n in 1:D, m in 1:D
        x = zero(T)
        for l in 1:D
            x += k[l] * Gam[l, m, n]
        end
        Eh[m, n] = x - k[n] * V[m]
    end
    for Q in subs
        R = P ⊻ Q
        (Q == 0 || R == 0) && continue
        GQ = st.Gam[Q+1]; GR = st.Gam[R+1]; VQ = st.V[Q+1]
        @inbounds for n in 1:D, m in 1:D
            x = zero(T)
            for r in 1:D
                x += VQ[r] * GR[r, m, n]
                for l in 1:D
                    x -= GQ[l, n, r] * GR[r, l, m]
                end
            end
            Eh[m, n] += x
        end
    end
    EC = zeros(T, D, D, D)
    if st.hasC
        # stress tensor  St = (1/12) A.g - c2 g tr A
        for Q in subs
            R = P ⊻ Q
            Q == 0 && continue                       # A_0 = 0
            A = st.A[Q+1]; trA = st.trA[Q+1]
            if R == 0
                @inbounds for n in 1:D, m in 1:D
                    Eh[m, n] -= A[m, n] * eta[n] * st.c1
                end
                @inbounds for m in 1:D
                    Eh[m, m] += st.c2 * eta[m] * trA
                end
            else
                hR = st.h[R+1]
                Eh .-= st.c1 .* (A * hR)
                Eh .+= (st.c2 * trA) .* hR
            end
        end
        prs = st.prs; pr = st.pr; sg = st.sg; np = length(prs)
        sG = zeros(T, np, np)                         # sqrt(-g) G^{....}: formed here, not stored
        for Q in subs
            R = P ⊻ Q
            R == 0 && continue
            sG .+= st.s[Q+1] .* st.Gup[R+1]
        end
        @inbounds for (q, (r, s)) in enumerate(prs), n in 1:r-1
            x = zero(T)
            for m in 1:D
                m == n && continue
                x += k[m] * sg[m, n] * sG[pr[m, n], q]
            end
            EC[n, r, s] = x; EC[r, s, n] = x; EC[s, n, r] = x
            EC[r, n, s] = -x; EC[n, s, r] = -x; EC[s, r, n] = -x
        end
        if !iszero(st.cs)
            D == 11 || error("the Chern-Simons term needs D = 11")
            half = st.cs / 2
            for Q in subs
                R = P ⊻ Q
                (Q == 0 || R == 0) && continue
                GQ = st.G[Q+1]; GR = st.G[R+1]
                @inbounds for (tri, a, b, sgn) in EPS_TABLE
                    x = half * sgn * GQ[pr[a[1], a[2]], pr[a[3], a[4]]] * GR[pr[b[1], b[2]], pr[b[3], b[4]]]
                    iszero(x) && continue
                    n, r, s = tri
                    EC[n, r, s] -= x; EC[r, s, n] -= x; EC[s, n, r] -= x
                    EC[r, n, s] += x; EC[n, s, r] += x; EC[s, r, n] += x
                end
            end
        end
    end
    return Eh, EC
end

function gauge_violation(st::Pert{T}, P::Int) where {T}
    D = st.D; eta = st.eta; k = st.k[P+1]; h = st.h[P+1]; C = st.C[P+1]
    trh = sum(eta[a] * h[a, a] for a in 1:D)
    v = zero(T)
    for n in 1:D
        x = -k[n] * trh / 2
        for m in 1:D
            x += eta[m] * k[m] * h[m, n]
        end
        v = max(v, abs(x))
    end
    if st.hasC
        for r in 1:D, n in 1:D
            x = zero(T)
            for m in 1:D
                x += eta[m] * k[m] * C[m, n, r]
            end
            v = max(v, abs(x))
        end
    end
    return v
end

"""
    perturbiner(ks, es, cs; cscoef = 1, stress = 1, tracefac = 1, check = false, maxsize = length(ks))

With `maxsize < length(ks)` only the currents of at most `maxsize` particles are computed and no source is formed at
the top mask: the classical solution to that order with every leg as a source, as needed by `../eight`.

`stress` and `tracefac` rescale the 1/12 and the 1/(16(D-2)) of the Einstein equation; they exist for the controls of the
regression script and are 1 otherwise.

Multi-particle currents for the legs `ks[i]` (lower momenta), graviton polarizations `es[i]` (D x D, lower) and three-form
polarizations `cs[i]` (D x D x D, lower); a leg may carry either or both.  Returns the state `Pert`; `Eh` and `EC` at the
top mask hold the sources that are contracted with the last leg.  With `check = true` the field equations are re-evaluated
on every solved current and the gauge conditions are tested (`maxres`, `maxgauge`).
"""
function perturbiner(ks::Vector{Vector{T}}, es::Vector{Matrix{T}}, cpol::Vector{Array{T,3}};
                     cscoef = 1, stress = 1, tracefac = 1, check::Bool = false, maxsize::Int = length(ks)) where {T}
    m = length(ks); D = length(ks[1])
    nm = 1 << m
    eta = ones(T, D); eta[1] = -one(T)
    hasC = any(!iszero, cpol)
    cs = (D == 11 && hasC) ? T(cscoef) : zero(T)
    z2() = [zeros(T, D, D) for _ in 1:nm]
    z3() = [zeros(T, D, D, D) for _ in 1:nm]
    prs, pr, sg = pair_tables(D)
    e4 = Matrix{T}(undef, 0, 0)
    z4() = [e4 for _ in 1:nm]                         # filled by derive! when there is a three-form
    kP = [zeros(T, D) for _ in 1:nm]
    for P in 1:nm-1, i in 1:m
        (P >> (i - 1)) & 1 == 1 && (kP[P+1] .+= ks[i])
    end
    k2 = [minkdot(kP[i], kP[i]) for i in 1:nm]
    st = Pert{T}(D, m, eta, cs, T(tracefac) / (16 * (D - 2)), T(stress) / 12, hasC, kP, k2, z2(), z3(), z2(), zeros(T, nm), zeros(T, nm),
                 z3(), z3(), [zeros(T, D) for _ in 1:nm], prs, pr, sg, z4(), z4(), z4(), z4(), z2(), zeros(T, nm),
                 z2(), z3(), zero(T), zero(T))
    top = nm - 1
    for P in 0:top
        np = count_ones(P)
        np > maxsize && continue                      # currents of at most `maxsize` particles (all legs as sources)
        if np == 1
            i = trailing_zeros(P) + 1
            st.h[P+1] = copy(es[i]); st.C[P+1] = copy(cpol[i])
            derive!(st, P)
        elseif np == 0
            derive!(st, P)
        else
            derive!(st, P)                            # with h_P = C_P = 0
            Eh, EC = residuals(st, P)
            if P == top && maxsize == m
                st.Eh[P+1] = Eh; st.EC[P+1] = EC
            else
                iszero(k2[P+1]) && error("vanishing propagator for the multi-particle label $P")
                st.h[P+1] = (2 / k2[P+1]) .* Eh
                if hasC
                    Cl = zeros(T, D, D, D)
                    @inbounds for s in 1:D, r in 1:D, n in 1:D
                        Cl[n, r, s] = -eta[n] * eta[r] * eta[s] * EC[n, r, s] / k2[P+1]
                    end
                    st.C[P+1] = Cl
                end
                derive!(st, P)
                if check
                    Eh2, EC2 = residuals(st, P)
                    st.maxres = max(st.maxres, maximum(abs, Eh2), maximum(abs, EC2))
                    st.maxgauge = max(st.maxgauge, gauge_violation(st, P))
                end
            end
        end
    end
    return st
end

"""
    amplitude(ks, es, cs; last = n, cscoef = 1, check = false)

Tree amplitude of the n legs (all incoming, sum of momenta zero), up to an overall normalization common to all external
states:  M = e_n^{mn} (Rt - St)_{mn} - (1/6) c_{n,nrs} EC^{nrs}  evaluated on the currents of the other n-1 legs.  The
relative factor -1/6 is the ratio of the variations of the action with respect to g and C, so that M is the same
multilinear function whichever leg is taken `last`.  Returns `(M, state)`.
"""
function amplitude(ks::Vector{Vector{T}}, es::Vector{Matrix{T}}, cpol::Vector{Array{T,3}};
                   last::Int = length(ks), cscoef = 1, stress = 1, tracefac = 1, check::Bool = false) where {T}
    n = length(ks); D = length(ks[1])
    ord = vcat(setdiff(1:n, last), last)
    st = perturbiner(ks[ord[1:n-1]], es[ord[1:n-1]], cpol[ord[1:n-1]]; cscoef = cscoef, stress = stress,
                     tracefac = tracefac, check = check)
    top = (1 << (n - 1)) - 1
    Eh = st.Eh[top+1]; EC = st.EC[top+1]
    e = es[last]; c = cpol[last]; eta = st.eta
    M = zero(T)
    @inbounds for b in 1:D, a in 1:D
        M += eta[a] * eta[b] * e[a, b] * Eh[a, b]
    end
    if st.hasC && !iszero(c)
        x = zero(T)
        @inbounds for i in eachindex(c)
            x += c[i] * EC[i]
        end
        M -= x / 6
    end
    return M, st
end

# ------------------------------------------------------------------------------------------------------------------------
# kinematics (generated in exact rationals, then converted)
# ------------------------------------------------------------------------------------------------------------------------

rq(rng, den = 12) = big(rand(rng, -den:den)) // big(rand(rng, 1:den))

"random rational null vector (lower indices) with the last `D - dk` components zero"
function random_null(rng, D::Int, dk::Int = D)
    while true
        u = [rq(rng, 6) for _ in 1:dk-2]
        u2 = sum(abs2, u)
        E = rq(rng, 6)
        iszero(E) && continue
        nvec = vcat((2 .* u) ./ (u2 + 1), (u2 - 1) / (u2 + 1))        # unit vector in dk-1 dimensions
        k = zeros(Rational{BigInt}, D)
        k[1] = -E
        k[2:dk] .= E .* nvec
        return k
    end
end

"n massless momenta summing to zero, in a dk-dimensional subspace; rational"
function random_kinematics(rng, n::Int, D::Int; dk::Int = D)
    while true
        ks = [random_null(rng, D, dk) for _ in 1:n-2]
        K = sum(ks)
        r = random_null(rng, D, dk)
        Kr = minkdot(K, r); K2 = minkdot(K, K)
        (iszero(Kr) || iszero(K2)) && continue
        al = -K2 / (2 * Kr)
        push!(ks, -K .- al .* r); push!(ks, al .* r)
        ok = true                                         # no vanishing multi-particle invariant
        for P in 1:(1<<n)-2
            np = count_ones(P)
            (np < 2 || np > n - 2) && continue
            kp = sum(ks[i] for i in 1:n if (P >> (i - 1)) & 1 == 1)
            iszero(minkdot(kp, kp)) && (ok = false; break)
        end
        ok && return ks
    end
end

"projector (mixed, P[m,n] = P^m_n) onto the space transverse to k and to a random null reference q"
function transverse_projector(rng, k::Vector{Rational{BigInt}})
    D = length(k)
    while true
        q = random_null(rng, D)
        kq = minkdot(k, q)
        iszero(kq) && continue
        eta = ones(Rational{BigInt}, D); eta[1] = -1
        Pm = zeros(Rational{BigInt}, D, D)
        for m in 1:D, n in 1:D
            Pm[m, n] = (m == n ? 1 : 0) - (eta[m] * k[m] * q[n] + eta[m] * q[m] * k[n]) / kq
        end
        return Pm, eta
    end
end

"random transverse traceless graviton polarization (lower indices), rational"
function random_graviton(rng, k::Vector{Rational{BigInt}})
    D = length(k)
    Pm, eta = transverse_projector(rng, k)
    M = [rq(rng) for _ in 1:D, _ in 1:D]; M = M + transpose(M)
    e = transpose(Pm) * M * Pm
    Pi = [eta[m] * Pm[m, n] for m in 1:D, n in 1:D]                 # transverse metric, lower
    tre = sum(eta[a] * e[a, a] for a in 1:D)
    return e .- (tre / (D - 2)) .* Pi
end

function antisymmetrize3(M::Array{T,3}) where {T}
    D = size(M, 1); c = zeros(T, D, D, D)
    for a in 1:D, b in 1:D, d in 1:D
        c[a, b, d] = M[a, b, d] + M[b, d, a] + M[d, a, b] - M[b, a, d] - M[a, d, b] - M[d, b, a]
    end
    return c
end

"random transverse three-form polarization (lower indices), rational"
function random_threeform(rng, k::Vector{Rational{BigInt}})
    D = length(k)
    Pm, _ = transverse_projector(rng, k)
    M = antisymmetrize3([rq(rng, 4) for _ in 1:D, _ in 1:D, _ in 1:D])
    c = zeros(Rational{BigInt}, D, D, D)
    for a in 1:D, b in 1:D, d in 1:D
        iszero(M[a, b, d]) && continue
        for a2 in 1:D
            iszero(Pm[a, a2]) && continue
            for b2 in 1:D
                iszero(Pm[b, b2]) && continue
                for d2 in 1:D
                    c[a2, b2, d2] += M[a, b, d] * Pm[a, a2] * Pm[b, b2] * Pm[d, d2]
                end
            end
        end
    end
    return c
end

"pure-gauge graviton  e = k xi + xi k  with xi.k = 0"
function pure_gauge_graviton(rng, k::Vector{Rational{BigInt}})
    D = length(k)
    Pm, _ = transverse_projector(rng, k)
    xi = transpose(Pm) * [rq(rng) for _ in 1:D]
    return [k[a] * xi[b] + xi[a] * k[b] for a in 1:D, b in 1:D]
end

"pure-gauge three-form  c = k ^ lambda  with k.lambda = 0"
function pure_gauge_threeform(rng, k::Vector{Rational{BigInt}})
    D = length(k)
    Pm, _ = transverse_projector(rng, k)
    L = [rq(rng) for _ in 1:D, _ in 1:D]; L = transpose(Pm) * (L - transpose(L)) * Pm
    return [k[a] * L[b, d] + k[b] * L[d, a] + k[d] * L[a, b] for a in 1:D, b in 1:D, d in 1:D]
end

mandelstam(ks, i, j) = minkdot(ks[i] .+ ks[j], ks[i] .+ ks[j])

# ------------------------------------------------------------------------------------------------------------------------
# t8 and the linearized t8 t8 R^4 matrix element (target of the four-graviton check)
# ------------------------------------------------------------------------------------------------------------------------

"t8 contracted with four antisymmetric tensors (lower indices; products taken with eta)"
function t8(F1::Matrix{T}, F2::Matrix{T}, F3::Matrix{T}, F4::Matrix{T}) where {T}
    D = size(F1, 1)
    up(F) = [(a == 1 ? -F[a, b] : F[a, b]) for a in 1:D, b in 1:D]          # eta F
    A1 = up(F1); A2 = up(F2); A3 = up(F3); A4 = up(F4)
    return 8 * (tr(A1 * A2 * A3 * A4) + tr(A1 * A3 * A2 * A4) + tr(A1 * A3 * A4 * A2)) -
           2 * (tr(A1 * A2) * tr(A3 * A4) + tr(A1 * A3) * tr(A2 * A4) + tr(A1 * A4) * tr(A2 * A3))
end

"""
t8 t8 R^4 on four gravitons, multilinear in the polarizations: the linearized Riemann tensor of a plane wave is
R_{mnrs} = (1/2) sum_a F[e_{.a}]_{mn} F[delta_a]_{rs} with F[v] = k ^ v, so the contraction is a sum over four column labels.
The overall normalization (1/2)^4 is dropped.
"""
function t8t8R4(ks::Vector{Vector{T}}, es::Vector{Matrix{T}}) where {T}
    D = length(ks[1])
    F(k, v) = [k[a] * v[b] - k[b] * v[a] for a in 1:D, b in 1:D]
    unit(a) = (v = zeros(T, D); v[a] = one(T); v)
    FL = [[F(ks[i], es[i][:, a]) for a in 1:D] for i in 1:4]
    FR = [[F(ks[i], unit(a)) for a in 1:D] for i in 1:4]
    tot = zero(T)
    for a1 in 1:D, a2 in 1:D, a3 in 1:D, a4 in 1:D
        l = t8(FL[1][a1], FL[2][a2], FL[3][a3], FL[4][a4])
        iszero(l) && continue
        tot += l * t8(FR[1][a1], FR[2][a2], FR[3][a3], FR[4][a4])
    end
    return tot
end

end # module
