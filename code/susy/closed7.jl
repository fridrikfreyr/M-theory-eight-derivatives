# closed7.jl -- the space of supersymmetric closed amplitudes at fixed momenta (as closed.jl and closed6.jl), built through
# the decomposition of each copy's bosonic invariants into irreducible representations of the little group, so that it
# reaches seven points with momenta in three dimensions: little group SO(7), 2048 bosonic invariants per copy, dimension
# 640.  closed6.jl solves for the bilinears on the weight-zero pairs (132 004 unknowns here, a dense kernel out of reach).
#
# Method (exact, in the prime field of ../contact/Contact.jl):
#  1. One copy (EngineA): the first a = 3 legs are the Fock side.  X = W_1 x W_2 x W_3 = S (x) M_X (S the irreducible
#     module of the 16 supercharges, dim M_X = 16), the vacua w_alpha (common kernel of q_L, definite parity) and the
#     basis q'_I w_alpha of X; an invariant is f_{alpha beta}(q'_I w_alpha' x y) = delta sign Pi_beta(Q'_{I reversed} y),
#     Pi_beta (beta = 1 .. 16^(n-3)/256) a basis of the functionals on Y = W_4 x .. x W_n vanishing on Q_L Y.  Per state y
#     of legs 4..n one table Pi_beta(Q'_I y) (256 sparse products and one exact BLAS product); a state x (x) y then costs
#     one product with the inverse Fock matrix.  At three legs (a = 2) this is Invariants.jl.
#  2. Weight states: a Witt basis (a_i, b_i; z) of the space orthogonal to the momenta gives Cartan elements H_i = a_i ^ b_i;
#     each leg gets a basis of joint eigenvectors (rotleg), products of them are weight states.  The bosonic invariants
#     are evaluated on weight states x (x) y (all x of legs 1..3, a few y of legs 4..n) and nb independent states s_k are
#     selected; the dual basis g_j(s_k) = delta_jk consists of weight vectors, of weight lam_j = -mu(s_j).
#  3. One generic generator J = sum_t a_t ^ b_t of so(perp) is evaluated: rho(J) g = -g o J, M_J = -F(J s) G.  In the
#     weight basis the entries of M_J at weight difference alpha are c_alpha rho(X_alpha), c_alpha the coefficient of the
#     root vector X_alpha in J: one evaluation gives every root vector.  Checks: no entry at any other difference, the
#     weight-zero part equals sum_i h_i rho(H_i), [E_k, F_l] = delta_kl rho([X_k, X_-k]).
#  4. Highest-weight vectors of weight nu: common kernel of the simple raising E_k on the weight space nu (m_nu of them).
#     Each generates an irreducible module, spanned by words F_{k1} .. F_{kl} v chosen greedily, breadth first; the
#     greedy choices depend only on the isomorphism class, so every copy of nu, left or right, gets the same words and
#     the same matrices of E_k, F_k (checked exactly).  T (all these vectors) is a basis (checked weight space by
#     weight space).
#  5. The closed space: c = T_L (sum_nu sum_ij lambda_ij e_ij (x) P_nu) T_R^T, with P_nu the invariant pairing of the
#     model of nu with itself (rho P + P rho^T = 0, unique up to scale).  Basis (nu, i, j), dimension sum_nu m^L m^R.
# A product state: x = (values of the bosonic invariants) W, W = G T, and the basis element (nu, i, j) has the value
# x_L[copy i of nu] P_nu x_R[copy j of nu]^T (same bilinear convention as closed.jl: value = F_L c F_R^T).
#
#   julia closed7.jl n [--dk 3] [--seed S] [--out FILE]     build the space at one point, report, optionally store it
isdefined(Main, :closed_space6) || include(joinpath(@__DIR__, "closed6.jl"))
using SparseArrays, LinearAlgebra, Serialization

# ---------------------------------------------------------------------------------------------------------------------
# exact linear algebra on raw residues (column-contiguous row reduction; Invariants.rref_modp is row-strided)
const PP = Int64(PRIME)
@inline mulm(a::Int64, b::Int64) = (a * b) % PP

"in-place reduced row echelon form of a matrix of residues 0..p-1; returns the pivot columns"
function rref_raw!(M::Matrix{Int64})
    nr, nc = size(M); piv = Int[]; r = 1; f = zeros(Int64, nr); idx = Int[]
    for c in 1:nc
        r > nr && break
        p = 0
        @inbounds for i in r:nr
            if M[i, c] != 0; p = i; break; end
        end
        p == 0 && continue
        if p != r
            @inbounds for j in 1:nc; M[r, j], M[p, j] = M[p, j], M[r, j]; end
        end
        ic = invmod(M[r, c], PP)
        @inbounds for j in c:nc; M[r, j] = mulm(M[r, j], ic); end
        empty!(idx)
        @inbounds for i in 1:nr
            if i != r && M[i, c] != 0; push!(idx, i); f[i] = PP - M[i, c]; end
        end
        if !isempty(idx)
            @inbounds for j in c+1:nc
                mrj = M[r, j]; mrj == 0 && continue
                for i in idx
                    M[i, j] = (M[i, j] + f[i] * mrj) % PP
                end
            end
            @inbounds for i in idx; M[i, c] = 0; end
        end
        push!(piv, c); r += 1
    end
    return piv
end
rawres(A::AbstractMatrix{Fp}) = Int64[x.v for x in A]
fpres(A::AbstractArray{Int64}) = map(x -> Fp(x, Val(:raw)), A)
rank_f(A::AbstractMatrix{Fp}) = size(A, 1) == 0 || size(A, 2) == 0 ? 0 : length(rref_raw!(rawres(A)))
"inverse of a square matrix"
function inv_f(A::AbstractMatrix{Fp})
    n = size(A, 1); M = hcat(rawres(A), Matrix{Int64}(LinearAlgebra.I, n, n)); piv = rref_raw!(M)
    (length(piv) >= n && piv[n] == n) || error("inv_f: singular")
    return fpres(M[:, n+1:end])
end
"basis of the kernel (columns)"
function kernel_f(A::AbstractMatrix{Fp})
    nc = size(A, 2)
    size(A, 1) == 0 && return Matrix{Fp}(I_fp(nc))
    M = rawres(A); piv = rref_raw!(M); free = setdiff(1:nc, piv)
    N = zeros(Fp, nc, length(free))
    for (j, fr) in enumerate(free)
        N[fr, j] = one(Fp)
        for (r, p) in enumerate(piv); N[p, j] = -Fp(M[r, fr], Val(:raw)); end
    end
    return N
end
"pivot columns (independent columns, greedy from the left)"
indep_cols(A::AbstractMatrix{Fp}) = rref_raw!(rawres(A))
mm(A, B) = matmul_modp(A, B)

# ---------------------------------------------------------------------------------------------------------------------
# one copy with a legs on the Fock side

"parity of the basis index i (0-based) of a tensor product of m legs (kron order: first leg most significant)"
function idx_parity(i::Int, m::Int)
    p = 0
    for _ in 1:m; p ⊻= ((i % 16) >= 8); i ÷= 16; end
    return p
end

struct EngineA
    legs::Vector{Leg}
    a::Int
    wpar::Vector{Int}                      # parities of the vacua w_alpha
    fockinv::Matrix{Fp}                    # row (alpha - 1) 256 + I + 1: coordinate along q'_I w_alpha
    QY::Vector{SparseMatrixCSC{Fp,Int}}    # the 8 creation supercharges on Y
    Pi::Matrix{Fp}                         # dim Y x m_Y
    pipar::Vector{Int}
    bos::Vector{Int}                       # bosonic invariants: columns (beta - 1) m_X + alpha with wpar = pipar
end

function sparse_apply(As, v)
    for A in As; v = A * v; end
    return v
end

"definite-parity basis of the image of the product of the sparse operators As (applied in order) on vectors of dimension d"
function image_basis(rng, As, d::Int, m::Int, nlegs::Int)
    cols = Vector{Fp}[]; par = Int[]
    pars = [idx_parity(i - 1, nlegs) for i in 1:d]
    for p in 0:1
        R = zeros(Fp, d, m ÷ 2 + 6)
        for j in 1:size(R, 2), i in 1:d
            pars[i] == p && (R[i, j] = Fp(rand(rng, 1:PRIME-1)))
        end
        W = reduce(hcat, [sparse_apply(As, R[:, j]) for j in 1:size(R, 2)])
        for c in indep_cols(W); push!(cols, W[:, c]); push!(par, p); end
    end
    length(cols) == m || error("image_basis: rank $(length(cols)), expected $m")
    return reduce(hcat, cols), par
end

"the engine of one copy (gluino chirality chir) with legs 1..a on the Fock side"
function build_engineA(rng, ks::Vector{Vector{Fp}}, chir::Int, a::Int)
    n = length(ks); legs = [make_leg_basis(rng, k, chir) for k in ks]
    K = sum(ks[1:a]); dX = 16^a; mX = dX ÷ 256; dY = 16^(n - a); mY = dY ÷ 256
    mY >= 1 || error("build_engineA: needs n - a >= 2")
    while true
        v = Invariants.null_orthogonal(rng, K); vp = Invariants.null_orthogonal(rng, K)
        iszero(mdot(v, vp)) && continue
        L = Invariants.isotropic_basis(rng, v, chir); Lp = Invariants.isotropic_basis(rng, vp, chir)
        qL = [Invariants.qtotal(legs[1:a], e) for e in L]; qLp = [Invariants.qtotal(legs[1:a], e) for e in Lp]
        Wv, wpar = image_basis(rng, qL, dX, mX, a)
        Phi = zeros(Fp, dX, dX)
        for al in 1:mX
            o = (al - 1) * 256
            Phi[:, o+1] = Wv[:, al]
            for I in 1:255
                j = trailing_zeros(I) + 1
                Phi[:, o+I+1] = qLp[j] * Phi[:, o+(I&(I-1))+1]
            end
        end
        rank_f(Phi) == dX || continue
        fockinv = inv_f(Phi); Phi = nothing
        rest = legs[a+1:n]
        QY = [Invariants.qtotal(rest, e) for e in Lp]
        QYL = [sparse(transpose(Invariants.qtotal(rest, e))) for e in L]
        Pi, pipar = image_basis(rng, QYL, dY, mY, n - a)
        bos = [(b - 1) * mX + al for b in 1:mY for al in 1:mX if wpar[al] == pipar[b]]
        return EngineA(legs, a, wpar, fockinv, QY, Pi, pipar, bos)
    end
end

fock_sign(k::Int, w::Int) = isodd(k + k * w + k * (k - 1) ÷ 2) ? -1 : 1

"T0[I + 1, beta] = Pi_beta(Q'_{ik} ... Q'_{i1} y)   (unsigned)"
function tableA(E::EngineA, y::Vector{Fp})
    Vt = Matrix{Fp}(undef, length(y), 256)
    function go(v::Vector{Fp}, I::Int, top::Int)
        Vt[:, I+1] = v
        for j in top+1:8
            go(E.QY[j] * v, I | (1 << (j - 1)), j)
        end
    end
    go(y, 0, 0)
    return mm(permutedims(Vt), E.Pi)
end

"""
values of all invariants (columns (beta - 1) m_X + alpha) on the states x_j (x) y, given the Fock coordinates
C = fockinv * [x_1 ... x_N] (dim X x N) and the table T0 of y
"""
function valuesA(E::EngineA, C::Matrix{Fp}, T0::Matrix{Fp})
    mX = length(E.wpar); mY = size(T0, 2); N = size(C, 2)
    out = Matrix{Fp}(undef, N, mX * mY)
    for al in 1:mX
        blk = C[(al-1)*256+1:al*256, :]
        for I in 0:255
            fock_sign(count_ones(I), E.wpar[al]) == -1 && (blk[I+1, :] .= .-blk[I+1, :])
        end
        V = mm(permutedims(blk), T0)                                   # N x mY
        for b in 1:mY
            out[:, (b-1)*mX+al] = V[:, b]
        end
    end
    return out
end

"values of all invariants on product states (vectors of n coordinate vectors); one table per distinct state of legs a+1..n"
function evaluateA(E::EngineA, states; cache = Dict{Vector{Fp},Matrix{Fp}}())
    n = length(E.legs); a = E.a
    groups = Dict{Vector{Fp},Vector{Int}}()
    for (s, st) in enumerate(states); push!(get!(groups, reduce(kron, st[a+1:n]), Int[]), s); end
    out = zeros(Fp, length(states), length(E.wpar) * size(E.Pi, 2))
    for (y, ss) in groups
        T0 = get!(() -> tableA(E, y), cache, y)
        C = mm(E.fockinv, reduce(hcat, [reduce(kron, states[s][1:a]) for s in ss]))
        out[ss, :] = valuesA(E, C, T0)
    end
    return out
end

"supersymmetry of every constructed functional: sum_i (sign) f(Q_eta on leg i) = 0 on random product states"
function check_invariance(rng, E::EngineA, ks, chir; nst = 2, control::Bool = false)
    n = length(ks); ok = true
    for _ in 1:nst
        eta = weyl(rvec(rng, 32), chir)
        kinds = [rand(rng, Bool) ? 'b' : 'f' for _ in 1:n]
        z = [coords(E.legs[i], s) for (i, s) in enumerate(copy_state(rng, ks, String(kinds), chir))]
        terms = Vector{Vector{Fp}}[]; signs = Int[]
        for i in 1:(control ? n - 1 : n)                                 # control: the last leg's term left out
            nf = count(==('f'), kinds[1:i-1])
            zi = copy(z); zi[i] = qleg(E.legs[i], eta) * z[i]
            push!(terms, zi); push!(signs, isodd(nf) ? -1 : 1)
        end
        V = evaluateA(E, terms)
        ok &= all(iszero, sum(Fp(signs[i]) .* V[i, :] for i in eachindex(terms)))
    end
    return ok
end

"the functionals E.bos vanish on states with an odd number of gluinos, the others on states with an even number"
function check_bosonic(rng, E::EngineA, ks, chir)
    n = length(ks); fer = setdiff(1:length(E.wpar)*size(E.Pi, 2), E.bos)
    odd = [[coords(E.legs[i], s) for (i, s) in enumerate(copy_state(rng, ks, String([j == q ? 'f' : 'b' for j in 1:n]), chir))] for q in (1, n)]
    even = [[coords(E.legs[i], s) for (i, s) in enumerate(copy_state(rng, ks, String([j in (1, q) ? 'f' : 'b' for j in 1:n]), chir))] for q in (2, n)]
    Vo = evaluateA(E, odd); Ve = evaluateA(E, even)
    return all(iszero, Vo[:, E.bos]) && all(iszero, Ve[:, fer]) && any(!iszero, Ve[:, E.bos]) && any(!iszero, Vo[:, fer])
end

# ---------------------------------------------------------------------------------------------------------------------
# weights and root vectors

const Wt = Vector{Rational{Int}}

"weight basis of a leg: (P 16 x 16, weights, parity) from the joint eigenvectors of rotleg(H_i)"
function leg_weights(l::Leg, prs)
    Rs = [rotleg(l, [a], [b]) for (a, b) in prs]
    P, W = joint_eigen(Rs, 1)
    par = [all(iszero, P[1:8, k]) ? 1 : (all(iszero, P[9:16, k]) ? 0 : error("mixed parity")) for k in 1:16]
    return P, W, par
end

"root vectors X = vecs_i ^ vecs_j of so(perp) in the Witt basis, as (as, bs), with their weights"
function roots_of(prs, Z)
    r = length(prs); Hm = [liemat([a], [b]) for (a, b) in prs]
    vecs = vcat([a for (a, _) in prs], [b for (_, b) in prs], Z)
    out = Tuple{Tuple{Vector{Vector{Fp}},Vector{Vector{Fp}}},Wt}[]
    for i in eachindex(vecs), j in i+1:length(vecs)
        (i <= r && j == i + r) && continue
        g = ([vecs[i]], [vecs[j]]); M = liemat(g...); k0 = findfirst(!iszero, M)
        w = Rational{Int}[]
        for H in Hm
            C = H * M - M * H; c = C[k0] / M[k0]
            C == c .* M || error("roots_of: not a root vector")
            push!(w, c == one(Fp) ? 1 : c == -one(Fp) ? -1 : c == zero(Fp) ? 0 : error("roots_of: weight"))
        end
        push!(out, (g, w))
    end
    return out
end

"positive roots (first non-zero entry positive) and the simple ones (positive, not a sum of two positive)"
function simple_roots(roots)
    ispos(w) = (k = findfirst(!=(0), w); w[k] > 0)
    pos = [w for (_, w) in roots if ispos(w)]
    sums = Set([p .+ q for p in pos for q in pos])
    return sort([w for w in pos if !(w in sums)]; rev = true)
end

# ---------------------------------------------------------------------------------------------------------------------
# one side: the representation of so(perp) on the bosonic invariants

struct SideRep
    lam::Vector{Wt}                            # weights of the dual basis g_j
    G::Matrix{Fp}                              # (values on the g basis) = (values on E.bos) * G
    simple::Vector{Wt}                         # simple roots
    E::Vector{SparseMatrixCSC{Fp,Int}}         # rho(X_alpha_k): columns are the images of g_j (raising)
    F::Vector{SparseMatrixCSC{Fp,Int}}         # rho(X_-alpha_k) (lowering)
    ny::Int                                    # states y of legs a+1..n used
    checks::Dict{String,Bool}
end

"""
The representation of so(perp) on the bosonic invariants of one copy, in a weight basis, from one generic generator J
(see the header, steps 2 and 3).  y states of legs a+1..n are added `ny_step` at a time until nb independent weight
states are found.
"""
function side_rep(rng, E::EngineA, ks, prs, Z, J, roots; ny_step::Int = 4, ny_max::Int = 64, verbose = true, tag = "")
    t0 = time(); n = length(ks); a = E.a; r = length(prs); nb = length(E.bos); dX = 16^a
    LW = [leg_weights(E.legs[i], prs) for i in 1:n]
    jsof(c) = ntuple(i -> ((c - 1) ÷ 16^(a - i)) % 16 + 1, a)               # kron column -> leg indices
    xw = [sum(LW[i][2][js[i]] for i in 1:a) for js in (jsof(c) for c in 1:dX)]
    xp = [sum(LW[i][3][js[i]] for i in 1:a) % 2 for js in (jsof(c) for c in 1:dX)]
    Call = mm(E.fockinv, reduce(kron, [LW[i][1] for i in 1:a]))              # Fock coordinates of all weight states x
    yvec(js) = reduce(kron, [LW[a+q][1][:, js[q]] for q in 1:n-a])
    yw(js) = sum(LW[a+q][2][js[q]] for q in 1:n-a); yp(js) = sum(LW[a+q][3][js[q]] for q in 1:n-a) % 2
    # selection: greedy pivots over the candidates in order; the rows selected so far span all earlier candidates, so
    # each batch is reduced together with them only (the same selection as over all candidates at once)
    yjs = NTuple{n - a,Int}[]; tabs = Matrix{Fp}[]; Fsel = zeros(Fp, 0, nb); sel = Tuple{Int,Int}[]
    while length(sel) < nb
        length(yjs) >= ny_max && error("side_rep: rank $(length(sel)) of $nb with $(length(yjs)) states y")
        Fnew = Matrix{Fp}[]; labnew = Tuple{Int,Int}[]
        for _ in 1:ny_step
            yj = ntuple(_ -> rand(rng, 1:16), n - a); push!(yjs, yj); q = length(yjs)
            push!(tabs, tableA(E, yvec(yj)))
            xs = [c for c in 1:dX if xp[c] == yp(yj)]
            push!(Fnew, valuesA(E, Call[:, xs], tabs[q])[:, E.bos]); append!(labnew, [(q, c) for c in xs])
        end
        A = vcat(Fsel, reduce(vcat, Fnew)); lab = vcat(sel, labnew); Fnew = nothing
        rows = indep_cols(permutedims(A)); Fsel = A[rows, :]; sel = lab[rows]; A = nothing
        verbose && (@printf("%s   %d states y: rank on the weight states %d of %d   (%.0f s)\n", tag, length(yjs), length(sel), nb, time() - t0); flush(stdout))
    end
    G = inv_f(Fsel); Fsel = nothing
    lam0 = [-(xw[c] .+ yw(yjs[q])) for (q, c) in sel]
    # rho(J) on the g basis: M = -F(J s_k) G
    Rl = [rotleg(E.legs[i], J...) for i in 1:n]
    Frot = zeros(Fp, nb, nb); groups = Dict{Int,Vector{Int}}()
    for (k, (q, _)) in enumerate(sel); push!(get!(groups, q, Int[]), k); end
    for i in 1:n, (q, kk) in groups
        if i <= a
            X = reduce(hcat, [reduce(kron, [m == i ? Rl[i] * LW[m][1][:, jsof(sel[k][2])[m]] : LW[m][1][:, jsof(sel[k][2])[m]] for m in 1:a]) for k in kk])
            Frot[kk, :] .+= valuesA(E, mm(E.fockinv, X), tabs[q])[:, E.bos]
        else
            yj = yjs[q]
            yr = reduce(kron, [a + p == i ? Rl[i] * LW[a+p][1][:, yj[p]] : LW[a+p][1][:, yj[p]] for p in 1:n-a])
            Frot[kk, :] .+= valuesA(E, Call[:, [sel[k][2] for k in kk]], tableA(E, yr))[:, E.bos]
        end
    end
    tabs = nothing
    M = .-mm(Frot, G)
    verbose && (@printf("%s   generator J on %d selected states (%d states y)   (%.0f s)\n", tag, nb, length(groups), time() - t0); flush(stdout))
    # root components of J and of the matrix M
    Hm = [liemat([x], [y]) for (x, y) in prs]
    cJ = lie_coords(vcat([liemat(g...) for (g, _) in roots], Hm), liemat(J...))
    nr = length(roots); any(iszero, cJ[1:nr]) && error("side_rep: J is not generic")
    hJ = cJ[nr+1:end]
    cart(l) = sum(hJ[i] * Fp(numerator(l[i])) / Fp(denominator(l[i])) for i in 1:r)
    s = all(M[k, k] == cart(lam0[k]) for k in 1:nb) ? 1 : all(M[k, k] == -cart(lam0[k]) for k in 1:nb) ? -1 : 0
    s == 0 && error("side_rep: the weight-zero part of rho(J) is not sum h_i rho(H_i)")
    lam = [s .* l for l in lam0]
    ridx = Dict(w => q for (q, (_, w)) in enumerate(roots))
    trip = [(Int[], Int[], Fp[]) for _ in 1:nr]; stray = 0
    for j in 1:nb, k in 1:nb
        x = M[k, j]; iszero(x) && continue
        d = lam[k] .- lam[j]
        if all(iszero, d)
            k == j || (stray += 1)
        elseif haskey(ridx, d)
            q = ridx[d]; push!(trip[q][1], k); push!(trip[q][2], j); push!(trip[q][3], x / cJ[q])
        else
            stray += 1
        end
    end
    rho = [sparse(t[1], t[2], t[3], nb, nb) for t in trip]
    simple = simple_roots(roots)
    Es = [rho[ridx[w]] for w in simple]; Fs_ = [rho[ridx[-w]] for w in simple]
    comm_ok = true
    for k in eachindex(simple), l in eachindex(simple)
        C = Es[k] * Fs_[l] - Fs_[l] * Es[k]
        if k == l
            Xk = liemat(roots[ridx[simple[k]]][1]...); Xm = liemat(roots[ridx[-simple[k]]][1]...)
            c = lie_coords(Hm, Xk * Xm - Xm * Xk)
            D = sparse(1:nb, 1:nb, [sum(c[i] * Fp(numerator(l_[i])) / Fp(denominator(l_[i])) for i in 1:r) for l_ in lam], nb, nb)
            comm_ok &= C == D
        else
            comm_ok &= nnz(dropzeros(C)) == 0
        end
    end
    checks = Dict("rank" => length(sel) == nb, "no stray entries" => stray == 0, "Cartan part" => true, "[E,F]" => comm_ok,
                  "integral weights" => all(l -> all(x -> denominator(x) == 1, l), lam))
    verbose && (@printf("%s   root vectors from J: stray entries %d, [E_k, F_l] = delta rho(H) %s, weights integral %s; sign %d   (%.0f s, maxrss %.2f GB)\n",
                        tag, stray, comm_ok, checks["integral weights"], s, time() - t0, Sys.maxrss() / 2^30); flush(stdout))
    return SideRep(lam, G, simple, Es, Fs_, length(groups), checks)
end

# ---------------------------------------------------------------------------------------------------------------------
# decomposition into irreducible modules

struct Decomp
    hw::Vector{Wt}                             # highest weights, in a fixed order
    mult::Vector{Int}
    dims::Vector{Int}
    words::Vector{Vector{Tuple{Int,Int}}}      # per irrep: basis vector q + 1 = F_{gen} (basis vector parent)
    mwts::Vector{Vector{Wt}}                   # weights of the word basis
    model::Vector{Vector{Matrix{Fp}}}          # per irrep: E_1..E_r, F_1..F_r on the word basis
    T::Matrix{Fp}                              # nb x nb: columns irrep nu, copy i, basis vector
    off::Vector{Vector{Int}}                   # 0-based column offset of copy i of irrep nu
    ok::Bool                                   # T invertible, every copy has the matrices of the model
end

"small dense blocks of a weight-shifting sparse matrix: blk[l] = X[wsp[l + shift], wsp[l]]"
function weight_blocks(X::SparseMatrixCSC{Fp,Int}, wsp, shift)
    out = Dict{Wt,Matrix{Fp}}()
    for (l, idx) in wsp
        t = l .+ shift; haskey(wsp, t) || continue
        out[l] = Matrix(X[wsp[t], idx])
    end
    return out
end

"coordinates of w (restricted to a weight space) in the columns of B (full column rank); error if not in the span"
function coords_in(B::Matrix{Fp}, w::Vector{Fp})
    M = rawres(hcat(B, w)); piv = rref_raw!(M); m = size(B, 2)
    (length(piv) == m && piv == collect(1:m)) || error("coords_in: not in the span")
    return fpres(M[1:m, end])
end

"""
highest-weight vectors, modules by greedy words, the basis T and the model matrices (header, step 4).  `drop` > 0 leaves
out the raising operator E_drop and returns the multiplicities only (a control: they change).
"""
function decompose(S::SideRep; drop::Int = 0)
    nb = length(S.lam); r = length(S.simple)
    wsp = Dict{Wt,Vector{Int}}()
    for (j, l) in enumerate(S.lam); push!(get!(wsp, l, Int[]), j); end
    Eb = [weight_blocks(S.E[k], wsp, S.simple[k]) for k in 1:r]
    Fb = [weight_blocks(S.F[k], wsp, -S.simple[k]) for k in 1:r]
    hws = Wt[]; hwv = Matrix{Fp}[]
    for l in sort(collect(keys(wsp)); rev = true)
        bl = [Eb[k][l] for k in 1:r if k != drop && haskey(Eb[k], l)]
        K = kernel_f(isempty(bl) ? zeros(Fp, 0, length(wsp[l])) : reduce(vcat, bl))
        size(K, 2) > 0 && (push!(hws, l); push!(hwv, K))
    end
    mult = [size(K, 2) for K in hwv]
    drop > 0 && return Decomp(hws, mult, Int[], Vector{Tuple{Int,Int}}[], Vector{Wt}[], Vector{Matrix{Fp}}[], zeros(Fp, 0, 0), Vector{Int}[], false)
    words = Vector{Tuple{Int,Int}}[]; mwts = Vector{Wt}[]; dims = Int[]; model = Vector{Matrix{Fp}}[]
    T = zeros(Fp, nb, nb); off = Vector{Int}[]; col = 0; ok = true
    for (h, l0) in enumerate(hws)
        # words from the first copy: breadth first, greedy within each weight space
        v0 = hwv[h][:, 1]; vecs = [v0]; wts = [l0]; wd = Tuple{Int,Int}[]; ech = Dict{Wt,Matrix{Fp}}(l0 => reshape(v0, :, 1))
        q = 1
        while q <= length(vecs)
            for i in 1:r
                haskey(Fb[i], wts[q]) || continue
                l = wts[q] .- S.simple[i]; w = Fb[i][wts[q]] * vecs[q]
                all(iszero, w) && continue
                B = get(ech, l, zeros(Fp, length(wsp[l]), 0))
                if rank_f(hcat(B, w)) > size(B, 2)
                    ech[l] = hcat(B, w); push!(vecs, w); push!(wts, l); push!(wd, (q, i))
                end
            end
            q += 1
        end
        d = length(vecs); push!(words, wd); push!(mwts, wts); push!(dims, d)
        # the model: E_k, F_k on the word basis of the first copy
        byw = Dict{Wt,Vector{Int}}()
        for (p, l) in enumerate(wts); push!(get!(byw, l, Int[]), p); end
        Bw = Dict(l => reduce(hcat, [vecs[p] for p in ps]) for (l, ps) in byw)
        mats = Matrix{Fp}[]
        for (blks, sgn) in ((Eb, 1), (Fb, -1)), k in 1:r
            R = zeros(Fp, d, d)
            for p in 1:d
                haskey(blks[k], wts[p]) || continue
                w = blks[k][wts[p]] * vecs[p]; all(iszero, w) && continue
                t = wts[p] .+ sgn .* S.simple[k]
                haskey(byw, t) || error("decompose: image outside the module")
                R[byw[t], p] = coords_in(Bw[t], w)
            end
            push!(mats, R)
        end
        push!(model, mats)
        # every copy: the same words; columns of T
        offs = Int[]
        for c in 1:size(hwv[h], 2)
            vs = Vector{Vector{Fp}}(undef, d); vs[1] = hwv[h][:, c]
            for (p, (par, i)) in enumerate(wd)
                vs[p+1] = Fb[i][wts[par]] * vs[par]
            end
            push!(offs, col)
            for p in 1:d
                T[wsp[wts[p]], col+p] = vs[p]
            end
            col += d
        end
        push!(off, offs)
    end
    col == nb || (ok = false)
    # T invertible: square and invertible on every weight space (its columns are weight vectors)
    if ok
        cw = vcat([repeat(mwts[h], length(off[h])) for h in eachindex(hws)]...)
        for (l, idx) in wsp
            cs = findall(==(l), cw)
            ok &= length(cs) == length(idx) && rank_f(T[idx, cs]) == length(idx)
        end
    end
    # every copy carries the model matrices: X T = T blockdiag(model)
    if ok
        for (g, X) in enumerate(vcat(S.E, S.F))
            XT = X * T; TB = zeros(Fp, nb, nb)
            for h in eachindex(hws), o in off[h]
                d = dims[h]; TB[:, o+1:o+d] = T[:, o+1:o+d] * model[h][g]
            end
            ok &= XT == TB
        end
    end
    return Decomp(hws, mult, dims, words, mwts, model, T, off, ok)
end

"the invariant pairing P of a model with itself: rho P + P rho^T = 0 for all E_k, F_k; unique up to scale"
function invariant_pairing(mats::Vector{Matrix{Fp}}, wts::Vector{Wt}, simple::Vector{Wt})
    d = length(wts); r = length(simple)
    unk = [(p, q) for p in 1:d for q in 1:d if all(iszero, wts[p] .+ wts[q])]; uidx = Dict(u => i for (i, u) in enumerate(unk))
    rows = Vector{Fp}[]
    for (g, R) in enumerate(mats[1:r])                                  # raising operators only; the rest checked below
        sh = simple[g]
        for p in 1:d, q in 1:d
            all(iszero, wts[p] .+ wts[q] .- sh) || continue
            row = zeros(Fp, length(unk))
            for x in 1:d                                                # (R P)[p, q] + (P R^T)[p, q]
                iszero(R[p, x]) || (haskey(uidx, (x, q)) && (row[uidx[(x, q)]] += R[p, x]))
                iszero(R[q, x]) || (haskey(uidx, (p, x)) && (row[uidx[(p, x)]] += R[q, x]))
            end
            any(!iszero, row) && push!(rows, row)
        end
    end
    K = kernel_f(isempty(rows) ? zeros(Fp, 0, length(unk)) : permutedims(reduce(hcat, rows)))
    size(K, 2) == 1 || error("invariant_pairing: kernel of dimension $(size(K, 2))")
    P = zeros(Fp, d, d)
    for (i, (p, q)) in enumerate(unk); P[p, q] = K[i, 1]; end
    all(R * P + P * transpose(R) == zeros(Fp, d, d) for R in mats) || error("invariant_pairing: not invariant under all generators")
    return P
end

# ---------------------------------------------------------------------------------------------------------------------
# the closed space

"""
The closed space at fixed momenta (header).  `C` holds the basis elements (irrep, left copy, right copy), so that
length(S.C) is the dimension as for ClosedSpace; evaluate_closed_fast(S, lefts, rights) has the same meaning.
"""
struct ClosedSpace7
    ks::Vector{Vector{Fp}}
    EL::EngineA
    ER::EngineA
    WL::Matrix{Fp}                             # (values of EL.bos) * WL = adapted coordinates of the left copy
    WR::Matrix{Fp}
    hw::Vector{Wt}                             # irreps occurring on both sides
    dims::Vector{Int}
    offL::Vector{Vector{Int}}                  # 0-based offsets of the copies in the adapted coordinates
    offR::Vector{Vector{Int}}
    P::Vector{Matrix{Fp}}                      # invariant pairing of each irrep
    C::Vector{NTuple{3,Int}}                   # basis: (irrep, left copy, right copy)
end

"legs on the Fock side: 2 at five points (dim Y = 4096), 3 from six on (dim Y = 16^(n-3); 65 536 at seven points)"
default_a(n::Int) = n <= 5 ? 2 : 3

"momenta as rows (lower index m, as closed6.jl), the space orthogonal to them"
function perp_space(ks)
    n = length(ks); A = zeros(Fp, n, 10)
    for i in 1:n, m in 1:10; A[i, m] = (m == 1 ? -1 : 1) * ks[i][m]; end
    return kernel_modp(A)
end

"""
    closed_space7(rng, ks; a = 3, engines_only = false, drop = 0)

The closed space at the momenta ks (ten-dimensional, lower indices), and a dictionary of checks and sizes.  The random
numbers are drawn in the order Witt basis, left engine, right engine, then the rest, so `engines_only = true` rebuilds
the engines of a stored space.  `drop`: control, see decompose.
"""
function closed_space7(rng, ks::Vector{Vector{Fp}}; a::Int = default_a(length(ks)), engines_only::Bool = false, verbose::Bool = true,
                       drop::Int = 0, ny_step::Int = 4)
    t0 = time(); n = length(ks)
    perp = perp_space(ks); d = size(perp, 2)
    prs, Z = witt_basis(rng, perp)
    EL = build_engineA(rng, ks, +1, a); ER = build_engineA(rng, ks, -1, a)
    empty7(EL, ER) = ClosedSpace7(ks, EL, ER, zeros(Fp, 0, 0), zeros(Fp, 0, 0), Wt[], Int[], Vector{Int}[], Vector{Int}[], Matrix{Fp}[], NTuple{3,Int}[])
    engines_only && return empty7(EL, ER), Dict{String,Any}()
    verbose && (@printf("   n = %d: perp %d, Witt index %d; engines built (m_X %d, m_Y %d, %d bosonic invariants per copy)   (%.0f s, maxrss %.2f GB)\n",
                        n, d, length(prs), length(EL.wpar), size(EL.Pi, 2), length(EL.bos), time() - t0, Sys.maxrss() / 2^30); flush(stdout))
    J = ([perp * rvec(rng, d) for _ in 1:3], [perp * rvec(rng, d) for _ in 1:3])
    roots = roots_of(prs, Z)
    SL = side_rep(rng, EL, ks, prs, Z, J, roots; verbose = verbose, tag = "   [L]", ny_step = ny_step)
    SR = side_rep(rng, ER, ks, prs, Z, J, roots; verbose = verbose, tag = "   [R]", ny_step = ny_step)
    DL = decompose(SL; drop = drop); DR = decompose(SR; drop = drop)
    verbose && (@printf("   decomposition: left %s, right %s; T invertible with the model matrices on every copy: %s %s   (%.0f s)\n",
                        string(sort(collect(zip(DL.hw, DL.mult)); rev = true)), string(sort(collect(zip(DR.hw, DR.mult)); rev = true)),
                        DL.ok, DR.ok, time() - t0); flush(stdout))
    same = true; hw = Wt[]; dims = Int[]; offL = Vector{Int}[]; offR = Vector{Int}[]; P = Matrix{Fp}[]; C = NTuple{3,Int}[]
    for (hl, l) in enumerate(DL.hw)
        hr = findfirst(==(l), DR.hw); hr === nothing && continue
        same &= DL.words[hl] == DR.words[hr] && DL.model[hl] == DR.model[hr] && DL.mwts[hl] == DR.mwts[hr]
        push!(hw, l); push!(dims, DL.dims[hl]); push!(offL, DL.off[hl]); push!(offR, DR.off[hr])
        push!(P, invariant_pairing(DL.model[hl], DL.mwts[hl], SL.simple))
        h = length(hw)
        for i in eachindex(DL.off[hl]), j in eachindex(DR.off[hr]); push!(C, (h, i, j)); end
    end
    WL = mm(SL.G, DL.T); WR = mm(SR.G, DR.T)
    info = Dict{String,Any}("d" => d, "witt" => length(prs), "dim" => length(C), "same models" => same,
                            "decomposition" => DL.ok && DR.ok, "checksL" => SL.checks, "checksR" => SR.checks,
                            "hwL" => Dict(zip(DL.hw, DL.mult)), "hwR" => Dict(zip(DR.hw, DR.mult)), "dimsL" => Dict(zip(DL.hw, DL.dims)),
                            "ny" => (SL.ny, SR.ny), "time" => time() - t0, "SL" => SL, "SR" => SR)
    verbose && (@printf("   closed space of dimension %d; left and right copies of each irrep have the same words and matrices: %s   (%.0f s, maxrss %.2f GB)\n",
                        length(C), same, time() - t0, Sys.maxrss() / 2^30); flush(stdout))
    return ClosedSpace7(ks, EL, ER, WL, WR, hw, dims, offL, offR, P, C), info
end

"adapted coordinates of one copy (:L or :R) on product states given by their physical leg states ((:b, eps) or (:f, u))"
function side_coords(S::ClosedSpace7, side::Symbol, states; cache = Dict{Vector{Fp},Matrix{Fp}}())
    E, W = side == :L ? (S.EL, S.WL) : (S.ER, S.WR); n = length(S.ks)
    F = evaluateA(E, [[coords(E.legs[i], st[i]) for i in 1:n] for st in states]; cache = cache)[:, E.bos]
    return mm(F, W)
end

"values of the basis on product states from the adapted coordinates XL, XR (one row per state)"
function pair_rows(S::ClosedSpace7, XL::Matrix{Fp}, XR::Matrix{Fp})
    ns = size(XL, 1); out = zeros(Fp, ns, length(S.C)); col = Dict(c => q for (q, c) in enumerate(S.C))
    for h in eachindex(S.hw)
        d = S.dims[h]
        for (i, oi) in enumerate(S.offL[h])
            Y = XL[:, oi+1:oi+d] * S.P[h]
            for (j, oj) in enumerate(S.offR[h])
                q = col[(h, i, j)]
                @inbounds for s in 1:ns
                    acc = zero(Fp)
                    for p in 1:d; acc += Y[s, p] * XR[s, oj+p]; end
                    out[s, q] = acc
                end
            end
        end
    end
    return out
end

"""
sum_ab M[a, b] c_ab for every basis element c, with M given in adapted coordinates (nb x nb), e.g. M = XL' K XR as in
the Ramond-Ramond rows of ../eight/system6.jl (where it is FL' K FR against the matrices C of a ClosedSpace)
"""
function pair_bilinear(S::ClosedSpace7, M::AbstractMatrix{Fp})
    out = zeros(Fp, length(S.C))
    for (q, (h, i, j)) in enumerate(S.C)
        d = S.dims[h]; oi = S.offL[h][i]; oj = S.offR[h][j]
        out[q] = sum(M[oi+1:oi+d, oj+1:oj+d] .* S.P[h])
    end
    return out
end

"the basis of the closed space on product states (lefts[s], rights[s]): (states) x (dim), as evaluate_closed_fast"
function evaluate_closed_fast(S::ClosedSpace7, lefts, rights; cacheL = Dict{Vector{Fp},Matrix{Fp}}(), cacheR = Dict{Vector{Fp},Matrix{Fp}}())
    return pair_rows(S, side_coords(S, :L, lefts; cache = cacheL), side_coords(S, :R, rights; cache = cacheR))
end

"""
invariance of every basis element under a fresh generic generator of so(perp), by direct evaluation on rotated states:
sum over legs of B(J_leg s) = 0 on states s (NS and Ramond-Ramond legs) of a few groups sharing legs a+1..n.  Returns
(all invariant, number of basis elements that are not) for the space and, as a control from the same evaluations, for
the space with the pairing of the irrep of dimension > 1 with the most basis elements replaced by a random matrix on the
same weight pairs.
"""
function check_rotations(rng, S::ClosedSpace7; ngroups = 2, per = 12)
    n = length(S.ks); a = S.EL.a; perp = perp_space(S.ks); d = size(perp, 2)
    J = ([perp * rvec(rng, d) for _ in 1:3], [perp * rvec(rng, d) for _ in 1:3])
    RL = [rotleg(S.EL.legs[i], J...) for i in 1:n]; RR = [rotleg(S.ER.legs[i], J...) for i in 1:n]
    h = argmax([S.dims[x] > 1 ? length(S.offL[x]) * length(S.offR[x]) : 0 for x in eachindex(S.dims)]); Pp = copy(S.P)
    Pp[h] = map(x -> iszero(x) ? x : Fp(rand(rng, 1:PRIME-1)), S.P[h])
    S2 = ClosedSpace7(S.ks, S.EL, S.ER, S.WL, S.WR, S.hw, S.dims, S.offL, S.offR, Pp, S.C)
    lefts = Any[]; rights = Any[]
    for _ in 1:ngroups
        tail = [make_leg(rng, S.ks[i], 'N') for i in a+1:n]
        for _ in 1:per
            head = [make_leg(rng, S.ks[i], rand(rng, Bool) ? 'N' : 'R') for i in 1:a]
            nR = count(h -> h[1][1] == :f, head)                      # an even number of Ramond-Ramond legs
            isodd(nR) && (head[a] = make_leg(rng, S.ks[a], head[a][1][1] == :f ? 'N' : 'R'))
            push!(lefts, vcat([h[1] for h in head], [t[1] for t in tail])); push!(rights, vcat([h[2] for h in head], [t[2] for t in tail]))
        end
    end
    cl(E, sts) = [[coords(E.legs[i], st[i]) for i in 1:n] for st in sts]
    CL = cl(S.EL, lefts); CR = cl(S.ER, rights)
    side(E, W, cs) = mm(evaluateA(E, cs)[:, E.bos], W)
    XL = side(S.EL, S.WL, CL); XR = side(S.ER, S.WR, CR)
    tot = zeros(Fp, length(lefts), length(S.C)); tot2 = copy(tot)
    for i in 1:n
        rl = [(c = copy(x); c[i] = RL[i] * x[i]; c) for x in CL]; rr = [(c = copy(x); c[i] = RR[i] * x[i]; c) for x in CR]
        YL = side(S.EL, S.WL, rl); YR = side(S.ER, S.WR, rr)
        tot .+= pair_rows(S, YL, XR) .+ pair_rows(S, XL, YR)
        tot2 .+= pair_rows(S2, YL, XR) .+ pair_rows(S2, XL, YR)
    end
    bad(M) = count(c -> any(!iszero, M[:, c]), 1:size(M, 2))
    return all(iszero, tot), bad(tot), all(iszero, tot2), bad(tot2)
end

"store the space (adapted bases, pairings, basis; the engines are rebuilt from the random numbers)"
function save_space7(file::String, S::ClosedSpace7, info)
    open(file * ".part", "w") do io
        serialize(io, (dim = length(S.C), WL = S.WL, WR = S.WR, hw = S.hw, dims = S.dims, offL = S.offL, offR = S.offR, P = S.P, C = S.C,
                       witt = info["witt"], checks = Dict(k => v for (k, v) in info if !(k in ("time", "SL", "SR")))))
    end
    mv(file * ".part", file; force = true)
end

"the stored space with its engines rebuilt from rng (the same seed as for the build) and the momenta ks"
function load_space7(file::String, rng, ks; a::Int = default_a(length(ks)))
    D = open(deserialize, file)
    E, _ = closed_space7(rng, ks; a = a, engines_only = true, verbose = false)
    return ClosedSpace7(ks, E.EL, E.ER, D.WL, D.WR, D.hw, D.dims, D.offL, D.offR, D.P, D.C)
end

"kinematics of a point with momenta in dk dimensions (k^11 = 0 slice), as point_ks of ../eight/six_r4.jl"
function kin7(rng, n::Int, dk::Int)
    ks11 = [Fp.(k) for k in random_kinematics(rng, n, 11; dk = dk)]
    return ks11, [k[1:10] for k in ks11]
end

if abspath(PROGRAM_FILE) == @__FILE__
    n = parse(Int, ARGS[1])
    arg(a, d) = (i = findfirst(==(a), ARGS); i === nothing ? d : parse(Int, ARGS[i+1]))
    dk = arg("--dk", 3); seed = arg("--seed", 1)
    rng = MersenneTwister(seed); ks11, ks = kin7(rng, n, dk)
    @printf("closed7.jl: n = %d, dk = %d, seed %d; Julia %s, BLAS threads %d\n", n, dk, seed, VERSION, LinearAlgebra.BLAS.get_num_threads()); flush(stdout)
    S, info = closed_space7(rng, ks)
    @printf("RESULT n = %d dk = %d: dim %d   (%.0f s, maxrss %.2f GB)\n", n, dk, length(S.C), info["time"], Sys.maxrss() / 2^30)
    i = findfirst(==("--out"), ARGS); i === nothing || save_space7(ARGS[i+1], S, info)
end
