# The space of supersymmetric functionals ("invariants") of n on-shell super-Yang-Mills multiplets in ten
# dimensions, exactly, in the prime field of ../contact/Contact.jl.
#
# A leg is the 16-dimensional multiplet W = (8 gluon polarizations modulo gauge) + (8 gluinos, kslash u = 0, one
# chirality).  The supercharge Q_eta (eta a spinor of the same chirality) acts on a leg by
#     gluino u  ->  gluon  eps_m = eta^T C Gamma_m u ,          gluon eps  ->  gluino  - kslash epsslash eta ,
# and on H = W_1 x ... x W_n with the sign (-1)^(number of gluinos to the left), which is the form in which the
# colour-ordered amplitudes of SYM.jl satisfy  A(Q_eta z) = 0.  An invariant is a linear functional f on H with
# f(Q_eta z) = 0 for all eta and z.
#
# Construction.  On X = W_1 x W_2 the supercharges q_eta obey {q_eta, q_eta'} = c eta^T C (k1+k2)slash eta', a
# non-degenerate form, so X (dimension 256) is the irreducible module of the Clifford algebra.  For a null vector v
# orthogonal to k1 + k2 the space L = ker vslash is isotropic; the vacuum w is the common kernel of q_L, and X is
# spanned by q_I w, I a subset of a basis of a complementary isotropic space L' = ker v'slash.  An invariant is then
# fixed by phi(y) = f(w x y) on Y = W_3 x ... x W_n,
#     f(q_{i1} ... q_{ik} w x y) = sign(k) phi(Q_{ik} ... Q_{i1} y) ,   sign(k) = (-1)^(k + k |w| + k(k-1)/2) ,
# and phi must vanish on the images of Q_L; phi = chi . Q_{l1} ... Q_{l8} does for any functional chi on Y.
# Operators on Y are sparse matrices (SparseArrays); nothing of size 16^n is stored.
module Invariants

using SparseArrays, Random
using ..Contact: Fp, PRIME
using ..SYM: gam, gam11, slash, cbil, weyl, DIM

export Leg, make_leg_basis, coords, Engine, build_engine, evaluate, evaluate_fast, matmul_modp, halves, qleg, rotleg, sqrt_modp, kernel_modp, rref_modp, solve_right, mdot

mdot(a, b) = -a[1] * b[1] + sum(a[i] * b[i] for i in 2:length(a))

"row-reduce (copy) over F_p; returns (reduced matrix, pivot columns)"
function rref_modp(A::Matrix{Fp})
    M = copy(A); nr, nc = size(M); piv = Int[]; r = 1
    for c in 1:nc
        r > nr && break
        p = findfirst(i -> !iszero(M[i, c]), r:nr)
        p === nothing && continue
        p += r - 1
        if p != r
            for j in 1:nc; M[r, j], M[p, j] = M[p, j], M[r, j]; end
        end
        ic = inv(M[r, c])
        for j in c:nc; M[r, j] *= ic; end
        for i in 1:nr
            (i == r || iszero(M[i, c])) && continue
            f = M[i, c]
            for j in c:nc; M[i, j] -= f * M[r, j]; end
        end
        push!(piv, c); r += 1
    end
    return M, piv
end

"basis of the kernel of A (columns of the result)"
function kernel_modp(A::Matrix{Fp})
    R, piv = rref_modp(A); nc = size(A, 2); free = setdiff(1:nc, piv)
    N = zeros(Fp, nc, length(free))
    for (j, f) in enumerate(free)
        N[f, j] = one(Fp)
        for (r, p) in enumerate(piv)
            N[p, j] = -R[r, f]
        end
    end
    return N
end

"X with A X = B for square invertible A"
function solve_right(A::Matrix{Fp}, B::Matrix{Fp})
    n = size(A, 1); R, piv = rref_modp(hcat(A, B))
    length(piv) >= n && piv[1:n] == collect(1:n) || error("singular matrix")
    return R[:, n+1:end]
end

"a square root modulo the prime (which is 3 mod 4), or nothing"
function sqrt_modp(x::Fp)
    PRIME % 4 == 3 || error("sqrt_modp needs a prime that is 3 mod 4 (CONTACT_PRIME = $PRIME): callers retry until a root exists, so another prime would loop forever")
    r = Fp(powermod(x.v, (PRIME + 1) ÷ 4, PRIME))
    return r * r == x ? r : nothing
end

struct Leg
    k::Vector{Fp}
    chir::Int
    eb::Vector{Vector{Fp}}          # 8 gluon polarizations: e.k = 0, e.q = 0
    ginv::Matrix{Fp}                # inverse Gram matrix of eb
    ub::Vector{Vector{Fp}}          # 8 gluino wave functions
    uinv::Matrix{Fp}                # 8 x 32 left inverse of the matrix of ub on the span of ub
end

rvec(rng, n) = Fp.(rand(rng, 1:PRIME-1, n))

function make_leg_basis(rng, k::Vector{Fp}, chir::Int)
    q = rvec(rng, DIM)
    A = zeros(Fp, 2, DIM)
    for m in 1:DIM
        s = m == 1 ? -1 : 1
        A[1, m] = s * k[m]; A[2, m] = s * q[m]
    end
    N = kernel_modp(A); eb = [N[:, j] for j in 1:size(N, 2)]
    length(eb) == 8 || error("gluon basis")
    G = Fp[mdot(a, b) for a in eb, b in eb]
    ginv = solve_right(G, Matrix{Fp}([i == j ? one(Fp) : zero(Fp) for i in 1:8, j in 1:8]))
    ub = Vector{Vector{Fp}}()
    while length(ub) < 8                                          # independent vectors kslash P xi
        u = weyl(slash(k, rvec(rng, 32)), chir)
        _, piv = rref_modp(reduce(hcat, vcat(ub, [u])))
        length(piv) == length(ub) + 1 && push!(ub, u)
    end
    U = reduce(hcat, ub)                                          # 32 x 8
    _, rows = rref_modp(Matrix(transpose(U)))                     # 8 independent rows of U
    Ui = solve_right(U[rows, :], Matrix{Fp}([i == j ? one(Fp) : zero(Fp) for i in 1:8, j in 1:8]))
    uinv = zeros(Fp, 8, 32); uinv[:, rows] = Ui
    return Leg(k, chir, eb, ginv, ub, uinv)
end

"coordinates (16) of a physical state of a leg: (:b, eps) or (:f, u)"
function coords(l::Leg, st)
    c = zeros(Fp, 16)
    if st[1] == :b
        c[1:8] = l.ginv * Fp[mdot(e, st[2]) for e in l.eb]
    else
        c[9:16] = l.uinv * st[2]
    end
    return c
end

"the 16 x 16 matrix of Q_eta on a leg (columns are the images of the basis states)"
function qleg(l::Leg, eta::Vector{Fp})
    Q = zeros(Fp, 16, 16)
    for a in 1:8
        u = slash(l.k, slash(l.eb[a], eta))
        Q[9:16, a] = -(l.uinv * u)
        Q[1:8, 8+a] = l.ginv * Fp[mdot(e, cbil(eta, l.ub[a])) for e in l.eb]
    end
    return Q
end

"the 16 x 16 matrix of the rotation generator sum_t a_t ^ b_t on a leg (a_t, b_t orthogonal to the momentum)"
function rotleg(l::Leg, as, bs)
    R = zeros(Fp, 16, 16)
    for (a, b) in zip(as, bs)
        ab = mdot(a, b)
        for c in 1:8
            e = l.eb[c]; v = mdot(b, e) .* a .- mdot(a, e) .* b
            R[1:8, c] += l.ginv * Fp[mdot(x, v) for x in l.eb]
            u = l.ub[c]; w = (slash(a, slash(b, u)) .- ab .* u) ./ Fp(2)
            R[9:16, 8+c] += l.uinv * w
        end
    end
    return R
end

const GRADE = Fp[(i == j ? (i <= 8 ? 1 : -1) : 0) for i in 1:16, j in 1:16]

"Q_eta on W_a x ... x W_b as a sparse matrix: sum_i Gamma x .. x Gamma x Q_i x 1 x .. x 1"
function qtotal(legs::Vector{Leg}, eta::Vector{Fp})
    m = length(legs); id = sparse(Fp[(i == j ? 1 : 0) for i in 1:16, j in 1:16]); gr = sparse(GRADE)
    tot = spzeros(Fp, 16^m, 16^m)
    for i in 1:m
        fac = [j < i ? gr : j == i ? sparse(qleg(legs[j], eta)) : id for j in 1:m]
        tot += reduce(kron, fac)
    end
    return tot
end

struct Engine
    legs::Vector{Leg}
    wpar::Int                          # fermion parity of the vacuum (0 or 1)
    fockinv::Matrix{Fp}                # 256 x 256: coordinates of x in the basis q_I w
    QY::Vector{SparseMatrixCSC{Fp,Int}}   # the 8 creation supercharges on Y
    phi::Matrix{Fp}                    # dim Y x (number of invariants): phi_chi as columns
end

"a null vector orthogonal to K"
function null_orthogonal(rng, K::Vector{Fp})
    while true
        a = rvec(rng, DIM); b = rvec(rng, DIM); k2 = mdot(K, K)
        a = a .- (mdot(a, K) / k2) .* K; b = b .- (mdot(b, K) / k2) .* K
        ab = mdot(a, b); a2 = mdot(a, a); b2 = mdot(b, b)
        r = sqrt_modp(ab * ab - a2 * b2)
        r === nothing && continue
        return a .+ ((-ab + r) / b2) .* b
    end
end

"basis (8 spinors of chirality chir) of the kernel of vslash"
function isotropic_basis(rng, v::Vector{Fp}, chir::Int)
    out = Vector{Vector{Fp}}()
    while length(out) < 8
        u = weyl(slash(v, rvec(rng, 32)), chir)
        _, piv = rref_modp(reduce(hcat, vcat(out, [u])))
        length(piv) == length(out) + 1 && push!(out, u)
    end
    return out
end

"""
    build_engine(rng, ks, chir; ninv = 20)

The engine for n legs with momenta `ks` (ten-dimensional, lower indices) and gluino chirality `chir`; `ninv` random
functionals chi, which span the 16^n / 2^16 invariants when ninv exceeds that number.
"""
function build_engine(rng, ks::Vector{Vector{Fp}}, chir::Int; ninv::Int = 20)
    n = length(ks); legs = [make_leg_basis(rng, k, chir) for k in ks]
    K = ks[1] .+ ks[2]
    while true
        v = null_orthogonal(rng, K); vp = null_orthogonal(rng, K)
        iszero(mdot(v, vp)) && continue
        L = isotropic_basis(rng, v, chir); Lp = isotropic_basis(rng, vp, chir)
        qX(eta) = Matrix(qtotal(legs[1:2], eta))
        qL = [qX(e) for e in L]; qLp = [qX(e) for e in Lp]
        W = kernel_modp(reduce(vcat, qL))
        size(W, 2) == 1 || continue
        w = W[:, 1]
        par = [iszero(w[i]) ? -1 : ((i - 1) ÷ 16 >= 8) ⊻ ((i - 1) % 16 >= 8) ? 1 : 0 for i in 1:256]
        ps = unique(filter(>=(0), par)); length(ps) == 1 || error("vacuum of mixed parity")
        Phi = zeros(Fp, 256, 256)                                   # columns q_I w, I as bitmask + 1
        Phi[:, 1] = w
        for I in 1:255
            j = trailing_zeros(I) + 1                               # smallest element: q_I = q_j q_{I \\ j}
            Phi[:, I+1] = qLp[j] * Phi[:, (I&(I-1))+1]
        end
        _, piv = rref_modp(Phi)
        length(piv) == 256 || continue
        fockinv = solve_right(Phi, Matrix{Fp}([i == j ? one(Fp) : zero(Fp) for i in 1:256, j in 1:256]))
        rest = legs[3:n]
        QY = [qtotal(rest, e) for e in Lp]
        QYL = [sparse(transpose(qtotal(rest, e))) for e in L]
        dy = 16^(n - 2); phi = zeros(Fp, dy, ninv)
        for c in 1:ninv
            x = rvec(rng, dy)
            for A in QYL                                            # chi . Q_{l1} ... Q_{l8}
                x = A * x
            end
            phi[:, c] = x
        end
        return Engine(legs, ps[1], fockinv, QY, phi)
    end
end

"table T[I+1, c] = sign(|I|) phi_c(Q_{ik} ... Q_{i1} y),  I = {i1 < ... < ik}"
function fock_table(E::Engine, y::Vector{Fp})
    T = zeros(Fp, 256, size(E.phi, 2))
    function go(v::Vector{Fp}, I::Int, top::Int)
        k = count_ones(I)
        s = isodd(k + k * E.wpar + k * (k - 1) ÷ 2) ? -1 : 1
        for c in 1:size(E.phi, 2)
            acc = zero(Fp)
            @inbounds for i in eachindex(v)
                iszero(v[i]) || (acc += v[i] * E.phi[i, c])
            end
            T[I+1, c] = s * acc
        end
        for j in top+1:8
            go(E.QY[j] * v, I | (1 << (j - 1)), j)
        end
    end
    go(y, 0, 0)
    return T
end

"16-bit halves of a matrix over F_p as Float64 matrices (for matmul_modp)"
halves(M::AbstractMatrix{Fp}) = (Float64[x.v >> 16 for x in M], Float64[x.v & 0xffff for x in M])

"""
A B over F_p, exactly, from the 16-bit halves of A and B: four Float64 (BLAS) products.  Every entry and partial sum is an
integer below 2^53 while the inner dimension is at most 2^20 (halves below 2^15 and 2^16), so nothing is rounded.
"""
function matmul_modp(Ah, Al, Bh, Bl)
    size(Ah, 2) <= 2^20 || error("matmul_modp: inner dimension above 2^20")
    hh = Ah * Bh; mid = Ah * Bl; mid .+= Al * Bh; ll = Al * Bl
    out = Matrix{Fp}(undef, size(hh))
    @inbounds for i in eachindex(out)
        h = Int64(hh[i]) % PRIME; m = Int64(mid[i]) % PRIME; l = Int64(ll[i]) % PRIME
        out[i] = Fp(((((h << 16) % PRIME) << 16) % PRIME + (m << 16) % PRIME + l) % PRIME, Val(:raw))
    end
    return out
end
matmul_modp(A::AbstractMatrix{Fp}, B::AbstractMatrix{Fp}) = matmul_modp(halves(A)..., halves(B)...)

"""
`fock_table` with the contraction against the functionals done as one exact matrix product (`matmul_modp`); `ph` are
the halves of E.phi.  Memory: three 256 x dim Y matrices (0.4 GB at six points).
"""
function fock_table_fast(E::Engine, y::Vector{Fp}, ph)
    Vt = Matrix{Fp}(undef, length(y), 256)                          # columns sign(|I|) Q_{ik} ... Q_{i1} y
    function go(v::Vector{Fp}, I::Int, top::Int)
        k = count_ones(I)
        Vt[:, I+1] = isodd(k + k * E.wpar + k * (k - 1) ÷ 2) ? -v : v
        for j in top+1:8
            go(E.QY[j] * v, I | (1 << (j - 1)), j)
        end
    end
    go(y, 0, 0)
    return matmul_modp(halves(permutedims(Vt))..., ph...)
end

"`evaluate` with `fock_table_fast`"
function evaluate_fast(E::Engine, states; ph = halves(E.phi), cache = Dict{Vector{Fp},Matrix{Fp}}())
    n = length(E.legs); out = zeros(Fp, length(states), size(E.phi, 2))
    for (si, st) in enumerate(states)
        y = reduce(kron, st[3:n])
        T = get!(() -> fock_table_fast(E, y, ph), cache, y)
        out[si, :] = transpose(T) * (E.fockinv * kron(st[1], st[2]))
    end
    return out
end

"""
    evaluate(E, states)

`states`: a vector of states, each a vector of n coordinate vectors (16 each, from `coords`).  Returns the matrix
(states) x (invariants).  With q_I = q_{i1} ... q_{ik} (i1 < ... < ik) acting on the vacuum, the supercharges are
moved to Y in the order i1 first.
"""
function evaluate(E::Engine, states)
    n = length(E.legs); out = zeros(Fp, length(states), size(E.phi, 2))
    cache = Dict{Vector{Fp},Matrix{Fp}}()
    for (si, st) in enumerate(states)
        y = reduce(kron, st[3:n])
        T = get!(() -> fock_table(E, y), cache, y)
        cI = E.fockinv * kron(st[1], st[2])
        out[si, :] = transpose(T) * cI
    end
    return out
end

end # module
