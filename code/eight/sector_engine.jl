# sector_engine.jl -- weight sectors of the closed supersymmetric space at n points (n = 7, 8), momenta in a
# three-dimensional subspace of the slice k^11 = 0 (little group SO(7)), exactly modulo the prime of ../contact.
#   points  make_point(seed, n): momenta (kin7 of ../susy/closed7.jl), a Witt basis of their orthogonal complement
#           (pairs a_i, b_i and z), per leg and copy the weight basis of the 16 states (doubled weights, parities), the
#           adapted basis a1 a2 a3 b1 b2 b3 z k_i t_i q_i of each leg and the inverse of its wedge map on three-forms
#   states  product weight states, one basis vector per leg and copy; NS legs gluon x gluon, RR legs gluino x gluino;
#           left weight mu, right weight -mu; NS legs without dilaton content (eps.epst = 0)
#   fields  leg_pol: the 11d polarizations of a leg and their decomposable terms (graviton e = (eps epst + epst eps)/2,
#           B-field C_{mn 11} = cB (eps_m epst_n - epst_m eps_n)/2, cB = -1; RR h_{m 11} = a_m/8, C_{npr} = x_{npr}/8,
#           q-gauge) -- the conventions of the double copy (../susy/closed.jl), checked by the two-derivative amplitude
#           at eight points with controls
#   engine  per copy the supersymmetric functionals of a weight sector without the whole space: two isotropic spaces
#           of supercharges L = ker vslash, L' = ker v'slash commuting with the Cartan generators, halves X = legs 1..4
#           and Y = legs 5..n, the functionals f_ab = B(P_X S_I x, P_Y S'_I y) (formula at build_copy)
#   restricted  the closed space restricted to a sector that is not a full product (root conditions)
# Needs system7.jl (with closed7.jl, g2r3.jl, packed.jl) loaded first: sector8.jl does that.
isdefined(Main, :sys_amplitudes) && isdefined(Main, :closed_space7) && isdefined(Main, :rr_fields) || error("sector_engine.jl: include system7.jl first")
using Printf, Random, LinearAlgebra, SparseArrays

const W3 = NTuple{3,Int}                       # doubled weight
dbl(w) = (Int(2w[1]), Int(2w[2]), Int(2w[3]))

const TRIPLES = [(n, p, r) for n in 1:10 for p in n+1:10 for r in p+1:10]

struct PointW
    n::Int
    ks11::Vector{Vector{Fp}}
    ks::Vector{Vector{Fp}}
    prs::Vector{Tuple{Vector{Fp},Vector{Fp}}}
    Z::Vector{Vector{Fp}}
    legs::Dict{Symbol,Vector{Leg}}
    P::Dict{Symbol,Vector{Matrix{Fp}}}
    wt::Dict{Symbol,Vector{Vector{W3}}}
    par::Dict{Symbol,Vector{Vector{Int}}}
    qref::Vector{Vector{Fp}}
    wedgeinv::Vector{Matrix{Fp}}
    basis::Vector{Vector{Vector{Fp}}}                  # per leg: a1 a2 a3 b1 b2 b3 z k_i t_i q_i
end

function wedge3(u1, u2, u3)
    [u1[n] * (u2[p] * u3[r] - u2[r] * u3[p]) - u1[p] * (u2[n] * u3[r] - u2[r] * u3[n]) + u1[r] * (u2[n] * u3[p] - u2[p] * u3[n]) for (n, p, r) in TRIPLES]
end
pt_ks_span(ks) = (M = reduce(hcat, ks); piv = rref_modp(M)[2]; [M[:, j] for j in piv])

"point of n legs; seed 7000 + P gives the momenta of system7.jl point P (point_ks)"
function make_point(seed::Int, n::Int; dk::Int = 3)
    rng = MersenneTwister(seed); ks11, ks = kin7(rng, n, dk)
    perp = perp_space(ks); prs, Z = witt_basis(rng, perp)
    length(prs) == 3 && length(Z) == 1 || error("Witt basis: $(length(prs)) pairs, $(length(Z)) rest")
    legs = Dict(:L => [make_leg_basis(rng, k, +1) for k in ks], :R => [make_leg_basis(rng, k, -1) for k in ks])
    P = Dict{Symbol,Vector{Matrix{Fp}}}(); wt = Dict{Symbol,Vector{Vector{W3}}}(); par = Dict{Symbol,Vector{Vector{Int}}}()
    for s in (:L, :R)
        P[s] = Matrix{Fp}[]; wt[s] = Vector{W3}[]; par[s] = Vector{Int}[]
        for l in legs[s]
            Pm, Wm, pm = leg_weights(l, prs); push!(P[s], Pm); push!(wt[s], [dbl(w) for w in Wm]); push!(par[s], pm)
        end
    end
    qref = [ref_q(rng, k) for k in ks]
    wedgeinv = Matrix{Fp}[]; basis = Vector{Vector{Fp}}[]
    for i in 1:n
        M = reduce(hcat, pt_ks_span(ks)); row = Fp[mdot(M[:, j], ks[i]) for j in 1:size(M, 2)]
        Nk = M * kernel_modp(reshape(row, 1, :))
        t = Nk[:, 1]; rank_f(hcat(t, ks[i])) == 2 || (t = Nk[:, 2])
        q = ks[findfirst(j -> !iszero(mdot(ks[j], ks[i])), 1:n)]
        B = vcat([a for (a, _) in prs], [b for (_, b) in prs], Z, [ks[i], t, q])
        rank_f(reduce(hcat, B)) == 10 || error("adapted basis")
        W = zeros(Fp, 120, 120)
        for (c, (A, Bb, Cc)) in enumerate(TRIPLES); W[:, c] = wedge3(B[A], B[Bb], B[Cc]); end
        push!(wedgeinv, inv_f(W)); push!(basis, B)
    end
    return PointW(n, ks11, ks, prs, Z, legs, P, wt, par, qref, wedgeinv, basis)
end

function phys(pt::PointW, s::Symbol, i::Int, j::Int)
    l = pt.legs[s][i]; c = pt.P[s][i][:, j]
    pt.par[s][i][j] == 0 ? sum(c[a] .* l.eb[a] for a in 1:8) : sum(c[8+a] .* l.ub[a] for a in 1:8)
end

const E11 = vcat(zeros(Fp, 10), one(Fp))
ext(v) = vcat(v, zero(Fp))

"""
11d polarizations of leg i in the product state (jL, jR), as ../check_sugra.jl (validated at eight points by the
two-derivative amplitude with controls): NS graviton e = (eps epst + epst eps)/2 (eps.epst = 0 required), B-field
C_{mn 11} = cB (eps_m epst_n - epst_m eps_n)/2; RR e_{m 11} = c2 a_m, C_{npr} = c4 x_{npr} (rr_fields, q-gauge).
Also returns the decomposition: hterms (coef, [v1, v2]) with sum coef (v1 v2 + v2 v1) = e, cterms (coef, [v1, v2, v3])
with sum coef v1^v2^v3 = C (unit weight on the six terms), both in the conventions of Eight.leg_tensors.
"""
function leg_pol(pt::PointW, i, jL, jR; cB = Fp(-1), c2 = Fp(1) / Fp(8), c4 = Fp(1) / Fp(8))
    e = zeros(Fp, 11, 11); c = zeros(Fp, 11, 11, 11)
    hterms = Tuple{Fp,Vector{Vector{Fp}}}[]; cterms = Tuple{Fp,Vector{Vector{Fp}}}[]
    if pt.par[:L][i][jL] == 0
        ep = phys(pt, :L, i, jL); et = phys(pt, :R, i, jR)
        iszero(mdot(ep, et)) || error("dilaton content")
        for m in 1:10, n in 1:10
            e[m, n] = (ep[m] * et[n] + et[m] * ep[n]) / Fp(2)
            b = cB * (ep[m] * et[n] - et[m] * ep[n]) / Fp(2)
            c[m, n, 11] = b; c[n, 11, m] = b; c[11, m, n] = b; c[n, m, 11] = -b; c[m, 11, n] = -b; c[11, n, m] = -b
        end
        push!(hterms, (Fp(1) / Fp(2), [ext(ep), ext(et)])); push!(cterms, (cB / Fp(2), [ext(ep), ext(et), E11]))
    else
        a, x = rr_fields(pt.ks[i], pt.qref[i], phys(pt, :L, i, jL), phys(pt, :R, i, jR))
        for m in 1:10; e[m, 11] = c2 * a[m]; e[11, m] = c2 * a[m]; end
        for (q, (n, p, r)) in enumerate(TRIPLES)
            y = c4 * x[q]
            c[n, p, r] = y; c[p, r, n] = y; c[r, n, p] = y; c[p, n, r] = -y; c[n, r, p] = -y; c[r, p, n] = -y
        end
        all(iszero, a) || push!(hterms, (c2, [ext(a), E11]))
        cv = pt.wedgeinv[i] * x
        for (q, (A, B, C)) in enumerate(TRIPLES)
            iszero(cv[q]) && continue
            push!(cterms, (c4 * cv[q], [ext(pt.basis[i][A]), ext(pt.basis[i][B]), ext(pt.basis[i][C])]))
        end
    end
    return e, c, hterms, cterms
end

"drop the decomposable C terms containing k_i (index 8 of the adapted basis; G = k ^ C kills them)"
dropk(pt::PointW, i, cterms) = [t for t in cterms if !any(v -> v == ext(pt.basis[i][8]), t[2])]

# ---------------------------------------------------------------------------------------------------------------------
# sector states

function byweight(pt::PointW, s::Symbol, i::Int, p::Int)
    d = Dict{W3,Vector{Int}}()
    for j in 1:16
        pt.par[s][i][j] == p && push!(get!(d, pt.wt[s][i][j], Int[]), j)
    end
    return d
end

"uniform random choice of one basis vector per leg (parities ps) on side s with total weight tot"
function sample_side(rng, pt::PointW, s::Symbol, ps::Vector{Int}, tot::W3)
    n = pt.n; bw = [byweight(pt, s, i, ps[i]) for i in 1:n]
    cnt = [Dict{W3,BigInt}() for _ in 1:n+1]; cnt[n+1][(0, 0, 0)] = 1
    for i in n:-1:1, (w, c) in cnt[i+1], (u, js) in bw[i]
        k = w .+ u; cnt[i][k] = get(cnt[i], k, big(0)) + c * length(js)
    end
    haskey(cnt[1], tot) || return nothing, big(0)
    out = Int[]; rem = tot
    for i in 1:n
        opts = [(u, js) for (u, js) in bw[i] if haskey(cnt[i+1], rem .- u)]
        wts = [length(js) * cnt[i+1][rem.-u] for (u, js) in opts]
        r = rand(rng, 1:sum(wts)); q = findfirst(x -> (r -= x) <= 0, wts)
        u, js = opts[q]; push!(out, rand(rng, js)); rem = rem .- u
    end
    return out, cnt[1][tot]
end

"a sector state: kinds (N/R per leg), left weight mu, right weight -mu; NS legs without dilaton content (eps.epst = 0)"
function sample_state(rng, pt::PointW, kinds::String, mu::W3; tries = 2000)
    ps = [c == 'R' ? 1 : 0 for c in kinds]
    for _ in 1:tries
        jL, _ = sample_side(rng, pt, :L, ps, mu); jL === nothing && return nothing
        jR, _ = sample_side(rng, pt, :R, ps, .-mu)
        ok = all(i -> ps[i] == 1 || iszero(mdot(phys(pt, :L, i, jL[i]), phys(pt, :R, i, jR[i]))), 1:pt.n)
        ok && return jL, jR
    end
    return nothing
end

# ---------------------------------------------------------------------------------------------------------------------
# the per-copy engine
# Legs 1..4 = X, 5..8 = Y (each 16^4 = 65 536, in the weight bases of the legs).  Two isotropic spaces of supercharges
# L = ker vslash, L' = ker v'slash with v, v' null in span(momenta, z) and orthogonal to K_X = k1+..+k4, so that they
# commute with the Cartan generators and have weight bases q_i (L), q'_i (L'), normalized {q_i, q'_j}_X = delta_ij
# (then {q'_i, q_j}_Y = -delta_ij since K_Y = -K_X).  X = sum_I q'_I Vac_X (Vac_X = ker of all q on X), Y = sum_J q_J Vac_Y
# (Vac_Y = ker of all q' on Y).  Every invariant is
#     f_B(x (x) y) = sum_I s(|I|, |x| + |I|) B( P_X S_I x , P_Y S'_I y ),   S_I = q_{ik}..q_{i1},  S'_I = q'_{ik}..q'_{i1}
# (i1 < .. < ik, i1 applied first), s(k, w) = (-1)^(k + k w + k(k-1)/2), P_X = prod (1 - q'_i q_i), P_Y = prod (1 + q_i q'_i)
# the projectors onto the vacua, B any bilinear form on Vac_X x Vac_Y.  B = e_a e_b^T on pivot coordinates of the vacua
# gives a basis, graded by weight: f_ab is non-zero only on states of weight wt(a) + wt(b).

"weight-basis matrix of Q_eta on leg i of side s"
qlegw(pt::PointW, s::Symbol, i::Int, eta) = (P = pt.P[s][i]; inv_f(P) * qleg(pt.legs[s][i], eta) * P)

"spinor Cartan generators (a ^ b on spinors, as rotleg)"
spinH(a, b, u) = (slash(a, slash(b, u)) .- mdot(a, b) .* u) ./ Fp(2)

"null vector in span(momenta, z) orthogonal to K"
function null_in_vm(rng, pt::PointW, K)
    M = reduce(hcat, vcat(pt.ks, pt.Z)); _, piv = rref_modp(M); B = M[:, piv]          # 10 x 4
    size(B, 2) == 4 || error("span(momenta, z) has dimension $(size(B, 2))")
    # orthogonal to K inside span B
    row = Fp[mdot(B[:, j], K) for j in 1:4]; N = kernel_modp(reshape(row, 1, 4)); V = B * N   # 10 x 3
    while true
        x = V * rvec(rng, 3); y = V * rvec(rng, 3)
        xx = mdot(x, x); xy = mdot(x, y); yy = mdot(y, y); iszero(yy) && continue
        r = sqrt_modp(xy * xy - xx * yy); r === nothing && continue
        v = x .+ ((-xy + r) / yy) .* y; all(iszero, v) && continue
        return v
    end
end

"weight basis (8 spinors) of ker vslash in chirality chir, with doubled weights"
function weight_spinors(rng, pt::PointW, v, chir)
    L = Invariants.isotropic_basis(rng, v, chir); U = reduce(hcat, L)          # 32 x 8
    _, rows = rref_modp(Matrix(transpose(U))); Ui = inv_f(U[rows, :])
    Hs = [Ui * reduce(hcat, [spinH(a, b, U[:, j]) for j in 1:8])[rows, :] for (a, b) in pt.prs]
    # check invariance: U * H = spinH(U)
    for (q, (a, b)) in enumerate(pt.prs)
        U * Hs[q] == reduce(hcat, [spinH(a, b, U[:, j]) for j in 1:8]) || error("ker vslash not invariant under H_$q")
    end
    Pm, Wm = joint_eigen(Hs, 1)
    return [U * Pm[:, j] for j in 1:8], [dbl(w) for w in Wm]
end

struct Half
    s::Symbol
    legs::UnitRange{Int}
    wt::Vector{W3}                     # weights of the 65 536 basis vectors (kron order, first leg most significant)
    par::Vector{Int}
    strip::Vector{SparseMatrixCSC{Fp,Int}}
    create::Vector{SparseMatrixCSC{Fp,Int}}
    g::Fp                              # {strip_i, create_i}
    swt::Vector{W3}                    # weights of the strip operators
    piv::Dict{W3,Vector{Int}}          # pivot coordinates of the vacua of each weight
    r::Dict{W3,Matrix{Fp}}             # functionals (P^T e_pivot), one row per pivot, full length 65 536 (sparse would do)
    cache::Dict{Int,Vector{Tuple{W3,Vector{Fp}}}}
end

"total Q_eta on legs `lg` (sparse, weight basis), grading on the legs before inside the half"
function qhalf(pt::PointW, s::Symbol, lg, eta)
    id = sparse(I_fp(16)); out = spzeros(Fp, 16^length(lg), 16^length(lg))
    grs = [sparse(Diagonal(Fp[iseven(p) ? 1 : -1 for p in pt.par[s][i]])) for i in lg]
    for (q, i) in enumerate(lg)
        fac = [r < q ? grs[r] : r == q ? sparse(qlegw(pt, s, i, eta)) : id for r in eachindex(lg)]
        out += reduce(kron, fac)
    end
    return out
end

function half_weights(pt::PointW, s::Symbol, lg)
    m = length(lg); N = 16^m; wt = Vector{W3}(undef, N); par = Vector{Int}(undef, N)
    for e in 1:N
        js = [((e - 1) ÷ 16^(m - q)) % 16 + 1 for q in 1:m]
        wt[e] = reduce(.+, [pt.wt[s][lg[q]][js[q]] for q in 1:m]); par[e] = sum(pt.par[s][lg[q]][js[q]] for q in 1:m) % 2
    end
    return wt, par
end

"apply P = prod_i (1 - c_i s_i / g) to a vector"
function proj(H::Half, v)
    for i in 1:8
        v = v .- (H.create[i] * (H.strip[i] * v)) ./ H.g
    end
    return v
end
function projT(H::Half, v, ST, CT)
    for i in 8:-1:1
        v = v .- (ST[i] * (CT[i] * v)) ./ H.g
    end
    return v
end

"vacua by weight: pivot coordinates and the functionals r = P^T e_pivot"
function build_half(rng, pt::PointW, s::Symbol, lg, strip, create, g, swt)
    wt, par = half_weights(pt, s, lg); N = length(wt)
    blocks = Dict{W3,Vector{Int}}()
    for e in 1:N; push!(get!(blocks, wt[e], Int[]), e); end
    H = Half(s, lg, wt, par, strip, create, g, swt, Dict{W3,Vector{Int}}(), Dict{W3,Matrix{Fp}}(), Dict{Int,Vector{Tuple{W3,Vector{Fp}}}}())
    ST = [sparse(transpose(A)) for A in strip]; CT = [sparse(transpose(A)) for A in create]
    tot = 0
    for (w, idx) in blocks
        cols = Vector{Fp}[]; rk = 0
        while true
            nnew = max(2, rk)
            for _ in 1:nnew
                v = spzeros(Fp, N); v[idx] = rvec(rng, length(idx)); push!(cols, Vector(proj(H, v))[idx])
            end
            B = reduce(hcat, cols); r = rank_f(B)
            r == rk && break
            rk = r; length(cols) >= length(idx) && break
        end
        rk == 0 && continue
        B = reduce(hcat, cols); pr = indep_cols(permutedims(B))        # pivot rows of the vacuum basis
        rows = idx[pr]; H.piv[w] = rows
        R = zeros(Fp, length(rows), N)
        for (a, e) in enumerate(rows)
            u = spzeros(Fp, N); u[e] = one(Fp); R[a, :] = Vector(projT(H, u, ST, CT))
        end
        H.r[w] = R; tot += rk
    end
    return H, tot
end

"(weight, pivot coordinates of P S_I e) for the 256 subsets I (bitmask order) of the basis vector e"
function half_data(H::Half, e::Int)
    get!(H.cache, e) do
        N = length(H.wt); vs = Vector{SparseVector{Fp,Int}}(undef, 256); ws = Vector{W3}(undef, 256)
        v0 = spzeros(Fp, N); v0[e] = one(Fp); vs[1] = v0; ws[1] = H.wt[e]
        for I in 1:255
            j = 8 - leading_zeros(UInt8(I)); p = I & ~(1 << (j - 1))          # j = largest element (1-based)
            vs[I+1] = H.strip[j] * vs[p+1]; ws[I+1] = ws[p+1] .+ H.swt[j]
        end
        out = Vector{Tuple{W3,Vector{Fp}}}(undef, 256)
        for I in 0:255
            w = ws[I+1]
            if !haskey(H.r, w) || nnz(vs[I+1]) == 0
                out[I+1] = (w, Fp[])
            else
                R = H.r[w]; v = vs[I+1]; ni, nv = findnz(v)
                out[I+1] = (w, Fp[sum(R[a, ni[t]] * nv[t] for t in eachindex(ni); init = zero(Fp)) for a in 1:size(R, 1)])
            end
        end
        out
    end
end

ssign(k, w) = isodd(k + k * w + (k * (k - 1)) ÷ 2) ? -1 : 1

struct CopyW
    X::Half
    Y::Half
end

"the engine of side s (:L chirality +1, :R chirality -1)"
function build_copy(rng, pt::PointW, s::Symbol; v = nothing, vp = nothing, verbose = true)
    t0 = time(); chir = s == :L ? 1 : -1; KX = sum(pt.ks[1:4])
    v === nothing && (v = null_in_vm(rng, pt, KX))
    while vp === nothing || iszero(mdot(v, vp)); vp = null_in_vm(rng, pt, KX); end
    eL, wL = weight_spinors(rng, pt, v, chir); eLp, wLp = weight_spinors(rng, pt, vp, chir)
    qX = [qhalf(pt, s, 1:4, e) for e in eL]; qpX = [qhalf(pt, s, 1:4, e) for e in eLp]
    # normalization {q_i, q'_j}_X = delta_ij (scalars): G on a random vector
    N = 16^4; x = rvec(rng, N); k0 = findfirst(!iszero, x)
    G = Fp[((qX[i] * (qpX[j] * x)) .+ (qpX[j] * (qX[i] * x)))[k0] / x[k0] for i in 1:8, j in 1:8]
    Gi = inv_f(G)
    for j in 1:8                     # q'_j -> sum_k q'_k Gi[k, j]: must stay a weight vector
        ks_ = findall(!iszero, Gi[:, j]); length(ks_) == 1 || error("normalization mixes weights")
    end
    eLp = [sum(Gi[k, j] .* eLp[k] for k in 1:8) for j in 1:8]; wLp = [wLp[findfirst(!iszero, Gi[:, j])] for j in 1:8]
    qpX = [qhalf(pt, s, 1:4, e) for e in eLp]
    YL = 5:pt.n; NY = 16^length(YL)
    qY = [qhalf(pt, s, YL, e) for e in eL]; qpY = [qhalf(pt, s, YL, e) for e in eLp]
    # checks: the algebra on both halves
    y = rvec(rng, NY); ok = true
    for i in 1:8, j in 1:8
        ok &= (qX[i] * (qpX[j] * x)) .+ (qpX[j] * (qX[i] * x)) == (i == j ? x : zeros(Fp, N))
        ok &= (qY[i] * (qpY[j] * y)) .+ (qpY[j] * (qY[i] * y)) == (i == j ? .-y : zeros(Fp, NY))
        ok &= iszero((qX[i] * (qX[j] * x)) .+ (qX[j] * (qX[i] * x))) && iszero((qpY[i] * (qpY[j] * y)) .+ (qpY[j] * (qpY[i] * y)))
    end
    ok || error("supercharge algebra on X, Y fails")
    all(wLp[i] == .-wL[i] for i in 1:8) || error("dual weights")
    verbose && (@printf("   [%s] supercharges built, algebra checked; weights of q: %s   (%.0f s)\n", s, string(wL), time() - t0); flush(stdout))
    X, nx = build_half(rng, pt, s, 1:4, qX, qpX, one(Fp), wL)
    Y, ny = build_half(rng, pt, s, YL, qpY, qY, -one(Fp), wLp)
    verbose && (@printf("   [%s] vacua: X %d, Y %d (expected 256, %d)   (%.0f s, maxrss %.2f GB)\n", s, nx, ny, NY ÷ 256, time() - t0, Sys.maxrss() / 2^30); flush(stdout))
    (nx == 256 && ny == NY ÷ 256) || error("vacuum count")
    return CopyW(X, Y), (v, vp, eL, eLp)
end

"basis index of X (or Y) from the leg indices js of its legs"
kidx(js) = 1 + sum((js[q] - 1) * 16^(length(js) - q) for q in eachindex(js))

"the invariant pairs of sector mu: list of (wX, a, wY, b)"
function sector_pairs(C::CopyW, mu::W3)
    out = Tuple{W3,Int,W3,Int}[]
    for (w, rows) in C.X.piv
        haskey(C.Y.piv, mu .- w) || continue
        for a in eachindex(rows), b in eachindex(C.Y.piv[mu.-w]); push!(out, (w, a, mu .- w, b)); end
    end
    return out
end

"values of the sector-mu invariants (pairs) on the basis state with leg indices js (n)"
function copy_vals(C::CopyW, pairs, js)
    ex = kidx(js[1:4]); ey = kidx(js[5:end])
    dx = half_data(C.X, ex); dy = half_data(C.Y, ey); px = C.X.par[ex]
    pidx = Dict{Tuple{W3,W3},Vector{Int}}()
    for (q, (wx, a, wy, b)) in enumerate(pairs); push!(get!(pidx, (wx, wy), Int[]), q); end
    out = zeros(Fp, length(pairs))
    for I in 0:255
        wx, ax = dx[I+1]; wy, by = dy[I+1]
        (isempty(ax) || isempty(by)) && continue
        haskey(pidx, (wx, wy)) || continue
        k = count_ones(I); sg = Fp(ssign(k, (px + k) % 2))
        for q in pidx[(wx, wy)]
            _, a, _, b = pairs[q]; out[q] += sg * ax[a] * by[b]
        end
    end
    return out
end

# ---------------------------------------------------------------------------------------------------------------------
# restricted closed space
"root vectors of so(perp) in the weight bases of the legs: (doubled weight, per side and leg the 16 x 16 matrix)"
function root_ops(pt::PointW)
    out = Tuple{W3,Dict{Symbol,Vector{Matrix{Fp}}}}[]
    for ((as, bs), w) in roots_of(pt.prs, pt.Z)
        d = Dict(s => [inv_f(pt.P[s][i]) * rotleg(pt.legs[s][i], as, bs) * pt.P[s][i] for i in 1:pt.n] for s in (:L, :R))
        push!(out, (dbl(w), d))
    end
    return out
end

"X (per-leg matrices Rs) on the basis state js: list of (coefficient, indices)"
function xstate(Rs, js)
    out = Tuple{Fp,Vector{Int}}[]
    for i in eachindex(js), j2 in 1:16
        c = Rs[i][j2, js[i]]; iszero(c) && continue
        nj = copy(js); nj[i] = j2; push!(out, (c, nj))
    end
    return out
end

"a uniformly random basis state (both parities on every leg) of side s with total weight tot"
function sample_any(rng, pt::PointW, s::Symbol, tot::W3)
    n = pt.n; bw = [Dict{W3,Vector{Int}}() for _ in 1:n]
    for i in 1:n, j in 1:16; push!(get!(bw[i], pt.wt[s][i][j], Int[]), j); end
    cnt = [Dict{W3,BigInt}() for _ in 1:n+1]; cnt[n+1][(0, 0, 0)] = 1
    for i in n:-1:1, (w, c) in cnt[i+1], (u, js) in bw[i]
        k = w .+ u; cnt[i][k] = get(cnt[i], k, big(0)) + c * length(js)
    end
    out = Int[]; rem = tot
    for i in 1:n
        opts = [(u, js) for (u, js) in bw[i] if haskey(cnt[i+1], rem .- u)]
        wts = [length(js) * cnt[i+1][rem.-u] for (u, js) in opts]
        r = rand(rng, 1:sum(wts)); q = findfirst(x -> (r -= x) <= 0, wts)
        u, js = opts[q]; push!(out, rand(rng, js)); rem = rem .- u
    end
    return out
end

"solve F X = G exactly (F full column rank, checked on all rows)"
function solve_cols(F::Matrix{Fp}, G::Matrix{Fp})
    rows = indep_cols(permutedims(F)); length(rows) == size(F, 2) || error("solve_cols: rank $(length(rows)) of $(size(F, 2))")
    X = mm(inv_f(F[rows, :]), G[rows, :]); mm(F, X) == G || error("solve_cols: inconsistent")
    return X
end

"transpose of A_beta(lam): (d_lam x d_{lam+beta}), from N random states of weight lam of copy C (side s)"
function pullback(rng, C::CopyW, pt::PointW, s::Symbol, Rs, lam::W3, beta::W3; extra = 8)
    p0 = sector_pairs(C, lam); p1 = sector_pairs(C, lam .+ beta)
    (isempty(p0) || isempty(p1)) && return zeros(Fp, length(p0), length(p1))
    Fr = Vector{Fp}[]; Gr = Vector{Fp}[]; r = 0
    while true                                              # states until the sector functionals are independent on them
        for _ in 1:(length(p0) + extra)
            js = sample_any(rng, pt, s, lam); push!(Fr, copy_vals(C, p0, js)); g = zeros(Fp, length(p1))
            for (c, nj) in xstate(Rs, js); g .+= c .* copy_vals(C, p1, nj); end
            push!(Gr, g)
        end
        F = permutedims(reduce(hcat, Fr)); r = rank_f(F)
        r == length(p0) && break
        length(Fr) > 40 * length(p0) + 200 && error("pullback: rank $r of $(length(p0)) on $(length(Fr)) states")
    end
    F = permutedims(reduce(hcat, Fr)); G = permutedims(reduce(hcat, Gr))
    return solve_cols(F, G)
end

"""
basis (columns, vec of C with left index fastest) of the solutions of the root conditions in sector mu, and the number
of conditions; dL, dR the numbers of left and right sector functionals
"""
function restricted_space(rng, CL::CopyW, CR::CopyW, pt::PointW, mu::W3; roots = root_ops(pt), verbose = true, drop::Vector{W3} = W3[])
    t0 = time(); pL = sector_pairs(CL, mu); pR = sector_pairs(CR, .-mu); dL = length(pL); dR = length(pR)
    blocks = Matrix{Fp}[]
    rdict = Dict(w => d for (w, d) in roots)
    for (al, d) in roots
        al in drop && continue
        haskey(rdict, .-al) || error("no negative root")
        dm = rdict[.-al]
        X = pullback(rng, CL, pt, :L, d[:L], mu, al); Y = pullback(rng, CL, pt, :L, dm[:L], mu .+ al, .-al)
        XR = pullback(rng, CR, pt, :R, d[:R], .-mu .- al, al); YR = pullback(rng, CR, pt, :R, dm[:R], .-mu, .-al)
        Lop = mm(X, Y); Rop = permutedims(mm(YR, XR))                       # dL x dL, dR x dR
        # Lop C - C Rop = 0, vec(C) column-major: (I kron Lop) - (Rop^T kron I)
        push!(blocks, Matrix(kron(I_fp(dR), Lop) .- kron(permutedims(Rop), I_fp(dL))))
        verbose && (@printf("   root %s: d(mu+alpha) left %d, right %d   (%.0f s)\n", string(al), size(X, 2), size(XR, 1), time() - t0); flush(stdout))
    end
    K = kernel_f(reduce(vcat, blocks))
    return K, dL, dR
end
