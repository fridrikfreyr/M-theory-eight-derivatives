# closed6.jl -- the space of supersymmetric closed amplitudes at fixed momenta (as closed.jl), built so that it scales to
# six points.  closed.jl solves for the rotation-invariant bilinears c[a, b] of left and right bosonic invariants with a
# dense system of size (3 nl nr) x (nl nr); at six points nl = nr = 128 and that is 6 GB, and its evaluations of the
# invariants (47 s per state) on about 10^4 rotated states are out of reach.  Here:
#   1. the invariants are evaluated with exact BLAS products (evaluate_fast, 1.5 s per state at six points), on nb + 32
#      states and on their images under two generic generators of the little group only (legs 1, 2 reuse their table);
#   2. the action D_J of the whole little-group algebra so(perp) follows from commutators, D_[J,K] = SIGMA [D_J, D_K];
#   3. a Witt basis of perp (null a_i, b_i with a_i.b_j = delta_ij, anisotropic rest z) gives commuting generators
#      H_i = a_i ^ b_i, diagonal over F_p with weights in Z/2; the bilinears are written in their eigenbases, the
#      unknowns are the pairs of opposite weight, and the root generators (a_i ^ a_j, a_i ^ b_j, a_i ^ z, z ^ z', ...)
#      are imposed one after the other, each touching only one weight space (sparse rows, SparseArrays).
# Checked at four and five points against closed.jl: the same dimension and the same span.
#   julia closed6.jl [n] [--seed S]
isdefined(Main, :closed_space) || include(joinpath(@__DIR__, "closed.jl"))
using SparseArrays

const ETA10 = Fp[i == j ? (i == 1 ? -1 : 1) : 0 for i in 1:10, j in 1:10]
"the matrix of the Lie element sum_t a_t ^ b_t on vectors: v -> sum_t a_t (b_t.v) - b_t (a_t.v) (as in rotleg)"
liemat(as, bs) = sum(a * transpose(ETA10 * b) - b * transpose(ETA10 * a) for (a, b) in zip(as, bs))

"""
sign in D_[J,K] = SIGMA (D_J D_K - D_K D_J) for the matrices D of side_data_fast: +1, fixed at five points by the check
that a third generator rebuilt from commutators equals its evaluation (with -1 it does not; test_susy.jl, J5 and K7)
"""
const SIGMA = Ref(1)

"random state of the given legs with nf gluinos on them (at random places)"
function part_state(rng, ks, legs, nf, chir)
    pos = Set(randperm(rng, length(legs))[1:nf])
    return [(j in pos) ? (:f, weyl(slash(ks[i], rvec(rng, 32)), chir)) : copy_state(rng, [ks[i]], "b", chir)[1] for (j, i) in enumerate(legs)]
end

"""
m bosonic states in `share` groups, each group with one state y of legs 3..n (none or one gluino) and random states of
legs 1, 2 of the matching parity: the evaluator then builds `share` tables instead of one per state (2026-12-05:
S_6 at three-dimensional momenta in 3 min instead of 2.5 h, same dimension)
"""
function shared_states(rng, E::Engine, ks, chir, m::Int, share::Int)
    n = length(ks); per = cld(m, share); cs = Vector{Vector{Fp}}[]
    for q in 1:share
        nfy = isodd(q) ? 0 : 1
        y = part_state(rng, ks, 3:n, min(nfy, n - 2), chir)
        for _ in 1:per
            x = part_state(rng, ks, 1:2, nfy == 0 ? rand(rng, (0, 2)) : 1, chir)
            push!(cs, [coords(E.legs[i], s) for (i, s) in enumerate(vcat(x, y))])
        end
    end
    return cs
end

"""
The bosonic invariants of one copy on nb + extra states (all gluons, or two gluinos; with `share` > 0 states sharing
`share` configurations of legs 3..n, see shared_states), the independent columns, and the matrices D_J (nb x nb) of the
generators Js on them; ok if every rotated invariant lies in their span.
"""
function side_data_fast(rng, E::Engine, ks, chir, Js; extra::Int = 32, share::Int = 0)
    n = length(ks); nb = max(16^n ÷ 2^17, 1)
    if share > 0                                                          # states sharing `share` states of legs 3..n
        cs = shared_states(rng, E, ks, chir, nb + extra, share)
    else
        pats = vcat(["b"^n], ["b"^(i - 1) * "f" * "b"^(j - i - 1) * "f" * "b"^(n - j) for i in 1:n for j in i+1:n])
        cs = [[coords(E.legs[i], s) for (i, s) in enumerate(copy_state(rng, ks, pats[(q-1)%length(pats)+1], chir))] for q in 1:nb+extra]
    end
    ph = halves(E.phi); base = Dict{Vector{Fp},Matrix{Fp}}()               # tables of legs 3..n, reused by rotations of legs 1, 2
    F = evaluate_fast(E, cs; ph = ph, cache = base)
    _, cols = rref_modp(F); F8 = F[:, cols]
    _, rows = rref_modp(Matrix(transpose(F8)))
    Ds = Matrix{Fp}[]; ok = length(cols) == nb
    for (as, bs) in Js
        R = [rotleg(E.legs[i], as, bs) for i in 1:n]
        FJ = zeros(Fp, length(cs), length(cols))
        for i in 1:n
            rot = [(c2 = copy(c); c2[i] = R[i] * c[i]; c2) for c in cs]
            FJ .+= evaluate_fast(E, rot; ph = ph, cache = i <= 2 ? base : Dict{Vector{Fp},Matrix{Fp}}())[:, cols]
        end
        Dt = solve_right(F8[rows, :], FJ[rows, :])
        ok &= F8 * Dt == FJ
        push!(Ds, Matrix(transpose(Dt)))
    end
    return cols, Ds, ok
end

rank_fp(M) = rank_modp!(copy(M))[1]

"a basis of so(perp) as matrices, with the D's of both sides, by commutators of the generators; dim = d(d - 1)/2"
function lie_closure(Xs, DLs, DRs, d::Int)
    X = copy(Xs); DL = copy(DLs); DR = copy(DRs); target = d * (d - 1) ÷ 2
    flat(M) = vec(M)
    q = 1
    while length(X) < target && q <= length(X)^2
        i = (q - 1) ÷ length(X) + 1; j = (q - 1) % length(X) + 1; q += 1
        i < j || continue
        Z = X[i] * X[j] - X[j] * X[i]
        if rank_fp(reduce(hcat, flat.(vcat(X, [Z])))) > length(X)
            push!(X, Z); push!(DL, SIGMA[] .* (DL[i] * DL[j] - DL[j] * DL[i])); push!(DR, SIGMA[] .* (DR[i] * DR[j] - DR[j] * DR[i]))
            q = 1
        end
    end
    length(X) == target || error("lie_closure: the generators span $(length(X)) of $target dimensions")
    return X, DL, DR
end

"coefficients of the matrix L in the basis X (exact solve)"
function lie_coords(X, L)
    A = reduce(hcat, vec.(X)); M = hcat(A, vec(L)); R, piv = rref_modp(M)
    length(piv) == length(X) || error("lie_coords: not in the span")
    return R[1:length(X), end]
end

"Witt basis of the space spanned by the columns of P (10 x d): pairs (a, b), null, a.b = 1, mutually orthogonal; and the rest Z"
function witt_basis(rng, P::Matrix{Fp})
    V = P; prs = Tuple{Vector{Fp},Vector{Fp}}[]
    while size(V, 2) >= 2
        a = nothing
        for _ in 1:200
            x = V * rvec(rng, size(V, 2)); y = V * rvec(rng, size(V, 2))
            xx = mdot(x, x); xy = mdot(x, y); yy = mdot(y, y)
            iszero(yy) && continue
            r = sqrt_modp(xy * xy - xx * yy); r === nothing && continue
            a = x .+ ((-xy + r) / yy) .* y; all(iszero, a) && (a = nothing; continue)
            break
        end
        a === nothing && break
        w = V * rvec(rng, size(V, 2))
        while iszero(mdot(a, w)); w = V * rvec(rng, size(V, 2)); end
        w = w ./ mdot(a, w); b = w .- (mdot(w, w) / Fp(2)) .* a
        push!(prs, (a, b))
        W = reduce(hcat, [V[:, j] .- mdot(V[:, j], b) .* a .- mdot(V[:, j], a) .* b for j in 1:size(V, 2)])
        _, piv = rref_modp(W); V = W[:, piv]
    end
    return prs, [V[:, j] for j in 1:size(V, 2)]
end

"joint eigenbasis of commuting diagonalizable matrices As (m x m) with eigenvalues in Z/2, |lambda| <= lmax: (P, weights)"
function joint_eigen(As, lmax::Int)
    m = size(As[1], 1); spaces = [(Matrix{Fp}(I_fp(m)), Rational{Int}[])]
    cands = [x // 2 for x in -2lmax:2lmax]
    for A in As
        new = Tuple{Matrix{Fp},Vector{Rational{Int}}}[]
        for (B, w) in spaces
            tot = 0
            for l in cands
                K = kernel_modp((A - Fp(l) .* I_fp(m)) * B)            # B y with A B y = l B y
                size(K, 2) == 0 && continue
                push!(new, (B * K, vcat(w, l))); tot += size(K, 2)
            end
            tot == size(B, 2) || error("joint_eigen: not diagonalizable over F_p with weights in Z/2 (got $tot of $(size(B, 2)))")
        end
        spaces = new
    end
    P = reduce(hcat, [B for (B, _) in spaces]); W = reduce(vcat, [[w for _ in 1:size(B, 2)] for (B, w) in spaces])
    return P, W
end
I_fp(m) = Fp[i == j ? 1 : 0 for i in 1:m, j in 1:m]

"""
The closed space at fixed momenta, as closed_space, built as described at the top.  Returns the ClosedSpace and a
dictionary with the sizes of the steps.  `share` > 0: the invariants are evaluated on states sharing `share`
configurations of legs 3..n (shared_states; much faster from six points on); 0, the default, keeps the original states
(and so the random numbers of the spaces stored by ../eight/six_r4.jl).
"""
function closed_space6(rng, ks::Vector{Vector{Fp}}; extra::Int = 32, verbose::Bool = true, check::Bool = true, algebra_only::Bool = false,
                       engines_only::Bool = false, share::Int = 0)
    n = length(ks); t0 = time()
    A = zeros(Fp, n, 10)
    for i in 1:n, m in 1:10
        A[i, m] = (m == 1 ? -1 : 1) * ks[i][m]
    end
    perp = kernel_modp(A); d = size(perp, 2)
    rv() = perp * rvec(rng, d)
    Js = [([rv() for _ in 1:3], [rv() for _ in 1:3]) for _ in 1:(check ? 3 : 2)]      # the third only checks the algebra
    nb = max(16^n ÷ 2^17, 1); ninv = 2 * nb + 8
    EL = build_engine(rng, ks, +1; ninv = ninv); ER = build_engine(rng, ks, -1; ninv = ninv)
    # the engines alone, with the random numbers drawn exactly as for the whole space (to evaluate a stored space)
    engines_only && return ClosedSpace(ks, EL, ER, Int[], Int[], Matrix{Fp}[]), Dict{String,Any}()
    colL, DL0, okL = side_data_fast(rng, EL, ks, +1, Js; extra = extra, share = share)
    verbose && (@printf("   left: %d bosonic invariants, rotations closed %s   (%.0f s)\n", length(colL), okL, time() - t0); flush(stdout))
    colR, DR0, okR = side_data_fast(rng, ER, ks, -1, Js; extra = extra, share = share)
    verbose && (@printf("   right: %d bosonic invariants, rotations closed %s   (%.0f s)\n", length(colR), okR, time() - t0); flush(stdout))
    (okL && okR) || error("a rotated invariant is not in the span of the invariants")
    X, DL, DR = lie_closure([liemat(J...) for J in Js[1:2]], DL0[1:2], DR0[1:2], d)
    Dof(L) = (c = lie_coords(X, L); (sum(c[k] .* DL[k] for k in eachindex(X)), sum(c[k] .* DR[k] for k in eachindex(X))))
    algebra = check ? Dof(liemat(Js[3]...)) == (DL0[3], DR0[3]) : missing
    verbose && (@printf("   so(%d) from two generators by commutators; the third generator from them equals its evaluation: %s   (%.0f s)\n", d, string(algebra), time() - t0); flush(stdout))
    algebra_only && return nothing, Dict{String,Any}("algebra" => algebra)
    prs, Z = witt_basis(rng, perp); r = length(prs)
    Hs = [liemat([a], [b]) for (a, b) in prs]
    HD = [Dof(H) for H in Hs]
    PL, WL = joint_eigen([Matrix(transpose(h[1])) for h in HD], n)       # AL = PL^-1 DL^T PL diagonal
    PR, WR = joint_eigen([Matrix(transpose(h[2])) for h in HD], n)       # AR = PR^T DR PR^-T diagonal
    PLi = solve_right(PL, I_fp(size(PL, 1))); PRti = solve_right(Matrix(transpose(PR)), I_fp(size(PR, 1)))
    unk = [(a, b) for a in eachindex(WL) for b in eachindex(WR) if WL[a] + WR[b] == zeros(Rational{Int}, r)]
    u = length(unk); nl = length(WL); nr = length(WR)
    verbose && (@printf("   perp dimension %d, Witt index %d, anisotropic %d; weight-zero pairs %d of %d   (%.0f s)\n", d, r, length(Z), u, nl * nr, time() - t0); flush(stdout))
    # root generators: wedges of the Witt vectors that are not Cartan elements
    vecs = vcat([a for (a, _) in prs], [b for (_, b) in prs], Z)
    roots = [liemat([vecs[i]], [vecs[j]]) for i in eachindex(vecs) for j in i+1:length(vecs) if !(i <= r && j == i + r)]
    K = I_fp(u)
    for L in roots
        size(K, 2) == 0 && break
        DLr, DRr = Dof(L)
        AL = PLi * transpose(DLr) * PL; AR = Matrix(transpose(PR)) * DRr * PRti
        rowsI = Int[]; colsI = Int[]; vals = Fp[]
        for (p, (a, b)) in enumerate(unk)
            for ap in 1:nl
                iszero(AL[ap, a]) || (push!(rowsI, (b - 1) * nl + ap); push!(colsI, p); push!(vals, AL[ap, a]))
            end
            for bp in 1:nr
                iszero(AR[b, bp]) || (push!(rowsI, (bp - 1) * nl + a); push!(colsI, p); push!(vals, AR[b, bp]))
            end
        end
        S = sparse(rowsI, colsI, vals, nl * nr, u)
        nzr = unique(rowsI); B = Matrix(S[nzr, :]) * K
        K = K * kernel_modp(B)
    end
    C = Matrix{Fp}[]
    for j in 1:size(K, 2)
        ct = zeros(Fp, nl, nr)
        for (p, (a, b)) in enumerate(unk)
            ct[a, b] = K[p, j]
        end
        push!(C, PL * ct * transpose(PR))
    end
    verbose && (@printf("   closed space of dimension %d   (%.0f s)\n", length(C), time() - t0); flush(stdout))
    return ClosedSpace(ks, EL, ER, colL, colR, C), Dict("d" => d, "witt" => r, "u" => u, "dim" => length(C), "algebra" => algebra)
end

"evaluate_closed with the exact BLAS evaluation of the invariants (evaluate_fast); same values"
function evaluate_closed_fast(S::ClosedSpace, lefts, rights)
    n = length(S.ks)
    FL = evaluate_fast(S.EL, [[coords(S.EL.legs[i], l[i]) for i in 1:n] for l in lefts])[:, S.colL]
    FR = evaluate_fast(S.ER, [[coords(S.ER.legs[i], r[i]) for i in 1:n] for r in rights])[:, S.colR]
    out = zeros(Fp, length(lefts), length(S.C))
    for (j, c) in enumerate(S.C)
        Y = FL * c
        for s in 1:length(lefts)
            out[s, j] = sum(Y[s, b] * FR[s, b] for b in 1:size(c, 2))
        end
    end
    return out
end

"at four or five points: closed_space6 against closed_space on the same momenta (dimension, span on product states)"
function compare_closed(n::Int; seed::Int = 1, nst::Int = 16)
    rng = MersenneTwister(seed)
    ks11 = [Fp.(k) for k in random_kinematics(rng, n, 11; dk = 10)]; ks = [k[1:10] for k in ks11]
    S0, _ = closed_space(rng, ks); S1, info = closed_space6(rng, ks; verbose = false)
    V0 = Matrix{Fp}[]; V1 = Matrix{Fp}[]; fast = true
    for kinds in (n == 4 ? ["NNNN", "NNRR"] : ["NNNNN", "NNNRR"])
        lefts = Any[]; rights = Any[]
        for _ in 1:nst
            L = Any[]; R = Any[]
            for i in 1:n
                l, r, _ = make_leg(rng, ks[i], kinds[i]); push!(L, l); push!(R, r)
            end
            push!(lefts, L); push!(rights, R)
        end
        push!(V0, evaluate_closed(S0, lefts, rights)); push!(V1, evaluate_closed(S1, lefts, rights))
        fast &= evaluate_closed_fast(S1, lefts, rights) == V1[end]
    end
    A0 = reduce(vcat, V0); A1 = reduce(vcat, V1)
    r0 = rank_fp(A0); r1 = rank_fp(A1); r01 = rank_fp(hcat(A0, A1))
    @printf("n = %d: closed.jl dimension %d (rank %d on states), closed6.jl dimension %d (rank %d), jointly %d; weight-zero pairs %d, Witt index %d; algebra check %s; fast evaluation equal %s\n",
            n, length(S0.C), r0, length(S1.C), r1, r01, info["u"], info["witt"], string(info["algebra"]), fast)
    return length(S0.C), length(S1.C), r0, r1, r01, info["algebra"], fast
end

if abspath(PROGRAM_FILE) == @__FILE__
    n = length(ARGS) >= 1 && !startswith(ARGS[1], "--") ? parse(Int, ARGS[1]) : 5
    i = findfirst(==("--seed"), ARGS); seed = i === nothing ? 1 : parse(Int, ARGS[i+1])
    if "--compare" in ARGS
        compare_closed(n; seed = seed)
    else
        rng = MersenneTwister(seed)
        ks11 = [Fp.(k) for k in random_kinematics(rng, n, 11; dk = 10)]; ks = [k[1:10] for k in ks11]
        @printf("n = %d, seed %d\n", n, seed); flush(stdout)
        closed_space6(rng, ks)
    end
end
