# The space of supersymmetric closed-string-type amplitudes at fixed momenta (type IIA): products of a bosonic
# invariant of the left copy (gluino chirality +) and of the right copy (chirality -), invariant under the rotations
# that fix all momenta.  Exact modulo a prime.  Compared with the amplitudes of ../sugra on product states.
#   julia closed.jl [n] [--seed S]
isdefined(Main, :TESTING) || (const TESTING = true)
isdefined(Main, :make_leg) || include("doublecopy.jl")
isdefined(Main, :Invariants) || include("Invariants.jl")
using .Invariants, LinearAlgebra

struct ClosedSpace
    ks::Vector{Vector{Fp}}
    EL::Engine
    ER::Engine
    colL::Vector{Int}                 # 8 (or fewer) independent bosonic invariants of each side
    colR::Vector{Int}
    C::Vector{Matrix{Fp}}             # rotation-invariant bilinears c[a, b]
end

"random product state of one copy: gluon or gluino on each leg"
function copy_state(rng, ks, kinds, chir)
    out = Any[]
    for (i, c) in enumerate(kinds)
        k = ks[i]
        if c == 'b'
            q = rvec(rng, 10); v = rvec(rng, 10)
            while iszero(mdot(q, k))                       # small random entries: q.k = 0 happens (seen on a cluster run)
                q = rvec(rng, 10)
            end
            push!(out, (:b, v .- (mdot(v, k) / mdot(q, k)) .* q))
        else
            push!(out, (:f, weyl(slash(k, rvec(rng, 32)), chir)))
        end
    end
    return out
end

"independent bosonic invariants of one copy and the matrices D_J of the rotation generators on them"
function side_data(rng, E::Engine, ks, chir, Js)
    n = length(ks)
    pats = n == 4 ? ["bbbb", "ffbb", "bfbf", "ffff"] : n == 5 ? ["bbbbb", "ffbbb", "bfbfb", "bbbff", "fbbbf"] :
           vcat(["b"^n], ["b"^(i - 1) * "f" * "b"^(j - i - 1) * "f" * "b"^(n - j) for i in 1:n for j in i+1:n])
    nb = 16^n ÷ 2^17; reps = max(2, cld(3 * max(nb, 1), length(pats)))
    cs = Any[]
    for p in pats, _ in 1:reps
        push!(cs, [coords(E.legs[i], s) for (i, s) in enumerate(copy_state(rng, ks, p, chir))])
    end
    F = evaluate(E, cs)
    _, cols = rref_modp(F); F8 = F[:, cols]
    _, rows = rref_modp(Matrix(transpose(F8)))
    Ds = Matrix{Fp}[]; ok = true
    for (as, bs) in Js
        R = [rotleg(E.legs[i], as, bs) for i in 1:n]
        FJ = zeros(Fp, length(cs), length(cols))
        for i in 1:n
            rot = [(c2 = copy(c); c2[i] = R[i] * c[i]; c2) for c in cs]
            FJ .+= evaluate(E, rot)[:, cols]
        end
        Dt = solve_right(F8[rows, :], FJ[rows, :])                  # F8 D^T = FJ
        ok &= F8 * Dt == FJ                                          # the rotated invariants are invariants
        push!(Ds, Matrix(transpose(Dt)))
    end
    return cols, Ds, ok
end

function closed_space(rng, ks::Vector{Vector{Fp}}; nJ::Int = 3)
    n = length(ks)
    A = zeros(Fp, n, 10)
    for i in 1:n, m in 1:10
        A[i, m] = (m == 1 ? -1 : 1) * ks[i][m]
    end
    perp = kernel_modp(A); np = size(perp, 2)                        # vectors orthogonal to all momenta
    rv() = perp * rvec(rng, np)
    Js = [([rv() for _ in 1:3], [rv() for _ in 1:3]) for _ in 1:nJ]
    ninv = 2 * (16^n ÷ 2^16) + 4
    EL = build_engine(rng, ks, +1; ninv = ninv); ER = build_engine(rng, ks, -1; ninv = ninv)
    colL, DL, okL = side_data(rng, EL, ks, +1, Js); colR, DR, okR = side_data(rng, ER, ks, -1, Js)
    (okL && okR) || error("a rotated invariant is not in the span of the invariants")
    nl = length(colL); nr = length(colR)
    # (J c)[a', b'] = sum_a c[a, b'] D[a, a'] + sum_b c[a', b] Dt[b, b'];  unknowns c[a, b] -> index (b - 1) nl + a
    M = zeros(Fp, nJ * nl * nr, nl * nr)
    for (j, (D, Dt)) in enumerate(zip(DL, DR)), ap in 1:nl, bp in 1:nr
        row = (j - 1) * nl * nr + (bp - 1) * nl + ap
        for a in 1:nl
            M[row, (bp-1)*nl+a] += D[a, ap]
        end
        for b in 1:nr
            M[row, (b-1)*nl+ap] += Dt[b, bp]
        end
    end
    N = kernel_modp(M)
    C = [reshape(N[:, j], nl, nr) for j in 1:size(N, 2)]
    return ClosedSpace(ks, EL, ER, colL, colR, C), np
end

"values of the closed invariants on product states given by their left and right copy states: (states) x (dim)"
function evaluate_closed(S::ClosedSpace, lefts, rights)
    n = length(S.ks)
    FL = evaluate(S.EL, [[coords(S.EL.legs[i], l[i]) for i in 1:n] for l in lefts])[:, S.colL]
    FR = evaluate(S.ER, [[coords(S.ER.legs[i], r[i]) for i in 1:n] for r in rights])[:, S.colR]
    out = zeros(Fp, length(lefts), length(S.C))
    for s in 1:length(lefts), (j, c) in enumerate(S.C)
        out[s, j] = sum(FL[s, a] * c[a, b] * FR[s, b] for a in 1:size(c, 1), b in 1:size(c, 2))
    end
    return out
end

"supergravity amplitude of a product state from its eleven-dimensional components, with cB = -1, c2 = c4 = 1/8"
function sugra_product(ks11, comps; cscoef = 1)
    n = length(comps); tot = zero(Fp)
    for choice in Iterators.product(ntuple(_ -> 1:2, n)...)
        w = one(Fp); es = Matrix{Fp}[]; cs = Array{Fp,3}[]
        for i in 1:n
            mo, e, c = comps[i][choice[i]]
            w *= Fp(-1)^mo[1] * (Fp(1) / Fp(8))^(mo[2] + mo[3]); push!(es, e); push!(cs, c)
        end
        M, _ = amplitude(ks11, es, cs; cscoef = cscoef)
        tot += w * M
    end
    return tot
end

"at one kinematic point: dimension of the closed space, its rank on states of the given sectors, and membership of the supergravity amplitude"
function run_closed(n::Int; seed::Int = 1, sectors = n == 4 ? ["NNNN", "NNRR", "RRRR"] : ["NNNNN", "NNNRR", "NRRRR"], nst::Int = 12, cscoef = 1, control = 2)
    rng = MersenneTwister(seed); t0 = time()
    ks11 = [Fp.(k) for k in random_kinematics(rng, n, 11; dk = 10)]; ks = [k[1:10] for k in ks11]
    S, np = closed_space(rng, ks)
    @printf("n = %d: %d + %d bosonic invariants per side, %d transverse dimensions, closed space of dimension %d   (%.0f s)\n",
            n, length(S.colL), length(S.colR), np, length(S.C), time() - t0); flush(stdout)
    res = Dict{String,Any}("dim" => length(S.C))
    Vall = Matrix{Fp}[]; tall = Fp[]; t2all = Fp[]
    for kinds in sectors
        lefts = Any[]; rights = Any[]; target = Fp[]; target2 = Fp[]
        nf = count(==('R'), kinds); sgn = isodd(nf * (nf - 1) ÷ 2) ? -1 : 1      # as in doublecopy.jl
        for _ in 1:nst
            L = Any[]; R = Any[]; comps = Any[]
            for i in 1:n
                l, r, c = make_leg(rng, ks[i], kinds[i]); push!(L, l); push!(R, r); push!(comps, c)
            end
            push!(lefts, L); push!(rights, R); push!(target, sugra_product(ks11, comps; cscoef = cscoef))
            push!(target2, sugra_product(ks11, comps; cscoef = control))
        end
        V = sgn .* evaluate_closed(S, lefts, rights)
        r, _ = rank_modp!(copy(V)); rt, _ = rank_modp!(hcat(V, target)); rc, _ = rank_modp!(hcat(V, target2))
        @printf("   %s: rank of the closed space on %d product states %d; supergravity amplitude %s; with Chern-Simons coefficient %s: %s   (%.0f s)\n",
                kinds, nst, r, rt == r ? "IN the space" : "NOT in the space", string(control), rc == r ? "in" : "not in", time() - t0); flush(stdout)
        res[kinds] = (r, rt == r, rc == r, count(!iszero, target))
        push!(Vall, V); append!(tall, target); append!(t2all, target2)
    end
    V = reduce(vcat, Vall)
    r, _ = rank_modp!(copy(V)); rt, _ = rank_modp!(hcat(V, tall)); rc, _ = rank_modp!(hcat(V, t2all))
    @printf("   all sectors jointly: rank %d; supergravity amplitude %s; with Chern-Simons coefficient %s: %s\n", r,
            rt == r ? "IN the space" : "NOT in the space", string(control), rc == r ? "in" : "not in"); flush(stdout)
    res["joint"] = (r, rt == r, rc == r)
    return res
end

function main_closed()
    n = length(ARGS) >= 1 && !startswith(ARGS[1], "--") ? parse(Int, ARGS[1]) : 5; seed = 1
    for (i, a) in enumerate(ARGS)
        a == "--seed" && (seed = parse(Int, ARGS[i+1]))
    end
    run_closed(n; seed = seed)
end
abspath(PROGRAM_FILE) == @__FILE__() && main_closed()
