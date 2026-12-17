# Regression script for code/susy: ten-dimensional super-Yang-Mills amplitudes with gluinos (SYM.jl) and the
# double copy against the eleven-dimensional two-derivative engine (doublecopy.jl).  Exact modulo a prime.
#   julia test_susy.jl
const TESTING = true
include("doublecopy.jl")
const T0 = time(); const RES = Tuple{String,Bool}[]
claim(name, ok, info = "") = (push!(RES, (name, ok)); @printf("%-4s %s  %s\n", ok ? "PASS" : "FAIL", name, info); flush(stdout))

function sym_point(rng, kinds)
    n = length(kinds)
    ks = [Fp.(k[1:10]) for k in random_kinematics(rng, n, 11; dk = 10)]
    legs = Any[]
    for (i, c) in enumerate(kinds)
        k = ks[i]; q = rvec(rng, 10)
        if c == 'b'
            v = rvec(rng, 10); push!(legs, (:b, v .- (mdot(v, k) / mdot(q, k)) .* q))
        else
            push!(legs, (:f, weyl(slash(k, rvec(rng, 32)), +1)))
        end
    end
    return ks, legs
end

# S1: Clifford algebra
let
    e(i) = (v = zeros(Int, 32); v[i] = 1; v)
    G = [hcat([gam(m, e(i)) for i in 1:32]...) for m in 1:10]
    ok = all((G[a] * G[b] + G[b] * G[a]) == 2 * (a == b ? (a == 1 ? -1 : 1) : 0) * one(G[1]) for a in 1:10, b in 1:10)
    ok &= all((G[1] * G[m]) == (G[1] * G[m])' for m in 1:10)
    G11 = reduce(*, G); ok &= G11 * G11 == one(G11) && G11 == hcat([gam11(e(i)) for i in 1:32]...)
    claim("S1 Clifford algebra, C Gamma^m symmetric, Gamma_11^2 = 1", ok)
end

# S2, S3: gauge invariance; independence of the leg taken off (cyclicity); decoupling of a leg
let rng = MersenneTwister(11)
    okg = true; okc = true; okd = true; nz = 0; ng = 0
    for kinds in ("bbbb", "ffbb", "bfbf", "fbbf", "ffff", "bbbbb", "ffbbb", "fffbf", "bfbbf", "ffffbb", "bfbbfb")
        ks, legs = sym_point(rng, kinds); n = length(kinds)
        a0 = amp(ks, legs, collect(1:n)); nz += !iszero(a0)
        for r in 1:n-1
            okc &= amp(ks, legs, [mod1(i + r, n) for i in 1:n]) == a0
        end
        for i in 1:n
            kinds[i] == 'b' || continue
            l2 = copy(legs); l2[i] = (:b, ks[i]); okg &= iszero(amp(ks, l2, collect(1:n))); ng += 1
        end
        okd &= iszero(sum(amp(ks, legs, vcat(collect(2:p), 1, collect(p+1:n))) for p in 1:n-1))
    end
    claim("S2 gauge invariance of the amplitudes with gluinos, 4 to 6 points", okg && nz == 11, "($ng pure-gauge legs, $nz amplitudes non-zero)")
    claim("S3a the amplitude does not depend on the leg taken off (gluon or gluino)", okc)
    claim("S3b decoupling identity, with a gluon or a gluino as the decoupled leg", okd)
end

"the two sums of the supersymmetry Ward identity: gluino -> gluon (eps = eta C Gamma u), gluon -> gluino (u = kslash epsslash eta)"
function ward(rng, kinds; beta = 1)
    ks, legs = sym_point(rng, kinds); n = length(kinds)
    eta = weyl(rvec(rng, 32), +1)
    Tf = zero(Fp); Tb = zero(Fp)
    for i in 1:n
        sg = isodd(count(==('f'), kinds[1:i-1])) ? -1 : 1
        l2 = copy(legs)
        if kinds[i] == 'f'
            l2[i] = (:b, cbil(eta, legs[i][2])); Tf += sg * amp(ks, l2, collect(1:n); beta = beta)
        else
            l2[i] = (:f, slash(ks[i], slash(legs[i][2], eta))); Tb += sg * amp(ks, l2, collect(1:n); beta = beta)
        end
    end
    return Tf, Tb
end
let rng = MersenneTwister(12)
    ok = true; nz = 0
    for kinds in ("fbbb", "bfbb", "bbbf", "fffb", "fbff", "fbbbb", "ffbfb", "bbfbb", "fffff", "fbbbbb", "bffbfb")
        Tf, Tb = ward(rng, kinds); ok &= Tf == Tb; nz += !iszero(Tb)
    end
    claim("S4 supersymmetry Ward identity of the Yang-Mills amplitudes, 4 to 6 points", ok && nz == 10, "($nz of 11 non-trivial)")
    Tf, Tb = ward(MersenneTwister(13), "ffbfb"; beta = 2)
    claim("K1 control: the Ward identity fails when the gluino current in the Yang-Mills equation is doubled", Tf != Tb && !iszero(Tb))
end

# S5: double copy = eleven-dimensional supergravity on the ten-dimensional slice
let
    K = -1 // 32; okin = true; okval = true; vals = Dict{String,Any}()
    for kinds in ("NNNN", "NNRR", "RRNN", "NRNR", "RNNR", "RRRR")
        isin, x = run_sector(kinds; npts = 12, seed = 5); okin &= isin; vals[kinds] = x
        for (m, v) in x                         # expected: K = -1/32, cB = -1, c2 = c4 = 1/8 (or both -1/8)
            okval &= v == (-1)^m[1] * (1 // 8)^(m[2] + m[3]) / K
        end
    end
    claim("S5a double copy s12 A(1234) A(1243) lies in the span of the supergravity amplitudes, all six sectors", okin)
    claim("S5b the coefficients factorize: K = -1/32, cB = -1, c2 c4 = c2^2 = c4^2 = 1/64", okval && length(vals["NNRR"]) == 7 && length(vals["RRRR"]) == 4)
    in2, _ = run_sector("NNRR"; npts = 12, seed = 5, cscoef = 2); in2r, _ = run_sector("RRRR"; npts = 12, seed = 5, cscoef = 2)
    in0, _ = run_sector("NNRR"; npts = 12, seed = 5, cscoef = 0); in0r, _ = run_sector("RRRR"; npts = 12, seed = 5, cscoef = 0)
    claim("K2 control: with the Chern-Simons coefficient 2 or 0 the double copy is outside the span (NNRR and RRRR)", !in2 && !in2r && !in0 && !in0r)
    inm, xm = run_sector("NNRR"; npts = 12, seed = 5, cscoef = -1); inmr, xr = run_sector("RRRR"; npts = 12, seed = 5, cscoef = -1)
    claim("S5c with the Chern-Simons coefficient -1 it is in the span with cB -> -cB, c2 c4 -> -c2 c4", inm && inmr &&
          xm[(1, 0, 2)] == -1 // 2 && xm[(1, 1, 1)] == 1 // 2 && xr[(0, 1, 3)] == 1 // 128 && xr[(0, 0, 4)] == -1 // 128)
end

# S6: five points, K5 [s12 s34 A(12345) At(21435) + s13 s24 A(13245) At(31425)], same cB, c2, c4
let
    K5 = 1 // 128; okin = true; okval = true; nm = 0
    for kinds in ("NNNNN", "NNNRR", "NRRRR")
        isin, x = run_sector(kinds; npts = 14, seed = 6); okin &= isin; nm += length(x)
        for (m, v) in x
            okval &= v == (-1)^m[1] * (1 // 8)^(m[2] + m[3]) / K5
        end
    end
    claim("S6a five points: the double copy lies in the span of the supergravity amplitudes (NS^5, NS^3 RR^2, NS RR^4)", okin)
    claim("S6b five points: the coefficients factorize with the four-point cB, c2, c4 and K5 = 1/128", okval && nm == 21, "($nm coefficients)")
    in2, _ = run_sector("NNNRR"; npts = 14, seed = 6, cscoef = 2); in0, _ = run_sector("NRRRR"; npts = 14, seed = 6, cscoef = 0)
    claim("K3 control: at five points, outside the span with the Chern-Simons coefficient 2 (NS^3 RR^2) or 0 (NS RR^4)", !in2 && !in0)
end

# I1-I4: the space of supersymmetric invariants of one copy (Invariants.jl), four and five points
include("Invariants.jl")
using .Invariants
function invariant_checks(n::Int, seed::Int)
    rng = MersenneTwister(seed)
    ks = [Fp.(k[1:10]) for k in random_kinematics(rng, n, 11; dk = 10)]
    rv(m) = Invariants.rvec(rng, m)
    E = build_engine(rng, ks, +1; ninv = n == 4 ? 6 : 20)
    l = E.legs[1]; e1 = weyl(rv(32), 1); e2 = weyl(rv(32), 1)
    A = qleg(l, e1) * qleg(l, e2) + qleg(l, e2) * qleg(l, e1); B = SYM.cdot(e1, slash(l.k, e2))
    alg = all(A[i, j] == (i == j ? 2 * B : zero(Fp)) for i in 1:16, j in 1:16) && !iszero(B)
    function rstate(i, kind)
        k = ks[i]
        kind == 'b' || return (:f, weyl(slash(k, rv(32)), +1))
        q = rv(10); v = rv(10); return (:b, v .- (mdot(v, k) / mdot(q, k)) .* q)
    end
    function states_of(kinds, m)
        phys = [[rstate(i, kinds[i]) for i in 1:n] for _ in 1:m]
        return phys, [[coords(E.legs[i], p[i]) for i in 1:n] for p in phys]
    end
    ranks = Int[]; trees = true; control = false
    for (par, kl) in ((0, n == 4 ? ["bbbb", "ffbb", "bfbf", "ffff"] : ["bbbbb", "ffbbb", "bfbfb", "bffff"]),
                      (1, n == 4 ? ["fbbb", "bfff"] : ["fbbbb", "bbfbb", "fffbb", "fffff"]))
        cs = Any[]; ph = Any[]
        for k in kl
            p, c = states_of(k, 6); append!(cs, c); append!(ph, p)
        end
        M = evaluate(E, cs); r, _ = rank_modp!(copy(M)); push!(ranks, r)
        par == 0 || continue
        for ord in (collect(1:n), vcat([1, 3, 2], collect(4:n)))
            a = Fp[amp(ks, p, ord) for p in ph]; ra, _ = rank_modp!(hcat(M, a)); trees &= ra == r && all(!iszero, a)
        end
        a = Fp[all(x -> x[1] == :b, p) ? prod(mdot(x[2], x[2]) for x in p) : zero(Fp) for p in ph]
        ra, _ = rank_modp!(hcat(M, a)); control = ra == r + 1
    end
    eta = weyl(rv(32), 1); _, cs = states_of(n == 4 ? "fbbb" : "fbfbf", 2); inv = true; nt = 0
    Qs = [qleg(E.legs[i], eta) for i in 1:n]
    for c in cs
        sts = Any[]; sg = Int[]
        for i in 1:n
            c2 = copy(c); c2[i] = Qs[i] * c[i]; push!(sts, c2)
            push!(sg, isodd(count(j -> any(!iszero, c[j][9:16]), 1:i-1)) ? -1 : 1)
        end
        M = evaluate(E, sts); nt += count(!iszero, M)
        inv &= all(iszero, sum(sg[i] .* M[i, :] for i in 1:n))
    end
    return alg, ranks, trees, control, inv && nt > 0
end
let
    a4, r4, t4, c4, i4 = invariant_checks(4, 21); a5, r5, t5, c5, i5 = invariant_checks(5, 22)
    claim("I1 supercharges on a leg: {Q_eta, Q_eta'} = 2 eta C kslash eta'", a4 && a5)
    claim("I2 number of invariants (bosonic, fermionic): (1, 0) at four points, (8, 8) at five", r4 == [1, 0] && r5 == [8, 8], "$r4 $r5")
    claim("I3 every constructed functional is annihilated by a random supercharge, exactly", i4 && i5)
    claim("I4 the Yang-Mills trees A(1,2,..), A(1,3,2,..) with gluons and gluinos lie in the span", t4 && t5)
    claim("K4 control: prod_i eps_i.eps_i on gluons is outside the span", c4 && c5)
end

# J1-J3: the closed-string space of supersymmetric amplitudes (closed.jl), four and five points
include("closed.jl")
let
    r4 = run_closed(4; seed = 31); r5 = run_closed(5; seed = 32)
    claim("J1 dimension of the space of supersymmetric closed amplitudes: 1 at four points, 5 at five", r4["dim"] == 1 && r5["dim"] == 5)
    claim("J2 the two-derivative amplitudes lie in it: NS and Ramond-Ramond sectors separately and jointly, n = 4, 5",
          all(r[k][2] for r in (r4, r5) for k in keys(r) if k != "dim") && r5["joint"][1] == 5)
    claim("K5 control: with the Chern-Simons coefficient 2 the Ramond-Ramond sectors and the joint test fail",
          !r4["NNRR"][3] && !r4["RRRR"][3] && !r5["NNNRR"][3] && !r5["NRRRR"][3] && !r4["joint"][3] && !r5["joint"][3])
end

# J4: the exact matrix-product evaluation (evaluate_fast, matmul_modp on 16-bit halves) equals the direct one, five points
let rng = MersenneTwister(33)
    ks = [Fp.(k[1:10]) for k in random_kinematics(rng, 5, 11; dk = 10)]
    E = build_engine(rng, ks, +1; ninv = 20)
    sts = [[coords(E.legs[i], s) for (i, s) in enumerate(copy_state(rng, ks, p, +1))] for p in ("bbbbb", "ffbbb", "bfbfb", "fbbbf")]
    A = evaluate(E, sts); ph = halves(E.phi)
    claim("J4 evaluation of the invariants by exact Float64 matrix products equals the direct sum (four states, five points)", evaluate_fast(E, sts; ph = ph) == A && any(!iszero, A))
    claim("K6 control: with the low halves of the functionals shifted by one the values differ", evaluate_fast(E, sts; ph = (ph[1], ph[2] .+ 1.0)) != A)
end

# J5: the closed space built for six points (closed6.jl: fast evaluation, Lie closure, weights) equals closed.jl at five points
include("closed6.jl")
let
    d0, d1, r0, r1, r01, alg, fast = compare_closed(5; seed = 34)
    claim("J5 closed6.jl at five points: dimension 5, the same span as closed.jl on NS and Ramond-Ramond product states, algebra check; evaluate_closed_fast equal", d0 == d1 == 5 && r0 == r1 == r01 == 5 && alg === true && fast)
    SIGMA[] = -1
    rng = MersenneTwister(35); ks = [Fp.(k[1:10]) for k in random_kinematics(rng, 5, 11; dk = 10)]
    bad = closed_space6(rng, ks; verbose = false, algebra_only = true)[2]["algebra"]
    SIGMA[] = 1
    claim("K7 control: with the other sign of the commutators the rebuilt generator differs from its evaluation", bad === false)
end

np = count(r -> r[2], RES)
@printf("\n%d claims: %d PASS, %d FAIL   (%.0f s)\n", length(RES), np, length(RES) - np, time() - T0)
exit(np == length(RES) ? 0 : 1)
