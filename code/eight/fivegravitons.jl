# fivegravitons.jl -- five gravitons: the amplitude of  t8 t8 R^4 + c E  on the classical solution against the space of
# supersymmetric amplitudes of ../susy (ten-dimensional slice of momenta, one kinematic point).  E is the sum over
# permutations of the generalized Kronecker delta (euler_data.jl), so that -(1/4!) eps11 eps11 R^4 = E/4 in our signature.
# No term with five fields exists in this sector, hence c is determined.
# With states of four gravitons and one B-field (C_{mn 11}), where only C ^ X8 contributes, the relative coefficient of
# E and C ^ X8 is determined.
#   julia fivegravitons.jl [--seed S] [--states N] [--bstates N]
#   julia fivegravitons.jl --circle [--two] [--ystates N] ...     one graviton polarized along the eleventh direction
const TESTING = true
include(joinpath(@__DIR__, "../susy/closed.jl")); include(joinpath(@__DIR__, "Eight.jl")); include(joinpath(@__DIR__, "euler_data.jl"))
using .Eight

"null polarization vector transverse to k (ten dimensions)"
function null_pol(rng, k)
    while true
        q = rvec(rng, 10); iszero(mdot(q, k)) && continue                 # q.k = 0 happens with small random entries
        tr(v) = v .- (mdot(v, k) / mdot(q, k)) .* q
        a = tr(rvec(rng, 10)); b = tr(rvec(rng, 10))
        aa = mdot(a, a); ab = mdot(a, b); bb = mdot(b, b)                   # (a + x b)^2 = 0
        r = sqrt_modp(ab * ab - aa * bb)
        r === nothing || return a .+ ((-ab + r) / bb) .* b
    end
end

"transverse polarization vector (ten dimensions)"
function trans_pol(rng, k)
    q = rvec(rng, 10)
    while iszero(mdot(q, k)); q = rvec(rng, 10); end                       # q.k = 0 happens with small random entries
    v = rvec(rng, 10)
    return v .- (mdot(v, k) / mdot(q, k)) .* q
end

"""
At one kinematic point: `nst` states of five gravitons and `nb` states of four gravitons and one B-field (C_{mn 11}).
Columns: the closed space; t8 t8 R^4 and E (graviton rows only: they vanish with a single three-form); C ^ X8 (B rows).
A product state (eps, eps) is the graviton e = eps eps, and (eps, epst) - (epst, eps) is C = cB eps ^ epst ^ e11, cB = -1.
"""
function run_five(; seed::Int = 1, nst::Int = 8, nb::Int = 0, n::Int = 5)
    rng = MersenneTwister(seed); t0 = time()
    ks11 = [Fp.(k) for k in random_kinematics(rng, n, 11; dk = 10)]; ks = [k[1:10] for k in ks11]
    S, _ = closed_space(rng, ks)
    @printf("n = %d, seed %d: closed space of dimension %d   (%.0f s)\n", n, seed, length(S.C), time() - t0); flush(stdout)
    t8 = t8t8_monomials(); eu = [(Fp(c), f) for (c, f) in EULER]; z = zero(Fp); e11 = vcat(zeros(Fp, 10), one(Fp))
    lefts = Any[]; a8 = Fp[]; aE = Fp[]; gauge = Bool[]; half = Fp(1) / Fp(2)
    for s in 1:nst
        eps = [null_pol(rng, ks[i]) for i in 1:n]
        push!(lefts, Any[(:b, e) for e in eps])
        pt = point_from("h"^n, ks11, [[vcat(e, z), vcat(e, z)] for e in eps]); st = classical(pt)
        push!(a8, half^n * amplitude8(pt, st, t8)); push!(aE, half^n * amplitude8(pt, st, eu))
        if s == 1
            pg = gauge_leg(pt, 1); push!(gauge, iszero(amplitude8(pg, classical(pg), eu)))
        end
        @printf("   graviton state %d done   (%.0f s)\n", s, time() - t0); flush(stdout)
    end
    V = evaluate_closed(S, lefts, lefts)
    L1 = Any[]; R1 = Any[]; L2 = Any[]; R2 = Any[]; aX4 = Fp[]; aX22 = Fp[]; zeroB = true
    for s in 1:nb
        j = rand(rng, 1:n); eps = [null_pol(rng, ks[i]) for i in 1:n]; a = trans_pol(rng, ks[j]); b = trans_pol(rng, ks[j])
        l = Any[(:b, e) for e in eps]; r = copy(l); l2 = copy(l); r2 = copy(l)
        l[j] = (:b, a); r[j] = (:b, b); l2[j] = (:b, b); r2[j] = (:b, a)
        push!(L1, l); push!(R1, r); push!(L2, l2); push!(R2, r2)
        kinds = join(i == j ? 'C' : 'h' for i in 1:n)
        pt = point_from(kinds, ks11, [i == j ? [vcat(a, z), vcat(b, z), e11] : [vcat(eps[i], z), vcat(eps[i], z)] for i in 1:n])
        x4, x22 = x8_amplitude(pt); w = -half^(n - 1); push!(aX4, w * x4); push!(aX22, w * x22)
        s == 1 && (zeroB = iszero(amplitude8(pt, classical(pt), eu[1:2])))
    end
    if nb > 0
        V = vcat(V, evaluate_closed(S, L1, R1) .- evaluate_closed(S, L2, R2))
        @printf("   %d states with one B-field done   (%.0f s)\n", nb, time() - t0); flush(stdout)
    end
    pad(g) = vcat(g, zeros(Fp, nb)); padb(x) = vcat(zeros(Fp, nst), x)
    rk(M) = rank_modp!(copy(M))[1]
    c8 = pad(a8); cE = pad(aE); cX = padb(aX4 .- aX22 ./ Fp(4)); cX4 = padb(aX4); cX22 = padb(aX22)
    r = rk(V); res = Dict{String,Any}("dim" => length(S.C), "rank" => r, "gauge" => gauge[1], "nonzero" => any(!iszero, aE))
    @printf("   rank of the space on %d + %d states: %d;  with t8t8R^4: %d;  with E: %d;  with both: %d\n", nst, nb, r, rk(hcat(V, c8)), rk(hcat(V, cE)), rk(hcat(V, c8, cE)))
    res["t8in"] = rk(hcat(V, c8)) == r; res["Ein"] = rk(hcat(V, cE)) == r
    res["c0"] = nothing
    if rk(hcat(V, c8)) == r + 1 && rk(hcat(V, c8, cE)) == r + 1
        K = kernel_modp(hcat(V, c8, cE)); res["c0"] = rational_reconstruct(K[end, 1] / K[end-1, 1])
        println("   supersymmetric combination without C:  t8t8R^4 + c0 E,  c0 = ", res["c0"])
    end
    if nb > 0
        rX = rk(hcat(V, cX)); rEX = rk(hcat(V, cE, cX)); r3 = rk(hcat(V, cE, cX4, cX22))
        @printf("   with C^X8: %d;  with E and C^X8: %d;  with E, C tr R^4 and C (tr R^2)^2 separately: %d;  operators without C on one-B states vanish: %s\n", rX, rEX, r3, zeroB)
        res["Xin"] = rX == r; res["x"] = nothing; res["x22"] = nothing
        if rX == r + 1 && rEX == r + 1
            K = kernel_modp(hcat(V, cE, cX)); res["x"] = rational_reconstruct(K[end, 1] / K[end-1, 1])
            println("   supersymmetric combination:  E + x eps11 C [tr R^4 - (tr R^2)^2/4],  x = ", res["x"])
        end
        if r3 == r + 2
            K = kernel_modp(hcat(V, cE, cX4, cX22)); res["x22"] = (rational_reconstruct(K[end-1, 1] / K[end-2, 1]), rational_reconstruct(K[end, 1] / K[end-2, 1]))
            println("   with the two traces free:  E + x4 eps11 C tr R^4 + x22 eps11 C (tr R^2)^2,  (x4, x22) = ", res["x22"])
        end
    end
    return res
end

"orthogonal basis (not normalized) of the vectors transverse to k and q, ten dimensions"
function transverse_basis(rng, k)
    q = rvec(rng, 10); ws = Vector{Vector{Fp}}()
    while iszero(mdot(q, k)); q = rvec(rng, 10); end                           # q.k = 0 happens with small random entries
    while length(ws) < 8
        v = rvec(rng, 10)
        v = v .- (mdot(v, k) / mdot(q, k)) .* q                                  # v.k = 0
        v = v .- ((mdot(v, q) - mdot(q, q) * mdot(v, k) / mdot(q, k)) / mdot(q, k)) .* k   # v.q = 0 (k.k = 0)
        for w in ws
            v = v .- (mdot(v, w) / mdot(w, w)) .* w
        end
        iszero(mdot(v, v)) || push!(ws, v)
    end
    return ws
end

"""
States with one graviton polarized along the eleventh direction, e = a a - (a.a) y y (a transverse in ten dimensions,
the other four legs null gravitons).  In ten dimensions this is the NS state (a, a) plus gamma (a.a) times the trace
state T = sum_i (w_i, w_i)/w_i^2.  `gamma` = -1/2 from `run_gamma`, `run_gamma_rr` (four points, two derivatives).  With `eight = true` the
eight-derivative amplitudes of t8 t8 R^4 and E are then tested against the space with that gamma, together with
`nst` five-graviton states and `nb` one-B states for C ^ X8.
"""
function run_circle(; seed::Int = 1, nst::Int = 4, nb::Int = 6, ny::Int = 7, eight::Bool = true, n::Int = 5, gamma = -1 // 2, controls = [1 // 4])
    rng = MersenneTwister(seed); t0 = time(); z = zero(Fp); half = Fp(1) / Fp(2)
    ks11 = [Fp.(k) for k in random_kinematics(rng, n, 11; dk = 10)]; ks = [k[1:10] for k in ks11]
    S, _ = closed_space(rng, ks); nc = length(S.C)
    @printf("n = %d, seed %d: closed space of dimension %d   (%.0f s)\n", n, seed, nc, time() - t0); flush(stdout)
    t8 = t8t8_monomials(); eu = [(Fp(c), f) for (c, f) in EULER]; e11 = vcat(zeros(Fp, 10), one(Fp))
    emat(v, w) = Fp[(v[a] * w[b] + w[a] * v[b]) * half for a in 1:11, b in 1:11]; c0 = zeros(Fp, 11, 11, 11)
    VA = Matrix{Fp}[]; VT = Matrix{Fp}[]; m2 = Fp[]; a8 = Fp[]; aE = Fp[]; aX = Fp[]
    for s in 1:nst                                                             # five gravitons
        eps = [vcat(null_pol(rng, ks[i]), z) for i in 1:n]; l = Any[(:b, e[1:10]) for e in eps]
        push!(VA, evaluate_closed(S, [l], [l])); push!(VT, zeros(Fp, 1, nc))
        push!(m2, amplitude(ks11, [emat(e, e) for e in eps], [c0 for _ in 1:n])[1])
        if eight
            pt = point_from("h"^n, ks11, [[e, e] for e in eps]); st = classical(pt)
            push!(a8, half^n * amplitude8(pt, st, t8)); push!(aE, half^n * amplitude8(pt, st, eu)); push!(aX, z)
        end
    end
    for s in 1:nb                                                              # four gravitons and one B-field
        j = rand(rng, 1:n); eps = [vcat(null_pol(rng, ks[i]), z) for i in 1:n]; a = vcat(trans_pol(rng, ks[j]), z); b = vcat(trans_pol(rng, ks[j]), z)
        l = Any[(:b, e[1:10]) for e in eps]; l1 = copy(l); r1 = copy(l); l1[j] = (:b, a[1:10]); r1[j] = (:b, b[1:10])
        push!(VA, evaluate_closed(S, [l1], [r1]) .- evaluate_closed(S, [r1], [l1])); push!(VT, zeros(Fp, 1, nc))
        pt = point_from(join(i == j ? 'C' : 'h' for i in 1:n), ks11, [i == j ? [a, b, e11] : [eps[i], eps[i]] for i in 1:n])
        es = [i == j ? zeros(Fp, 11, 11) : emat(eps[i], eps[i]) for i in 1:n]; cs = [i == j ? -pt.cs[i] : c0 for i in 1:n]
        push!(m2, amplitude(ks11, es, cs)[1])
        if eight
            x4, x22 = x8_amplitude(pt); push!(aX, -half^(n - 1) * (x4 - x22 / Fp(4))); push!(a8, z); push!(aE, z)
        end
    end
    @printf("   %d + %d states without the eleventh direction done   (%.0f s)\n", nst, nb, time() - t0); flush(stdout)
    for s in 1:ny                                                              # one graviton along the eleventh direction
        j = rand(rng, 1:n); eps = [vcat(null_pol(rng, ks[i]), z) for i in 1:n]
        a = trans_pol(rng, ks[j]); sq = sqrt_modp(-mdot(a, a))
        while sq === nothing
            a = trans_pol(rng, ks[j]); sq = sqrt_modp(-mdot(a, a))
        end
        a2 = mdot(a, a); l = Any[(:b, e[1:10]) for e in eps]; la = copy(l); la[j] = (:b, a)
        push!(VA, evaluate_closed(S, [la], [la]))
        T = zeros(Fp, 1, nc)
        for w in transverse_basis(rng, ks[j])
            lw = copy(l); lw[j] = (:b, w); T .+= evaluate_closed(S, [lw], [lw]) ./ mdot(w, w)
        end
        push!(VT, a2 .* T)
        ey = emat(vcat(a, z), vcat(a, z)) .- a2 .* emat(e11, e11)
        push!(m2, amplitude(ks11, [i == j ? ey : emat(eps[i], eps[i]) for i in 1:n], [c0 for _ in 1:n])[1])
        if eight
            x8 = z; xE = z
            for sg in (1, -1)
                nn = vcat(a, sg * sq); pols = [i == j ? [nn, nn] : [eps[i], eps[i]] for i in 1:n]
                pt = point_from("h"^n, ks11, pols); st = classical(pt)
                x8 += amplitude8(pt, st, t8); xE += amplitude8(pt, st, eu)
            end
            push!(a8, half^(n + 1) * x8); push!(aE, half^(n + 1) * xE); push!(aX, z)
        end
        @printf("   state %d with the eleventh direction done   (%.0f s)\n", s, time() - t0); flush(stdout)
    end
    A = reduce(vcat, VA); T = reduce(vcat, VT); rk(M) = rank_modp!(copy(M))[1]; res = Dict{String,Any}()
    # two-derivative amplitude: alpha, beta free
    M = hcat(A, T); r = rk(M); rt = rk(hcat(M, m2)); res["two_in"] = rt == r; res["gamma"] = nothing
    @printf("   two derivatives: rank of [(a,a) | trace] columns %d on %d states; amplitude %s\n", r, length(m2), rt == r ? "IN the span" : "NOT in the span")
    res["two_any"] = rt == r
    for g in vcat(gamma, controls)
        V = A .+ Fp(g) .* T; r = rk(V); d = Dict{String,Any}("two" => rk(hcat(V, m2)) == r, "rank" => r)
        if eight
            d["alone"] = (rk(hcat(V, a8)) == r, rk(hcat(V, aE)) == r, rk(hcat(V, aX)) == r)
            d["r2"] = rk(hcat(V, a8, aE)) - r; d["r3"] = rk(hcat(V, a8, aE, aX)) - r; d["sol"] = nothing
            @printf("   gamma = %s: rank of the space %d;  t8t8R^4, E, X alone in the space: %s;  rank added by t8t8R^4 and E: %d;  by all three: %d\n",
                    string(g), r, string(d["alone"]), d["r2"], d["r3"])
            if d["r3"] == 2
                K = kernel_modp(hcat(V, a8, aE, aX)); d["sol"] = (rational_reconstruct(K[end-1, 1] / K[end-2, 1]), rational_reconstruct(K[end, 1] / K[end-2, 1]))
                println("      unique supersymmetric combination  t8t8R^4 + c E + x X:  (c, x) = ", d["sol"])
            elseif d["r3"] == 3
                println("      no supersymmetric combination")
            end
        end
        res[string(g)] = d
    end
    return res
end

"""
The constant gamma of the dictionary  e = a a - (a.a) y y  <->  (a, a) + gamma (a.a) T,  from the two-derivative
four-point amplitude with two such legs (a single one does not see gamma: one dilaton does not couple at two
derivatives).  Returns the rationals p/q (|p|, q <= 16) that solve the quadratic condition, state by state.
"""
function run_gamma(; seed::Int = 1, nst::Int = 3, n::Int = 4)
    rng = MersenneTwister(seed); z = zero(Fp); half = Fp(1) / Fp(2)
    ks11 = [Fp.(k) for k in random_kinematics(rng, n, 11; dk = 10)]; ks = [k[1:10] for k in ks11]
    S, _ = closed_space(rng, ks); length(S.C) == 1 || error("four points: one invariant expected")
    e11 = vcat(zeros(Fp, 10), one(Fp)); emat(v, w) = Fp[(v[a] * w[b] + w[a] * v[b]) * half for a in 1:11, b in 1:11]; c0 = zeros(Fp, 11, 11, 11)
    ev(l) = evaluate_closed(S, [l], [l])[1, 1]
    eps = [null_pol(rng, ks[i]) for i in 1:n]; l = Any[(:b, e) for e in eps]
    alpha = amplitude(ks11, [emat(vcat(e, z), vcat(e, z)) for e in eps], [c0 for _ in 1:n])[1] / ev(l)
    cand = sort(unique([p // q for p in -16:16, q in 1:16]); by = x -> (denominator(x), abs(numerator(x)))); out = Any[]
    for s in 1:nst
        eps = [null_pol(rng, ks[i]) for i in 1:n]; l = Any[(:b, e) for e in eps]
        a = trans_pol(rng, ks[1]); b = trans_pol(rng, ks[2]); a2 = mdot(a, a); b2 = mdot(b, b)
        w1 = transverse_basis(rng, ks[1]); w2 = transverse_basis(rng, ks[2])
        st(x, y) = (m = copy(l); m[1] = (:b, x); m[2] = (:b, y); m)
        q0 = ev(st(a, b)); q1 = b2 * sum(ev(st(a, w)) / mdot(w, w) for w in w2) + a2 * sum(ev(st(w, b)) / mdot(w, w) for w in w1)
        q2 = a2 * b2 * sum(ev(st(w, v)) / (mdot(w, w) * mdot(v, v)) for w in w1, v in w2)
        es = [emat(vcat(e, z), vcat(e, z)) for e in eps]
        es[1] = emat(vcat(a, z), vcat(a, z)) .- a2 .* emat(e11, e11); es[2] = emat(vcat(b, z), vcat(b, z)) .- b2 .* emat(e11, e11)
        M = amplitude(ks11, es, [c0 for _ in 1:n])[1]
        push!(out, [g for g in cand if alpha * (q0 + Fp(g) * q1 + Fp(g) * Fp(g) * q2) == M])
        println("   state ", s, ": gamma in ", out[end], "   (amplitude non-zero: ", !iszero(M), ", gamma-dependent: ", !iszero(q1) || !iszero(q2), ")"); flush(stdout)
    end
    return out
end

"""
The same constant from a four-point amplitude that is linear in it: one leg e = a a - (a.a) y y, one graviton, two
Ramond-Ramond states (the dilaton couples linearly to the Ramond-Ramond kinetic terms), which also fixes the sign that
the quadratic condition of `run_gamma` leaves open.
"""
function run_gamma_rr(; seed::Int = 1, nst::Int = 3)
    n = 4; rng = MersenneTwister(seed); z = zero(Fp); half = Fp(1) / Fp(2)
    ks11 = [Fp.(k) for k in random_kinematics(rng, n, 11; dk = 10)]; ks = [k[1:10] for k in ks11]
    S, _ = closed_space(rng, ks)
    e11 = vcat(zeros(Fp, 10), one(Fp)); emat(v, w) = Fp[(v[a] * w[b] + w[a] * v[b]) * half for a in 1:11, b in 1:11]
    c0 = zeros(Fp, 11, 11, 11); e0 = zeros(Fp, 11, 11); ns(e) = [((0, 0, 0), e, c0), ((0, 0, 0), e0, c0)]; out = Any[]
    for s in 1:nst
        L = Any[nothing, nothing]; R = Any[nothing, nothing]; comps = Any[nothing, nothing]
        for i in 3:4
            l, r, c = make_leg(rng, ks[i], 'R'); push!(L, l); push!(R, r); push!(comps, c)
        end
        e1 = null_pol(rng, ks[1]); e2 = null_pol(rng, ks[2]); a = trans_pol(rng, ks[1]); a2 = mdot(a, a)
        ev(x) = (L[1] = (:b, x); R[1] = (:b, x); L[2] = (:b, e2); R[2] = (:b, e2); evaluate_closed(S, [copy(L)], [copy(R)])[1, 1])
        comps[2] = ns(emat(vcat(e2, z), vcat(e2, z)))
        comps[1] = ns(emat(vcat(e1, z), vcat(e1, z))); alpha = sugra_product(ks11, comps) / ev(e1)
        comps[1] = ns(emat(vcat(a, z), vcat(a, z)) .- a2 .* emat(e11, e11)); M = sugra_product(ks11, comps)
        vT = sum(ev(w) / mdot(w, w) for w in transverse_basis(rng, ks[1]))
        push!(out, rational_reconstruct((M / alpha - ev(a)) / (a2 * vT)))
        println("   state ", s, ": gamma = ", out[end]); flush(stdout)
    end
    return out
end

if abspath(PROGRAM_FILE) == @__FILE__
    arg(name, d) = (i = findfirst(==(name), ARGS); i === nothing ? d : parse(Int, ARGS[i+1]))
    if "--gamma" in ARGS
        run_gamma(; seed = arg("--seed", 1)); run_gamma_rr(; seed = arg("--seed", 1))
    elseif "--circle" in ARGS
        run_circle(; seed = arg("--seed", 1), nst = arg("--states", 4), nb = arg("--bstates", 6), ny = arg("--ystates", 7), eight = !("--two" in ARGS))
    else
        run_five(; seed = arg("--seed", 1), nst = arg("--states", 8), nb = arg("--bstates", 8))
    end
end
