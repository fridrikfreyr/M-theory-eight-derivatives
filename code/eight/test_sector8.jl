# test_sector8.jl -- regression script of sector_engine.jl and sector8.jl (G^8 by weight sectors at eight points).
#   W1  eight points, point 1: the supercharge algebra and the vacuum counts of both copies (checked in build_copy),
#       the numbers of per-copy functionals of six sectors equal the characters (control: the characters of seven legs)
#   W2  every functional of the sectors (8,0,0) and (6,2,2) is annihilated by the 16 weight supercharges (control: the
#       sign rule without its parity term)
#   W3  the restricted closed space of the sector (4,4,2) (not a full product) has the dimension D_mu = 118 of the
#       characters (control: without the root conditions of the roots with a third component, 136)
#   W4  FastVal = Contact.orbit_sum on two G^8 pivot orbits at a generic configuration (control: another configuration)
#   W5  the decomposable terms of leg_pol reproduce the 11d polarizations of an NS and an RR leg (control: c4 changed)
#   W7  seven points, end to end (sector (6,0,0), D = 1, point 1 of system7.jl): on five states with two RR legs
#       (four of them see (0,7,1): its orbit columns vanish on many NS states) the full amplitude
#       (known action through six fields + the seven-field operators as monomials x the coefficients of the basis
#       files) is annihilated by the sector conditions, through merge_states (controls: one coefficient of either
#       seven-field class + 1; the seven-field part left out)
#   W8  merge_states solves planted data (D = 1, 147 orbits): the planted coefficients come back (control: one changed
#       amplitude makes the system inconsistent)
# Run in the background: about 1.5 h on one core, about 5 GB (2026-12-09; README).
#   julia test_sector8.jl
include(joinpath(@__DIR__, "sector8.jl"))
include(joinpath(@__DIR__, "../susy/Characters.jl")); using .Characters
using Printf, Random
const NP = Ref(0); const NF = Ref(0); const T0 = time()
function claim(name, ok)
    ok ? (NP[] += 1) : (NF[] += 1)
    @printf("%s  %s   (%.0f s, maxrss %.2f GB)\n", ok ? "PASS" : "FAIL", name, time() - T0, Sys.maxrss() / 2^30); flush(stdout)
end
@printf("test_sector8: Julia %s, prime %d, threads %d\n", VERSION, PRIME, Threads.nthreads()); flush(stdout)

# ---------------------------------------------------------------------------------------------------------------------
# W1, W2: the engine at eight points
const ONLY = split(get(ENV, "ONLY", "W1,W2,W3,W4,W5,W6,W7,W8"), ",")    # a subset of the claims (development only)
run_(w) = w in ONLY
S8 = any(run_, ("W1", "W2", "W3", "W4", "W5", "W6")) ? sector_setup(1, 8, (8, 0, 0)) : nothing
G7 = Characters.so(7)
chdim(n, mu) = (Mp = Characters.m_char(G7, n, 1); Mm = Characters.m_char(G7, n, -1); (get(Mp, mu, 0) + get(Mm, mu, 0)) ÷ 2)
mus = [(8, 0, 0), (4, 4, 4), (6, 2, 2), (4, 4, 2), (6, 2, 0), (4, 4, 0)]
run_("W1") && let cnt = [(length(sector_pairs(S8.CL, mu)), length(sector_pairs(S8.CR, .-mu))) for mu in mus]
@printf("   per-copy functionals %s; characters %s\n", string(cnt), string([chdim(8, mu) for mu in mus]))
claim("W1 eight points: supercharge algebra, 256 + 256 vacua per copy, sector sizes = characters (control: seven legs differ)",
      all(c[1] == c[2] == chdim(8, mu) for (c, mu) in zip(cnt, mus)) && any(c[1] != chdim(7, mu) for (c, mu) in zip(cnt, mus)))
end

"Q_eta on a basis product state: list of (coefficient, indices)"
function qstate(pt, s, eta, js)
    out = Tuple{Fp,Vector{Int}}[]; sgn = 1
    for i in 1:pt.n
        Q = qlegw(pt, s, i, eta)
        for j2 in 1:16
            c = Q[j2, js[i]]; iszero(c) && continue
            nj = copy(js); nj[i] = j2; push!(out, (Fp(sgn) * c, nj))
        end
        isodd(pt.par[s][i][js[i]]) && (sgn = -sgn)
    end
    return out
end
function rand_state(rng, pt, s, w)
    n = pt.n
    for _ in 1:100000
        js = rand(rng, 1:16, n - 1); rem = w .- reduce(.+, [pt.wt[s][i][js[i]] for i in 1:n-1])
        c = findall(j -> pt.wt[s][n][j] == rem, 1:16); isempty(c) && continue
        return vcat(js, rand(rng, c))
    end
    error("no state")
end
"values of the sector functionals on Q_eta z, with the full sign rule or without its parity term"
function qvar(C, p_, pt, s, eta, z; parity = true)
    tot = zeros(Fp, length(p_))
    for (c, js) in qstate(pt, s, eta, z)
        if parity
            tot .+= c .* copy_vals(C, p_, js)
        else
            dx = half_data(C.X, kidx(js[1:4])); dy = half_data(C.Y, kidx(js[5:end]))
            for I_ in 0:255
                wx, ax = dx[I_+1]; wy, by = dy[I_+1]; (isempty(ax) || isempty(by)) && continue
                k = count_ones(I_); sg = Fp(isodd(k + (k * (k - 1)) ÷ 2) ? -1 : 1)
                for (q, (pwx, a, pwy, b)) in enumerate(p_); (pwx == wx && pwy == wy) && (tot[q] += c * sg * ax[a] * by[b]); end
            end
        end
    end
    return tot
end
run_("W2") && let rng = MersenneTwister(5), C = S8.CL, pt = S8.pt, bad = 0, badc = 0
    qs = vcat(C.X.swt, [.-w for w in C.X.swt])   # weights of the 16 weight supercharges (q, then q')
    _, (v, vp, eL, eLp) = build_copy(MersenneTwister(101), pt, :L; verbose = false)
    for mu in [(8, 0, 0), (6, 2, 2)], (q, eta) in enumerate(vcat(eL, eLp))
        p_ = sector_pairs(C, mu); z = rand_state(rng, pt, :L, mu .- qs[q])
        bad += any(!iszero, qvar(C, p_, pt, :L, eta, z))
        mu == (6, 2, 2) && (badc += any(!iszero, qvar(C, p_, pt, :L, eta, z; parity = false)))
    end
    claim("W2 functionals of (8,0,0), (6,2,2) annihilated by the 16 weight supercharges: $bad of 32 non-zero (control without parity term: $badc of 16 non-zero)",
          bad == 0 && badc > 0)
end

# W3: restricted closed space of (4,4,2)
run_("W3") && let t = time()
    K, dL, dR = restricted_space(MersenneTwister(301), S8.CL, S8.CR, S8.pt, (4, 4, 2); verbose = false)
    Kc, _, _ = restricted_space(MersenneTwister(302), S8.CL, S8.CR, S8.pt, (4, 4, 2); verbose = false,
                                drop = [w for (w, _) in root_ops(S8.pt) if w[3] != 0])
    claim("W3 restricted closed space of (4,4,2): dimension $(size(K, 2)) of $dL x $dR, characters 118 (control without the roots with a third component: $(size(Kc, 2)))",
          size(K, 2) == 118 && size(Kc, 2) != 118)
end

# W4: FastVal against Contact.orbit_sum on G^8
run_("W4") && let g = g8_plans(S8.pt), rng = MersenneTwister(12), rv() = vcat(rvec(rng, 10), rvec(rng, 1))
    pd1 = pointdata(point_from("CCCCCCCC", S8.pt.ks11, [[rv(), rv(), rv()] for _ in 1:8]))
    pd2 = pointdata(point_from("CCCCCCCC", S8.pt.ks11, [[rv(), rv(), rv()] for _ in 1:8]))
    T = FastVal.fast_tables(pd1); qs = (1, 147)
    f = [FastVal.fast_orbit_sum(g.plans[q], T, g.grp; ide = g.ide) for q in qs]
    c1 = [Contact.orbit_sum(g.reps[q], pd1, g.grp) for q in qs]; c2 = [Contact.orbit_sum(g.reps[q], pd2, g.grp) for q in qs]
    claim("W4 FastVal = Contact.orbit_sum on G^8 pivot orbits 1 and 147 (control: another configuration differs)", f == c1 && f != c2)
end

# W5: decomposition of the leg polarizations
run_("W5") && let pt = S8.pt, ok = true, okc = true
    kinds, jL, jR, _, _ = sector_state(S8, 1)
    for i in (findfirst(==('N'), kinds), findfirst(==('R'), kinds))
        e, c, ht, ct = leg_pol(pt, i, jL[i], jR[i]); _, c2_, _, _ = leg_pol(pt, i, jL[i], jR[i]; c4 = Fp(1) / Fp(4))
        ed = zeros(Fp, 11, 11); cd = zeros(Fp, 11, 11, 11)
        for (cf, v) in ht; ed .+= cf .* Eight.leg_tensors('h', v)[1]; end
        for (cf, v) in ct; cd .+= cf .* Eight.leg_tensors('C', v)[2]; end
        ok &= ed == e && cd == c; kinds[i] == 'R' && (okc &= cd != c2_)
    end
    claim("W5 decomposable terms reproduce e and C of an NS and an RR leg (control: c4 doubled differs)", ok && okc)
end

S8 = nothing; GC.gc()

# W7: seven points end to end
run_("W7") && let S7 = sector_setup(1, 7, (6, 0, 0)), full = Any[], t = time()
    for I in 1:5
        t1 = time(); kinds, jL, jR, rows, _ = sector_state(S7, I; nrr = [2])
        r = state_columns(S7, jL, jR)
        push!(full, parse_line(state_line(S7, I, kinds, jL, jR, rows, 0, r)))
        @printf("   seven points, state %d %s: rows %s, operators non-zero %d, monomials non-zero %d + %d   (%.0f s)\n", I, kinds,
                all(iszero, rows) ? "0" : "non-zero", count(!iszero, r.known), count(!iszero, r.m160), count(!iszero, r.m071), time() - t1); flush(stdout)
    end
    res = merge_states(full)
    c160 = seven_coefs("g160"); c071 = seven_coefs("g071")
    j160 = findfirst(j -> any(r -> !iszero(r.m160[j]), full), 1:172); j071 = findfirst(j -> any(r -> !iszero(r.m071[j]), full), 1:260)
    (j160 === nothing || j071 === nothing) && error("W7: a seven-field class is not seen by the states")
    d160 = copy(c160); d160[j160] += one(Fp); d071 = copy(c071); d071[j071] += one(Fp)
    r1 = merge_states(full; c160 = d160, verbose = false); r2 = merge_states(full; c071 = d071, verbose = false)
    r3 = merge_states(full; c160 = zero(c160), c071 = zero(c071), verbose = false)
    amps = [sum(known_weights() .* r.known) + sum(c160 .* r.m160) + sum(c071 .* r.m071) for r in full]
    claim(@sprintf("W7 seven points: the full amplitude on 5 states of (6,0,0) (non-zero on %d) satisfies the %d sector conditions (controls: g160 coefficient %d + 1: %d of %d non-zero; g071 coefficient %d + 1: %d; seven-field part left out: %d)",
                   count(!iszero, amps), res["conditions"], j160, r1["residual_nonzero"], res["conditions"], j071, r2["residual_nonzero"], r3["residual_nonzero"]),
          res["consistent"] && res["two"] && res["conditions"] >= 4 && all(!iszero, amps) && !r1["consistent"] && !r2["consistent"] && !r3["consistent"])
end

# W8: merge on planted data
run_("W8") && let rng = MersenneTwister(8), ns = 160, c = Fp(5)
    x0 = Fp.(rand(rng, 1:PRIME-1, 147)); lines = Any[]
    for s in 1:ns
        row = Fp[Fp(rand(rng, 0:PRIME-1))]; O = Fp.(rand(rng, 0:PRIME-1, 147))
        b = c * row[1] - sum(O .* x0)
        push!(lines, (tag = 'S', P = 1, I = s, key = (1, "", string(s), ""), kinds = "", rows = row, a2 = zero(Fp), g8 = O,
                      known = Fp[b], m160 = Fp[0], m071 = Fp[0]))
    end
    w = Fp[1]; z = Fp[0]
    res = merge_states(lines; w = w, c160 = z, c071 = z, verbose = false)
    bad = copy(lines); bad[3] = merge(bad[3], (known = Fp[bad[3].known[1] + one(Fp)],))
    resc = merge_states(bad; w = w, c160 = z, c071 = z, verbose = false)
    claim("W8 merge_states returns the planted 147 coefficients from 160 planted states (control: one amplitude changed, inconsistent)",
          haskey(res, "solution") && res["solution"] == x0 && !resc["consistent"])
end

@printf("\n%d PASS, %d FAIL of %d claims   (%.0f s, maxrss %.2f GB)\n", NP[], NF[], length(ONLY), time() - T0, Sys.maxrss() / 2^30)
