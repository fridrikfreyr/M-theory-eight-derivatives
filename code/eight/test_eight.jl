# test_eight.jl -- regression claims for Eight.jl (one PASS/FAIL line each).  julia test_eight.jl  (~12 min)
include(joinpath(@__DIR__, "fivegravitons.jl")); include(joinpath(@__DIR__, "../contact/pps_data.jl"))     # loads ../sugra, ../contact, ../susy, Eight.jl
const NP = Ref(0); const NF = Ref(0)
function claim(name, ok, detail = "")
    ok === true ? (NP[] += 1) : (NF[] += 1)
    @printf("%s  %s  %s\n", ok === true ? "PASS" : "FAIL", name, detail); flush(stdout)
end
t0 = time(); rng = MersenneTwister(11)
sij(pt, i, j) = Eight.mdot(pt.ks[i] .+ pt.ks[j], pt.ks[i] .+ pt.ks[j])
stu(pt) = sij(pt, 1, 2) * sij(pt, 1, 3) * sij(pt, 2, 3)
ratio(pt, op) = amplitude8(pt, classical(pt), op) / (stu(pt) * amplitude(pt.ks, pt.es, pt.cs)[1])
const T8T8 = t8t8_monomials()
const B32 = [(Fp(c), PPS_DF2R2[i]) for (i, c) in PPS_32]; const B33 = [(Fp(c), PPS_DF4[i]) for (i, c) in PPS_33]

# E1-E3: four fields.  The evaluator on plane waves against the two-derivative amplitude
let pts = [make_point8(rng, "hhhh") for _ in 1:2]
    r = [rational_reconstruct(ratio(pt, T8T8)) for pt in pts]
    claim("E1  <t8 t8 R^4> = -192 s t u M_tree from the 36 monomials of t8 t8, two points", all(==(-192 // 1), r), string(r))
    wrong = copy(T8T8); wrong[1] = (Fp(63), wrong[1][2])                                       # 64 -> 63
    r = [ratio(pt, wrong) for pt in pts]
    claim("E1b control: one of the 36 coefficients changed, the ratio is not constant", r[1] != r[2])
end
let pt = make_point8(rng, "hhCC"), pt2 = make_point8(rng, "CCCC")
    claim("E2  bracket (3.2) of Peeters-Plefka-Stern = -12 s t u M_tree(hhCC)", rational_reconstruct(ratio(pt, B32)) == -12 // 1)
    claim("E3  bracket (3.3) of Peeters-Plefka-Stern = -72 s t u M_tree(CCCC)", rational_reconstruct(ratio(pt2, B33)) == -72 // 1)
end

# E4-E5: the curvature of two-particle currents
r4(st, R, l, m, s, n) = (l == m || s == n) ? zero(Fp) : st.sg[l, m] * st.sg[s, n] * R[st.pr[l, m], st.pr[s, n]]
g4(st, G, b, c, d, e) = (b == c || d == e) ? zero(Fp) : st.sg[b, c] * st.sg[d, e] * G[st.pr[b, c], st.pr[d, e]]
eta(a) = a == 1 ? -1 : 1
let pt = make_point8(rng, "hhhhh"), st = classical(pt)
    R12 = riemann_packed(st, 3); R1 = riemann_packed(st, 1); R2 = riemann_packed(st, 2); L12 = riemann_packed(st, 3; connection = false)
    cyc = all(iszero(r4(st, R12, l, m, s, n) + r4(st, R12, l, s, n, m) + r4(st, R12, l, n, m, s)) for l in 1:4, m in 1:11, s in 1:11, n in 1:11)
    h1 = st.h[2]; h2 = st.h[3]
    ricci(R) = [sum(eta(l) * r4(st, R, l, m, l, n) for l in 1:11) -
                sum(eta(l) * eta(s) * (h1[l, s] * r4(st, R2, l, m, s, n) + h2[l, s] * r4(st, R1, l, m, s, n)) for l in 1:11, s in 1:11) for m in 1:11, n in 1:11]
    claim("E4  Riemann tensor of a two-graviton current: pair symmetry, cyclic identity, vanishing Ricci tensor",
          R12 == transpose(R12) && cyc && all(iszero, ricci(R12)) && !all(iszero, R12))
    claim("E4b control: without the terms quadratic in the connection the Ricci tensor does not vanish", !all(iszero, ricci(L12)))
end
let pt = make_point8(rng, "CChhh"), st = classical(pt)
    R12 = riemann_packed(st, 3); G1 = st.G[2]; G2 = st.G[3]
    gg(m, n) = sum(eta(a) * eta(b) * eta(c) * 2 * g4(st, G1, m, a, b, c) * g4(st, G2, n, a, b, c) for a in 1:11, (b, c) in st.prs)
    g2 = sum(eta(m) * gg(m, m) for m in 1:11)
    rhs(x, y) = [(gg(m, n) + gg(n, m)) / Fp(x) - (m == n ? eta(m) * 2 * g2 / Fp(y) : zero(Fp)) for m in 1:11, n in 1:11]
    ric = [sum(eta(l) * r4(st, R12, l, m, l, n) for l in 1:11) for m in 1:11, n in 1:11]
    claim("E5  Ricci tensor of a two-three-form current = G_{m abc} G_n^{abc}/12 - g_{mn} G^2/144", ric == rhs(12, 144) && !all(iszero, ric))
    claim("E5b control: not with 1/12 -> 1/6 or 1/144 -> 1/72", ric != rhs(6, 144) && ric != rhs(12, 72))
end

# E6-E9: five fields.  Every monomial is a scalar, so its amplitude on the classical solution is gauge invariant
function gauge(kinds, op; legs = 1:length(kinds), kw...)
    pt = make_point8(rng, kinds)
    return !iszero(amplitude8(pt, classical(pt), op; kw...)), [iszero(amplitude8(gauge_leg(pt, i), classical(gauge_leg(pt, i)), op; kw...)) for i in legs]
end
let m = T8T8[[1, 8, 36]]
    nz, g = gauge("hhhhh", m)
    claim("E6  three monomials of t8 t8 R^4 on five gravitons: non-zero, zero for each pure-gauge leg", nz && all(g))
    _, g = gauge("hhhhh", m; legs = 1:1, insertion = false); _, g2 = gauge("hhhhh", m; legs = 1:1, connection = false)
    claim("E6b control: not without the graviton on the inverse metrics, nor without the quadratic part of the curvature", !g[1] && !g2[1])
    nz, g = gauge("hhhCC", T8T8)
    claim("E6c t8 t8 R^4 on hhhCC (curvature sourced by two three-forms): non-zero, gauge invariant in all legs", nz && all(g))
end
let m = [(Fp(1), PPS_DF2R2[5])]
    nz, g = gauge("hhhCC", m)
    claim("E7  a (nabla G)^2 R^2 monomial on hhhCC: non-zero, gauge invariant in all legs", nz && all(g))
    _, g = gauge("hhhCC", m; insertion = false); _, g2 = gauge("hhhCC", m; connection = false)
    claim("E7b control: graviton legs fail without the inverse-metric gravitons, and without the connection terms", !any(g[1:3]) && !any(g2[1:3]))
    nz, g = gauge("hCCCC", m)
    claim("E8  the same monomial on hCCCC: non-zero, gauge invariant in all legs", nz && all(g))
    nz, g = gauge("CCCCC", m)
    claim("E8b the same monomial on CCCCC vanishes (no graviton to exchange into two curvatures)", !nz)
end
let m = [(Fp(1), PPS_DF4[5])]
    nz, g = gauge("CCCCC", m; legs = 1:2)
    claim("E9  a (nabla G)^4 monomial on CCCCC (through the Chern-Simons vertex): non-zero, gauge invariant in two legs", nz && all(g))
    pt = make_point8(rng, "CCCCC")
    claim("E9b control: it vanishes without the Chern-Simons term", iszero(amplitude8(pt, classical(pt; cscoef = 0), m)))
end

# E10-E13: supersymmetry at five points on the ten-dimensional slice, sectors without unknown five-field terms
let pt = make_point8(rng, "hhhh"), eu = [(Fp(c), f) for (c, f) in EULER]
    claim("E10 the Euler term E (six monomials without Ricci tensors) vanishes on four gravitons; a single monomial does not",
          iszero(amplitude8(pt, classical(pt), eu)) && !iszero(amplitude8(pt, classical(pt), eu[2:2])))
    res = run_five(; seed = 41, nst = 4, nb = 7)
    claim("E11 five gravitons and four gravitons with one B-field: closed space of rank 5; t8t8R^4, E, C^X8 separately not supersymmetric",
          res["dim"] == 5 && res["rank"] == 5 && !res["t8in"] && !res["Ein"] && !res["Xin"] && res["gauge"])
    claim("E12 t8 t8 R^4 + c0 E is supersymmetric for c0 = -1/4", res["c0"] == -1 // 4, string(res["c0"]))
    claim("E13 E + x4 eps C tr R^4 + x22 eps C (tr R^2)^2 is supersymmetric for (x4, x22) = (-8, 2), both fitted", res["x22"] == (-8 // 1, 2 // 1) && res["x"] == -8 // 1, string(res["x22"]))
    res = run_circle(; seed = 7, nst = 2, nb = 6, ny = 5); d = res["-1//2"]; dc = res["1//4"]            # fewer states do not discriminate
    claim("E14 with one graviton polarized along the eleventh direction: unique combination t8t8R^4 + E/4 - 4 X, both fitted",
          d["rank"] == 5 && d["alone"] == (false, false, false) && d["r2"] == 2 && d["sol"] == (1 // 4, -4 // 1), string(d["sol"]))
    claim("E14b control: no supersymmetric combination with the other sign of the dilaton (gamma = 1/4)", dc["r3"] == 3)
    g1 = run_gamma(; seed = 44, nst = 2); g2 = run_gamma_rr(; seed = 44, nst = 2)
    claim("E15 dictionary of that state from two-derivative four-point amplitudes: gamma in {-1/2, 1/4} (two legs), gamma = -1/2 (with two Ramond-Ramond states)",
          all(==([-1 // 2, 1 // 4]), g1) && all(==(-1 // 2), g2))
end
# E16: the full Lovelock density
include(joinpath(@__DIR__, "euler_full_data.jl"))
let eu = [(Fp(c), f) for (c, f) in EULER], ef = [(Fp(c), f) for (c, f) in EULER_FULL]
    pt = make_point8(rng, "hhhhh"); st = classical(pt)
    claim("E16 E with its Ricci terms (25 monomials, index pairs inside the two-particle curvature) equals E without them on five gravitons",
          amplitude8(pt, st, ef) == amplitude8(pt, st, eu) && !iszero(amplitude8(pt, st, eu)))
    pt = make_point8(rng, "hhhCC"); st = classical(pt); pg = gauge_leg(pt, 1); pc = gauge_leg(pt, 4)
    claim("E16b on hhhCC the two differ, and the full density is gauge invariant (a graviton and a three-form leg)",
          amplitude8(pt, st, ef) != amplitude8(pt, st, eu) && iszero(amplitude8(pg, classical(pg), ef)) && iszero(amplitude8(pc, classical(pc), ef)))
end
# E17: the G^2 R^3 solution in the covariant basis g2r3_basis.txt
include(joinpath(@__DIR__, "covariant.jl"))
let res = run_covariant(; npts = 34, seed = 77, sol = SOL_G2R3_L), d = res["d"]
    claim("E17 G^2 R^3 (Lovelock scheme) is an exact combination of the 30 covariant monomials; the two G^2-contracted ones have 20/9, -40/9",
          res["rC"] == 30 && res["rCO"] == 30 && d !== nothing && d[25] == 20 // 9 && d[29] == -40 // 9, string(d === nothing ? "-" : d[[25, 29]]))
    bad = merge(SOL_G2R3_L, Dict(139 => -26 // 1))
    claim("E17b control: with one orbit coefficient changed the expansion gives other values for these two", run_covariant(; npts = 34, seed = 77, sol = bad)["d"][[25, 29]] != [20 // 9, -40 // 9])
end
# E18-E19: the parity-odd four-field term eps (nabla G)^3 R (t12.jl), at four and at five points
const L_ODD_T = [(Fp(-16), ["E:abcdefghijk", "R:abml", "D:cdeno", "D:fghnl", "D:mijko"])]
let pts = [make_point8(rng, "hCCC") for _ in 1:2]
    r = [rational_reconstruct(ratio(pt, L_ODD_T)) for pt in pts]
    claim("E18 <L_odd> = -192 s t u M_tree(hCCC), L_odd = -16 eps R (nabla G)^3, two points", all(==(-192 // 1), r), string(r))
    alt = vcat(L_ODD_T, [(Fp(1), ["E:abcdefghijk", "R:amnl", "D:bcdeo", "D:fghnl", "D:mijko"])])        # another of the five
    r = [ratio(pt, alt) for pt in pts]
    claim("E18b control: with another parity-odd monomial added the ratio is not constant", r[1] != r[2])
end
let m = L_ODD_T, pt = make_point8(rng, "hhCCC"), st = classical(pt)
    v = amplitude8_eps(pt, st, m); g = [iszero(amplitude8_eps(gauge_leg(pt, i), classical(gauge_leg(pt, i)), m)) for i in (1, 3)]
    claim("E19 L_odd on hhCCC: non-zero, gauge invariant in a graviton and a three-form leg", !iszero(v) && all(g))
    p1 = gauge_leg(pt, 1)
    claim("E19b control: the graviton leg fails without the graviton on the inverse metrics", !iszero(amplitude8_eps(p1, classical(p1), m; insertion = false)))
end
# E20: epsilon contact terms with the terms of each factor merged on the slots contracted with epsilon (merge_eps_terms)
let pt = make_point8(rng, "hhCCC"), m = ["E:abcdefghijk", "R:plkb", "R:fnco", "G:jpgh", "G:madi", "D:nolem"]
    merged = amplitude8(pt, nothing, [(one(Fp), m)])
    Eight.MERGE_EPS[] = 0; plain = amplitude8(pt, nothing, [(one(Fp), m)])
    Eight.MERGE_EPS[] = -1; wrong = amplitude8(pt, nothing, [(one(Fp), m)]); Eight.MERGE_EPS[] = 1
    claim("E20 epsilon contact term on hhCCC: merging the terms on the epsilon slots changes nothing (non-zero)", merged == plain && !iszero(plain))
    claim("E20b control: merged without the sign of the permutation it differs", wrong != plain)
end
# E21-E23: the evaluator at any multiplicity (amplitude_n.jl) and the six-point R^4 chain (six_r4.jl) run at five points
include(joinpath(@__DIR__, "six_r4.jl"))
let cases = [("hhhhh", T8T8[1:2], amplitude8), ("hhhCC", B32[1:3], amplitude8), ("hhCCC", L_ODD_T, amplitude8_eps),
             ("hhCCC", [(one(Fp), ["E:abcdefghijk", "R:plkb", "R:fnco", "G:jpgh", "G:madi", "D:nolem"])], (pt, st, m) -> amplitude8(pt, nothing, m))]
    ok = true
    for (legs, m, ref) in cases
        pt = make_point8(rng, legs); st = classical(pt); a = amplitude8n(pt, st, m)
        ok &= a == ref(pt, st, m) && !iszero(a)
    end
    x = [(pt = make_point8(rng, "hhhhC"); (amplitude8n(pt, classical(pt), X8_TR4), amplitude8n(pt, classical(pt), X8_TR22)) == x8_amplitude(pt)) for _ in 1:2]
    claim("E21 amplitude8n equals the five-point evaluators: t8t8R^4 (hhhhh), bracket (3.2) (hhhCC), L_odd and an epsilon contact term (hhCCC), eps C tr R^4 and eps C (tr R^2)^2 (hhhhC, two points)", ok && all(x))
    pt = make_point8(rng, "hhhhh"); st = classical(pt); m2 = [(T8T8[1][1] + 1, T8T8[1][2]), T8T8[2]]
    claim("E21b control: with one coefficient changed the value differs from the five-point evaluator", amplitude8n(pt, st, m2) != amplitude8(pt, st, T8T8[1:2]))
end
let pt = make_point8(rng, "hhhhhh"), m = T8T8[1:1]
    a = amplitude8n(pt, classical(pt), m); g = [(p = gauge_leg(pt, i); iszero(amplitude8n(p, classical(p), m))) for i in (1, 6)]
    claim("E22 a t8t8R^4 monomial on six gravitons: non-zero, gauge invariant in legs 1 and 6", !iszero(a) && all(g))
    p = gauge_leg(pt, 1)
    claim("E22b control: without sqrt(-g) leg 1 is not gauge invariant", !iszero(amplitude8n(p, classical(p), m; sqrtg = false)))
end
let dir = mktempdir()
    NPT[] = 5; redirect_stdout(devnull) do
        run_space(1, dir; ng = 8, nb = 8, nc = 12); run_amp(1, 'g', 0, dir; per = 8); run_amp(1, 'b', 0, dir; per = 8)
    end
    r1 = merge_six(1, dir)
    redirect_stdout(devnull) do; run_amp(1, 'c', 0, dir; per = 12); end
    r2 = merge_six(1, dir)
    rows0 = read_tagged(dir, 1, "_rows_"); redirect_stdout(devnull) do; run_rows(1, 'c', 2:4, dir); end
    again = Dict(l[1:2] => l for l in (split(x) for x in readlines(stem(dir, 1) * "_rows_c2-4.txt")))
    same = all(Fp.(parse.(Int, again[["c", string(s)]][3:end])) == rows0[('c', s)] for s in 2:4); NPT[] = 6
    claim("E23 the six-point chain (six_r4.jl) at five points, gravitons and one B-field: the supersymmetric combinations of t8t8R^4, E, C tr R^4, C (tr R^2)^2 are t8t8R^4 - E/4 and E - 8 C tr R^4 + 2 C (tr R^2)^2; none alone", r1.five === true && r1.margin > 5)
    claim("E23b with two B-fields as well: the only supersymmetric combination of t8t8R^4, E, the two C terms, B_(3.2) and the covariant G^2R^3 is the eleven-dimensional action; rows from the stored space equal", r2.m == 1 && r2.action && length(r2.act) == 6 && same)
    claim("E23c control: with the coefficient of G^2R^3 doubled the action is not supersymmetric", rank_fp(vcat(r2.R, permutedims(ACTION11 .+ Fp[0, 0, 0, 0, 0, 1]))) > r2.m)
    # Ramond-Ramond product states (h_{m 11} and C_{mnp} on two legs) on the same space
    NPT[] = 5; redirect_stdout(devnull) do; run_rows(1, 'r', 1:12, dir); run_amp(1, 'r', 0, dir; per = 12); end
    r3 = merge_six(1, dir); r3f = merge_six(1, dir; flip = "r")
    ks11, ks = point_ks(1); js, eps, rr = six_state(1, 'r', 3, ks); tot = zeros(Fp, 2)
    for ch in Iterators.product(1:2, 1:2)                     # each Ramond-Ramond leg split into its h_{m 11} and C_{mnp} parts
        es = Matrix{Fp}[]; cs = Array{Fp,3}[]
        for i in 1:5
            if i in js
                q = findfirst(==(i), js); c = rr[q][3][ch[q]]; push!(es, c[2] ./ Fp(8)); push!(cs, c[3] ./ Fp(8))
            else
                v = vcat(eps[i], zero(Fp)); push!(es, v * transpose(v)); push!(cs, zeros(Fp, 11, 11, 11))
            end
        end
        pt = Point("hhhhh", ks11, copy(ks11), collect(1:5), [Int[] for _ in 1:5], es, cs)
        tot .+= Fp[amplitude(ks11, es, cs)[1], amplitude_nil(pt, classical(pt), G2R3_COV)]
    end
    lin = tot == six_amplitudes_rr(1, 3)[[1, 7]] && all(!iszero, tot); NPT[] = 6
    claim("E25 Ramond-Ramond product states in the six-point chain at five points: every column non-zero on them; with all kinds of state the only supersymmetric combination is again the eleven-dimensional action; leg tensors linear (h_{m 11} and C_{mnp} parts summed)",
          r3.m == 1 && r3.action && length(r3.act) == 6 && lin)
    claim("E25b control: with the Grassmann sign of the Ramond-Ramond rows reversed the two-derivative amplitude leaves the space and no combination survives", r3f.m == 0 && !r3f.action)
end
# E24: the graded evaluator (nilpotent.jl) against amplitude8n, with and without epsilon, five and six points
let cases = [("hhhhh", T8T8[1:3]), ("CCCCC", B33[1:2]), ("hhhCC", B32[1:3]), ("hhCCC", L_ODD_T), ("hhhhC", X8_TR4), ("hhhhhh", T8T8[1:1])]
    ok = true
    for (legs, m) in cases
        pt = make_point8(rng, legs); st = classical(pt); a = amplitude_nil(pt, st, m)
        ok &= a == amplitude8n(pt, st, m) && !iszero(a)
    end
    claim("E24 graded evaluator (nilpotent.jl) equals amplitude8n: t8t8R^4 (hhhhh, hhhhhh), bracket (3.3) (CCCCC), bracket (3.2) (hhhCC), L_odd (hhCCC), eps C tr R^4 (hhhhC)", ok)
    pt = make_point8(rng, "hhhhhh"); st = classical(pt)
    claim("E24b control: without sqrt(-g) the six-graviton value differs", amplitude_nil(pt, st, T8T8[1:1]; sqrtg = false) != amplitude8n(pt, st, T8T8[1:1]))
end
@printf("\n%d claims: %d PASS, %d FAIL   (%.0f s)\n", NP[] + NF[], NP[], NF[], time() - t0)
exit(NF[] == 0 ? 0 : 1)
