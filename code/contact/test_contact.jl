# test_contact.jl -- regression claims for Contact.jl and fourpoint.jl (one PASS/FAIL line each).  julia test_contact.jl  (~2 min)
const TESTING = true
include(joinpath(@__DIR__, "fourpoint.jl"))
using LinearAlgebra
const NP = Ref(0); const NF = Ref(0)
function claim(name, ok, detail = "")
    ok === true ? (NP[] += 1) : (NF[] += 1)
    @printf("%s  %s  %s\n", ok === true ? "PASS" : "FAIL", name, detail); flush(stdout)
end
t0 = time()
rng = MersenneTwister(77)
# C1: the prime field
let ok = true
    for _ in 1:200
        a = Fp(rand(rng, Int64)); b = Fp(rand(rng, 1:PRIME-1)); c = Fp(rand(rng, Int64))
        ok &= (a + b) * c == a * c + b * c && (a / b) * b == a && a - a == zero(Fp) && Fp(3 // 7) * Fp(7) == Fp(3)
    end
    claim("C1  arithmetic in F_p: distributivity, inverses, reduction of rationals", ok)
end
# C2: determinants
let ok = true
    for m in 1:5, _ in 1:5
        A = [big(rand(rng, -9:9)) // 1 for _ in 1:m, _ in 1:m]
        ok &= Contact.det_modp(Fp.(A)) == Fp(det(A))
    end
    claim("C2  determinants mod p agree with exact rational determinants, sizes 1-5", ok)
end
# C3: pattern values against dense contractions
function manual_point(vecs::Vector{Vector{Q}}, nodevecs, kidx; eps = false)
    nv = length(vecs); D = length(vecs[1]); nb = eps ? D : 0
    g = zeros(Fp, nv + nb, nv + nb)
    for x in 1:nv, y in 1:nv; g[x, y] = Fp(minkdot(vecs[x], vecs[y])); end
    nvs = [copy(v) for v in nodevecs]
    if eps
        for a in 1:D, x in 1:nv; g[nv+a, x] = Fp(vecs[x][a]); g[x, nv+a] = g[nv+a, x]; end
        push!(nvs, collect(nv+1:nv+D))
    end
    return PointData(g, nvs, kidx, zeros(Fp, 1, 1))
end
rv(D) = [Sugra.rq(rng) for _ in 1:D]
let D = 11, ratios = Fp[], ratios2 = Fp[]
    eta = ones(Q, D); eta[1] = -1
    for _ in 1:4
        vecs = [rv(D) for _ in 1:16]
        # four 2-forms: tr(F1 F2 F3 F4)
        F(i) = [vecs[2i-1][a] * vecs[2i][b] - vecs[2i-1][b] * vecs[2i][a] for a in 1:D, b in 1:D]
        up(M) = [eta[a] * M[a, b] for a in 1:D, b in 1:D]
        dense = tr(up(F(1)) * up(F(2)) * up(F(3)) * up(F(4)))
        pd = manual_point(vecs, [[1, 2], [3, 4], [5, 6], [7, 8]], Int[])
        p = Pattern(Tuple{Int,Int}[], Tuple{Int,Int}[], [(1, 2, 1), (1, 4, 1), (2, 3, 1), (3, 4, 1)])
        push!(ratios, Fp(dense) / Contact.value(p, pd, [1], [1, 2, 3, 4]))
        # four 4-forms: G1_{ab cd} G2^{cd}_{ef} G3^{ef}_{gh} G4^{gh ab}, through matrices over all index pairs
        function G(i)
            v = vecs[4i-3:4i]; M = zeros(Q, D * D, D * D)
            for a in 1:D, b in 1:D, c in 1:D, d in 1:D
                M[(a-1)*D+b, (c-1)*D+d] = det([v[r][x] for r in 1:4, x in (a, b, c, d)]) * eta[c] * eta[d]
            end
            M
        end
        dense2 = tr(G(1) * G(2) * G(3) * G(4))
        pd2 = manual_point(vecs, [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16]], Int[])
        p2 = Pattern(Tuple{Int,Int}[], Tuple{Int,Int}[], [(1, 2, 2), (1, 4, 2), (2, 3, 2), (3, 4, 2)])
        push!(ratios2, Fp(dense2) / Contact.value(p2, pd2, [1], [1, 2, 3, 4]))
    end
    claim("C3  a ring of four 2-forms equals the dense trace up to a fixed sign", all(==(ratios[1]), ratios) &&
          (ratios[1] == Fp(1) || ratios[1] == Fp(-1)), "ratio $(ratios[1])")
    claim("C3b a ring of four 4-forms (two index pairs per link) equals the dense contraction up to the factor 2!^4",
          all(==(ratios2[1]), ratios2) && (ratios2[1] == Fp(16) || ratios2[1] == Fp(-16)), "ratio $(ratios2[1])")
end
# C4: the epsilon node
let D = 11, ok = true, r0 = nothing
    for _ in 1:3
        vecs = [rv(D) for _ in 1:11]
        pd = manual_point(vecs, [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10]], [11]; eps = true)
        p = Pattern([(4, 1)], Tuple{Int,Int}[], [(1, 4, 4), (2, 4, 4), (3, 4, 2)])
        dense = det([vecs[r][a] for r in 1:11, a in 1:D])
        r = Fp(dense) / Contact.value(p, pd, [1], [1, 2, 3, 4])
        r0 === nothing && (r0 = r)
        ok &= r == r0 && (r == Fp(1) || r == Fp(-1))
    end
    claim("C4  epsilon contracted with two 4-forms, a 2-form and a momentum is the 11 x 11 determinant up to a fixed sign", ok)
end
# C5: R^4 at four points
let c = CLASSES["hhhh"]
    pats = enumerate_patterns(c); grp = group_of(c); reps = orbit_representatives(pats, grp)
    np = 12; M = zeros(Fp, length(reps) + 2, np); r2 = MersenneTwister(5)
    for j in 1:np
        pd, target = make_point(r2, c)
        for (i, p) in enumerate(reps); M[i, j] = orbit_sum(p, pd, grp); end
        M[end-1, j] = target; M[end, j] = target * pd.mand[1, 2]
    end
    r, _ = rank_modp!(copy(M[1:end-2, :])); rt, _ = rank_modp!(copy(M[1:end-1, :]))
    rc, _ = rank_modp!(copy(M[vcat(1:length(reps), length(reps) + 2), :]))
    claim("C5  four gravitons: $(length(pats)) patterns, $(length(reps)) orbits, six independent contact amplitudes",
          length(pats) == 2019 && length(reps) == 23 && r == 6, "rank $r")
    claim("C5b s t u M_tree(hhhh), computed mod p by the perturbiner, lies in their span", rt == r)
    claim("C5c control: s^2 t u M_tree does not", rc == r + 1)
end
# C6: the four-point terms of Peeters, Plefka, Stern (hep-th/0507178), brackets of (3.2) and (3.3)
include(joinpath(@__DIR__, "pps.jl"))
let
    res = run_pps(; npts = 2, seed = 7)
    claim("C6  PPS (3.2) bracket = -12 s t u M_tree(hhCC), so 16 x bracket = -192 s t u M_tree", all(==(-12 // 1), res["hhCC"]))
    claim("C6b PPS (3.3) bracket = -72 s t u M_tree(CCCC), so 8/3 x bracket = -192 s t u M_tree", all(==(-72 // 1), res["CCCC"]))
    c = CLASSES["hhCC"]; rng = MersenneTwister(7); wrong = copy(PPS_32); wrong[16] = 7      # 8 B16 -> 7 B16
    r = Fp[]
    for _ in 1:2
        pd, target = make_point(rng, c); push!(r, pps_amplitude(pd, c, PPS_DF2R2, wrong) / target)
    end
    claim("C6c control: with one coefficient of (3.2) changed the ratio is not constant", r[1] != r[2])
end
@printf("\n%d claims: %d PASS, %d FAIL   (%.0f s)\n", NP[] + NF[], NP[], NF[], time() - t0)
exit(NF[] == 0 ? 0 : 1)
