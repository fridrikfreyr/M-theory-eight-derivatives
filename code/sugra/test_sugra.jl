# test_sugra.jl -- regression claims for Sugra.jl (one PASS/FAIL line each).   julia test_sugra.jl        (~1 min)
# Kinematics and polarizations are generated in exact rationals from a fixed seed; claims marked "exact" are evaluated in
# Rational{BigInt} and must vanish identically, the others in BigFloat (256 bits) with the stated relative tolerance.
include(joinpath(@__DIR__, "Sugra.jl"))
using .Sugra, Random, Printf

const NPASS = Ref(0); const NFAIL = Ref(0)
function claim(name, ok, detail = "")
    ok = ok === true
    ok ? (NPASS[] += 1) : (NFAIL[] += 1)
    @printf("%s  %s  %s\n", ok ? "PASS" : "FAIL", name, detail)
    flush(stdout)
end
sci(x) = @sprintf("%.1e", Float64(abs(x)))

const Q = Rational{BigInt}
function setup(rng, types::String, D; dk = D)
    n = length(types)
    ks = random_kinematics(rng, n, D; dk = dk)
    es = [types[i] == 'h' ? random_graviton(rng, ks[i]) : zeros(Q, D, D) for i in 1:n]
    cs = [types[i] == 'C' ? random_threeform(rng, ks[i]) : zeros(Q, D, D, D) for i in 1:n]
    return ks, es, cs
end
to(T, ks, es, cs) = ([T.(k) for k in ks], [T.(e) for e in es], [T.(c) for c in cs])

"largest |M(pure gauge on leg i)| / |M| over the legs, largest relative spread over the choice of last leg, and M"
function gauge_and_bose(rng, T, types, ks, es, cs; kw...)
    n = length(types)
    kf, ef, cf = to(T, ks, es, cs)
    M, st = amplitude(kf, ef, cf; check = true, kw...)
    bose = zero(T)
    for l in 1:n-1
        M2, _ = amplitude(kf, ef, cf; last = l, kw...)
        bose = max(bose, abs(M2 - M))
    end
    gau = zero(T)
    for i in 1:n
        e2 = copy(ef); c2 = copy(cf)
        if types[i] == 'h'
            e2[i] = T.(pure_gauge_graviton(rng, ks[i]))
        else
            c2[i] = T.(pure_gauge_threeform(rng, ks[i]))
        end
        Mg, _ = amplitude(kf, e2, c2; kw...)
        gau = max(gau, abs(Mg))
    end
    scale = iszero(M) ? one(T) : abs(M)
    return gau / scale, bose / scale, M, st
end

setprecision(BigFloat, 256)
const BF = BigFloat
t0 = time()

# ---- G1: four gravitons, exact ------------------------------------------------------------------------------------------
let rng = MersenneTwister(20261203)
    worst = big(0) // 1; res = big(0) // 1; nz = true
    for D in (5, 11), _ in 1:2
        ks, es, cs = setup(rng, "hhhh", D)
        g, b, M, st = gauge_and_bose(rng, Q, "hhhh", ks, es, cs)
        worst = max(worst, g, b); res = max(res, st.maxres, st.maxgauge); nz &= !iszero(M)
    end
    claim("G1  four gravitons, D = 5 and 11, exact: pure-gauge legs decouple, the amplitude does not depend on the leg taken last",
          iszero(worst) && nz, "max = $(worst)")
    claim("G1b solved currents satisfy the full field equations and the de Donder condition, exact", iszero(res), "max = $(res)")
end

# ---- G2: four gravitons = t8 t8 R^4 / (s t u) ---------------------------------------------------------------------------
let rng = MersenneTwister(4)
    for D in (6, 11)
        T = D == 6 ? Q : BF
        ratios = T[]
        for _ in 1:4
            ks, es, cs = setup(rng, "hhhh", D)
            kf, ef, cf = to(T, ks, es, cs)
            M, _ = amplitude(kf, ef, cf)
            s = mandelstam(kf, 1, 2); t = mandelstam(kf, 1, 3); u = mandelstam(kf, 2, 3)
            # the 11^4-term sum for t8 t8 R^4 is done in exact arithmetic for D = 6 and in double precision for D = 11
            R4 = D == 6 ? t8t8R4(kf, ef) : T(t8t8R4([Float64.(k) for k in ks], [Float64.(e) for e in es]))
            push!(ratios, M * s * t * u / R4)
        end
        spread = maximum(abs.(ratios .- ratios[1])) / abs(ratios[1])
        claim("G2  D = $D: M(hhhh) s t u / (t8 t8 R^4) is the same number at four random points" * (D == 6 ? ", exact" : ""),
              D == 6 ? iszero(spread) : spread < 1e-9, "ratio = $(D == 6 ? ratios[1] : Float64(ratios[1])), spread = $(sci(spread))")
    end
end

# ---- G3: five and six gravitons -----------------------------------------------------------------------------------------
let rng = MersenneTwister(5)
    ks, es, cs = setup(rng, "hhhhh", 11)
    g, b, M, st = gauge_and_bose(rng, Q, "hhhhh", ks, es, cs)
    claim("G3  five gravitons, D = 11, exact: gauge invariance, Bose symmetry, field equations, de Donder",
          iszero(g) && iszero(b) && iszero(st.maxres) && iszero(st.maxgauge) && !iszero(M))
    ks, es, cs = setup(rng, "hhhhhh", 11)
    g, b, M, st = gauge_and_bose(rng, BF, "hhhhhh", ks, es, cs)
    claim("G3b six gravitons, D = 11: the same", max(g, b) < 1e-55, "gauge $(sci(g)), Bose $(sci(b))")
end

# ---- F1: three-form legs, four points -----------------------------------------------------------------------------------
let rng = MersenneTwister(6)
    for types in ("hhCC", "hCCC", "CCCC")
        ks, es, cs = setup(rng, types, 11)
        g, b, M, st = gauge_and_bose(rng, BF, types, ks, es, cs)
        rs = max(st.maxres, st.maxgauge) / abs(M)
        claim("F1  $types, D = 11: gauge invariance on every leg, independence of the last leg, field equations and gauges",
              max(g, b, rs) < 1e-55 && abs(M) > 1e-20, "gauge $(sci(g)), Bose $(sci(b)), equations $(sci(rs))")
    end
end

# ---- F2: one point with three-form legs in exact arithmetic ----------------------------------------------------------
let rng = MersenneTwister(7)
    ks, es, cs = setup(rng, "hCCC", 11)
    g, b, M, st = gauge_and_bose(rng, Q, "hCCC", ks, es, cs)
    claim("F2  hCCC, D = 11, exact: all of F1 hold identically", iszero(g) && iszero(b) && iszero(st.maxres) &&
          iszero(st.maxgauge) && !iszero(M))
end

# ---- F3: parity and the Chern-Simons coupling ------------------------------------------------------------------------
let rng = MersenneTwister(8)
    ks, es, cs = setup(rng, "hCCC", 11); kf, ef, cf = to(BF, ks, es, cs)
    Mp, _ = amplitude(kf, ef, cf); Mm, _ = amplitude(kf, ef, cf; cscoef = -1); M0, _ = amplitude(kf, ef, cf; cscoef = 0)
    claim("F3  hCCC is odd in the Chern-Simons coefficient and vanishes without it", abs(Mp + Mm) < 1e-55 * abs(Mp) &&
          abs(M0) < 1e-55 * abs(Mp), "M = $(Float64(Mp))")
    ks, es, cs = setup(rng, "CCCC", 11); kf, ef, cf = to(BF, ks, es, cs)
    Mp, _ = amplitude(kf, ef, cf); Mm, _ = amplitude(kf, ef, cf; cscoef = -1); M0, _ = amplitude(kf, ef, cf; cscoef = 0)
    M2, _ = amplitude(kf, ef, cf; cscoef = 2)
    quad = abs((M2 - M0) - 4 * (Mp - M0)) / abs(Mp)
    claim("F3b CCCC is even and quadratic in the Chern-Simons coefficient, with a non-zero quadratic part",
          abs(Mp - Mm) < 1e-55 * abs(Mp) && quad < 1e-55 && abs(Mp - M0) > 1e-6 * abs(Mp),
          "C-exchange / total = $(Float64((Mp - M0) / Mp))")
    ks, es, cs = setup(rng, "hhCC", 11); kf, ef, cf = to(BF, ks, es, cs)
    Mp, _ = amplitude(kf, ef, cf); M0, _ = amplitude(kf, ef, cf; cscoef = 0)
    claim("F3c hhCC does not depend on the Chern-Simons coefficient", abs(Mp - M0) < 1e-55 * abs(Mp))
end

# ---- F4: five and six points with three-form legs ---------------------------------------------------------------------
let rng = MersenneTwister(9)
    for types in ("hhhCC", "hCCCC", "CCCCC", "hhCCCC")
        ks, es, cs = setup(rng, types, 11)
        g, b, M, st = gauge_and_bose(rng, BF, types, ks, es, cs)
        claim("F4  $types, D = 11: gauge invariance on every leg and independence of the last leg",
              max(g, b) < 1e-50 && abs(M) > 1e-20, "gauge $(sci(g)), Bose $(sci(b)), M = $(Float64(M))")
    end
end

# ---- F5: momenta in ten dimensions (the circle reduction used later) ------------------------------------------------
let rng = MersenneTwister(10)
    ks, es, cs = setup(rng, "hhCCC", 11; dk = 10)
    g, b, M, st = gauge_and_bose(rng, BF, "hhCCC", ks, es, cs)
    claim("F5  hhCCC with all momenta in a ten-dimensional subspace: the same checks", max(g, b) < 1e-50 && abs(M) > 1e-20,
          "gauge $(sci(g)), Bose $(sci(b))")
end

# ---- controls ---------------------------------------------------------------------------------------------------------
let rng = MersenneTwister(11)
    ks, es, cs = setup(rng, "hhCC", 11)
    g, b, M, st = gauge_and_bose(rng, BF, "hhCC", ks, es, cs; stress = 11 // 10)
    claim("K1  control: with the stress tensor rescaled by 11/10 the amplitude depends on the leg taken last", b > 1e-3,
          "Bose $(sci(b))")
    ks, es, cs = setup(rng, "CCCC", 11)
    g, b, M, st = gauge_and_bose(rng, BF, "CCCC", ks, es, cs; tracefac = 2)
    # (the amplitude itself stays gauge invariant: the change amounts to a gauge-invariant G^2 G^2 exchange term)
    claim("K2  control: with the trace term of the Einstein equation doubled the recursion leaves the de Donder gauge",
          st.maxgauge / abs(M) > 1e-6, "de Donder $(sci(st.maxgauge / abs(M))), gauge $(sci(g))")
    ks, es, cs = setup(rng, "hhhh", 11); kf, ef, cf = to(BF, ks, es, cs)
    ef[1] = ef[1] + BF.(pure_gauge_graviton(rng, ks[1])); ef2 = copy(ef); ef2[2] = ef2[2] .+ ef2[2][1, 2]
    Ma, _ = amplitude(kf, ef, cf); Mb, _ = amplitude(kf, ef2, cf); Mc, _ = amplitude(kf, ef2, cf; last = 1)
    claim("K3  control: a non-transverse polarization breaks the independence of the last leg", abs(Mb - Mc) > 1e-6 * abs(Ma))
end

@printf("\n%d claims: %d PASS, %d FAIL   (%.0f s)\n", NPASS[] + NFAIL[], NPASS[], NFAIL[], time() - t0)
exit(NFAIL[] == 0 ? 0 : 1)
