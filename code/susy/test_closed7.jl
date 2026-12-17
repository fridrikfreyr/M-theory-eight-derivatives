# test_closed7.jl -- regression claims of closed7.jl (the closed space through irreducible representations of the little
# group), at six and seven points with momenta in three dimensions.  One PASS/FAIL line per claim, each with a control
# that must fail; exact modulo the prime of ../contact/Contact.jl.
#   julia test_closed7.jl [six] [seven]        (both by default)
# Seeds fixed below; one core (OPENBLAS_NUM_THREADS=1).
include(joinpath(@__DIR__, "closed7.jl"))
include(joinpath(@__DIR__, "Characters.jl"))
using .Characters

const RESULTS = Tuple{String,Bool}[]
function claim(name, ok, msg)
    push!(RESULTS, (name, ok)); @printf("%s %s: %s\n", ok ? "PASS" : "FAIL", name, msg); flush(stdout)
end
rk(M) = rank_f(M)

"irrep multiplicities of the characters (doubled weights) in the form of closed_space7's info"
char_hw(ch) = Dict(Rational{Int}[x // 2 for x in w] => Int(c) for (w, c) in ch.me)

"""
product states (left, right, eleven-dimensional components) in `ngroups` groups that share the legs from `from` on
(so that the evaluators build one table per group and side); kinds: 'N' only, or 'N'/'R' with an even number of 'R'
"""
function grouped_states(rng, ks, from::Int, ngroups::Int, per::Int; rr::Bool = true)
    n = length(ks); lefts = Any[]; rights = Any[]; comps = Any[]
    pick() = rr && rand(rng) < 0.4 ? 'R' : 'N'
    for _ in 1:ngroups
        tk = [pick() for _ in from:n]; tail = [make_leg(rng, ks[i], tk[i-from+1]) for i in from:n]
        for _ in 1:per
            hk = [pick() for _ in 1:from-1]
            isodd(count(==('R'), vcat(hk, tk))) && (hk[end] = hk[end] == 'R' ? 'N' : 'R')
            head = [make_leg(rng, ks[i], hk[i]) for i in 1:from-1]; legs = vcat(head, tail)
            push!(lefts, [l[1] for l in legs]); push!(rights, [l[2] for l in legs]); push!(comps, [l[3] for l in legs])
        end
    end
    return lefts, rights, comps
end

"row-wise values F_L c F_R^T for each bilinear c"
bil_rows(FL, Cs, FR) = reduce(hcat, [vec(sum((FL * c) .* FR; dims = 2)) for c in Cs])

"""
the two-derivative amplitude of a product state from its eleven-dimensional components (multilinear in each leg, so
the components are summed with the weights of sugra_product of closed.jl: cB per B-field, 1/8 per RR field)
"""
function sugra_combined(ks11, comps; cB = Fp(-1))
    es = Matrix{Fp}[]; cs = Array{Fp,3}[]
    for c in comps
        w(mo) = cB^mo[1] * (Fp(1) / Fp(8))^(mo[2] + mo[3])
        push!(es, sum(w(mo) .* e for (mo, e, _) in c)); push!(cs, sum(w(mo) .* x for (mo, _, x) in c))
    end
    return amplitude(ks11, es, cs)[1]
end

function six_points()
    t0 = time(); println("== six points, momenta in three dimensions"); flush(stdout)
    rng = MersenneTwister(61); ks11, ks = kin7(rng, 6, 3)
    S7, info = closed_space7(MersenneTwister(62), ks; verbose = false)
    ch = closed_dim(so(7), 6)
    okc = info["decomposition"] && info["same models"] && all(values(info["checksL"])) && all(values(info["checksR"]))
    claim("C1", length(S7.C) == ch.S == 24 && info["hwL"] == info["hwR"] == char_hw(ch) && okc,
          @sprintf("dimension %d (characters %d); irreps of each copy as the characters %s; side checks, invertible T, equal models %s   (%.0f s)",
                   length(S7.C), ch.S, info["hwL"] == info["hwR"] == char_hw(ch), okc, time() - t0))
    SLd = decompose(info["SL"]; drop = length(info["SL"].simple)); SRd = decompose(info["SR"]; drop = length(info["SR"].simple))
    dd = sum(m * get(Dict(zip(SRd.hw, SRd.mult)), l, 0) for (l, m) in zip(SLd.hw, SLd.mult))
    claim("C1-control", dd != 24, @sprintf("with the last simple raising operator left out the multiplicities give %d", dd))
    # the same span as closed6.jl (states that share legs 3..6)
    S6, info6 = closed_space6(MersenneTwister(63), ks; share = 3, verbose = false)
    lefts, rights, comps6 = grouped_states(MersenneTwister(64), ks, 3, 8, 8)
    n = 6
    FL = evaluate_fast(S6.EL, [[coords(S6.EL.legs[i], l[i]) for i in 1:n] for l in lefts])[:, S6.colL]
    FR = evaluate_fast(S6.ER, [[coords(S6.ER.legs[i], r[i]) for i in 1:n] for r in rights])[:, S6.colR]
    V6 = bil_rows(FL, S6.C, FR); V7 = evaluate_closed_fast(S7, lefts, rights)
    r6 = rk(V6); r7 = rk(V7); r67 = rk(hcat(V6, V7))
    claim("C2", length(S6.C) == 24 && r6 == r7 == r67 == 24,
          @sprintf("closed6.jl dimension %d; on %d product states (NS and RR) rank %d, closed7.jl rank %d, jointly %d   (%.0f s)",
                   length(S6.C), length(lefts), r6, r7, r67, time() - t0))
    rng2 = MersenneTwister(65); u = rvec(rng2, size(S6.C[1], 1)); v = rvec(rng2, size(S6.C[1], 2))
    Vp = bil_rows(FL, [S6.C[1] + u * transpose(v)], FR)
    claim("C2-control", rk(hcat(V7, Vp)) == r7 + 1, "a bilinear of closed6.jl plus a random rank-one matrix is outside the span")
    # the six-point two-derivative amplitude lies in the space (Grassmann sign of the RR legs as run_closed of closed.jl)
    sg = [Fp(isodd(nf * (nf - 1) ÷ 2) ? -1 : 1) for nf in (count(x -> x[1] == :f, l) for l in lefts)]
    amp = sg .* Fp[sugra_combined(ks11, c) for c in comps6]; amp2 = sg .* Fp[sugra_combined(ks11, c; cB = Fp(-2)) for c in comps6]
    ampx = copy(amp); ampx[end] *= 2
    claim("C2b", rk(hcat(V7, amp)) == r7 && any(!iszero, amp),
          @sprintf("the six-point two-derivative amplitude lies in the space on the same %d states (%d with Ramond-Ramond legs)   (%.0f s)",
                   length(amp), count(l -> any(x -> x[1] == :f, l), lefts), time() - t0))
    claim("C2b-control", rk(hcat(V7, ampx)) == r7 + 1 && rk(hcat(V7, amp2)) == r7 + 1,
          "the amplitude doubled on one state, and with the B-field weight -2 instead of -1, are outside")
    ok, nz, okp, nzp = check_rotations(MersenneTwister(66), S7)
    claim("C3", ok, @sprintf("every basis element is invariant under a fresh generic rotation, by direct evaluation on rotated states   (%.0f s)", time() - t0))
    claim("C3-control", !okp, @sprintf("with a randomized pairing of one irrep %d basis elements are not invariant", nzp))
    # the stored space: serialized, reloaded with the engines rebuilt from the same seed, the same values
    f = joinpath(mktempdir(), "space6.jls"); save_space7(f, S7, info)
    Sl = load_space7(f, MersenneTwister(62), ks); Sx = load_space7(f, MersenneTwister(99), ks)
    Vl = evaluate_closed_fast(Sl, lefts[1:16], rights[1:16]); Vx = evaluate_closed_fast(Sx, lefts[1:16], rights[1:16])
    claim("C3b", Vl == V7[1:16, :], @sprintf("stored (%.1f MB) and reloaded with the engines rebuilt from the seed: the same values on 16 states   (%.0f s)",
                                           filesize(f) / 2^20, time() - t0))
    claim("C3b-control", Vx != V7[1:16, :], "reloaded with engines from another seed the values differ")
    return S7
end

function seven_points()
    t0 = time(); println("== seven points, momenta in three dimensions"); flush(stdout)
    rng = MersenneTwister(71); ks11, ks = kin7(rng, 7, 3)
    tb = @elapsed (res = closed_space7(MersenneTwister(72), ks; verbose = true)); S, info = res
    @printf("   build %.0f s, maxrss %.2f GB\n", tb, Sys.maxrss() / 2^30); flush(stdout)
    # supersymmetry of the engine's functionals, both copies
    r4 = MersenneTwister(73)
    ok4 = check_invariance(r4, S.EL, ks, +1) && check_invariance(r4, S.ER, ks, -1) && check_bosonic(r4, S.EL, ks, +1) && check_bosonic(r4, S.ER, ks, -1)
    ok4c = check_invariance(MersenneTwister(74), S.EL, ks, +1; control = true)
    claim("C4", ok4, @sprintf("every functional of both seven-point engines (three legs on the Fock side) is supersymmetric; E.bos are the bosonic ones   (%.0f s)", time() - t0))
    claim("C4-control", !ok4c, "without the term of the last leg the supersymmetry variation does not vanish")
    ch = closed_dim(so(7), 7)
    okc = info["decomposition"] && info["same models"] && all(values(info["checksL"])) && all(values(info["checksR"]))
    claim("C5", length(S.C) == ch.S == 640 && info["hwL"] == info["hwR"] == char_hw(ch) && okc,
          @sprintf("dimension %d (characters %d); irreps of each copy as the characters %s; side checks, invertible T, equal models %s",
                   length(S.C), ch.S, info["hwL"] == info["hwR"] == char_hw(ch), okc))
    SLd = decompose(info["SL"]; drop = 3); SRd = decompose(info["SR"]; drop = 3)
    dd = sum(m * get(Dict(zip(SRd.hw, SRd.mult)), l, 0) for (l, m) in zip(SLd.hw, SLd.mult))
    claim("C5-control", dd != 640, @sprintf("with the last simple raising operator left out the multiplicities give %d", dd))
    ok, _, okp, nzp = check_rotations(MersenneTwister(75), S)
    claim("C6", ok, @sprintf("all 640 basis elements are invariant under a fresh generic rotation (direct evaluation)   (%.0f s)", time() - t0))
    claim("C6-control", !okp, @sprintf("with a randomized pairing of one irrep %d basis elements are not invariant", nzp))
    # products of colour-ordered SYM amplitudes, A(1..7) of the left states times A(sigma) of the right states: a
    # supersymmetric, rotation-invariant bilinear of the two copies, so an element of the space (states with NS and RR legs)
    lefts, rights, _ = grouped_states(MersenneTwister(76), ks, 4, NGROUPS7[], PER7[])
    te = @elapsed (V = evaluate_closed_fast(S, lefts, rights))
    sig = [1, 3, 5, 7, 2, 4, 6]
    ta = @elapsed (tgt = Fp[amp(ks, l, collect(1:7)) * amp(ks, r, sig) for (l, r) in zip(lefts, rights)])
    tb2 = Fp[amp(ks, l, collect(1:7); beta = 2) * amp(ks, r, sig) for (l, r) in zip(lefts, rights)]
    r = rk(V); tx = copy(tgt); tx[1] *= 2; nrr = count(l -> any(x -> x[1] == :f, l), lefts)
    claim("C7", rk(hcat(V, tgt)) == r && length(tgt) > r && any(!iszero, tgt),
          @sprintf("on %d product states (%d with Ramond-Ramond legs; %d groups sharing legs 4..7) the space has rank %d (margin %d); A(1234567) At(1357246) lies in it   (rows %.0f s, amplitudes %.0f s)",
                   length(tgt), nrr, NGROUPS7[], r, length(tgt) - r, te, ta))
    claim("C7-control", rk(hcat(V, tx)) == r + 1 && rk(hcat(V, tb2)) == r + 1,
          "the product doubled on one state, and with the gluino current of the left amplitude doubled (beta = 2), are outside")
    # the two-derivative amplitude vanishes at seven points on momenta in three dimensions (it is not a test of the space)
    vals = Fp[]; vals4 = Fp[]
    for dk in (3, 4)
        k11, k10 = kin7(MersenneTwister(77), 7, dk)
        _, _, cc = grouped_states(MersenneTwister(78), k10, 7, 4, 1)
        append!(dk == 3 ? vals : vals4, [sugra_combined(k11, c) for c in cc])
    end
    claim("C8", all(iszero, vals), "the seven-point two-derivative amplitude vanishes on 4 states (NS and RR) with momenta in three dimensions")
    claim("C8-control", all(!iszero, vals4), "it does not vanish on the same kind of states with momenta in four dimensions")
    @printf("   seven points: %.0f s, maxrss %.2f GB\n", time() - t0, Sys.maxrss() / 2^30)
end
const NGROUPS7 = Ref(16); const PER7 = Ref(50)

if abspath(PROGRAM_FILE) == @__FILE__
    t0 = time()
    @printf("test_closed7.jl: Julia %s, BLAS threads %d, prime %d\n", VERSION, LinearAlgebra.BLAS.get_num_threads(), PRIME)
    secs = isempty(ARGS) ? ["six", "seven"] : ARGS
    "six" in secs && six_points()
    "seven" in secs && seven_points()
    np = count(x -> x[2], RESULTS)
    @printf("%d/%d claims passed   (%.0f s, maxrss %.2f GB)\n", np, length(RESULTS), time() - t0, Sys.maxrss() / 2^30)
    np == length(RESULTS) || exit(1)
end
