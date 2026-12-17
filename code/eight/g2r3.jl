# g2r3.jl -- three gravitons and two three-forms at five points: the amplitude of the four-field terms
#     t8 t8 R^4 + E/4 + 16 B_(3.2)        (B_(3.2): the (nabla G)^2 R^2 bracket of Peeters-Plefka-Stern)
# on the classical solution, plus the contact amplitudes of G^2 R^3 with unknown coefficients, against the space of
# supersymmetric amplitudes of ../susy.  One kinematic point on the ten-dimensional slice; NS states with two B-fields
# (C_{mn 11}) on legs 4, 5 and null gravitons on legs 1-3.  Writes nothing; prints ranks and timings.
#   julia g2r3.jl [--seed S] [--states N]                       one point, ranks only
#   julia g2r3.jl --block B [--states N] [--seed S] [--out DIR]   one point (seed S + B, default S = 2000) written to DIR
#   julia g2r3.jl --rr [--gravitons G] [--targets T]           Ramond-Ramond states (pure C_{mnp}); with --block: seed S + 500 + B, file b rr<B>
#   julia g2r3.jl --merge [--out DIR]                          solve from all block files in DIR (prime: CONTACT_PRIME)
isdefined(Main, :run_five) || include(joinpath(@__DIR__, "fivegravitons.jl"))
isdefined(Main, :PPS_32) || include(joinpath(@__DIR__, "../contact/pps_data.jl"))
isdefined(Main, :EULER_FULL) || include(joinpath(@__DIR__, "euler_full_data.jl"))

isdefined(Main, :pointdata) || include(joinpath(@__DIR__, "g2r3_point.jl"))

function run_g2r3(; seed::Int = 1, nst::Int = 8)
    n = 5; rng = MersenneTwister(seed); t0 = time(); z = zero(Fp); half = Fp(1) / Fp(2); e11 = vcat(zeros(Fp, 10), one(Fp))
    ks11 = [Fp.(k) for k in random_kinematics(rng, n, 11; dk = 10)]; ks = [k[1:10] for k in ks11]
    S, _ = closed_space(rng, ks); nc = length(S.C)
    c = Contact.ClassSpec("hhhCC", 0, false); grp = Contact.group_of(c); reps = Contact.orbit_representatives(Contact.enumerate_patterns(c), grp)
    @printf("seed %d: closed space of dimension %d, %d orbits of G^2 R^3   (%.0f s)\n", seed, nc, length(reps), time() - t0); flush(stdout)
    t8 = t8t8_monomials(); eu = [(Fp(cf), f) for (cf, f) in EULER]; ef = [(Fp(cf), f) for (cf, f) in EULER_FULL]; b32 = [(Fp(cf), PPS_DF2R2[i]) for (i, cf) in PPS_32]
    V = zeros(Fp, nst, nc); O = zeros(Fp, nst, length(reps)); m2 = zeros(Fp, nst); k8 = zeros(Fp, nst); kE = zeros(Fp, nst); k32 = zeros(Fp, nst); kF = zeros(Fp, nst)
    tt = zeros(5)
    for s in 1:nst
        eps = [null_pol(rng, ks[i]) for i in 1:3]; ab = [(trans_pol(rng, ks[i]), trans_pol(rng, ks[i])) for i in 4:5]
        t = time()
        for s4 in (1, -1), s5 in (1, -1)                                   # (a, b) - (b, a) on each B leg
            l = Any[(:b, e) for e in eps]; r = copy(l)
            for (j, sg) in ((1, s4), (2, s5))
                x, y = sg == 1 ? ab[j] : reverse(ab[j]); push!(l, (:b, x)); push!(r, (:b, y))
            end
            V[s, :] .+= (s4 * s5) .* vec(evaluate_closed(S, [l], [r]))
        end
        tt[1] += time() - t; t = time()
        pols = vcat([[vcat(e, z), vcat(e, z)] for e in eps], [[vcat(x, z), vcat(y, z), e11] for (x, y) in ab])
        pt = point_from("hhhCC", ks11, pols); st = classical(pt); w = half^3                      # cB^2 = 1
        m2[s] = w * amplitude(ks11, pt.es, pt.cs)[1]
        k8[s] = w * amplitude8(pt, st, t8); kE[s] = w * amplitude8(pt, st, eu); kF[s] = w * amplitude8(pt, st, ef); tt[2] += time() - t; t = time()
        k32[s] = w * amplitude8(pt, st, b32); tt[3] += time() - t; t = time()
        pd = pointdata(pt)
        for (i, p) in enumerate(reps)
            O[s, i] = w * Contact.orbit_sum(p, pd, grp)
        end
        tt[4] += time() - t
        (s <= 2 || s % 10 == 0) && (@printf("   state %d   (%.0f s)\n", s, time() - t0); flush(stdout))
    end
    @printf("   per state: supersymmetric space %.1f s, t8t8R^4 and E %.1f s, (3.2) %.1f s, contact orbits %.1f s\n", (tt[1:4] ./ nst)...)
    rk(M) = rank_modp!(copy(M))[1]
    r = rk(V); rO = rk(O); rVO = rk(hcat(V, O)); K = k8 .+ kE ./ Fp(4) .+ Fp(16) .* k32
    @printf("   rank of the space on %d states: %d;  two-derivative amplitude in it: %s\n", nst, r, rk(hcat(V, m2)) == r)
    @printf("   rank of the %d contact columns: %d;  together with the space: %d  (conditions left: %d)\n", length(reps), rO, rVO, nst - rVO)
    @printf("   in the span of space + contact terms:  full four-field combination %s;  t8t8R^4 alone %s;  with 8 instead of 16 for (3.2) %s;  without contact terms %s\n",
            rk(hcat(V, O, K)) == rVO, rk(hcat(V, O, k8)) == rVO, rk(hcat(V, O, k8 .+ kE ./ Fp(4) .+ Fp(8) .* k32)) == rVO, rk(hcat(V, K)) == r)
    return Dict("rank" => r, "rO" => rO, "rVO" => rVO, "V" => V, "O" => O, "K" => (k8, kE, k32), "kF" => kF, "m2" => m2)
end

# ---- Ramond-Ramond states -------------------------------------------------------------------------------------
"eleven-dimensional content of the product state (u, ut) in the gauge q: a_m (e_{m 11} = a_m / 8) and x_{npr}, n < p < r (C = x / 8), as in ../susy/doublecopy.jl"
function rr_fields(k, q, u, ut)
    kq = mdot(k, q); qu = [lower(m) * q[m] for m in 1:10]; a = zeros(Fp, 10); x = Fp[]
    for m in 1:10, n in 1:10
        m == n && continue
        a[m] -= lower(m) * lower(n) * SYM.cgam(ut, (m, n), u) * qu[n] / kq
    end
    for n in 1:10, p in n+1:10, r in p+1:10
        y = zero(Fp)
        for m in 1:10
            (m == n || m == p || m == r) && continue
            y += qu[m] * lower(m) * lower(n) * lower(p) * lower(r) * SYM.cgam(ut, (m, n, p, r), u)
        end
        push!(x, y / kq)
    end
    return a, x
end

"spinor bases of a leg and the matrix that sends the 64 coefficients X_ij of sum_ij X_ij (u_i, ut_j) to (a, C)"
function rr_basis(rng, k, q)
    us = [weyl(slash(k, rvec(rng, 32)), +1) for _ in 1:8]; uts = [weyl(slash(k, rvec(rng, 32)), -1) for _ in 1:8]
    A = zeros(Fp, 130, 64)
    for i in 1:8, j in 1:8
        a, x = rr_fields(k, q, us[i], uts[j]); A[:, 8*(i-1)+j] = vcat(a, x ./ Fp(8))
    end
    return us, uts, A
end

"coefficients X (8 x 8) of the product states that make the pure three-form C = u1 ^ u2 ^ u3 (u's transverse to k and q)"
function rr_target(A, u::Vector{Vector{Fp}})
    b = zeros(Fp, 130); i = 10
    for n in 1:10, p in n+1:10, r in p+1:10
        i += 1
        b[i] = u[1][n] * (u[2][p] * u[3][r] - u[2][r] * u[3][p]) - u[1][p] * (u[2][n] * u[3][r] - u[2][r] * u[3][n]) + u[1][r] * (u[2][n] * u[3][p] - u[2][p] * u[3][n])
    end
    R, piv = rref_modp(hcat(A, b)); (length(piv) == 64 && piv[end] <= 64) || error("rr_target: rank $(length(piv)), or the target is not in the image")
    return permutedims(reshape(R[1:64, end], 8, 8))                               # X[i, j]
end

"vector transverse to k and q"
function trans2(rng, k, q)
    v = rvec(rng, 10); v = v .- (mdot(v, k) / mdot(q, k)) .* q
    return v .- ((mdot(v, q) - mdot(q, q) * mdot(v, k) / mdot(q, k)) / mdot(q, k)) .* k
end

"""
The same system on Ramond-Ramond states: legs 4, 5 carry pure three-forms C_{mnp} = u1 ^ u2 ^ u3 with ten-dimensional
indices, written as combinations of product states (u_i, ut_j) so that the components e_{m 11} cancel.  For each of
`ng` choices of graviton polarizations the left and right invariants are evaluated on the 64 + 64 spinor states of
legs 4, 5 once, and `nt` targets are then formed from them.
"""
function run_g2r3_rr(; seed::Int = 1, ng::Int = 2, nt::Int = 4)
    n = 5; rng = MersenneTwister(seed); t0 = time(); z = zero(Fp); half = Fp(1) / Fp(2)
    ks11 = [Fp.(k) for k in random_kinematics(rng, n, 11; dk = 10)]; ks = [k[1:10] for k in ks11]
    S, _ = closed_space(rng, ks); nc = length(S.C)
    c = Contact.ClassSpec("hhhCC", 0, false); grp = Contact.group_of(c); reps = Contact.orbit_representatives(Contact.enumerate_patterns(c), grp)
    t8 = t8t8_monomials(); eu = [(Fp(cf), f) for (cf, f) in EULER]; ef = [(Fp(cf), f) for (cf, f) in EULER_FULL]; b32 = [(Fp(cf), PPS_DF2R2[i]) for (i, cf) in PPS_32]
    qs = [rvec(rng, 10) for _ in 4:5]; bas = [rr_basis(rng, ks[3+j], qs[j]) for j in 1:2]
    @printf("seed %d (Ramond-Ramond): closed space of dimension %d, spinor bases done   (%.0f s)\n", seed, nc, time() - t0); flush(stdout)
    nst = ng * nt; V = zeros(Fp, nst, nc); O = zeros(Fp, nst, length(reps)); m2 = zeros(Fp, nst); k8 = zeros(Fp, nst); kE = zeros(Fp, nst); k32 = zeros(Fp, nst); kF = zeros(Fp, nst)
    for g in 1:ng
        eps = [null_pol(rng, ks[i]) for i in 1:3]
        cl(E, sts) = [[coords(E.legs[i], st[i]) for i in 1:n] for st in sts]
        Ls = [Any[(:b, eps[1]), (:b, eps[2]), (:b, eps[3]), (:f, bas[1][1][i]), (:f, bas[2][1][k])] for i in 1:8 for k in 1:8]
        Rs = [Any[(:b, eps[1]), (:b, eps[2]), (:b, eps[3]), (:f, bas[1][2][j]), (:f, bas[2][2][l])] for j in 1:8 for l in 1:8]
        FL = evaluate(S.EL, cl(S.EL, Ls))[:, S.colL]; FR = evaluate(S.ER, cl(S.ER, Rs))[:, S.colR]          # rows (i, k) and (j, l)
        W = [FL * cc * permutedims(FR) for cc in S.C]                                                       # W[c][(i,k), (j,l)]
        @printf("   graviton configuration %d: invariants on 64 + 64 spinor states   (%.0f s)\n", g, time() - t0); flush(stdout)
        for t in 1:nt
            s = (g - 1) * nt + t
            us = [[trans2(rng, ks[3+j], qs[j]) for _ in 1:3] for j in 1:2]
            X4 = rr_target(bas[1][3], us[1]); X5 = rr_target(bas[2][3], us[2])
            for cidx in 1:nc
                x = zero(Fp)
                for i in 1:8, k in 1:8, j in 1:8, l in 1:8
                    x += X4[i, j] * X5[k, l] * W[cidx][8*(i-1)+k, 8*(j-1)+l]
                end
                V[s, cidx] = -x                                                    # Grassmann sign of two Ramond-Ramond legs, as in ../susy/closed.jl
            end
            pols = vcat([[vcat(e, z), vcat(e, z)] for e in eps], [[vcat(u, z) for u in us[j]] for j in 1:2])
            pt = point_from("hhhCC", ks11, pols); st = classical(pt); w = half^3
            m2[s] = w * amplitude(ks11, pt.es, pt.cs)[1]
            k8[s] = w * amplitude8(pt, st, t8); kE[s] = w * amplitude8(pt, st, eu); kF[s] = w * amplitude8(pt, st, ef); k32[s] = w * amplitude8(pt, st, b32)
            pd = pointdata(pt)
            for (i, p) in enumerate(reps)
                O[s, i] = w * Contact.orbit_sum(p, pd, grp)
            end
        end
        @printf("   %d targets done   (%.0f s)\n", nt, time() - t0); flush(stdout)
    end
    rk(M) = rank_modp!(copy(M))[1]; r = rk(V)
    @printf("   rank of the space on %d states: %d;  two-derivative amplitude in it: %s;  rank of the contact columns %d, with the space %d\n",
            nst, r, rk(hcat(V, m2)) == r, rk(O), rk(hcat(V, O)))
    return Dict("rank" => r, "V" => V, "O" => O, "K" => (k8, kE, k32), "kF" => kF, "m2" => m2, "two" => rk(hcat(V, m2)) == r)
end

"one kinematic point (seed + block), written to dir/g2r3_p<prime>_b<block>.txt: per state the rows V, O and m2, k8, kE, k32, kF (kF: E with its Ricci terms; files without 'known 5' in the header lack it)"
function run_block_g2r3(block::Int, dir::String; nst::Int = 40, seed::Int = 2000, rr::Bool = false, ng::Int = 4)
    res = rr ? run_g2r3_rr(; seed = seed + 500 + block, ng = ng, nt = nst ÷ ng) : run_g2r3(; seed = seed + block, nst = nst); mkpath(dir)
    nst = size(res["V"], 1); file = joinpath(dir, "g2r3_p$(PRIME)_b$(rr ? "rr" : "")$(block).txt"); tmp = file * ".part"; k8, kE, k32 = res["K"]
    open(tmp, "w") do io
        println(io, "# g2r3 prime ", PRIME, " block ", rr ? "rr" : "", block, " seed ", seed + (rr ? 500 : 0) + block, " states ", nst, " space ", size(res["V"], 2), " known 5 orbits ", size(res["O"], 2))
        for s in 1:nst
            println(io, join((x.v for x in vcat(res["V"][s, :], [res["m2"][s], k8[s], kE[s], k32[s], res["kF"][s]], res["O"][s, :])), " "))
        end
    end
    mv(tmp, file; force = true)
    return file
end

"""
All complete block files in `dir`: at each point the coefficients of the space are eliminated with the left null
space of V, and the conditions  N (K + O c) = 0  are stacked.  Reports the rank of the contact columns in the
conditions, whether the system is consistent for K = k8 + kE/4 + w k32 (w = 16 and controls), and the solution on
the pivot orbits.
"""
function solve_g2r3(dir::String; ws = [16, 8, 0], points = nothing)
    files = sort(filter(f -> startswith(f, "g2r3_p$(PRIME)_b") && endswith(f, ".txt"), readdir(dir)))
    points === nothing || (files = files[1:min(points, length(files))])
    NO = Matrix{Fp}[]; Nk = [Matrix{Fp}[] for _ in 1:4]; nc = 0; ok2 = true; full = true
    for f in files
        lines = readlines(joinpath(dir, f)); h = split(lines[1]); nc = parse(Int, h[findfirst(==("space"), h)+1])
        nk = (i = findfirst(==("known"), h); i === nothing ? 4 : parse(Int, h[i+1])); full &= nk == 5
        M = reduce(vcat, [permutedims(Fp.(parse.(Int, split(l)))) for l in lines[2:end]])
        V = M[:, 1:nc]; N = permutedims(kernel_modp(permutedims(V)))                    # N V = 0
        ok2 &= all(iszero, N * M[:, nc+1])
        for a in 1:(nk - 1)
            push!(Nk[a], reshape(N * M[:, nc+1+a], :, 1))
        end
        push!(NO, N * M[:, nc+nk+1:end])
    end
    A = reduce(vcat, NO); k8, kE, k32 = (reduce(vcat, Nk[a]) for a in 1:3); rk(M) = rank_modp!(copy(M))[1]
    r = rk(A); res = Dict{String,Any}("points" => length(files), "conditions" => size(A, 1), "rank" => r, "two" => ok2)
    @printf("G^2 R^3: %d points, %d conditions, %d orbits; rank of the contact terms in the conditions %d; two-derivative amplitude in the space at every point: %s\n",
            length(files), size(A, 1), size(A, 2), r, ok2)
    for w in ws
        b = k8 .+ kE ./ Fp(4) .+ Fp(w) .* k32; res["consistent$w"] = rk(hcat(A, b)) == r
        @printf("   t8t8R^4 + E/4 + %d (3.2) + contact terms supersymmetric: %s\n", w, res["consistent$w"])
    end
    res["consistent_t8"] = rk(hcat(A, k8 .+ Fp(16) .* k32)) == r
    @printf("   without E: %s\n", res["consistent_t8"])
    function solution(kx, name)
        R, piv = rref_modp(hcat(A, -(k8 .+ kx ./ Fp(4) .+ Fp(16) .* k32)))
        sol = [(p, rational_reconstruct(R[i, end])) for (i, p) in enumerate(piv) if p <= size(A, 2)]
        println("   solution, ", name, ", on the pivot orbits (orbit index => coefficient, the other orbits set to zero):")
        println("   ", join(("$p => $c" for (p, c) in sol), ",  "))
        return sol
    end
    res["consistent16"] && (res["solution"] = solution(kE, "E without Ricci terms"))
    if full
        kF = reduce(vcat, Nk[4]); res["consistent_full"] = rk(hcat(A, k8 .+ kF ./ Fp(4) .+ Fp(16) .* k32)) == r
        @printf("   with the full Lovelock density (Ricci terms kept) in place of E: %s\n", res["consistent_full"])
        res["consistent_full"] && (res["solution_full"] = solution(kF, "Lovelock scheme (E with Ricci terms)"))
    else
        println("   (some block files lack the column of E with Ricci terms: no solution in the Lovelock scheme)")
    end
    return res
end

if abspath(PROGRAM_FILE) == @__FILE__
    arg(name, d) = (i = findfirst(==(name), ARGS); i === nothing ? d : parse(Int, ARGS[i+1]))
    sarg(name, d) = (i = findfirst(==(name), ARGS); i === nothing ? d : ARGS[i+1])
    if "--merge" in ARGS
        solve_g2r3(sarg("--out", "blocks_g2r3"))
    elseif "--block" in ARGS
        run_block_g2r3(arg("--block", 0), sarg("--out", "blocks_g2r3"); nst = arg("--states", 40), rr = "--rr" in ARGS, ng = arg("--gravitons", 4), seed = arg("--seed", 2000))
    elseif "--rr" in ARGS
        run_g2r3_rr(; seed = arg("--seed", 1), ng = arg("--gravitons", 2), nt = arg("--targets", 4))
    else
        run_g2r3(; seed = arg("--seed", 1), nst = arg("--states", 8))
    end
end
