# g231.jl -- two gravitons and three three-forms at five points: the class (2,3,1), eps_11 R^2 G^2 nabla G.
# Every amplitude with an odd number of three-form legs comes from parity-odd terms.  The four-field terms contribute
#     16 B_(3.2) + L_odd                (through the Chern-Simons vertex and the graviton of the classical solution;
# t8t8R^4, E, C^X8 and B_(3.3) vanish on hhCCC), and the 42 contact amplitudes of the class enter with unknown
# coefficients; all against the space of supersymmetric amplitudes of ../susy.  States on the ten-dimensional slice:
# null gravitons on legs 1, 2 and B-fields (C_{mn 11}) on legs 3-5 (pure NS, an even number of Ramond-Ramond legs).
#   julia g231.jl [--seed S] [--states N]                        one point, ranks only
#   julia g231.jl --block B [--states N] [--seed S] [--out DIR]    one point (seed S + B, default S = 3000) written to DIR
#   julia g231.jl --merge [--out DIR]                           solve from all block files in DIR (prime: CONTACT_PRIME)
isdefined(Main, :run_g2r3) || include(joinpath(@__DIR__, "g2r3.jl"))
const L_ODD = [(Fp(-16), ["E:abcdefghijk", "R:abml", "D:cdeno", "D:fghnl", "D:mijko"])]

"pointdata with the epsilon node of ../contact appended (coordinate basis, components as in contact/fourpoint.jl)"
function pointdata_eps(pt::Eight.Point)
    pd = pointdata(pt); nv = size(pd.gram, 1); D = 11
    gram = zeros(Fp, nv + D, nv + D); gram[1:nv, 1:nv] = pd.gram
    for a in 1:D, x in 1:nv
        gram[nv+a, x] = pt.vecs[x][a]; gram[x, nv+a] = gram[nv+a, x]
    end
    return Contact.PointData(gram, vcat(pd.nodevecs, [collect(nv+1:nv+D)]), pd.kidx, pd.mand)
end

function run_g231(; seed::Int = 1, nst::Int = 12)
    n = 5; rng = MersenneTwister(seed); t0 = time(); z = zero(Fp); e11 = vcat(zeros(Fp, 10), one(Fp))
    ks11 = [Fp.(k) for k in random_kinematics(rng, n, 11; dk = 10)]; ks = [k[1:10] for k in ks11]
    S, _ = closed_space(rng, ks); nc = length(S.C)
    c = Contact.ClassSpec("hhCCC", 1, true); grp = Contact.group_of(c); reps = Contact.orbit_representatives(Contact.enumerate_patterns(c), grp)
    @printf("seed %d: closed space of dimension %d, %d orbits of (2,3,1)   (%.0f s)\n", seed, nc, length(reps), time() - t0); flush(stdout)
    b32 = [(Fp(cf), PPS_DF2R2[i]) for (i, cf) in PPS_32]; b33 = [(Fp(cf), PPS_DF4[i]) for (i, cf) in PPS_33]
    V = zeros(Fp, nst, nc); O = zeros(Fp, nst, length(reps)); m2 = zeros(Fp, nst); k32 = zeros(Fp, nst); kodd = zeros(Fp, nst); k33 = zeros(Fp, nst)
    tt = zeros(4)
    for s in 1:nst
        eps = [null_pol(rng, ks[i]) for i in 1:2]; ab = [(trans_pol(rng, ks[i]), trans_pol(rng, ks[i])) for i in 3:5]
        t = time()
        for sg in Iterators.product((1, -1), (1, -1), (1, -1))           # (a, b) - (b, a) on each B leg
            l = Any[(:b, e) for e in eps]; r = copy(l)
            for j in 1:3
                x, y = sg[j] == 1 ? ab[j] : reverse(ab[j]); push!(l, (:b, x)); push!(r, (:b, y))
            end
            V[s, :] .+= prod(sg) .* vec(evaluate_closed(S, [l], [r]))
        end
        tt[1] += time() - t; t = time()
        pols = vcat([[vcat(e, z), vcat(e, z)] for e in eps], [[vcat(x, z), vcat(y, z), e11] for (x, y) in ab])
        pt = point_from("hhCCC", ks11, pols); st = classical(pt); w = -(Fp(1) / Fp(4))          # graviton 1/2 each, cB^3 = -1
        m2[s] = w * amplitude(ks11, pt.es, pt.cs)[1]
        k32[s] = w * amplitude8(pt, st, b32); k33[s] = w * amplitude8(pt, st, b33); tt[2] += time() - t; t = time()
        kodd[s] = w * amplitude8_eps(pt, st, L_ODD); tt[3] += time() - t; t = time()
        pd = pointdata_eps(pt)
        for (i, p) in enumerate(reps)
            O[s, i] = w * Contact.orbit_sum(p, pd, grp)
        end
        tt[4] += time() - t
        (s <= 2 || s % 10 == 0) && (@printf("   state %d   (%.0f s)\n", s, time() - t0); flush(stdout))
    end
    @printf("   per state: supersymmetric space %.1f s, (3.2) and (3.3) %.1f s, L_odd %.1f s, contact orbits %.1f s\n", (tt ./ nst)...)
    rk(M) = rank_modp!(copy(M))[1]
    r = rk(V); rO = rk(O); rVO = rk(hcat(V, O)); K = Fp(16) .* k32 .+ kodd
    @printf("   rank of the space on %d states: %d;  two-derivative amplitude in it: %s;  (3.3) vanishes: %s\n", nst, r, rk(hcat(V, m2)) == r, all(iszero, k33))
    @printf("   rank of the %d contact columns: %d;  together with the space: %d  (conditions left: %d)\n", length(reps), rO, rVO, nst - rVO)
    @printf("   in the span of space + contact terms:  16 (3.2) + L_odd %s;  16 (3.2) - L_odd %s;  (3.2) alone %s;  L_odd alone %s;  without contact terms %s\n",
            rk(hcat(V, O, K)) == rVO, rk(hcat(V, O, Fp(16) .* k32 .- kodd)) == rVO, rk(hcat(V, O, k32)) == rVO, rk(hcat(V, O, kodd)) == rVO, rk(hcat(V, K)) == r)
    return Dict("rank" => r, "rO" => rO, "rVO" => rVO, "V" => V, "O" => O, "K" => (k32, kodd), "m2" => m2, "k33" => k33)
end

"one kinematic point (seed + block), written to dir/g231_p<prime>_b<block>.txt: per state the rows V, m2, k32, kodd, O"
function run_block_g231(block::Int, dir::String; nst::Int = 40, seed::Int = 3000)
    res = run_g231(; seed = seed + block, nst = nst); mkpath(dir)
    file = joinpath(dir, "g231_p$(PRIME)_b$(block).txt"); tmp = file * ".part"; k32, kodd = res["K"]
    open(tmp, "w") do io
        println(io, "# g231 prime ", PRIME, " block ", block, " seed ", seed + block, " states ", nst, " space ", size(res["V"], 2), " known 3 orbits ", size(res["O"], 2))
        for s in 1:nst
            println(io, join((x.v for x in vcat(res["V"][s, :], [res["m2"][s], k32[s], kodd[s]], res["O"][s, :])), " "))
        end
    end
    mv(tmp, file; force = true)
    return file
end

"""
All complete block files in `dir`: the coefficients of the space are eliminated at each point with the left null space
of V; the conditions N (w32 k32 + wodd kodd + O c) = 0 are stacked; consistency for (16, 1) and controls; solution.
"""
function solve_g231(dir::String; points = nothing)
    files = sort(filter(f -> startswith(f, "g231_p$(PRIME)_b") && endswith(f, ".txt"), readdir(dir)))
    points === nothing || (files = files[1:min(points, length(files))])
    NO = Matrix{Fp}[]; N32 = Matrix{Fp}[]; Nodd = Matrix{Fp}[]; ok2 = true
    for f in files
        lines = readlines(joinpath(dir, f)); h = split(lines[1]); nc = parse(Int, h[findfirst(==("space"), h)+1])
        M = reduce(vcat, [permutedims(Fp.(parse.(Int, split(l)))) for l in lines[2:end]])
        N = permutedims(kernel_modp(permutedims(M[:, 1:nc])))
        ok2 &= all(iszero, N * M[:, nc+1])
        push!(N32, reshape(N * M[:, nc+2], :, 1)); push!(Nodd, reshape(N * M[:, nc+3], :, 1)); push!(NO, N * M[:, nc+4:end])
    end
    A = reduce(vcat, NO); k32 = vec(reduce(vcat, N32)); kodd = vec(reduce(vcat, Nodd)); rk(M) = rank_modp!(copy(M))[1]
    r = rk(A); res = Dict{String,Any}("points" => length(files), "conditions" => size(A, 1), "rank" => r, "two" => ok2)
    @printf("(2,3,1): %d points, %d conditions, %d orbits; rank of the contact terms in the conditions %d; two-derivative amplitude in the space at every point: %s\n",
            length(files), size(A, 1), size(A, 2), r, ok2)
    for (w32, wo) in ((16, 1), (16, -1), (16, 0), (0, 1), (8, 1))
        ok = rk(hcat(A, Fp(w32) .* k32 .+ Fp(wo) .* kodd)) == r; res["consistent_$(w32)_$(wo)"] = ok
        @printf("   %d (3.2) + %d L_odd + contact terms supersymmetric: %s\n", w32, wo, ok)
    end
    if res["consistent_16_1"]
        R, piv = rref_modp(hcat(A, -(Fp(16) .* k32 .+ kodd)))
        sol = [(p, rational_reconstruct(R[i, end])) for (i, p) in enumerate(piv) if p <= size(A, 2)]
        println("   solution on the pivot orbits (orbit index => coefficient, the other orbits set to zero):")
        println("   ", join(("$p => $c" for (p, c) in sol), ",  ")); res["solution"] = sol
    end
    return res
end

if abspath(PROGRAM_FILE) == @__FILE__
    arg(name, d) = (i = findfirst(==(name), ARGS); i === nothing ? d : parse(Int, ARGS[i+1]))
    sarg(name, d) = (i = findfirst(==(name), ARGS); i === nothing ? d : ARGS[i+1])
    if "--merge" in ARGS
        solve_g231(sarg("--out", "blocks_g231"))
    elseif "--block" in ARGS
        run_block_g231(arg("--block", 0), sarg("--out", "blocks_g231"); nst = arg("--states", 40), seed = arg("--seed", 3000))
    else
        run_g231(; seed = arg("--seed", 1), nst = arg("--states", 12))
    end
end
