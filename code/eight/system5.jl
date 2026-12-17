# system5.jl -- the five-point linear system of a five-field class on NS states of the ten-dimensional slice:
# null gravitons on the first legs, B-fields (C_{mn 11}) on the others.  The four-field terms on the classical solution
# (named operators with the weights of t8t8R^4 + 16 B_(3.2) + 8/3 B_(3.3) + L_odd) plus the independent contact
# amplitudes of the class (pivot orbits, the pivot file of inputs.jl) against the space of supersymmetric amplitudes of ../susy.
#   julia system5.jl <class> [--seed S] [--states N]                       one point, ranks only
#   julia system5.jl <class> --block B [--states N] [--seed S] [--out DIR]   one point written to DIR
#   julia system5.jl <class> --rr [--gravitons G] [--targets T]             Ramond-Ramond three-forms on the last two legs
#                    (with --block: seed S + 500 + B, file b rr<B>; G configurations of the other legs, N / G targets each)
#   julia system5.jl <class> --merge [--out DIR] [--save FILE]              solve from the block files (prime: CONTACT_PRIME);
#        FILE: the report with the solution, which covariant5.jl, basis053.jl and system6.jl read (inputs.jl, solution5:
#        ../output/<class>/solution.txt)
# <class>: g231 (hhCCC, parity odd), g053 (CCCCC, parity odd) or g142 (hCCCC); NS states: B-fields on all three-form legs.
isdefined(Main, :pointdata_eps) || include(joinpath(@__DIR__, "g231.jl"))
isdefined(Main, :class_pivots) || include(joinpath(@__DIR__, "inputs.jl"))

b32_ops() = [(Fp(cf), PPS_DF2R2[i]) for (i, cf) in PPS_32]
b33_ops() = [(Fp(cf), PPS_DF4[i]) for (i, cf) in PPS_33]
"class => (legs, contact class, operators (name, evaluator, monomials), weights of the supersymmetric combination, controls)"
const SYSTEMS = Dict(
    "g231" => ("hhCCC", Contact.ClassSpec("hhCCC", 1, true),
               [("B32", amplitude8, b32_ops), ("Lodd", amplitude8_eps, () -> L_ODD), ("B33", amplitude8, b33_ops)],
               [16, 1, 0], [[16, -1, 0], [16, 0, 0], [0, 1, 0], [8, 1, 0]]),
    "g053" => ("CCCCC", Contact.ClassSpec("CCCCC", 3, true),
               [("B33", amplitude8, b33_ops), ("Lodd", amplitude8_eps, () -> L_ODD), ("B32", amplitude8, b32_ops)],
               [8 // 3, 1, 0], [[8 // 3, -1, 0], [8 // 3, 0, 0], [0, 1, 0], [4 // 3, 1, 0]]),
    "g142" => ("hCCCC", Contact.ClassSpec("hCCCC", 2, false),
               [("B32", amplitude8, b32_ops), ("B33", amplitude8, b33_ops), ("Lodd", amplitude8_eps, () -> L_ODD)],
               [16, 8 // 3, 1], [[16, 8 // 3, -1], [16, 8 // 3, 0], [8, 8 // 3, 1], [16, 4 // 3, 1]]))
fr(q::Real) = (r = Rational{Int}(q); Fp(numerator(r)) / Fp(denominator(r)))

function run_system5(name::String; seed::Int = 1, nst::Int = 12)
    legs, c, ops, wts, _ = SYSTEMS[name]; n = 5; nh = count(==('h'), legs); nB = n - nh
    rng = MersenneTwister(seed); t0 = time(); z = zero(Fp); e11 = vcat(zeros(Fp, 10), one(Fp))
    ks11 = [Fp.(k) for k in random_kinematics(rng, n, 11; dk = 10)]; ks = [k[1:10] for k in ks11]
    S, _ = closed_space(rng, ks); nc = length(S.C)
    grp = Contact.group_of(c); reps = Contact.orbit_representatives(Contact.enumerate_patterns(c), grp)
    length(reps) == class_norbits(legs) || error("orbit enumeration changed: $(length(reps)) orbits")
    reps = reps[class_pivots(legs)]; mons = [f() for (_, _, f) in ops]
    @printf("%s seed %d: closed space of dimension %d, %d independent contact orbits   (%.0f s)\n", name, seed, nc, length(reps), time() - t0); flush(stdout)
    V = zeros(Fp, nst, nc); O = zeros(Fp, nst, length(reps)); m2 = zeros(Fp, nst); K = zeros(Fp, nst, length(ops)); tt = zeros(2 + length(ops))
    w = (Fp(1) / Fp(2))^nh * Fp(-1)^nB                                                     # graviton 1/2 each, c_B = -1 each
    for s in 1:nst
        eps = [null_pol(rng, ks[i]) for i in 1:nh]; ab = [(trans_pol(rng, ks[i]), trans_pol(rng, ks[i])) for i in nh+1:n]
        t = time()
        for sg in Iterators.product(ntuple(_ -> (1, -1), nB)...)                       # (a, b) - (b, a) on each B leg
            l = Any[(:b, e) for e in eps]; r = copy(l)
            for j in 1:nB
                x, y = sg[j] == 1 ? ab[j] : reverse(ab[j]); push!(l, (:b, x)); push!(r, (:b, y))
            end
            V[s, :] .+= prod(sg) .* vec(evaluate_closed(S, [l], [r]))
        end
        tt[1] += time() - t
        pols = vcat([[vcat(e, z), vcat(e, z)] for e in eps], [[vcat(x, z), vcat(y, z), e11] for (x, y) in ab])
        pt = point_from(legs, ks11, pols); st = classical(pt)
        m2[s] = w * amplitude(ks11, pt.es, pt.cs)[1]
        for (j, (_, ev, _)) in enumerate(ops)
            t = time(); K[s, j] = w * ev(pt, st, mons[j]); tt[2+j] += time() - t
        end
        t = time(); pd = c.eps ? pointdata_eps(pt) : pointdata(pt)
        for (i, p) in enumerate(reps)
            O[s, i] = w * Contact.orbit_sum(p, pd, grp)
        end
        tt[2] += time() - t
        (s <= 2 || s % 10 == 0) && (@printf("   state %d   (%.0f s)\n", s, time() - t0); flush(stdout))
    end
    @printf("   per state: supersymmetric space %.1f s, contact orbits %.1f s, %s\n", tt[1] / nst, tt[2] / nst,
            join(("$(ops[j][1]) $(round(tt[2+j] / nst, digits = 1)) s" for j in eachindex(ops)), ", "))
    rk(M) = rank_modp!(copy(M))[1]; r = rk(V); rVO = rk(hcat(V, O)); Kw = K * fr.(wts)
    @printf("   rank of the space on %d states: %d;  two-derivative amplitude in it: %s;  operators non-zero: %s\n", nst, r, rk(hcat(V, m2)) == r,
            join(("$(ops[j][1]) $(!all(iszero, K[:, j]))" for j in eachindex(ops)), ", "))
    @printf("   rank of the contact columns %d, with the space %d (conditions left %d);  supersymmetric combination in the span: %s, without contact terms: %s\n",
            rk(O), rVO, nst - rVO, rk(hcat(V, O, Kw)) == rVO, rk(hcat(V, Kw)) == r)
    return Dict("V" => V, "O" => O, "K" => K, "m2" => m2)
end

"""
The same system with Ramond-Ramond three-forms C_{mnp} on the last two legs (B-fields on the others): for each of `ng`
configurations of the bosonic legs the invariants are evaluated on the 64 + 64 spinor states of the two RR legs for
every ordering of the B-fields, and `nt` pure three-form targets are then formed (as in g2r3.jl, `run_g2r3_rr`).
"""
function run_system5_rr(name::String; seed::Int = 1, ng::Int = 2, nt::Int = 8)
    legs, c, ops, wts, _ = SYSTEMS[name]; n = 5; nh = count(==('h'), legs); nB = n - nh - 2
    rng = MersenneTwister(seed); t0 = time(); z = zero(Fp); e11 = vcat(zeros(Fp, 10), one(Fp))
    ks11 = [Fp.(k) for k in random_kinematics(rng, n, 11; dk = 10)]; ks = [k[1:10] for k in ks11]
    S, _ = closed_space(rng, ks); nc = length(S.C)
    grp = Contact.group_of(c); reps = Contact.orbit_representatives(Contact.enumerate_patterns(c), grp)
    length(reps) == class_norbits(legs) || error("orbit enumeration changed: $(length(reps)) orbits")
    reps = reps[class_pivots(legs)]; mons = [f() for (_, _, f) in ops]
    qs = [rvec(rng, 10) for _ in 1:2]; bas = [rr_basis(rng, ks[n-2+j], qs[j]) for j in 1:2]
    @printf("%s seed %d (Ramond-Ramond on legs %d, %d): closed space of dimension %d, %d independent contact orbits   (%.0f s)\n",
            name, seed, n - 1, n, nc, length(reps), time() - t0); flush(stdout)
    nst = ng * nt; V = zeros(Fp, nst, nc); O = zeros(Fp, nst, length(reps)); m2 = zeros(Fp, nst); K = zeros(Fp, nst, length(ops))
    w = (Fp(1) / Fp(2))^nh * Fp(-1)^nB
    cl(E, sts) = [[coords(E.legs[i], st[i]) for i in 1:n] for st in sts]
    for g in 1:ng
        eps = [null_pol(rng, ks[i]) for i in 1:nh]; ab = [(trans_pol(rng, ks[i]), trans_pol(rng, ks[i])) for i in nh+1:nh+nB]
        W = [zeros(Fp, 64, 64) for _ in 1:nc]
        for sg in Iterators.product(ntuple(_ -> (1, -1), nB)...)
            l = Any[(:b, e) for e in eps]; r = copy(l)
            for j in 1:nB
                x, y = sg[j] == 1 ? ab[j] : reverse(ab[j]); push!(l, (:b, x)); push!(r, (:b, y))
            end
            Ls = [vcat(l, Any[(:f, bas[1][1][i]), (:f, bas[2][1][k])]) for i in 1:8 for k in 1:8]
            Rs = [vcat(r, Any[(:f, bas[1][2][j]), (:f, bas[2][2][m])]) for j in 1:8 for m in 1:8]
            FL = evaluate(S.EL, cl(S.EL, Ls))[:, S.colL]; FR = evaluate(S.ER, cl(S.ER, Rs))[:, S.colR]
            for ci in 1:nc
                W[ci] .+= prod(sg) .* (FL * S.C[ci] * permutedims(FR))
            end
        end
        @printf("   configuration %d: invariants on 64 + 64 spinor states, %d orderings of the B-fields   (%.0f s)\n", g, 2^nB, time() - t0); flush(stdout)
        for t in 1:nt
            s = (g - 1) * nt + t
            us = [[trans2(rng, ks[n-2+j], qs[j]) for _ in 1:3] for j in 1:2]
            X4 = rr_target(bas[1][3], us[1]); X5 = rr_target(bas[2][3], us[2])
            for ci in 1:nc
                x = zero(Fp)
                for i in 1:8, k in 1:8, j in 1:8, m in 1:8
                    x += X4[i, j] * X5[k, m] * W[ci][8*(i-1)+k, 8*(j-1)+m]
                end
                V[s, ci] = -x                                                      # Grassmann sign of two Ramond-Ramond legs
            end
            pols = vcat([[vcat(e, z), vcat(e, z)] for e in eps], [[vcat(x, z), vcat(y, z), e11] for (x, y) in ab], [[vcat(u, z) for u in us[j]] for j in 1:2])
            pt = point_from(legs, ks11, pols); st = classical(pt)
            m2[s] = w * amplitude(ks11, pt.es, pt.cs)[1]
            for j in eachindex(ops)
                K[s, j] = w * ops[j][2](pt, st, mons[j])
            end
            pd = c.eps ? pointdata_eps(pt) : pointdata(pt)
            for (i, p) in enumerate(reps)
                O[s, i] = w * Contact.orbit_sum(p, pd, grp)
            end
        end
        @printf("   %d targets done   (%.0f s)\n", nt, time() - t0); flush(stdout)
    end
    rk(M) = rank_modp!(copy(M))[1]; r = rk(V); rVO = rk(hcat(V, O)); Kw = K * fr.(wts)
    @printf("   rank of the space on %d states: %d;  two-derivative amplitude in it: %s;  operators non-zero: %s\n", nst, r, rk(hcat(V, m2)) == r,
            join(("$(ops[j][1]) $(!all(iszero, K[:, j]))" for j in eachindex(ops)), ", "))
    @printf("   rank of the contact columns %d, with the space %d (conditions left %d);  supersymmetric combination in the span: %s, without contact terms: %s\n",
            rk(O), rVO, nst - rVO, rk(hcat(V, O, Kw)) == rVO, rk(hcat(V, Kw)) == r)
    return Dict("V" => V, "O" => O, "K" => K, "m2" => m2)
end

function run_block_system5(name::String, block::Int, dir::String; nst::Int = 12, seed::Int = 4000, rr::Bool = false, ng::Int = 2)
    res = rr ? run_system5_rr(name; seed = seed + 500 + block, ng = ng, nt = nst ÷ ng) : run_system5(name; seed = seed + block, nst = nst)
    mkpath(dir); nk = size(res["K"], 2); nst = size(res["V"], 1)
    file = joinpath(dir, "$(name)_p$(PRIME)_b$(rr ? "rr" : "")$(block).txt"); tmp = file * ".part"
    open(tmp, "w") do io
        println(io, "# $name prime ", PRIME, " block ", block, " seed ", seed + block, " states ", nst, " space ", size(res["V"], 2), " known ", 1 + nk, " orbits ", size(res["O"], 2))
        for s in 1:nst
            println(io, join((x.v for x in vcat(res["V"][s, :], [res["m2"][s]], res["K"][s, :], res["O"][s, :])), " "))
        end
    end
    mv(tmp, file; force = true)
    return file
end

function solve_system5(name::String, dir::String; io::IO = stdout)
    _, _, ops, wts, ctrl = SYSTEMS[name]; nk = length(ops)
    files = sort(filter(f -> startswith(f, "$(name)_p$(PRIME)_b") && endswith(f, ".txt"), readdir(dir)))
    NO = Matrix{Fp}[]; NK = Matrix{Fp}[]; ok2 = true
    for f in files
        lines = readlines(joinpath(dir, f)); h = split(lines[1]); nc = parse(Int, h[findfirst(==("space"), h)+1])
        M = reduce(vcat, [permutedims(Fp.(parse.(Int, split(l)))) for l in lines[2:end]])
        N = permutedims(kernel_modp(permutedims(M[:, 1:nc])))
        ok2 &= all(iszero, N * M[:, nc+1])
        push!(NK, N * M[:, nc+2:nc+1+nk]); push!(NO, N * M[:, nc+2+nk:end])
    end
    A = reduce(vcat, NO); KK = reduce(vcat, NK); rk(M) = rank_modp!(copy(M))[1]; r = rk(A)
    res = Dict{String,Any}("points" => length(files), "conditions" => size(A, 1), "rank" => r, "two" => ok2)
    @printf(io, "%s: %d points, %d conditions, %d independent orbits; rank of the contact terms in the conditions %d; two-derivative amplitude in the space at every point: %s\n",
            name, length(files), size(A, 1), size(A, 2), r, ok2)
    for wv in vcat([wts], ctrl)
        ok = rk(hcat(A, KK * fr.(wv))) == r; res[string(wv)] = ok
        @printf(io, "   %s + contact terms supersymmetric: %s\n", join(("$(w) $(ops[j][1])" for (j, w) in enumerate(wv)), " + "), ok)
    end
    if res[string(wts)] && r == size(A, 2)
        R, piv = rref_modp(hcat(A, -(KK * fr.(wts))))
        res["solution"] = [rational_reconstruct(R[i, end]) for i in 1:size(A, 2)]
        println(io, "   solution on the independent orbits (order of the pivot file):\n   ", join(string.(res["solution"]), ", "))
    end
    return res
end

if abspath(PROGRAM_FILE) == @__FILE__
    name = ARGS[1]
    arg(a, d) = (i = findfirst(==(a), ARGS); i === nothing ? d : parse(Int, ARGS[i+1]))
    sarg(a, d) = (i = findfirst(==(a), ARGS); i === nothing ? d : ARGS[i+1])
    if "--merge" in ARGS
        save = sarg("--save", ""); buf = IOBuffer()
        solve_system5(name, sarg("--out", "blocks_$name"); io = buf); rep = String(take!(buf)); print(rep)
        save == "" || (mkpath(dirname(abspath(save))); write(save, rep); println("written: $save"))
    elseif "--block" in ARGS
        run_block_system5(name, arg("--block", 0), sarg("--out", "blocks_$name"); nst = arg("--states", 12), seed = arg("--seed", 4000),
                          rr = "--rr" in ARGS, ng = arg("--gravitons", 2))
    elseif "--rr" in ARGS
        run_system5_rr(name; seed = arg("--seed", 1), ng = arg("--gravitons", 2), nt = arg("--targets", 8))
    else
        run_system5(name; seed = arg("--seed", 1), nst = arg("--states", 12))
    end
end
