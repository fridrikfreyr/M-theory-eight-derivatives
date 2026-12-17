# test_fast.jl -- regression claims for Stream.jl (orbits by streaming enumeration) and FastVal.jl (the fast evaluator),
# and for their use in ranks.jl (--fast, --stream, --orbits).  One PASS/FAIL line per claim.   julia test_fast.jl
# (21 claims, about 10 min and 1.4 GB on one core; the five- and six-point ranks R3-R5 take 8 of the 10 minutes)
# Every comparison is exact (mod p); each group of claims has a control that must fail.
include(joinpath(@__DIR__, "ranks.jl"))          # Contact, fourpoint (make_point), Stream, FastVal, the driver functions
const NP = Ref(0); const NF = Ref(0)
function claim(name, ok, detail = "")
    ok === true ? (NP[] += 1) : (NF[] += 1)
    @printf("%s  %s  %s\n", ok === true ? "PASS" : "FAIL", name, detail); flush(stdout)
end
t0 = time()
const ORB = joinpath(@__DIR__, "orbits")
@printf("# Julia %s, threads %d, prime %d\n", VERSION, Threads.nthreads(), PRIME); flush(stdout)
nodedeg(c) = [x[2] for x in nodes_of(c)]
epsnode(c) = c.eps ? length(nodes_of(c)) : 0

# ------------------------------------------------------------------------------------------------------------------------
# S: orbits by streaming enumeration
# ------------------------------------------------------------------------------------------------------------------------
let ok = true, det = String[]
    for (legs, nd, eps) in [("hhhh", 0, false), ("hhCC", 2, false), ("CCCC", 4, false), ("hCCC", 3, true), ("hhhCC", 0, false),
                            ("hhCCC", 1, true), ("hhCCCC", 0, false)]
        c = ClassSpec(legs, nd, eps)
        S, reps, stab, nlab = stream_orbits(c)
        pats = enumerate_patterns(c); grp = group_of(c); ref = orbit_representatives(pats, grp)
        k = Ref(0); seq = Ref(true)
        stream_patterns(S) do m, ins, mand
            k[] += 1; seq[] &= k[] <= length(pats) && Contact.key(to_pattern(S, m, ins, mand)) == Contact.key(pats[k[]])
        end
        same = Set(encode(S, p) for p in reps) == Set(canonical_word(S, p) for p in ref)
        sizes = sum(length(grp) ÷ s for s in stab) == length(pats)
        ok &= seq[] && k[] == length(pats) == nlab && length(reps) == length(ref) && same && sizes
        push!(det, "$legs $(length(pats))/$(length(reps))")
    end
    claim("S1  the stream is enumerate_patterns pattern by pattern, its orbits are those of orbit_representatives, orbit sizes add up",
          ok, join(det, ", "))
end
let
    c = ClassSpec("hhCCCC", 0, false); S, reps, _, nlab = stream_orbits(c)
    file = read_orbits(joinpath(ORB, "hhCCCC_nd0.txt"))
    claim("S2  hhCCCC: the streamed orbits equal the stored file orbits/hhCCCC_nd0.txt",
          nlab == 46843 && length(reps) == length(file) == 402 && Set(encode(S, p) for p in reps) == Set(canonical_word(S, p) for p in file),
          "$nlab labelled, $(length(reps)) orbits")
    # control: with the subgroup without F <-> Fb exchanges the orbits are finer and the comparison fails
    grp = group_of(c); sub = [g for g in grp if all(x -> nodes_of(c)[g[2][x]][3] == nodes_of(c)[x][3], 1:length(g[2]))]
    S2, reps2, _, nlab2 = stream_orbits(c; grp = sub)
    claim("S2c control: with the subgroup of order $(length(sub)) (no F <-> Fb exchange) the orbits differ from the stored file",
          nlab2 == nlab && Set(encode(S2, p) for p in reps2) != Set(canonical_word(S2, p) for p in file), "$(length(reps2)) orbits")
end
let
    c = ClassSpec("hCCCCC", 1, true); t = @elapsed (res = stream_orbits(c)); S, reps, _, nlab = res
    file = read_orbits(joinpath(ORB, "hCCCCC_nd1_eps.txt"))
    claim("S3  hCCCCC eps nd=1: the streamed orbits equal orbits/hCCCCC_nd1_eps.txt (written by enumeration)",
          nlab == 4078700 && length(reps) == length(file) == 21017 && Set(encode(S, p) for p in reps) == Set(canonical_word(S, p) for p in file),
          @sprintf("%d labelled, %d orbits, %.1f s", nlab, length(reps), t))
end
let ok = true, det = String[]
    for (legs, nd, eps) in [("hCCCCCC", 0, false), ("CCCCCCCC", 0, false), ("CCCCCCC", 1, true)]
        c = ClassSpec(legs, nd, eps); t = @elapsed (res = stream_orbits(c)); S, reps, _, nlab = res
        lines = [l for l in eachline(orbitfile(legs, nd, eps)) if !startswith(l, "#")]
        ok &= lines == pattern_line.(reps)
        push!(det, @sprintf("%s %d/%d %.0f s", legs, nlab, length(reps), t))
    end
    claim("S4  the stored seven- and eight-field orbit files are reproduced line by line by the stream", ok, join(det, ", "))
end

# ------------------------------------------------------------------------------------------------------------------------
# F: fast_value equals Contact.value
# ------------------------------------------------------------------------------------------------------------------------
"compare fast_value with Contact.value on `nsel` representatives x `nimg` group elements x 2 points; also the controls"
function compare_values(c::ClassSpec, reps; nsel = 40, nimg = 3, seed = 11)
    rng = MersenneTwister(seed); grp = group_of(c); deg = nodedeg(c); ne = epsnode(c)
    sel = [reps[rand(rng, 1:length(reps))] for _ in 1:nsel]; plans = [fast_plan(p, deg, ne) for p in sel]
    imgs = [[grp[rand(rng, 1:length(grp))] for _ in 1:nimg] for _ in 1:nsel]
    n = 0; bad = 0; nz = 0; badsign = 0; badkin = 0; badleg = 0; tc = 0.0; tf = 0.0
    for pt in 1:2
        pd, _ = make_point(rng, c; tree = false); T = fast_tables(pd)
        # perturbed kinematics: the Gram entries of the last polarization vector of leg 1 with all other vectors, + 1
        g2 = copy(pd.gram); a = pd.nodevecs[1][end]
        for y in axes(g2, 1); y != a && (g2[a, y] += Fp(1); g2[y, a] = g2[a, y]); end
        T2 = fast_tables(PointData(g2, pd.nodevecs, pd.kidx, pd.mand))
        for i in 1:nsel, (lm, nm) in imgs[i]
            tc += @elapsed (v = Contact.value(sel[i], pd, lm, nm))
            tf += @elapsed (w = fast_value(plans[i], T, lm, nm))
            n += 1; bad += v != w; nz += !iszero(v)
            # controls: without the reordering sign; perturbed kinematics; legs 1 and 2 exchanged in the data
            pl0 = plans[i]; pl1 = FastVal.FastPlan(pl0.mand, pl0.steps, pl0.epsins, pl0.epsnbrs, pl0.haseps, 1, pl0.maxstates, pl0.work)
            badsign += fast_value(pl1, T, lm, nm) != v
            badkin += fast_value(plans[i], T2, lm, nm) != v
            badleg += fast_value(plans[i], T, swapped_legs(c, lm, nm)...) != v
        end
    end
    return (; n, bad, nz, nneg = count(pl -> pl.sign < 0, plans), badsign, badkin, badleg, tc, tf)
end
"the group element followed by the exchange of the last two legs (three-forms in every class used here) in the data"
function swapped_legs(c::ClassSpec, lm, nm)
    n = length(c.legs); nodes = nodes_of(c)
    c.legs[n-1] == c.legs[n] == 'C' || error("the last two legs must be three-forms")
    xa = findfirst(x -> x[1] == n - 1, nodes); xb = findfirst(x -> x[1] == n, nodes)
    sw(j, a, b) = j == a ? b : j == b ? a : j
    return [sw(j, n - 1, n) for j in lm], [sw(x, xa, xb) for x in nm]
end
let rows = Any[]
    for (legs, nd, eps, file, nsel, nimg) in [("CCCC", 4, false, "", 40, 3), ("hCCC", 3, true, "", 40, 3),
                                              ("hhCCCC", 0, false, "hhCCCC_nd0.txt", 60, 4), ("hCCCCC", 1, true, "hCCCCC_nd1_eps.txt", 60, 3),
                                              ("hCCCCCC", 0, false, "hCCCCCC_nd0.txt", 20, 3), ("CCCCCCC", 1, true, "CCCCCCC_nd1_eps.txt", 20, 2)]
        c = ClassSpec(legs, nd, eps)
        reps = file == "" ? stream_orbits(c)[2] : read_orbits(joinpath(ORB, file))
        push!(rows, (legs * (eps ? " eps" : ""), compare_values(c, reps; nsel = nsel, nimg = nimg)))
    end
    tot(f) = sum(f(r[2]) for r in rows)
    claim("F1  fast_value == Contact.value exactly (CCCC nd 4, hCCC eps, hhCCCC, hCCCCC eps, hCCCCCC, CCCCCCC eps; 2 points)",
          tot(r -> r.bad) == 0 && tot(r -> r.nz) > tot(r -> r.n) ÷ 2,
          @sprintf("%d values, %d non-zero; %s", tot(r -> r.n), tot(r -> r.nz),
                   join([@sprintf("%s %.0f us vs %.0f us", r[1], 1e6 * r[2].tf / r[2].n, 1e6 * r[2].tc / r[2].n) for r in rows], ", ")))
    claim("F1a control: without the sign of the reordering they disagree (on the patterns whose plan has sign -1)",
          tot(r -> r.nneg) > 0 && tot(r -> r.badsign) > 0, "$(tot(r -> r.nneg)) plans with sign -1, $(tot(r -> r.badsign)) values differ")
    claim("F1b control: with the products of one polarization vector perturbed they disagree", tot(r -> r.badkin) >= tot(r -> r.nz) ÷ 2,
          "$(tot(r -> r.badkin)) of $(tot(r -> r.n)) differ")
    claim("F1c control: with the last two legs exchanged in the data they disagree", tot(r -> r.badleg) > 0,
          "$(tot(r -> r.badleg)) of $(tot(r -> r.n)) differ")
end

# ------------------------------------------------------------------------------------------------------------------------
# O: fast_orbit_sum equals Contact.orbit_sum
# ------------------------------------------------------------------------------------------------------------------------
"compare on the orbits `sel` at `npt` points (the plans, and the character read at the first point, are kept)"
function compare_orbits(c::ClassSpec, reps; npt = 1, seed = 5)
    grp = group_of(c); deg = nodedeg(c); ne = epsnode(c); ide = FastVal.identity_index(grp)
    plans = [orbit_plan(p, grp, deg, ne) for p in reps]
    rng = MersenneTwister(seed); n = 0; bad = 0; nz = 0; badchi = 0; nodd = 0
    for pt in 1:npt
        pd, _ = make_point(rng, c; tree = false); T = fast_tables(pd)
        for (i, p) in enumerate(reps)
            v = orbit_sum(p, pd, grp); w = fast_orbit_sum(plans[i], T, grp; ide = ide)
            n += 1; bad += v != w; nz += !iszero(v)
            if plans[i].chi < 0 && pt == 1          # control: the coset sum without the character
                nodd += 1
                naive = Fp(length(plans[i].stab)) * sum(fast_value(plans[i].plan, T, grp[g]...) for g in plans[i].cosets)
                badchi += naive != v
            end
        end
    end
    return (; n, bad, nz, nstab = count(op -> length(op.stab) > 1, plans), nodd, badchi)
end
let rows = Any[]
    for (legs, nd, eps, file, nsamp, npt) in [("hhhCC", 0, false, "", 0, 2), ("hCCC", 3, true, "", 0, 1), ("hhCCCC", 0, false, "hhCCCC_nd0.txt", 0, 1),
                                             ("hCCCCC", 1, true, "hCCCCC_nd1_eps.txt", 40, 1), ("hCCCCCC", 0, false, "hCCCCCC_nd0.txt", 40, 1)]
        c = ClassSpec(legs, nd, eps)
        reps = file == "" ? stream_orbits(c)[2] : read_orbits(joinpath(ORB, file))
        nsamp > 0 && (reps = reps[randperm(MersenneTwister(3), length(reps))[1:nsamp]])
        t = @elapsed (r = compare_orbits(c, reps; npt = npt))
        push!(rows, (legs * (eps ? " eps" : "") * (nsamp > 0 ? " ($nsamp sampled)" : " (all $(length(reps)))") * " $npt pt", r, t))
    end
    tot(f) = sum(f(r[2]) for r in rows)
    claim("O1  fast_orbit_sum == Contact.orbit_sum exactly on every orbit compared",
          tot(r -> r.bad) == 0 && tot(r -> r.nstab) > 0 && tot(r -> r.nodd) > 0,
          @sprintf("%d sums (%d non-zero), %d orbits with a stabilizer, %d with a sign character; %s", tot(r -> r.n), tot(r -> r.nz),
                   tot(r -> r.nstab), tot(r -> r.nodd), join([@sprintf("%s %.0f s", r[1], r[3]) for r in rows], ", ")))
    claim("O1c control: without the character the coset sums of the orbits with a sign character are wrong", tot(r -> r.badchi) > 0,
          "$(tot(r -> r.badchi)) of $(tot(r -> r.nodd)) differ")
end

# ------------------------------------------------------------------------------------------------------------------------
# R: ranks through ranks.jl with the fast path
# ------------------------------------------------------------------------------------------------------------------------
let
    # the fast driver and the original one give the same matrix (same representatives, same random points)
    c = ClassSpec("hhhCC", 0, false); grp = group_of(c); reps = class_reps(c; stream = true)
    plans = fast_plans(c, reps, grp); rng1 = MersenneTwister(1); rng2 = MersenneTwister(1); same = true; buf = UInt32[]
    for j in 1:6
        pd1, _ = make_point(rng1, c; tree = false); pd2, _ = make_point(rng2, c; tree = false)
        same &= orbit_column!(zeros(Fp, length(reps)), reps, nothing, pd1, grp, buf) ==
                orbit_column!(zeros(Fp, length(reps)), reps, plans, pd2, grp, buf)
    end
    claim("R1  hhhCC: the columns of ranks.jl with and without --fast are identical at 6 points", same)
    quiet_rank(args...; kw...) = (t = @elapsed (res = redirect_stdout(() -> run_rank(args...; kw...), devnull)); (res..., t))
    r, rh, t = quiet_rank("hhhCC", 0, false; npts = 80, fast = true)
    claim("R2  hhhCC (five points, R^3 G^2): rank 30 with --fast, saturated (80 points, the same on the first 40)", r == 30 && rh == 30,
          @sprintf("%.0f s", t))
    r, rh, t = quiet_rank("hhhCC", 0, false; npts = 40, fast = true)
    claim("R2c control: on 40 points the rank on the first half is 20 and the saturation test fails", rh == 20 && !(r == rh && r < 20),
          "rank $r, first half $rh")
    r, rh, t = quiet_rank("hCCCC", 2, false; npts = 300, fast = true)
    claim("R3  hCCCC nd=2 (five points, with Mandelstam factors): rank 147 with --fast, saturated (300 points, the same on the first 150)",
          r == 147 && rh == 147, @sprintf("%.0f s", t))
    r, rh, t = quiet_rank("hhCCC", 1, true; npts = 90, fast = true)
    claim("R4  hhCCC nd=1 eps (five points): rank 42 with --fast, saturated (90 points, the same on the first 45)", r == 42 && rh == 42,
          @sprintf("%.0f s", t))
    r, rh, t = quiet_rank("hhCCCC", 0, false; npts = 250, fast = true)
    claim("R5  hhCCCC (six points, G^4 R^2, 402 orbits): rank 120 with --fast, saturated (250 points, the same on the first 125)",
          r == 120 && rh == 120, @sprintf("%.0f s", t))
end
let dir = mktempdir()
    # block files: two --fast blocks merge to the rank; a block of the original driver (other representatives) is refused
    redirect_stdout(devnull) do
        run_block("hhhCC", 0, false, 0, dir; npts = 25, fast = true); run_block("hhhCC", 0, false, 1, dir; npts = 25, fast = true)
    end
    r, rh = redirect_stdout(() -> merge_blocks("hhhCC", 0, false, dir), devnull)
    redirect_stdout(devnull) do; run_block("hhhCC", 0, false, 2, dir; npts = 2); end
    refused = try; merge_blocks("hhhCC", 0, false, dir); false; catch e; occursin("different orbit representatives", sprint(showerror, e)); end
    claim("R6  two --fast block files merge to rank 30; a block of the original driver is refused by --merge", r == 30 && refused)
    # R7: momenta in a three-dimensional subspace (--dk 3) lose one contact term of hhhCC; the files are kept apart
    redirect_stdout(devnull) do
        run_block("hhhCC", 0, false, 10, dir; npts = 40, fast = true, dk = 3); run_block("hhhCC", 0, false, 11, dir; npts = 40, fast = true, dk = 3)
    end
    rm(joinpath(dir, "hhhCC_nd0_p$(PRIME)_b2.txt"))                  # the block of the original driver (R6)
    r3, rh3 = redirect_stdout(() -> merge_blocks("hhhCC", 0, false, dir; dk = 3), devnull)
    rg, _ = redirect_stdout(() -> merge_blocks("hhhCC", 0, false, dir), devnull)
    claim("R7  hhhCC with momenta in three dimensions (--dk 3): rank 29, saturated (80 points); the general-kinematics blocks in the same directory still give 30",
          r3 == 29 && rh3 == 29 && rg == 30, "dk 3: $r3 / $rh3, general: $rg")
end
let dir = mktempdir(), pdir = mktempdir(), sdir = mktempdir(), c = ClassSpec("hhhCC", 0, false)
    # R8: --merge --save-pivots: the pivot file of blocks of the original driver (orbits in the enumeration order) holds
    # the orbit count and 30 orbits whose columns have rank 30, each the first one independent of those before it
    # (control: the last pivot replaced by an earlier orbit leaves rank 29); blocks computed on the orbits of a file with
    # only those 30 (--orbits, --fast) give the same pivot file after the mapping (control: another orbit file is refused)
    redirect_stdout(devnull) do
        run_block("hhhCC", 0, false, 0, dir; npts = 35); run_block("hhhCC", 0, false, 1, dir; npts = 35)
        merge_blocks("hhhCC", 0, false, dir; save = true, pivdir = pdir)
    end
    piv, norb = Contact.read_pivots(joinpath(pdir, "hhhCC_nd0.txt")); ref = class_reps(c)
    rows = [Fp.(parse.(Int, split(l))) for f in readdir(dir; join = true) for l in eachline(f) if !startswith(l, "#")]
    A = Fp[rows[j][i] for j in eachindex(rows), i in 1:norb]; rk(cols) = rank_modp!(A[:, cols])[1]
    jn = findlast(j -> !(j in piv) && j < piv[end], 1:norb); alt = vcat(piv[1:end-1], jn)
    claim("R8  --save-pivots: $(length(piv)) independent orbits of $norb (rank of their columns $(rk(piv))); control: the last pivot replaced by orbit $jn gives rank $(rk(alt))",
          norb == length(ref) && length(piv) == 30 && rk(piv) == 30 && rk(alt) == 29)
    f30 = joinpath(sdir, "sub30.txt"); open(f30, "w") do io; println(io, "# 30 orbits"); foreach(p -> println(io, pattern_line(p)), ref[piv]); end
    f29 = joinpath(sdir, "sub29.txt"); open(f29, "w") do io; println(io, "# 29 orbits"); foreach(p -> println(io, pattern_line(p)), ref[piv[2:end]]); end
    redirect_stdout(devnull) do
        run_block("hhhCC", 0, false, 0, sdir; npts = 35, fast = true, orbits = f30); run_block("hhhCC", 0, false, 1, sdir; npts = 35, fast = true, orbits = f30)
        merge_blocks("hhhCC", 0, false, sdir; save = true, pivdir = sdir, orbits = f30)
    end
    same = readlines(joinpath(sdir, "hhhCC_nd0.txt"))[end-1:end] == readlines(joinpath(pdir, "hhhCC_nd0.txt"))[end-1:end]
    refused = try; redirect_stdout(() -> merge_blocks("hhhCC", 0, false, sdir; save = true, pivdir = sdir, orbits = f29), devnull); false
              catch e; occursin("not computed on the orbits", sprint(showerror, e)); end
    claim("R8b blocks on the orbits of a file with the 30 pivots (--orbits, --fast), merged with --orbits, give the same pivot file; control: merged with another orbit file they are refused",
          same && refused)
end
@printf("\n%d claims: %d PASS, %d FAIL   (%.0f s; maxrss %.2f GB)\n", NP[] + NF[], NP[], NF[], time() - t0, Sys.maxrss() / 2^30)
exit(NF[] == 0 ? 0 : 1)
