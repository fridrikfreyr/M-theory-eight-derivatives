# tune_pk.jl -- join orders of packed.jl tuned on one seven-point state of (1,6,0), point 1: for every monomial the K
# cheapest trees of the cost model and, with an epsilon, the CHAINS (env., default 8) cheapest chains from it are timed
# (each given up once it is slower than the best so far, or once a join holds 4 times the entries of the model's tree);
# every tree must give the same value (reported).  orders_n7.txt is the fastest tree per monomial over the output files
# of runs with K = 8 on R 1001 (2026-12-08; g053, g151, g062 split by monomial ranges over processes; the 56 monomials of the
# rational (0,5,3), basis_g053.txt, not yet there added from further runs, 2026-12-08).
# Six points: CLASS=g062 (or g151, g240) tunes on that class at point 1 with system6.jl's kinematics (orders_n6.txt from
# g062 R 1013 and g151 R 1013, 2026-12-08), tuned with an earlier (0,5,3) operator; the orders affect speed only.
#   [CLASS=name] julia tune_pk.jl kind idx K out op[:from-to] ...      lines `tree<TAB>monomial<TAB>seconds<TAB>model rank` to out
const DK6 = (include(joinpath(@__DIR__, "system6.jl")); POINT_DK[])
include(joinpath(@__DIR__, "system7.jl"))
using Printf
permutations_t(v) = length(v) <= 1 ? [v] : [vcat(v[i], p) for i in eachindex(v) for p in permutations_t(vcat(v[1:i-1], v[i+1:end]))]
NAME = get(ENV, "CLASS", "g160"); NPT[] = length(SYS6[NAME][1]); NPT[] == 6 && (POINT_DK[] = DK6); P = 1
kind = ARGS[1][1]; idx = parse(Int, ARGS[2]); K = parse(Int, ARGS[3]); CH = parse(Int, get(ENV, "CHAINS", "8")); out = ARGS[4]; specs = ARGS[5:end]
ks11, ks = point_ks(P); legs = SYS6[NAME][1]; z = zero(Fp); e11 = vcat(zeros(Fp, 10), one(Fp)); n = NPT[]; g, t = divrem(idx, 1000)
if kind == 'n'
    js, eps, ab = sys_state_n(NAME, P, idx, ks)
    pols = [i in js ? (x = ab[findfirst(==(i), js)]; [vcat(x[1], z), vcat(x[2], z), e11]) : [vcat(eps[i], z), vcat(eps[i], z)] for i in 1:n]
else
    rr, bl, eps, ab, qs, bas = kind == 'Q' ? sys_config_Q(NAME, P, g, ks) : sys_config_R(NAME, P, g, ks)
    us, _ = kind == 'Q' ? sys_target_Q(P, g, t, ks, rr, qs, bas) : sys_target_R(P, g, t, ks, rr, qs, bas)
    pols = [i in rr ? [vcat(u, z) for u in us[findfirst(==(i), rr)]] : i in bl ? (x = ab[findfirst(==(i), bl)]; [vcat(x[1], z), vcat(x[2], z), e11]) :
            [vcat(eps[i], z), vcat(eps[i], z)] for i in 1:n]
end
pt = point_from(legs, ks11, pols); st = classical(pt); pf = packed_factors(pt, st); for k in "RGDC"; pf.fac(k); end
io = open(out, "a"); T0 = time(); bad = 0; gain = 0.0; tot0 = 0.0
for spec in specs
    nm, rng = occursin(':', spec) ? (split(spec, ':')[1], split(spec, ':')[2]) : (spec, "")
    m = KNOWN6[String(nm)][1]()
    r = rng == "" ? (1:length(m)) : (parse(Int, split(rng, '-')[1]):parse(Int, split(rng, '-')[2]))
    for i in r
        facs = m[i][2]
        PK_DEADLINE[] = Inf; PK_STATS[] = (0, 0); a = time(); v0 = monomial_pk(facs, pf); t1 = time() - a      # model's best (also warms caches)
        Gs, Ls, nn, F, tr0 = PK_LAST[]
        PK_MAXNNZ[] = max(4 * PK_STATS[][1], 2_000_000)      # a candidate may not hold much more than the model's tree
        a = time(); monomial_pk(facs, pf; tree = tr0); t1 = time() - a
        cands = pk_order(Gs, Ls, nn, F; kbest = K)[1]
        # with an epsilon (the last tensor): chains from it, every order of the other factors, the C best by the model
        if any(==(0), Ls)
            nt = length(Gs); ch = Any[]
            for p in permutations_t(collect(1:nt-1))
                tc = nt; for f in p; tc = (tc, f); end; push!(ch, tc)
            end
            cc = sort([(pk_order(Gs, Ls, nn, F; costonly = t), t) for t in ch], by = first)
            append!(cands, [(c, t) for (c, t) in cc[1:min(CH, length(cc))] if !any(x -> x[2] == t, cands)])
        end
        bestt, bestr, besttree = t1, 1, tr0
        for (rk, (c, tr)) in enumerate(cands)
            tr == tr0 && continue
            PK_DEADLINE[] = time() + bestt
            a = time()
            try
                v = monomial_pk(facs, pf; tree = tr); dt = time() - a
                if v != v0
                    global bad += 1; @printf("   VALUE DIFFERS %s #%d tree %s\n", nm, i, string(tr))
                end
                dt < bestt && ((bestt, bestr, besttree) = (dt, rk, tr))
            catch e
                e isa PKTimeout || rethrow()
            end
        end
        PK_DEADLINE[] = Inf; PK_MAXNNZ[] = typemax(Int)
        global gain += t1 - bestt; global tot0 += t1
        println(io, string(besttree), "\t", join(facs, " "), "\t", @sprintf("%.3f", bestt), "\t", bestr); flush(io)
    end
    @printf("%-12s %4d monomials tuned   (%.0f s; model's trees %.1f s -> tuned %.1f s)   maxrss %.2f GB\n", nm, length(r), time() - T0, tot0, tot0 - gain, Sys.maxrss() / 2^30)
    flush(stdout)
end
close(io)
@printf("value mismatches between trees: %d\n", bad)
