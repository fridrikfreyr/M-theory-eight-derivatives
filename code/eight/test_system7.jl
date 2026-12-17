# test_system7.jl -- regression script of system7.jl (the seven-field class (1,6,0) hCCCCCC at seven points, momenta in
# three dimensions).  Builds the closed space of point 1 (6-10 min, 3.8 GB), then checks the hooks into system6.jl, the
# orbit columns of the visibility path against the amplitude path (NS, two- and four-leg Ramond-Ramond states), the merge
# path from visibility files (vis_rows7), the vanishing of the two-derivative amplitude, and that the known action
# through six fields is the rational set of the action files.
# Run in the background (about 35 min on one core, 6 GB).
#   julia test_system7.jl
include(joinpath(@__DIR__, "system7.jl"))
using Printf
const NP = Ref(0); const NF = Ref(0); t0 = time()
function claim(name, ok)
    ok ? (NP[] += 1) : (NF[] += 1)
    @printf("%s  %s\n", ok ? "PASS" : "FAIL", name); flush(stdout)
end

NPT[] = 7
const name = "g160"; const P = 1; const dir = mktempdir()
redirect_stdout(devnull) do; run_space7(P, dir); end
const S, ks = load_space(P, dir); const ks11 = point_ks(P)[1]

# T1: the closed space of the point, stored and loaded back through the hook of six_r4.jl
claim("T1 the closed space at seven points (dk = 3), stored and loaded through SPACE_LOADER, has dimension 640", length(S.C) == 640)

# T2: the NS rows of system6.jl (all orderings through evaluate_closed_fast, i.e. pair_rows) equal pair_bilinear (the
# pairing the Ramond-Ramond rows use through pair_all) of the bilinear sum_o sg_o XL_o' XR_o; control: its transpose
let s = 1, js1 = SYS6[name][1], nB = count(==('C'), js1)
    V = sys_rows_n(S, name, P, [s], ks)
    js, eps, ab = sys_state_n(name, P, s, ks); M = zeros(Fp, size(S.WL, 2), size(S.WR, 2))
    for sg in Iterators.product(ntuple(_ -> (1, -1), nB)...)
        l = Any[(:b, e) for e in eps]; r = copy(l)
        for (q, j) in enumerate(js); x, y = sg[q] == 1 ? ab[q] : reverse(ab[q]); l[j] = (:b, x); r[j] = (:b, y); end
        XL = side_vals(S, :L, [l]); XR = side_vals(S, :R, [r])
        M .+= Fp(prod(sg; init = 1)) .* (permutedims(XL) * XR)
    end
    claim("T2 NS rows by pair_rows (system6.jl, all 64 orderings in one call) equal pair_all = pair_bilinear of the summed bilinear",
          V[1, :] == pair_all(S, M) && any(!iszero, V))
    claim("T2b control: the transposed bilinear gives other values", size(M, 1) != size(M, 2) || pair_all(S, permutedims(M)) != V[1, :])
end

# T3: the visibility path (rows and FastVal orbit columns with the state weight) on NS states 1, 2 and Ramond-Ramond
# targets 1, 2 of configuration 1 equals the amplitude path of system6.jl (the orbit tail of sys_amplitudes, by
# Contact.orbit_sum, which builds the polarizations itself); control: the orbit columns of NS state 2 differ from those of state 1
let
    redirect_stdout(devnull) do
        run_vis7(name, P, 'n', 1, 2, dir); run_vis7(name, P, 'R', 1, 1, dir; nt = 2)
    end
    rows = Dict{Tuple{Char,Int},Vector{Fp}}(); orbs = Dict{Tuple{Char,Int},Vector{Fp}}()
    for f in filter(f -> occursin("_vis_", f), readdir(dir)), l in eachline(joinpath(dir, f))
        x = split(l); (x[1] == "row" ? rows : orbs)[(x[2][1], parse(Int, x[3]))] = Fp.(parse.(Int, x[4:end]))
    end
    reps, grp = sys_orbits(name); no = length(reps)
    tags = [('n', 1), ('n', 2), ('R', 1001), ('R', 1002)]
    Vn = sys_rows_n(S, name, P, [1, 2], ks)
    ref = Dict(t => sys_amplitudes(name, P, t[1], t[2], ks11, ks, reps, grp, [])[end-no+1:end] for t in tags)
    claim("T3 the visibility files hold the rows of sys_rows_n under the labels of their states (2 NS states), and rows for 2 RR targets",
          rows[('n', 1)] == Vn[1, :] && rows[('n', 2)] == Vn[2, :] && haskey(rows, ('R', 1001)) && haskey(rows, ('R', 1002)) && rows[('R', 1001)] != rows[('R', 1002)])
    claim("T3b visibility orbit columns ($no orbits, FastVal, weighted) equal the orbit columns of sys_amplitudes on the same 4 states",
          all(orbs[t] == ref[t] for t in tags) && all(count(!iszero, ref[t]) > no ÷ 2 for t in tags))
    claim("T3c control: the orbit columns of NS state 2 differ from those of state 1", orbs[('n', 2)] != ref[('n', 1)])
    # T3d: four-leg Ramond-Ramond targets (kind Q; at seven points on legs 2, 3 and two of 4-7): the polarizations of
    # state_pols7 with FastVal give the orbit columns of sys_amplitudes; control: another target differs
    c = SYS6[name][2]; nodes = Contact.nodes_of(c); deg = [x[2] for x in nodes]
    plans = [FastVal.orbit_plan(p, grp, deg, 0) for p in reps]; ide = FastVal.identity_index(grp)
    function fv(id)
        pols, w = state_pols7(name, P, 'Q', id, ks); pt = point_from(SYS6[name][1], ks11, pols)
        T = FastVal.fast_tables(pointdata(pt))
        return w .* Fp[FastVal.fast_orbit_sum(pl, T, grp; ide = ide) for pl in plans]
    end
    rq = sys_config_Q(name, P, 1, ks)[1]
    q1 = fv(1001); q2 = fv(1002); r1 = sys_amplitudes(name, P, 'Q', 1001, ks11, ks, reps, grp, [])[end-no+1:end]
    claim("T3d four-leg RR target (legs $(join(rq, ","))): FastVal orbit columns from state_pols7 equal those of sys_amplitudes",
          rq[1:2] == [2, 3] && length(rq) == 4 && q1 == r1 && count(!iszero, r1) > no ÷ 2)
    claim("T3e control: another four-leg target gives other orbit columns", q2 != r1)
    # T5: the merge path (vis_rows7): rows of the visibility files written as rows files and read back by sys_read under
    # (point, kind, id); orbit tails of amplitude files compared with the visibility orbit columns; control: one amplitude
    # file with a changed orbit entry is counted as disagreeing
    for (q, t) in enumerate(tags)
        sys_write(sysstem(dir, name, P) * "_amp_$(t[1])$(t[2])-$(t[2]).txt", t[1], [t[2]], permutedims(ref[t]))
    end
    a5, n5 = redirect_stdout(devnull) do; vis_rows7(name, dir); end; rd = sys_read(dir, name, "_rows_")
    claim("T5 vis_rows7: rows read back by sys_read equal sys_rows_n (NS 1, 2) and the RR rows; amplitude orbit tails agree on 4 of 4 states",
          rd[(P, 'n', 1)] == Vn[1, :] && rd[(P, 'n', 2)] == Vn[2, :] && rd[(P, 'R', 1001)] == rows[('R', 1001)] && (a5, n5) == (4, 4))
    bad = copy(ref[('n', 2)]); bad[end] += one(Fp)
    sys_write(sysstem(dir, name, P) * "_amp_n2-2.txt", 'n', [2], permutedims(bad))
    a5b, _ = redirect_stdout(devnull) do; vis_rows7(name, dir); end
    claim("T5b control: an amplitude file with one changed orbit entry is counted as disagreeing (3 of 4)", a5b == 3)
end

# T4: at seven points on three-dimensional momenta the two-derivative amplitude vanishes; control: the same
# states on momenta in ten dimensions (POINT_DK = 10) give a non-zero amplitude
function two_derivative7(kind, id)
    ks11_, ks_ = point_ks(P); pols, _ = state_pols7(name, P, kind, id, ks_)
    pt = point_from(SYS6[name][1], ks11_, pols)
    return amplitude(ks11_, pt.es, pt.cs)[1]
end
let two = two_derivative7
    a3 = [two('n', 1), two('n', 2), two('R', 1001)]
    POINT_DK[] = 10; a10 = [two('n', 1), two('n', 2), two('R', 1001)]; POINT_DK[] = 3
    claim("T4 the two-derivative amplitude vanishes on 2 NS states and 1 RR target at dk = 3", all(iszero, a3))
    claim("T4b control: on the same states with momenta in ten dimensions it does not", all(!iszero, a10))
end

# T6: (0,7,1) (g071, CCCCCCC with epsilon).  Its 260 independent orbits are the lines of CCCCCCC_nd1_eps_piv260.txt;
# the orbit columns of sys_amplitudes come from FastVal through the hook ORBIT_COLS and equal Contact.orbit_sum (on the
# first 3 orbits that are non-zero on the state: an NS state sees 68 of the 260) on an NS state, a two-leg and a four-leg Ramond-Ramond target; the hook leaves
# (1,6,0) on Contact.orbit_sum.  Controls: another state gives other columns; a changed weight is seen.
let nm = "g071", legs7 = "CCCCCCC"
    rd(f) = [l for l in eachline(joinpath(@__DIR__, "../contact/orbits", f)) if !startswith(l, "#")]
    reps7, grp7 = sys_orbits(nm)
    claim("T6 (0,7,1): 260 independent orbits of 20 250, the representatives of CCCCCCC_nd1_eps_piv260.txt",
          length(reps7) == 260 && rd("CCCCCCC_nd1_eps.txt")[class_pivots("CCCCCCC")] == rd("CCCCCCC_nd1_eps_piv260.txt"))
    tags = [('n', 1), ('R', 1001), ('Q', 1001)]; cols = Dict{Tuple{Char,Int},Vector{Fp}}(); ok = true
    for t in tags
        a = sys_amplitudes(nm, P, t[1], t[2], ks11, ks, reps7, grp7, [])        # two-derivative, then the 260 orbit columns
        pols, w = state_pols7(nm, P, t[1], t[2], ks); pd = pointdata_eps(point_from(legs7, ks11, pols))
        cols[t] = a[2:end]; nz = findall(!iszero, cols[t])[1:3]              # three orbits non-zero on the state
        ok &= length(a) == 261 && cols[t][nz] == w .* Fp[Contact.orbit_sum(reps7[i], pd, grp7) for i in nz]
    end
    claim("T6b orbit columns of sys_amplitudes for g071 (FastVal via ORBIT_COLS, weighted) equal Contact.orbit_sum on NS 1, RR 1001, Q 1001", ok)
    claim("T6c control: the three states give different orbit columns, and the hook returns nothing for g160 (Contact.orbit_sum there)",
          allunique([cols[t] for t in tags]) && fast_cols("g160", nothing, [], grp7) === nothing)
    # T7: the visibility path of g071 (rows of the closed space with seven B-fields, 128 orderings; FastVal columns
    # with the weight) on NS state 1: rows those of sys_rows_n, columns those of sys_amplitudes; NS states carry an odd
    # number of B-fields here, so the operators without epsilon vanish (computed with SKIP_EPS = false on the cheap ones;
    # the epsilon operator L_odd does not).  Control: L_odd on the state is non-zero.
    redirect_stdout(devnull) do; run_vis7(nm, P, 'n', 1, 1, dir); end
    rows, orbs = read_vis7(nm, dir); Vn = sys_rows_n(S, nm, P, [1], ks)
    claim("T7 g071 visibility file: rows of NS 1 equal sys_rows_n (non-zero), orbit columns equal those of sys_amplitudes",
          rows[(P, 'n', 1)] == Vn[1, :] && any(!iszero, Vn) && orbs[(P, 'n', 1)] == cols[('n', 1)])
    cheap = ["t8t8R^4", "E", "B32", "B33", "G2R3", "g142", "Lodd"]; SKIP_EPS[] = false; ev0 = EVALUATOR[]; EVALUATOR[] = "packed"
    v = sys_amplitudes(nm, P, 'n', 1, ks11, ks, Contact.Pattern[], grp7, [KNOWN6[k][1]() for k in cheap]); SKIP_EPS[] = true; EVALUATOR[] = ev0
    claim("T7b on a CCCCCCC NS state (seven B-fields) the operators without epsilon vanish: $(join(cheap[1:end-1], ", "))", all(iszero, v[2:end-1]))
    claim("T7c control: the epsilon operator L_odd does not", !iszero(v[end]))
end

# T8: the known action through six fields is the rational set of the action files: the (0,5,3) and six-field operators
# that system7.jl gives (KNOWN6) equal basis_g053.txt, basis_g240.txt, basis_g062_rat.txt, basis_g151_rat.txt read here
# term by term (exact rationals reduced mod p, no coefficient mod a prime in the files); controls: an environment that
# names another (0,6,2) or (0,5,3) file is refused, and one coefficient changed by one differs
let files = ["g053" => "basis_g053.txt", "g240" => "basis_g240.txt", "g062" => "basis_g062_rat.txt", "g151" => "basis_g151_rat.txt"]
    rd(f) = [split(l) for l in eachline(joinpath(@__DIR__, f)) if !(startswith(l, "#") || isempty(strip(l)))]
    q(t) = (x = split(t, "//"); Fp(parse(BigInt, x[1]) % PRIME) / Fp(length(x) == 1 ? 1 : parse(BigInt, x[2]) % PRIME))
    ok = all(!startswith(l[1], "p") for (_, f) in files for l in rd(f)); ref = Dict{String,Any}()
    for (k, f) in files
        ref[k] = [(q(l[1]), String.(l[2:end])) for l in rd(f) if !iszero(q(l[1]))]
        ok &= KNOWN6[k][1]() == ref[k] && length(ref[k]) > 50
    end
    function refused(var, val)
        old = get(ENV, var, nothing); ENV[var] = val
        r = try; set_six_files!(); false; catch e; occursin("system7.jl", sprint(showerror, e)); end
        old === nothing ? delete!(ENV, var) : (ENV[var] = old); set_six_files!()
        return r
    end
    ctl = refused("BASIS_g062", "basis_g062_other.txt") && refused("BASIS_g053", "basis_g053_other.txt")
    m = copy(ref["g062"]); m[1] = (m[1][1] + one(Fp), m[1][2]); ctl &= KNOWN6["g062"][1]() != m
    claim("T8 the (0,5,3), G^4R^2, (0,6,2), (1,5,1) operators of the known action are those of the rational action files, term by term", ok)
    claim("T8b control: another (0,6,2) or (0,5,3) file is refused; one coefficient changed by one differs", ctl)
end

@printf("%d claims: %d PASS, %d FAIL   (%.0f s)\n", NP[] + NF[], NP[], NF[], time() - t0)
