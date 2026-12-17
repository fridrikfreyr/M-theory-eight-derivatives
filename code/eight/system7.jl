# system7.jl -- the seven-field class (1,6,0) G^6R (hCCCCCC) at seven points, momenta in a three-dimensional subspace of
# the slice k^11 = 0, by the machinery of system6.jl: the known action (four-, five- and six-field terms) on the classical
# solution plus the 172 independent contact orbits (the pivot file of inputs.jl), against the closed space at seven points
# (../susy/closed7.jl, dimension 640).  The known action through six fields is the action itself, with exact rational
# coefficients (any prime): the (0,5,3) operator basis_g053.txt (basis053.jl) and the six-field operators basis_g240.txt
# (covariant6.jl), basis_g062_rat.txt and basis_g151_rat.txt (covrat6.jl); this file sets BASIS_g053, BASIS_g062,
# BASIS_g151 to them and refuses any other file.
# At odd multiplicity on three-dimensional momenta the two-derivative amplitude vanishes, so the column of
# the two-derivative amplitude is zero and the check "two-derivative amplitude in the space" is empty here.
# The class (0,7,1) (CCCCCCC, epsilon, 260 orbits) runs the same way under the name g071; its orbit columns are computed
# by FastVal (ORBIT_COLS) in both --vis and --amp.
#   julia system7.jl --space P [--out DIR]                     the closed space of point P (6-10 min, 3.8 GB), stored
#   julia system7.jl g160|g071 --rows P --kind n|R|Q --from A --to B [--targets T] [--out DIR]
#   julia system7.jl g160 --amp P  --kind n|R|Q --from A --to B [--targets T] [--tfrom T0] [--out DIR]
#   julia system7.jl g160 --merge [--out DIR] [--save FILE] [--col-op g053,g062,g151]   rows from the visibility files of DIR
#        (vis_rows7), then merge_sys; FILE: the solution mod p; --col-op: those operator columns from their --col files
#   julia system7.jl g160 --col P --op OP[,OP2,...] --kind n|R|Q --from A --to B [--targets T --tfrom T0] [--out DIR]   one operator column
#   julia system7.jl g160 --vis P --kind n|R|Q --from A --to B [--targets T] [--out DIR]   rows and orbit columns only
#   julia system7.jl g160 --merge-vis [--out DIR]               rank of the orbits in the conditions, per set of kinds
const SIX_FILES = ["g053" => "basis_g053.txt", "g062" => "basis_g062_rat.txt", "g151" => "basis_g151_rat.txt"]
"set BASIS_<k> to the files of SIX_FILES; an environment that names other files is an error"
function set_six_files!()
    for (k, f) in SIX_FILES
        get(ENV, "BASIS_$k", f) == f || error("system7.jl: BASIS_$k=$(ENV["BASIS_$k"]), but the known action needs $f")
        ENV["BASIS_$k"] = f
    end
end
set_six_files!()
isdefined(Main, :SYS6) || include(joinpath(@__DIR__, "system6.jl"))
isdefined(Main, :closed_space7) || include(joinpath(@__DIR__, "../susy/closed7.jl"))
isdefined(Main, :FastVal) || include(joinpath(@__DIR__, "../contact/FastVal.jl"))
using Printf, Random, Serialization

POINT_DK[] = 3
for k in ("g240", "g062", "g151"); KNOWN6[k] = (() -> cov_operator(k), 1 // 1); end
const KNOWN7_NAMES = ["t8t8R^4", "E", "C trR^4", "C (trR^2)^2", "B32", "B33", "Lodd", "G2R3", "g231", "g142", "g053", "g240", "g151", "g062"]
SYS6["g160"] = ("hCCCCCC", Contact.ClassSpec("hCCCCCC", 0, false), () -> class_pivots("hCCCCCC"), () -> class_norbits("hCCCCCC"), KNOWN7_NAMES)
# (0,7,1), G^6 nabla G with epsilon (CCCCCCC): 260 independent orbits; G^6R does not enter (it needs eight fields here)
SYS6["g071"] = ("CCCCCCC", Contact.ClassSpec("CCCCCCC", 1, true), () -> class_pivots("CCCCCCC"), () -> class_norbits("CCCCCCC"), KNOWN7_NAMES)

"orbit columns by FastVal for the classes in FAST_COLS (plans cached per class); the others by Contact.orbit_sum"
const FAST_COLS = Set(["g071"])
const FAST_PLANS = Dict{Tuple{String,Int},Any}()
function fast_cols(name, pd, reps, grp)
    name in FAST_COLS || return nothing
    isempty(reps) && return Fp[]                       # no orbit columns asked for (run_sys_col, operator-only calls)
    plans, ide = get!(FAST_PLANS, (name, length(reps))) do
        c = SYS6[name][2]; nodes = Contact.nodes_of(c); deg = [x[2] for x in nodes]
        ([FastVal.orbit_plan(p, grp, deg, c.eps ? length(nodes) : 0) for p in reps], FastVal.identity_index(grp))
    end
    T = FastVal.fast_tables(pd)
    return Fp[FastVal.fast_orbit_sum(pl, T, grp; ide = ide) for pl in plans]
end
ORBIT_COLS[] = fast_cols

side_vals(S::ClosedSpace7, side::Symbol, sts) = side_coords(S, side, sts)
pair_all(S::ClosedSpace7, M) = pair_bilinear(S, M)
space7_file(dir, P) = stem(dir, P) * "_space7.jls"
SPACE_LOADER[] = (P, dir) -> (ks = point_ks(P)[2]; (load_space7(space7_file(dir, P), space_rng(P), ks), ks))

function run_space7(P::Int, dir::String)
    t0 = time(); NPT[] = 7; ks11, ks = point_ks(P); mkpath(dir)
    S, info = closed_space7(space_rng(P), ks)
    save_space7(space7_file(dir, P), S, info)
    @printf("point %d: closed space of dimension %d stored   (%.0f s, maxrss %.2f GB)\n", P, length(S.C), time() - t0, Sys.maxrss() / 2^30)
end

"""
what the states see of the contact terms: rows (closed space) and the weighted orbit columns of the independent orbits
(by FastVal, checked against Contact.orbit_sum on the first state), without the operator columns; one line per state.
A state costs its rows (NS state of hCCCCCC, 64 orderings: 63 s; RR configuration with 8 targets: 9 min) and 1-2 s for
the 172 orbit columns; 4.1-4.4 GB with the space of the point
"""
function run_vis7(name::String, P::Int, kind::Char, from::Int, to::Int, dir::String; nt::Int = 8)
    t0 = time(); mkpath(dir); S, ks = load_space(P, dir); ks11, _ = point_ks(P)
    reps, grp = sys_orbits(name); c = SYS6[name][2]; nodes = Contact.nodes_of(c); deg = [x[2] for x in nodes]
    plans = [FastVal.orbit_plan(p, grp, deg, c.eps ? length(nodes) : 0) for p in reps]; ide = FastVal.identity_index(grp)   # 4th: the epsilon node, 0 if none
    @printf("vis %s point %d kind %c %d-%d: space loaded, %d orbits   (%.0f s)\n", name, P, kind, from, to, length(reps), time() - t0); flush(stdout)
    legs = SYS6[name][1]; z = zero(Fp); e11 = vcat(zeros(Fp, 10), one(Fp)); first = true
    open(sysstem(dir, name, P) * "_vis_$(kind)$(from)-$(to).txt", "w") do io
        for blk in from:to
            ids = kind == 'n' ? [blk] : [1000blk + t for t in 1:nt]
            V = kind == 'n' ? sys_rows_n(S, name, P, [blk], ks) : kind == 'Q' ? sys_rows_Q(S, name, P, blk, nt, ks) : sys_rows_R(S, name, P, blk, nt, ks)
            for (q, id) in enumerate(ids)
                pols, w = state_pols7(name, P, kind, id, ks)
                pt = point_from(legs, ks11, pols); pd = c.eps ? pointdata_eps(pt) : pointdata(pt); T = FastVal.fast_tables(pd)
                o = w .* Fp[FastVal.fast_orbit_sum(pl, T, grp; ide = ide) for pl in plans]
                if first
                    ok = all(w * Contact.orbit_sum(reps[i], pd, grp) == o[i] for i in 1:5); first = false
                    @printf("   FastVal equals Contact.orbit_sum on the first 5 orbits: %s (non-zero %d of %d)\n", ok, count(!iszero, o), length(o)); flush(stdout)
                    ok || error("FastVal mismatch")
                end
                println(io, "row ", kind, " ", id, " ", join((x.v for x in V[q, :]), " "))
                println(io, "orb ", kind, " ", id, " ", join((x.v for x in o), " ")); flush(io)
            end
            @printf("   block %d done   (%.0f s)\n", blk, time() - t0); flush(stdout)
        end
    end
end

"""
the polarizations of state (kind, id) and its weight (1/2 per graviton, -1 per B-field), as in sys_amplitudes (NS
states, Ramond-Ramond targets on two legs ('R') or four ('Q')); test_system7.jl checks the orbit columns against sys_amplitudes
"""
function state_pols7(name, P, kind, idx, ks)
    legs = SYS6[name][1]; z = zero(Fp); e11 = vcat(zeros(Fp, 10), one(Fp)); n = NPT[]
    wt(nB) = (Fp(1) / Fp(2))^count(==('h'), legs) * Fp(-1)^nB
    if kind == 'n'
        js, eps, ab = sys_state_n(name, P, idx, ks)
        return [i in js ? (x = ab[findfirst(==(i), js)]; [vcat(x[1], z), vcat(x[2], z), e11]) : [vcat(eps[i], z), vcat(eps[i], z)] for i in 1:n], wt(length(js))
    end
    g, t = divrem(idx, 1000)
    rr, bl, eps, ab, qs, bas = kind == 'Q' ? sys_config_Q(name, P, g, ks) : sys_config_R(name, P, g, ks)
    us, _ = kind == 'Q' ? sys_target_Q(P, g, t, ks, rr, qs, bas) : sys_target_R(P, g, t, ks, rr, qs, bas)
    return [i in rr ? [vcat(u, z) for u in us[findfirst(==(i), rr)]] : i in bl ? (x = ab[findfirst(==(i), bl)]; [vcat(x[1], z), vcat(x[2], z), e11]) :
            [vcat(eps[i], z), vcat(eps[i], z)] for i in 1:n], wt(length(bl))
end

"rows and orbit columns of the visibility files of class `name` in DIR, keyed (point, kind, id)"
function read_vis7(name::String, dir::String)
    rows = Dict{Tuple{Int,Char,Int},Vector{Fp}}(); orbs = Dict{Tuple{Int,Char,Int},Vector{Fp}}()
    pre = "sys6_$(name)_n$(NPT[])_p$(PRIME)_P"
    for f in filter(f -> startswith(f, pre) && endswith(f, ".txt"), readdir(dir))
        m = match(r"_P(\d+)_vis_", f); m === nothing && continue; P = parse(Int, m[1])
        for l in eachline(joinpath(dir, f))
            x = split(l); key = (P, x[2][1], parse(Int, x[3])); (x[1] == "row" ? rows : orbs)[key] = Fp.(parse.(Int, x[4:end]))
        end
    end
    return rows, orbs
end

"""
before merge_sys: the rows of the visibility files written as rows files (one per point and kind, \"_rows_vis\"), so that
the amplitudes need no second run of the rows; and the orbit tail of every amplitude compared with the orbit columns of
the same state in the visibility files (two evaluators, Contact.orbit_sum and FastVal).  Returns (agree, compared).
"""
function vis_rows7(name::String, dir::String)
    rows, orbs = read_vis7(name, dir); no = length(SYS6[name][3]())
    for P in sort(unique(t[1] for t in keys(rows))), kind in sort(unique(t[2] for t in keys(rows) if t[1] == P))
        tp = sort([t for t in keys(rows) if t[1] == P && t[2] == kind])
        sys_write(sysstem(dir, name, P) * "_rows_vis$(kind).txt", kind, [t[3] for t in tp], reduce(vcat, [permutedims(rows[t]) for t in tp]))
    end
    amps = sys_read(dir, name, "_amp_"); tc = [t for t in keys(amps) if haskey(orbs, t)]
    agree = count(t -> amps[t][end-no+1:end] == orbs[t], tc)
    @printf("%s: rows of %d states from the visibility files; orbit columns of the amplitudes equal those of the visibility files on %d of %d states\n",
            name, length(rows), agree, length(tc))
    return agree, length(tc)
end

"rank of the orbit columns in the conditions of the visibility files, per set of kinds"
function merge_vis7(name::String, dir::String)
    rows, orbs = read_vis7(name, dir)
    for kinds in ("n", "R", "nR", "Q", "nRQ")
        tags = sort([t for t in keys(orbs) if haskey(rows, t) && t[2] in kinds]); isempty(tags) && continue; NO = Matrix{Fp}[]
        for P in sort(unique(t[1] for t in tags))
            tp = filter(t -> t[1] == P, tags); V = reduce(vcat, [permutedims(rows[t]) for t in tp]); A = reduce(vcat, [permutedims(orbs[t]) for t in tp])
            push!(NO, permutedims(kernel_modp(permutedims(V))) * A)
        end
        O = reduce(vcat, NO)
        @printf("kinds %-3s: %4d states, %4d conditions, rank of the %d orbits %d\n", kinds, length(tags), size(O, 1), size(O, 2), rank_fp(O))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    NPT[] = 7
    arg(a, d) = (i = findfirst(==(a), ARGS); i === nothing ? d : parse(Int, ARGS[i+1]))
    sarg(a, d) = (i = findfirst(==(a), ARGS); i === nothing ? d : ARGS[i+1])
    dir = sarg("--out", "sys7")
    println("six-field operators of the known action: ", join(("$k $f" for (k, f) in SIX_FILES), ", ")); flush(stdout)
    if ARGS[1] == "--space"
        run_space7(parse(Int, ARGS[2]), dir)
    else
        name = ARGS[1]; kind = sarg("--kind", "n")[1]
        if "--rows" in ARGS
            run_sys_rows(name, arg("--rows", 1), kind, arg("--from", 1), arg("--to", 1), dir; nt = arg("--targets", 8))
        elseif "--amp" in ARGS
            run_sys_amp(name, arg("--amp", 1), kind, arg("--from", 1), arg("--to", 1), dir; nt = arg("--targets", 8), tfrom = arg("--tfrom", 1))
        elseif "--vis" in ARGS
            run_vis7(name, arg("--vis", 1), kind, arg("--from", 1), arg("--to", 1), dir; nt = arg("--targets", 8))
        elseif "--merge-vis" in ARGS
            merge_vis7(name, dir)
        elseif "--col" in ARGS
            for op in split(sarg("--op", "g053"), ",")     # several operators: one file each, in one process
                run_sys_col(name, arg("--col", 1), kind, arg("--from", 1), arg("--to", 1), dir; nt = arg("--targets", 8), tfrom = arg("--tfrom", 1), op = String(op))
            end
        elseif "--merge" in ARGS
            vis_rows7(name, dir); res = merge_sys(name, dir; col = sarg("--col-op", ""))
            sv = sarg("--save", "")                         # the unique solution mod PRIME on the independent orbits
            if sv != "" && haskey(res, "solution")
                open(sv, "w") do io; println(io, "# $name prime $PRIME"); foreach(x -> println(io, x.v), res["solution"]); end
            end
        end
    end
end
