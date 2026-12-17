# Rank of the Bose-symmetrized contact amplitudes of a class at any multiplicity, exactly, modulo a prime.
#   julia ranks.jl <legs> <nd> [eps] [--points N] [--seed S]        e.g.  julia ranks.jl hhhCC 0 --points 80
#   julia ranks.jl <legs> <nd> [eps] --block B [--points N] [--out DIR]     one block of points, written to DIR
#   julia ranks.jl <legs> <nd> [eps] --merge [--out DIR]                    rank from all block files in DIR
#   julia ranks.jl <legs> <nd> [eps] --merge [--out DIR] --save-pivots [--pivots PDIR] [--orbits FILE]
#        the same, and (rank saturated) the independent orbits to PDIR/<class>.txt (default ../output/pivots), the
#        pivot file that ../eight reads; with --orbits: blocks computed on the orbits of FILE, mapped to the class order
#   julia ranks.jl <legs> <nd> [eps] --save-orbits                         orbit representatives to orbits/<class>.txt
#   julia ranks.jl <legs> <nd> [eps] --save-orbits --stream                the same, by streaming enumeration (Stream.jl)
# <legs>: a string of h and C; <nd>: momenta inserted beyond those of the field strengths; eps: one epsilon_11.
# The rank is reported on all points and on the first half; it is the number of independent contact amplitudes
# only if the two agree and are smaller than half the number of points.
# Options (any mode but --merge; without them the behaviour is that of the original driver):
#   --fast          orbit sums by FastVal.jl (equal to Contact.orbit_sum); orbit representatives as with --stream
#   --orbits FILE   orbit representatives from FILE (format of --save-orbits)
#   --dk K          (block mode and --merge) momenta in a K-dimensional subspace (K < 11; files tagged _dkK)
#   --stream        orbit representatives from orbits/<class>.txt if present, else by streaming enumeration (memory per
#                   orbit, not per labelled pattern); without --fast, --orbits or --stream: the stored file in block mode,
#                   enumeration otherwise, as before
# The orbit sums of a representative do not depend on the evaluator, but differ in sign (and order) between two choices
# of representatives: block files written with --fast, --orbits or --stream carry a checksum of the representatives,
# and --merge refuses blocks whose checksums differ.
const TESTING = true
include(joinpath(@__DIR__, "fourpoint.jl"))
include(joinpath(@__DIR__, "Stream.jl"))
include(joinpath(@__DIR__, "FastVal.jl"))
using .Stream, .FastVal

function run_rank(legs::String, nd::Int, eps::Bool; npts::Int = 60, seed::Int = 1, fast::Bool = false,
                  orbits::String = "", stream::Bool = false)
    (fast || stream || orbits != "") && return run_rank_opt(legs, nd, eps; npts, seed, fast, orbits, stream)
    c = ClassSpec(legs, nd, eps); name = legs * (eps ? " eps" : "") * " nd=$nd"
    t0 = time()
    pats = enumerate_patterns(c); grp = group_of(c); reps = orbit_representatives(pats, grp)
    @printf("%s: %d labelled patterns, Bose group of order %d, %d orbits  (%.1f s)\n", name, length(pats), length(grp),
            length(reps), time() - t0); flush(stdout)
    pats = nothing
    rng = MersenneTwister(seed)
    M = zeros(Fp, length(reps), npts)
    for j in 1:npts
        pd, _ = make_point(rng, c; tree = false)
        for (i, p) in enumerate(reps)
            M[i, j] = orbit_sum(p, pd, grp)
        end
        (j <= 3 || j % 10 == 0) && (@printf("  point %d  (%.0f s)\n", j, time() - t0); flush(stdout))
    end
    nz = count(i -> any(!iszero, @view M[i, :]), 1:length(reps))
    r, _ = rank_modp!(copy(M)); half = npts ÷ 2; rh, _ = rank_modp!(copy(M[:, 1:half]))
    @printf("%s: %d orbits non-zero after the Bose sum; rank %d on %d points, rank %d on the first %d  -> %s   (%.0f s)\n",
            name, nz, r, npts, rh, half, (r == rh && r < half) ? "saturated" : "NOT saturated, more points needed", time() - t0)
    flush(stdout)
    return r, rh
end

classtag(legs, nd, eps) = legs * "_nd$(nd)" * (eps ? "_eps" : "")
"file-name tag of momenta restricted to a dk-dimensional subspace (none for general kinematics)"
dktag(dk) = dk < 11 ? "_dk$(dk)" : ""

orbitfile(legs, nd, eps) = joinpath(@__DIR__, "orbits", classtag(legs, nd, eps) * ".txt")
"one line per orbit representative:  ins j1 x1 ...; mand i1 j1 ...; edges A1 B1 m1 ..."
pattern_line(p::Pattern) = join(["ins"; [string(x, " ", j) for (x, j) in p.ins]; ";"; "mand"; [string(i, " ", j) for (i, j) in p.mand]; ";";
                                 "edges"; [string(a, " ", b, " ", m) for (a, b, m) in p.edges]], " ")
function parse_pattern(l::AbstractString)
    parts = [parse.(Int, split(x)[2:end]) for x in split(l, ";")]
    Pattern([(parts[1][q], parts[1][q+1]) for q in 1:2:length(parts[1])], [(parts[2][q], parts[2][q+1]) for q in 1:2:length(parts[2])],
            [(parts[3][q], parts[3][q+1], parts[3][q+2]) for q in 1:3:length(parts[3])])
end

"""
the orbit representatives of a class: read from orbits/<class>.txt if present (written by --save-orbits, so that the
labelled patterns, 6 GB for hCCCCC with nd = 1 and epsilon, are enumerated once and not in every task), else enumerated.
With `orbits` the file named there; with `stream` and no stored file, by streaming enumeration (Stream.jl).
"""
function class_reps(c::ClassSpec; orbits::String = "", stream::Bool = false)
    orbits != "" && return read_orbits(orbits)
    f = orbitfile(c.legs, c.nd, c.eps)
    isfile(f) && return read_orbits(f)
    stream && return stream_orbits(c)[2]
    pats = enumerate_patterns(c); return orbit_representatives(pats, group_of(c))
end
read_orbits(f::AbstractString) = [parse_pattern(l) for l in eachline(f) if !startswith(l, "#")]

"FNV-1a checksum of the representatives (stable across Julia versions, unlike `hash`)"
function reps_checksum(reps::Vector{Pattern})
    h = 0xcbf29ce484222325
    for p in reps, b in codeunits(pattern_line(p) * "\n")
        h = (h ⊻ b) * 0x00000100000001b3
    end
    return string(h; base = 16, pad = 16)
end

"orbit sums of all representatives at one point, by Contact.orbit_sum or (plans given) by FastVal.fast_orbit_sum"
function orbit_column!(col::AbstractVector{Fp}, reps, plans, pd, grp, detbuf)
    if plans === nothing
        for (i, p) in enumerate(reps); col[i] = orbit_sum(p, pd, grp); end
    else
        T = fast_tables(pd; detbuf = detbuf); ide = FastVal.identity_index(grp)
        for i in eachindex(plans); col[i] = fast_orbit_sum(plans[i], T, grp; ide = ide); end
    end
    return col
end

function fast_plans(c::ClassSpec, reps, grp)
    nodes = nodes_of(c); deg = [x[2] for x in nodes]; ne = c.eps ? length(nodes) : 0
    return [orbit_plan(p, grp, deg, ne) for p in reps]
end

"run_rank with the options --fast, --orbits, --stream"
function run_rank_opt(legs::String, nd::Int, eps::Bool; npts::Int = 60, seed::Int = 1, fast::Bool = false,
                      orbits::String = "", stream::Bool = false)
    c = ClassSpec(legs, nd, eps); name = legs * (eps ? " eps" : "") * " nd=$nd"
    t0 = time()
    grp = group_of(c); reps = class_reps(c; orbits = orbits, stream = stream || fast)
    plans = fast ? fast_plans(c, reps, grp) : nothing
    @printf("%s: %d orbits (representatives %s), Bose group of order %d, evaluator %s  (%.1f s)\n", name, length(reps),
            reps_checksum(reps), length(grp), fast ? "FastVal" : "Contact", time() - t0); flush(stdout)
    rng = MersenneTwister(seed); detbuf = UInt32[]
    M = zeros(Fp, length(reps), npts)
    for j in 1:npts
        pd, _ = make_point(rng, c; tree = false)
        orbit_column!(view(M, :, j), reps, plans, pd, grp, detbuf)
        (j <= 3 || j % 10 == 0) && (@printf("  point %d  (%.0f s)\n", j, time() - t0); flush(stdout))
    end
    nz = count(i -> any(!iszero, @view M[i, :]), 1:length(reps))
    r, _ = rank_modp!(copy(M)); half = npts ÷ 2; rh, _ = rank_modp!(copy(M[:, 1:half]))
    @printf("%s: %d orbits non-zero after the Bose sum; rank %d on %d points, rank %d on the first %d  -> %s   (%.0f s)\n",
            name, nz, r, npts, rh, half, (r == rh && r < half) ? "saturated" : "NOT saturated, more points needed", time() - t0)
    flush(stdout)
    return r, rh
end

function save_orbits(legs::String, nd::Int, eps::Bool; stream::Bool = false)
    c = ClassSpec(legs, nd, eps); t0 = time()
    if stream
        _, reps, _, nlab = stream_orbits(c); how = "ranks.jl --save-orbits --stream, lexicographically largest word"
    else
        pats = enumerate_patterns(c); grp = group_of(c); reps = orbit_representatives(pats, grp)
        nlab = length(pats); how = "ranks.jl --save-orbits"
    end
    mkpath(dirname(orbitfile(legs, nd, eps)))
    open(orbitfile(legs, nd, eps), "w") do io
        println(io, "# ", classtag(legs, nd, eps), ": ", length(reps), " orbit representatives of ", nlab, " labelled patterns (", how, ")")
        foreach(p -> println(io, pattern_line(p)), reps)
    end
    @printf("%s: %d labelled patterns, %d orbits (%.1f s)\n", classtag(legs, nd, eps), nlab, length(reps), time() - t0)
    back = class_reps(c)
    @printf("%s: %d orbits written; read back identical: %s\n", classtag(legs, nd, eps), length(reps), all(Contact.key(a) == Contact.key(b) for (a, b) in zip(reps, back)) && length(back) == length(reps))
end

"""
one block of points, written to `dir/<class>_p<prime>_b<block>.txt`: a header line, then one line per kinematic point
with the orbit sums as integers mod p.  The random generator is seeded with `seed + block`, so blocks are independent.
"""
function run_block(legs::String, nd::Int, eps::Bool, block::Int, dir::String; npts::Int = 10, seed::Int = 1000,
                   fast::Bool = false, orbits::String = "", stream::Bool = false, dk::Int = 11)
    c = ClassSpec(legs, nd, eps); t0 = time()
    opt = fast || stream || orbits != ""
    grp = group_of(c); reps = opt ? class_reps(c; orbits = orbits, stream = stream || fast) : class_reps(c)
    plans = fast ? fast_plans(c, reps, grp) : nothing
    opt && (@printf("  %d orbits (representatives %s), evaluator %s  (%.0f s)\n", length(reps), reps_checksum(reps),
                    fast ? "FastVal" : "Contact", time() - t0); flush(stdout))
    rng = MersenneTwister(seed + block); mkpath(dir)
    file = joinpath(dir, "$(classtag(legs, nd, eps))$(dktag(dk))_p$(PRIME)_b$(block).txt"); tmp = file * ".part"
    col = zeros(Fp, length(reps)); detbuf = UInt32[]
    open(tmp, "w") do io
        println(io, "# ", classtag(legs, nd, eps), " prime ", PRIME, " orbits ", length(reps), " block ", block, " seed ", seed + block,
                opt ? " reps $(reps_checksum(reps)) evaluator $(fast ? "FastVal" : "Contact")" : "", dk < 11 ? " dk $dk" : "")
        for j in 1:npts
            pd, _ = make_point(rng, c; tree = false, dk = dk)
            println(io, join((x.v for x in orbit_column!(col, reps, plans, pd, grp, detbuf)), " ")); flush(io)
            @printf("  block %d point %d  (%.0f s)\n", block, j, time() - t0); flush(stdout)
        end
    end
    mv(tmp, file; force = true)                          # a block file exists only when it is complete
    return file
end

"""
rank from all complete block files of a class in `dir`.  With `save`, the independent orbits (the pivot columns of the
orbit sums: the first orbits, in the order of the representatives, independent of those before them) are written to
`pivdir`/<class>.txt (Contact.write_pivots) when the rank is saturated (or `force`).  Blocks computed on the orbits of
a file `orbits` (--orbits, e.g. a list of independent orbits) are mapped to the order of the class (orbits/<class>.txt,
else the enumeration), which the readers in ../eight use.
"""
function merge_blocks(legs::String, nd::Int, eps::Bool, dir::String; dk::Int = 11, save::Bool = false,
                      pivdir::String = joinpath(@__DIR__, "../output/pivots"), orbits::String = "", force::Bool = false)
    tag = "$(classtag(legs, nd, eps))$(dktag(dk))_p$(PRIME)_b"
    files = sort([f for f in readdir(dir) if startswith(f, tag) && endswith(f, ".txt")])
    rows = Vector{Vector{Fp}}(); sums = Set{String}()
    for f in files, l in eachline(joinpath(dir, f))
        if startswith(l, "#")
            w = split(l); i = findfirst(==("reps"), w)
            push!(sums, i === nothing ? "none" : String(w[i+1]))
            continue
        end
        push!(rows, Fp.(parse.(Int, split(l))))
    end
    length(sums) <= 1 || error("block files with different orbit representatives (checksums $(join(sort(collect(sums)), ", "))); " *
                               "rows of different representatives differ in order and sign and cannot be merged")
    npts = length(rows); M = Fp[rows[j][i] for i in 1:length(rows[1]), j in 1:npts]
    r, _ = rank_modp!(copy(M)); half = npts ÷ 2; rh, _ = rank_modp!(copy(M[:, 1:half]))
    sat = r == rh && r < half
    @printf("%s: %d block files, %d points, %d orbits; rank %d on all points, rank %d on the first %d  -> %s\n",
            classtag(legs, nd, eps) * dktag(dk), length(files), npts, size(M, 1), r, rh, half,
            sat ? "saturated" : "NOT saturated, more points needed")
    save || return r, rh
    (sat || force) || (println("no pivot file written (rank not saturated)"); return r, rh)
    c = ClassSpec(legs, nd, eps); ref = class_reps(c); sum1 = only(sums)
    _, piv = rank_modp!(permutedims(M))                       # pivot columns of points x orbits: the independent orbits
    if orbits == ""
        (sum1 == "none" || sum1 == reps_checksum(ref)) ||
            error("the blocks were computed on other orbit representatives than those of the class (orbits/<class>.txt or the enumeration); give --orbits FILE")
        length(ref) == size(M, 1) || error("$(size(M, 1)) orbits in the blocks, $(length(ref)) in the class")
        idx = piv; how = String[]
    else
        sub = read_orbits(orbits); length(sub) == size(M, 1) && sum1 == reps_checksum(sub) ||
            error("the blocks were not computed on the orbits of $orbits")
        pos = Dict(pattern_line(p) => i for (i, p) in enumerate(ref))
        idx = sort([get(pos, pattern_line(sub[j]), 0) for j in piv]); idx[1] == 0 && error("an orbit of $orbits is not an orbit of the class")
        how = ["blocks on the $(length(sub)) orbits of $(basename(orbits)), mapped to the order of the class"]
    end
    file = joinpath(pivdir, classtag(legs, nd, eps) * ".txt")
    Contact.write_pivots(file, idx, length(ref),
                 vcat(["$(classtag(legs, nd, eps)): independent orbits (pivot columns of the orbit sums), ranks.jl --merge --save-pivots",
                       "rank $r on $npts points, rank $rh on the first $half$(sat ? "" : " (not saturated; written with force)"), prime $PRIME$(dk < 11 ? ", momenta in $dk dimensions" : "")"], how))
    println("pivot file written: $(length(idx)) independent orbits of $(length(ref)) -> $file")
    return r, rh
end

function main_ranks()
    legs = ARGS[1]; nd = parse(Int, ARGS[2]); eps = "eps" in ARGS; npts = 60; seed = 1
    for (i, a) in enumerate(ARGS)
        a == "--points" && (npts = parse(Int, ARGS[i+1]))
        a == "--seed" && (seed = parse(Int, ARGS[i+1]))
    end
    block = -1; dir = "blocks"; seedgiven = false
    for (i, a) in enumerate(ARGS)
        a == "--block" && (block = parse(Int, ARGS[i+1]))
        a == "--out" && (dir = ARGS[i+1])
        a == "--seed" && (seedgiven = true)
    end
    fast = "--fast" in ARGS; stream = "--stream" in ARGS; orbits = ""
    for (i, a) in enumerate(ARGS)
        a == "--orbits" && (orbits = ARGS[i+1])
    end
    dk = (i = findfirst(==("--dk"), ARGS); i === nothing ? 11 : parse(Int, ARGS[i+1]))
    pivdir = (i = findfirst(==("--pivots"), ARGS); i === nothing ? joinpath(@__DIR__, "../output/pivots") : ARGS[i+1])
    "--merge" in ARGS && return merge_blocks(legs, nd, eps, dir; dk = dk, save = "--save-pivots" in ARGS, pivdir = pivdir, orbits = orbits)
    "--save-orbits" in ARGS && return save_orbits(legs, nd, eps; stream = stream)
    block >= 0 && return run_block(legs, nd, eps, block, dir; npts = npts, seed = seedgiven ? seed : 1000, fast = fast,
                                   orbits = orbits, stream = stream, dk = dk)
    dk < 11 && error("--dk only in block mode (--block, then --merge --dk)")
    run_rank(legs, nd, eps; npts = npts, seed = seed, fast = fast, orbits = orbits, stream = stream)
end
abspath(PROGRAM_FILE) == @__FILE__() && main_ranks()
