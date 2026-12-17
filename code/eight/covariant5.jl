# covariant5.jl -- the five-field classes (2,3,1), (0,5,3), (1,4,2) in a basis of covariant operators.
# Contractions of one type of monomial per class (every index pair between two different factors, slots at random;
# no Ricci tensor, no divergence of G, no index pair inside epsilon) are evaluated as five-point contact amplitudes
# (general eleven-dimensional kinematics); independent ones are kept until their span is the space of contact
# amplitudes of the class (42, 72, 147, spanned by the independent orbits of the pivot file).  The solution of
# system5.jl (its report ../output/<class>/solution.txt, solution5 of inputs.jl) is then expanded in that basis:  sum_j d_j A[M_j] = sum_i c_i orbit_i  at every point.
#     (2,3,1)  hhCCC  eps R R G G nabla G          (0,5,3)  CCCCC  eps G G (nabla G)^3          (1,4,2)  hCCCC  R G G (nabla G)^2
# The expansion is then checked against supersymmetry with no contact orbits at all: the four-field terms of the class
# plus  sum_j d_j M_j  on the classical solution must lie in the supersymmetric space (system5.jl states); control: one
# d_j changed.
#   julia covariant5.jl <class> --block B [--candidates N] [--cseed S] [--seed S] [--out DIR]   one point (seed S + B, default 6000)
#   julia covariant5.jl <class> --merge [--out DIR]          basis, rank against the orbits, expansion (to basis_<class>.txt)
#   julia covariant5.jl <class> --check [--seed S] [--states N] [--rr] [--gravitons G] [--targets T]   supersymmetry, no orbits
isdefined(Main, :SYSTEMS) || include(joinpath(@__DIR__, "system5.jl"))
isdefined(Main, :solve_cols) || include(joinpath(@__DIR__, "covariant.jl"))

"class => (legs, factor kinds of the monomials)"
const COVTYPE = Dict("g231" => ("hhCCC", "ERRGGD"), "g053" => ("CCCCC", "EGGDDD"), "g142" => ("hCCCC", "RGGDD"))
nslots(k::Char) = k == 'E' ? 11 : k == 'D' ? 5 : 4
"most links epsilon can have with a factor without the monomial vanishing identically (cyclic identity, dG = 0)"
epsmax(k::Char) = k == 'R' ? 2 : 4

"""
A random contraction of the factors `kinds`, or nothing if it is identically zero by the rules above.  Epsilon (if
present) takes 11 slots of the other factors first; the remaining slots are paired at random, never within a factor.
"""
function random_monomial5(rng, kinds::String)
    nf = length(kinds); slots = [(f, j) for f in 1:nf for j in 1:nslots(kinds[f])]
    ie = findfirst(==('E'), kinds); lab = Dict{Tuple{Int,Int},Char}(); c = 'a'
    rest = ie === nothing ? slots : [s for s in slots if s[1] != ie]
    if ie !== nothing
        shuffle!(rng, rest); part = rest[1:11]; rest = rest[12:end]
        for f in 1:nf
            f == ie && continue
            count(s -> s[1] == f, part) <= epsmax(kinds[f]) || return nothing
        end
        for (j, s) in enumerate(part)
            lab[(ie, j)] = c; lab[s] = c; c += 1
        end
    end
    shuffle!(rng, rest)
    for q in 1:2:length(rest)
        rest[q][1] == rest[q+1][1] && return nothing
        lab[rest[q]] = c; lab[rest[q+1]] = c; c += 1
    end
    return [string(kinds[f], ':', join(lab[(f, j)] for j in 1:nslots(kinds[f]))) for f in 1:nf]
end

"the pivot orbit amplitudes of a class at the points (unit weight)"
function orbit_matrix(name::String, pts)
    legs, c, _ = SYSTEMS[name]
    grp = Contact.group_of(c); reps = Contact.orbit_representatives(Contact.enumerate_patterns(c), grp)
    length(reps) == class_norbits(legs) || error("orbit enumeration changed: $(length(reps)) orbits")
    reps = reps[class_pivots(legs)]; O = zeros(Fp, length(pts), length(reps))
    for (s, pt) in enumerate(pts)
        pd = c.eps ? pointdata_eps(pt) : pointdata(pt)
        for (i, p) in enumerate(reps)
            O[s, i] = Contact.orbit_sum(p, pd, grp)
        end
    end
    return O
end

basisfile(name) = joinpath(@__DIR__, "basis_$name.txt")
contact_column(pts, m) = Fp[amplitude8(pt, nothing, [(one(Fp), m)]) for pt in pts]

"all symmetric link-count matrices between factors with the given numbers of slots (zero diagonal)"
function link_graphs5(deg::Vector{Int})
    nf = length(deg); out = Matrix{Int}[]; prs = [(f, g) for f in 1:nf for g in f+1:nf]; d = zeros(Int, nf)
    function rec(q, L)
        if q > length(prs)
            d == deg && push!(out, copy(L)); return
        end
        f, g = prs[q]
        for m in 0:min(deg[f] - d[f], deg[g] - d[g])
            L[f, g] = L[g, f] = m; d[f] += m; d[g] += m
            rec(q + 1, L)
            d[f] -= m; d[g] -= m; L[f, g] = L[g, f] = 0
        end
    end
    rec(1, zeros(Int, nf, nf))
    return out
end

"a contraction with the given link counts (epsilon, if present, is one of the factors), the slots of each factor assigned at random"
function monomial_from_links5(rng, kinds::String, L::Matrix{Int})
    nf = length(kinds); free = [shuffle(rng, collect(1:nslots(kinds[f]))) for f in 1:nf]; lab = Dict{Tuple{Int,Int},Char}(); c = 'a'
    for f in 1:nf, g in f+1:nf, _ in 1:L[f, g]
        lab[(f, pop!(free[f]))] = c; lab[(g, pop!(free[g]))] = c; c += 1
    end
    return [string(kinds[f], ':', join(lab[(f, j)] for j in 1:nslots(kinds[f]))) for f in 1:nf]
end

"""
`ncand` distinct candidate monomials of the class, the same in every task: random contractions (seed cseed); with links = true the
link graphs between the factors are taken in turn (shuffled), each with its slots at random, so that rare
topologies are not missed. Epsilon is a factor with 11 slots; graphs giving it more links to a factor than epsmax allows
(the monomial would vanish identically) are dropped. For classes without epsilon the list is as before.
"""
function candidates(name::String; ncand::Int = 600, cseed::Int = 1, links::Bool = false)
    _, kinds = COVTYPE[name]; rng = MersenneTwister(cseed); out = Vector{String}[]; seen = Set{Vector{String}}()
    ie = findfirst(==('E'), kinds)
    graphs = links ? shuffle(rng, filter(L -> ie === nothing || all(L[ie, f] <= epsmax(kinds[f]) for f in eachindex(kinds) if f != ie),
                                         link_graphs5([nslots(k) for k in kinds]))) : Matrix{Int}[]; gi = 0
    while length(out) < ncand
        if links
            gi = gi % length(graphs) + 1; m = monomial_from_links5(rng, kinds, graphs[gi])
        else
            m = random_monomial5(rng, kinds)
        end
        (m === nothing || m in seen) && continue
        push!(seen, m); push!(out, m)
    end
    return out
end

"""
One kinematic point (seed `seed + block`, general eleven-dimensional kinematics): the independent orbit amplitudes and
the contact amplitudes of the candidates, one line, to DIR/<class>_p<prime>_c<block>.txt.
"""
function run_block_cov5(name::String, block::Int, dir::String; ncand::Int = 600, cseed::Int = 1, seed::Int = 6000, links::Bool = false)
    legs, _ = COVTYPE[name]; t0 = time()
    cands = candidates(name; ncand = ncand, cseed = cseed, links = links)
    pt = make_point8(MersenneTwister(seed + block), legs)
    O = orbit_matrix(name, [pt]); t1 = time() - t0
    C = Fp[amplitude8(pt, nothing, [(one(Fp), m)]) for m in cands]
    @printf("%s block %d: %d orbits %.0f s, %d candidates %.0f s (%d zero)\n", name, block, size(O, 2), t1, ncand, time() - t0 - t1, count(iszero, C))
    mkpath(dir); file = joinpath(dir, "$(name)_p$(PRIME)_c$(block).txt"); tmp = file * ".part"
    open(tmp, "w") do io
        println(io, "# $name prime $PRIME block $block seed $(seed + block) orbits $(size(O, 2)) candidates $ncand cseed $cseed", links ? " links" : "")
        println(io, join((x.v for x in vcat(vec(O), C)), " "))
    end
    mv(tmp, file; force = true)
    return file
end

"""
From the block files: the candidates whose contact amplitudes are independent (first ones in candidate order), the
rank of their span against the orbits, and the expansion of the solution of system5.jl in them; basis and expansion
written to basis_<class>.txt.  Several candidate runs (directories `dirs`, the same points: same SEED, different CSEED)
are merged on the points present in all of them, whose orbit values must agree.
"""
function solve_cov5(name::String, dirs::Vector{String})
    blk(dir) = Dict(parse(Int, match(r"_c(\d+)\.txt$", f)[1]) => joinpath(dir, f) for f in readdir(dir) if startswith(f, "$(name)_p$(PRIME)_c") && endswith(f, ".txt"))
    B = [blk(d) for d in dirs]; common = sort(collect(intersect(Set.(keys.(B))...)))
    hd(i) = (h = split(readlines(first(values(B[i])))[1]); (parse(Int, h[findfirst(==("orbits"), h)+1]), parse(Int, h[findfirst(==("candidates"), h)+1]), parse(Int, h[findfirst(==("cseed"), h)+1]), "links" in h))
    nO = hd(1)[1]; runs = [hd(i)[2:4] for i in eachindex(dirs)]; ncand = sum(first.(runs)); cseed = join([string(r[2], r[3] ? " (links)" : "") for r in runs], ",")
    cands = reduce(vcat, [candidates(name; ncand = nc, cseed = cs, links = lk) for (nc, cs, lk) in runs])
    rows = Matrix{Fp}[]
    for b in common
        v = [Fp.(parse.(Int, split(readlines(B[i][b])[2]))) for i in eachindex(dirs)]
        all(x -> x[1:nO] == v[1][1:nO], v) || error("block $b: the orbit values differ between the candidate runs")
        push!(rows, permutedims(vcat(v[1][1:nO], [x[nO+1:end] for x in v]...)))
    end
    M = reduce(vcat, rows); O = M[:, 1:nO]; Call = M[:, nO+1:end]
    rk(X) = rank_modp!(copy(X))[1]; rO = rk(O)
    _, piv = rref_modp(Call); basis = cands[piv]; C = Call[:, piv]; rC = length(piv); rCO = rk(hcat(C, O))
    @printf("%s: %d points, rank of the %d independent orbits %d; %d candidates (%d identically zero at these points), rank %d; with the orbits %d\n",
            name, size(M, 1), nO, rO, ncand, count(j -> all(iszero, Call[:, j]), 1:ncand), rC, rCO)
    res = Dict{String,Any}("rO" => rO, "rC" => rC, "rCO" => rCO, "basis" => basis, "d" => nothing)
    (rC == rCO == rO == nO) || return res
    x = solve_cols(C, O * fr.(solution5(name))); x === nothing && return res
    # a rational is trusted only with numerator and denominator below 2^12 (reconstruction at one prime is not unique
    # beyond about sqrt(p/2)); otherwise the value mod p is written, as p<prime>:<value>, enough for checks at that prime
    small(q) = q !== nothing && abs(numerator(q)) < 4096 && denominator(q) < 4096
    d = [(q = rational_reconstruct(x[j]); small(q) ? q : "p$(PRIME):$(x[j].v)") for j in eachindex(basis)]; res["d"] = d
    open(basisfile(name), "w") do io
        println(io, "# $rC contractions $(COVTYPE[name][2]) with independent five-point contact amplitudes on $(COVTYPE[name][1]) (covariant5.jl, ",
                "candidates $ncand cseed $cseed, $(size(M, 1)) points at prime $PRIME), and the coefficients of the class (system5.jl) in them:")
        println(io, "# coefficient  monomial")
        for (j, m) in enumerate(basis)
            println(io, rpad(string(d[j]), 12), " ", join(m, " "))
        end
    end
    println("the class in this basis (coefficient  monomial), also in $(basename(basisfile(name))):")
    foreach(j -> println("   ", lpad(string(d[j]), 12), "   ", join(basis[j], " ")), eachindex(basis))
    return res
end

"""
Supersymmetry of the four-field terms plus the covariant expansion (basis_<class>.txt), with no
contact orbits, on the states of system5.jl at one kinematic point; control: d_1 -> d_1 + 1.
"""
function check_covariant5(name::String; seed::Int = 1, nst::Int = 12, rr::Bool = false, ng::Int = 2, nt::Int = 4)
    legs, c, ops, wts, ctrl = SYSTEMS[name]
    lines = [split(l) for l in readlines(basisfile(name)) if !(startswith(l, "#") || isempty(strip(l)))]
    coef(t) = startswith(t, "p") ? (q = split(t[2:end], ":"); parse(Int, q[1]) == PRIME || error("coefficient mod another prime: $t"); Fp(parse(Int, q[2]))) :
                                   fr(Rational{Int}(eval(Meta.parse(t))))
    dF = [coef(l[1]) for l in lines]; basis = [String.(l[2:end]) for l in lines]
    T = [(dF[j], basis[j]) for j in eachindex(basis) if !iszero(dF[j])]
    cev(pt, st, m) = amplitude8(pt, nothing, m)
    SYSTEMS[name * "cov"] = (legs, c, vcat(ops, [("T", cev, () -> T), ("M1", cev, () -> [(one(Fp), basis[1])])]), vcat(wts, [1, 0]), ctrl)
    res = rr ? run_system5_rr(name * "cov"; seed = seed, ng = ng, nt = nt) : run_system5(name * "cov"; seed = seed, nst = nst)
    V, K = res["V"], res["K"]; rk(M) = rank_modp!(copy(M))[1]; r = rk(V)
    ok = rk(hcat(V, K * fr.(vcat(wts, [1, 0])))) == r; bad = rk(hcat(V, K * fr.(vcat(wts, [1, 1])))) == r
    nz = !all(iszero, K[:, end - 1])
    @printf("%s check: four-field terms + covariant expansion (no orbits) supersymmetric: %s;  covariant term non-zero: %s;  control d_1 + 1: %s\n", name, ok, nz, bad)
    return Dict("ok" => ok, "control" => bad, "nonzero" => nz)
end

if abspath(PROGRAM_FILE) == @__FILE__
    name = ARGS[1]
    arg(a, d) = (i = findfirst(==(a), ARGS); i === nothing ? d : parse(Int, ARGS[i+1]))
    sarg(a, d) = (i = findfirst(==(a), ARGS); i === nothing ? d : ARGS[i+1])
    if "--check" in ARGS
        check_covariant5(name; seed = arg("--seed", 1), nst = arg("--states", 12), rr = "--rr" in ARGS, ng = arg("--gravitons", 2), nt = arg("--targets", 4))
    elseif "--merge" in ARGS
        solve_cov5(name, String.(split(sarg("--out", "cov_$name"), ",")))         # --out DIR1,DIR2: several candidate runs
    else
        run_block_cov5(name, arg("--block", 0), sarg("--out", "cov_$name"); ncand = arg("--candidates", 600), cseed = arg("--cseed", 1), seed = arg("--seed", 6000), links = "--links" in ARGS)
    end
end
