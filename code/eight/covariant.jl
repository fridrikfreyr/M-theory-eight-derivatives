# covariant.jl -- the G^2 R^3 coefficients in a basis of covariant operators.
# Ricci-free contractions R R R G G (every link graph between the factors in turn, slots at random) are evaluated as five-point contact amplitudes (three gravitons, two
# three-forms, general eleven-dimensional kinematics); independent ones are kept until their span has the dimension
# of the space of contact amplitudes of the class (30).  The solution found in the orbit basis of ../contact
# (g2r3.jl) is then expanded in that basis:  sum_j d_j A[O_j] = sum_i c_i orbit_i  at every point.
#   julia covariant.jl [--points N] [--seed S] [--tries T] [--lovelock]     (basis read from g2r3_basis.txt if present)
isdefined(Main, :Eight) || (include(joinpath(@__DIR__, "../sugra/Sugra.jl")); include(joinpath(@__DIR__, "../contact/Contact.jl")); include(joinpath(@__DIR__, "Eight.jl")))
using .Sugra, .Contact, .Eight, Random, Printf
isdefined(Main, :pointdata) || include(joinpath(@__DIR__, "g2r3_point.jl"))

"the solution of g2r3.jl (cluster runs; E without Ricci terms): orbit index => coefficient"
const SOL_G2R3 = Dict(10 => 96, 12 => 48, 15 => -96, 17 => -96, 19 => 48, 32 => -96, 35 => 288, 37 => -192, 39 => -192, 44 => -192,
                      46 => 192, 49 => -192, 55 => 96, 62 => 96, 64 => 96, 66 => -96, 69 => 0, 94 => 0, 99 => 32, 100 => -96,
                      104 => 96, 112 => 48, 120 => 96, 122 => -32, 123 => -96, 128 => -96, 132 => 192, 134 => -96, 139 => -96, 142 => 48)

"the same in the Lovelock scheme (E with Ricci terms): differs on orbits 128, 132, 134, 139, 142"
const SOL_G2R3_L = merge(SOL_G2R3, Dict(128 => 0, 132 => 0, 134 => 0, 139 => -80 // 3, 142 => 40 // 3))

"a random Ricci-free contraction of the factors `kinds` (e.g. RRRGG), or nothing if a pair falls inside one factor"
function random_monomial(rng, kinds::String)
    slots = [(f, j) for f in eachindex(kinds) for j in 1:4]; shuffle!(rng, slots)
    lab = Dict{Tuple{Int,Int},Char}()
    for q in 1:2:length(slots)
        slots[q][1] == slots[q+1][1] && return nothing
        lab[slots[q]] = lab[slots[q+1]] = 'a' + (q ÷ 2)
    end
    return [string(kinds[f], ':', join(lab[(f, j)] for j in 1:4)) for f in eachindex(kinds)]
end

"all symmetric link-count matrices between the factors (zero diagonal, every factor with 4 links)"
function link_graphs(nf::Int)
    out = Matrix{Int}[]; prs = [(f, g) for f in 1:nf for g in f+1:nf]
    function rec(q, L, deg)
        if q > length(prs)
            all(==(4), deg) && push!(out, copy(L)); return
        end
        f, g = prs[q]
        for m in 0:min(4 - deg[f], 4 - deg[g])
            L[f, g] = L[g, f] = m; deg[f] += m; deg[g] += m
            rec(q + 1, L, deg)
            deg[f] -= m; deg[g] -= m; L[f, g] = L[g, f] = 0
        end
    end
    rec(1, zeros(Int, nf, nf), zeros(Int, nf))
    return out
end

"a contraction with the given link counts, slots of each factor assigned at random"
function monomial_from_links(rng, kinds::String, L::Matrix{Int})
    nf = length(kinds); free = [shuffle(rng, collect(1:4)) for _ in 1:nf]; lab = Dict{Tuple{Int,Int},Char}(); c = 'a'
    for f in 1:nf, g in f+1:nf, _ in 1:L[f, g]
        lab[(f, pop!(free[f]))] = c; lab[(g, pop!(free[g]))] = c; c += 1
    end
    return [string(kinds[f], ':', join(lab[(f, j)] for j in 1:4)) for f in 1:nf]
end

"x with C x = b over F_p, C of full column rank (Gauss-Jordan on [C b]); nothing if inconsistent"
function solve_cols(C::Matrix{Fp}, b::Vector{Fp})
    M = hcat(copy(C), b); m, n = size(C); r = 0; piv = Int[]
    for c in 1:n
        i = findfirst(k -> !iszero(M[k, c]), r+1:m); i === nothing && return nothing
        i += r; r += 1; M[r, :], M[i, :] = M[i, :], M[r, :]; M[r, :] .*= inv(M[r, c])
        for k in 1:m
            (k != r && !iszero(M[k, c])) && (M[k, :] .-= M[k, c] .* M[r, :])
        end
    end
    all(iszero, M[n+1:end, end]) || return nothing
    return M[1:n, end]
end

function run_covariant(; npts::Int = 40, seed::Int = 1, tries::Int = 2000, sol = SOL_G2R3, basisfile = joinpath(@__DIR__, "g2r3_basis.txt"))
    rng = MersenneTwister(seed); t0 = time()
    c = Contact.ClassSpec("hhhCC", 0, false); grp = Contact.group_of(c); reps = Contact.orbit_representatives(Contact.enumerate_patterns(c), grp)
    pts = [make_point8(rng, "hhhCC") for _ in 1:npts]
    O = zeros(Fp, npts, length(reps))
    for (s, pt) in enumerate(pts)
        pd = pointdata(pt)
        for (i, p) in enumerate(reps)
            O[s, i] = Contact.orbit_sum(p, pd, grp)
        end
    end
    target = O * Fp[Fp(get(sol, i, 0)) for i in 1:length(reps)]
    rk(M) = rank_modp!(copy(M))[1]; rO = rk(O)
    @printf("%d points: rank of the %d orbit amplitudes %d   (%.0f s)\n", npts, length(reps), rO, time() - t0); flush(stdout)
    basis = Vector{String}[]; cols = Vector{Fp}[]; seen = Set{Vector{Fp}}(); ntried = 0
    if isfile(basisfile)                                                   # a basis found earlier
        for l in readlines(basisfile)
            (startswith(l, "#") || isempty(strip(l))) && continue
            m = String.(split(l)); push!(basis, m); push!(cols, Fp[amplitude8(pt, nothing, [(one(Fp), m)]) for pt in pts])
        end
        @printf("%d monomials read from %s   (%.0f s)\n", length(basis), basename(basisfile), time() - t0); flush(stdout)
    end
    graphs = shuffle(rng, link_graphs(5)); gi = 0
    @printf("%d link graphs of five factors\n", length(graphs)); flush(stdout)
    while length(basis) < rO && ntried < tries
        gi = gi % length(graphs) + 1; m = monomial_from_links(rng, "RRRGG", graphs[gi])      # cycle through the link graphs
        ntried += 1
        v = Fp[amplitude8(pt, nothing, [(one(Fp), m)]) for pt in pts]
        (all(iszero, v) || v in seen) && continue
        push!(seen, v)
        if rk(hcat(cols..., v)) > length(cols)
            push!(basis, m); push!(cols, v)
            @printf("   %2d: %s   (%d tried, %.0f s)\n", length(basis), join(m, " "), ntried, time() - t0); flush(stdout)
        end
    end
    C = reduce(hcat, cols); rC = rk(C); rCO = rk(hcat(C, O))
    if !isfile(basisfile) && rC == rO
        open(basisfile, "w") do io
            println(io, "# 30 Ricci-free contractions R R R G G whose five-point contact amplitudes are independent (covariant.jl, seed $seed)")
            foreach(m -> println(io, join(m, " ")), basis)
        end
    end
    @printf("covariant monomials: rank %d after %d tries; together with the orbits %d\n", rC, ntried, rCO)
    res = Dict{String,Any}("rO" => rO, "rC" => rC, "rCO" => rCO, "basis" => basis, "d" => nothing)
    if rC == rCO && rk(hcat(C, target)) == rC
        x = solve_cols(C, target)
        d = [rational_reconstruct(x[j]) for j in 1:length(basis)]; res["d"] = d
        println("G^2 R^3 term in this basis (coefficient  monomial):")
        for (j, m) in enumerate(basis)
            println("   ", lpad(string(d[j]), 10), "   ", join(m, " "))
        end
    end
    return res
end

if abspath(PROGRAM_FILE) == @__FILE__
    arg(name, d) = (i = findfirst(==(name), ARGS); i === nothing ? d : parse(Int, ARGS[i+1]))
    run_covariant(; npts = arg("--points", 40), seed = arg("--seed", 1), tries = arg("--tries", 2000), sol = "--lovelock" in ARGS ? SOL_G2R3_L : SOL_G2R3)
end
