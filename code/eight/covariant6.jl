# covariant6.jl -- the six-field classes (2,4,0), (0,6,2), (1,5,1) as covariant operators, without a candidate search.
# Every contact pattern whose momenta act on distinct three-form legs is a covariant monomial (patmono.jl: R, G,
# nabla G, epsilon), and its six-point contact amplitude is a constant multiple r_p of the orbit sum (checked at two
# generic points per pattern).  The orbits of that kind have the full rank of each class (output/ranks6), so the solution
# of system6.jl is re-expressed on pivots among them (old pivots first) and written as
#     L = sum_p (c_p / r_p) M_p        to basis_<class>.txt (coefficients mod PRIME as p<prime>:<value>, or rationals)
# and checked at a fresh generic point against the orbit form of the solution (control: one coefficient changed).
#   julia covariant6.jl <class> --sys DIR [--ranks DIR]      class g240, g062 or g151; DIR the merged system6.jl data
# The solution of (0,6,2) and (1,5,1) depends on the (0,5,3) operator used in the system (BASIS_g053, see system6.jl).
isdefined(Main, :SYS6) || include(joinpath(@__DIR__, "system6.jl"))
include(joinpath(@__DIR__, "patmono.jl"))
isdefined(Main, :solve_cols) || include(joinpath(@__DIR__, "covariant.jl"))
using Printf, Random

"all orbit representatives of a class, in the order of ../contact/orbits/<class>.txt"
function all_reps6(name::String)
    legs, c, _ = SYS6[name]
    f = joinpath(@__DIR__, "../contact/orbits", "$(legs)_nd$(c.nd)$(c.eps ? "_eps" : "").txt")
    return [sys_parse_pattern(l) for l in eachline(f) if !startswith(l, "#")]
end

"orbit values of the rank runs (points x orbits), from DIR (output/ranks6/<legs>)"
function rank_rows6(dir::String)
    rows = Vector{Vector{Int}}()
    for fn in sort(readdir(dir)); endswith(fn, ".txt") || continue
        for l in eachline(joinpath(dir, fn)); startswith(l, "#") || push!(rows, parse.(Int, split(l))); end
    end
    return rows
end

"""
pivots among the orbits with a covariant monomial (the old pivots of that kind first) and the solution `c` (on the old
pivots) re-expressed on them, from the orbit values of the rank runs
"""
function covariant_pivots(name::String, c::Vector{Fp}, rankdir::String)
    legs, cs, piv, _ = SYS6[name]; reps = all_reps6(name); pv = piv()
    good = [pattern_monomial(legs, cs.eps, p) !== nothing for p in reps]
    all(good[pv]) && return pv, c
    rows = rank_rows6(rankdir); gp = [p for p in pv if good[p]]; ord = vcat(gp, [o for o in findall(good) if !(o in gp)])
    M = Fp[Fp(rows[i][o]) for i in eachindex(rows), o in ord]; r, pc = Contact.rank_modp!(copy(M)); r == length(pv) || error("rank $r")
    newp = ord[pc]; O = Fp[Fp(rows[i][o]) for i in eachindex(rows), o in newp]; b = Fp[sum(Fp(rows[i][pv[j]]) * c[j] for j in eachindex(pv)) for i in eachindex(rows)]
    x = solve_cols(O, b); x === nothing && error("the class is not in the span of the new pivots")
    return newp, x
end

function covariant6(name::String, sysdir::String, rankdir::String)
    legs, cs, _ = SYS6[name]; NPT[] = 6; grp = Contact.group_of(cs); reps = all_reps6(name); t0 = time()
    res = redirect_stdout(() -> merge_sys(name, sysdir), devnull)
    (res["consistent"] && res["rank"] == res["np"]) || error("the system of $name is not solved uniquely")
    c = res["solution"]; newp, x = covariant_pivots(name, c, rankdir)
    mons = [pattern_monomial(legs, cs.eps, reps[o]) for o in newp]
    # ratios r_p at two generic points; they must agree
    rat = Vector{Vector{Fp}}(); vals = Vector{Tuple{Vector{Fp},Vector{Fp}}}()
    for s in 1:3
        pt = make_point8(MersenneTwister(9100 + s), legs); st = classical(pt); nf = nil_factors(pt, st)
        m = Fp[amplitude_nil(pt, st, [(one(Fp), mm)]; nf = nf) for mm in mons]; pd = cs.eps ? pointdata_eps(pt) : pointdata(pt)
        o = Fp[Contact.orbit_sum(reps[q], pd, grp) for q in newp]; push!(vals, (m, o))
        s <= 2 && push!(rat, [iszero(o[j]) ? zero(Fp) : m[j] / o[j] for j in eachindex(newp)])
    end
    any(iszero, rat[1]) && error("an orbit sum vanishes at the first point")
    rat[1] == rat[2] || error("ratios differ between the points for $(count(rat[1] .!= rat[2])) patterns")
    d = x ./ rat[1]
    # check at the third point: the covariant operator against the orbit form, and the control
    m3, o3 = vals[3]; lhs = sum(d .* m3); rhs = sum(x .* o3); d2 = copy(d); d2[1] += one(Fp)
    rr = [rational_reconstruct(r) for r in rat[1]]
    @printf("%s: %d pivots (%d of the old ones), ratios equal at two points; ratios %s; check at a third point: %s; control (d_1 + 1): %s  (%.0f s)\n",
            name, length(newp), count(in(Set(SYS6[name][3]())), newp), join(sort(unique(rr)), " "), lhs == rhs, sum(d2 .* m3) == rhs, time() - t0)
    lhs == rhs || error("check failed")
    rq = [rational_reconstruct(v) for v in d]; small(q) = abs(numerator(q)) < 4096 && denominator(q) < 4096
    exact = name == "g240"                                              # integers, repeated at the second prime
    open(joinpath(@__DIR__, "basis_$name.txt"), "w") do io
        println(io, "# $(length(newp)) covariant monomials of $legs (covariant6.jl: contact patterns as monomials, ratio to the orbit sum at two points),",
                " and the coefficients of the solution of system6.jl ($(sysdir == "" ? "" : basename(normpath(sysdir))), prime $PRIME", name == "g240" ? "" : ", BASIS_g053=$(get(ENV, "BASIS_g053", "basis_g053.txt"))", ") in them:")
        println(io, "# coefficient  monomial")
        for j in eachindex(newp)
            println(io, rpad(exact && small(rq[j]) ? string(rq[j]) : "p$(PRIME):$(d[j].v)", 22), " ", join(mons[j], " "))
        end
    end
    println("written: basis_$name.txt")
end

if abspath(PROGRAM_FILE) == @__FILE__
    name = ARGS[1]; sarg(a, d) = (i = findfirst(==(a), ARGS); i === nothing ? d : ARGS[i+1])
    legs = SYS6[name][1]
    covariant6(name, sarg("--sys", joinpath(@__DIR__, "../output/sys6_$name")), sarg("--ranks", joinpath(@__DIR__, "../output/ranks6/$legs")))
end
