# covariant8.jl -- G^8 (0,8,0) CCCCCCCC as a covariant operator, by the route of covariant7.jl:
# each of the 147 pivot orbits (the pivot file of inputs.jl, nd = 0) is a single contraction of eight G's, M_p = r_p O_p, so
# L = sum_p (c_p / r_p) M_p with c the solution of sector8.jl --merge (rationals from crt6.jl).  r_p from two generic
# eleven-dimensional points (must agree); check at a third point, control: first coefficient + 1.
#   julia covariant8.jl SOLFILE OUTFILE
ENV["EVAL8"] = get(ENV, "EVAL8", "packed")
const CE = @__DIR__
include(joinpath(CE, "covariant7.jl"))
include(joinpath(CE, "sector8.jl"))          # FastVal plans of the 147 pivots (g8 columns), checked against Contact.orbit_sum (test W4)
SYS6["g080"] = ("CCCCCCCC", Contact.ClassSpec("CCCCCCCC", 0, false), () -> class_pivots("CCCCCCCC"), () -> class_norbits("CCCCCCCC"), KNOWN7_NAMES)
# orbit sums of the 147 pivots by FastVal (as sector8.jl; W4 of test_sector8.jl checks it against Contact.orbit_sum)
const GP = Ref{Any}(nothing)
function g8plans()
    GP[] === nothing || return GP[]
    c = Contact.ClassSpec("CCCCCCCC", 0, false); grp = Contact.group_of(c)
    allreps = [sys_parse_pattern(l) for l in eachline(joinpath(CE, "../contact/orbits/CCCCCCCC_nd0.txt")) if !startswith(l, "#")]
    reps = allreps[class_pivots("CCCCCCCC")]; deg = [x[2] for x in Contact.nodes_of(c)]
    GP[] = G8Plans(reps, grp, [FastVal.orbit_plan(p, grp, deg, 0) for p in reps], FastVal.identity_index(grp))
    return GP[]
end
ORBIT_COLS[] = (name, pd, reps, grp) -> g8_cols(g8plans(), pd)

function main(solfile, outfile)
    name = "g080"; legs, cs, piv, _ = SYS6[name]; NPT[] = 8; t0 = time()
    reps = all_reps7(name)[piv()]; length(reps) == 147 || error("pivots")
    c, cq = read_solution7(solfile); length(c) == 147 || error("147 coefficients expected")
    cq === nothing && error("need rationals")
    mons = [pattern_monomial(legs, false, p) for p in reps]; any(isnothing, mons) && error("pivot without monomial")
    rat = Vector{Vector{Fp}}()
    for s in 1:2
        m, o, _ = mono_orbit7(name, mons, reps, 9100 + s); any(iszero, o) && error("orbit sum vanishes")
        push!(rat, m ./ o); @printf("point %d done (%.0f s)\n", s, time() - t0); flush(stdout)
    end
    rat[1] == rat[2] || error("ratios differ at $(count(rat[1] .!= rat[2])) pivots")
    rq = ratios_rational(rat[1], ""); println("ratios: ", join(sort(unique(rq)), " "))
    open(outfile, "w") do io
        println(io, "# 147 covariant monomials of CCCCCCCC, the class (0,8,0) G^8, coefficients from $(basename(solfile)) (sector8.jl, crt6.jl); weight 1")
        println(io, "# coefficient  monomial")
        for j in 1:147; q = cq[j] / rq[j]; println(io, rpad(string(numerator(q), "//", denominator(q)), 34), " ", join(mons[j], " ")); end
    end
    # check at a fresh point: stored operator = orbit form; control
    old = get(ENV, "BASIS_x", nothing); ENV["BASIS_x"] = outfile
    ops = cov_operator("x")
    _, o, ev = mono_orbit7(name, Vector{String}[], reps, 9301)
    lhs = ev(ops); rhs = sum(c .* o); ops2 = copy(ops); ops2[1] = (ops2[1][1] + one(Fp), ops2[1][2])
    @printf("check at prime %d, fresh point: operator = orbit form %s (nonzero %s); control differs %s  (%.0f s)\n",
            PRIME, lhs == rhs, !iszero(rhs), ev(ops2) != rhs, time() - t0)
end
main(ARGS[1], ARGS[2])
