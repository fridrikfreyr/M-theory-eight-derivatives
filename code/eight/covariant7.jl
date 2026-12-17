# covariant7.jl -- the seven-field classes (1,6,0) hCCCCCC and (0,7,1) CCCCCCC as covariant operators.
# As covariant6.jl: a contact pattern whose momenta act on distinct three-form legs is a covariant monomial M_p
# (patmono.jl), and its contact amplitude is a constant multiple r_p of the orbit sum O_p.  At seven points every pivot
# orbit is of that kind ((1,6,0) has no momenta, (0,7,1) one, on a three-form leg), so no change of pivots is needed:
#     L = sum_p (c_p / r_p) M_p,
# with c the solution of system7.jl on the pivots (class_pivots) and r_p from two generic eleven-dimensional points, which
# must agree (r_p are small rationals).  Check at a third, fresh point: the operator equals the orbit form sum_p c_p O_p;
# control: one coefficient changed.  The solution is that of the known action of system7.jl (the rational six-field
# operators); written to basis_<class>_rat.txt, coefficients rational when the solution is, else p<prime>:<value>.
#   julia covariant7.jl <class> --sol FILE [--ratios2 F]  FILE: `system7.jl --merge --save` (residues) or rationals (a//b);
#        writes ratios_<class>_p<PRIME>.txt; when the ratios do not reconstruct at one prime, a run at a second prime
#        (CONTACT_PRIME=q, a solution file at q or any rationals) gives F = ratios_<class>_p<q>.txt
#   julia covariant7.jl <class> --sol FILE --check-only [--seed S]      check the stored basis file at PRIME
ENV["EVAL8"] = get(ENV, "EVAL8", "packed")
isdefined(Main, :closed_space7) || include(joinpath(@__DIR__, "system7.jl"))
isdefined(Main, :pattern_monomial) || include(joinpath(@__DIR__, "patmono.jl"))
isdefined(Main, :reconstruct) || include(joinpath(@__DIR__, "crt6.jl"))
using Printf, Random

"orbit representatives of a seven-field class (order of ../contact/orbits/<class>.txt)"
function all_reps7(name::String)
    legs, c, _ = SYS6[name]
    f = joinpath(@__DIR__, "../contact/orbits", "$(legs)_nd$(c.nd)$(c.eps ? "_eps" : "").txt")
    return [sys_parse_pattern(l) for l in eachline(f) if !startswith(l, "#")]
end

"the solution on the pivots: residues mod PRIME (first line `# <class> prime <p>`) or rationals; as Fp and, if rational, exactly"
function read_solution7(f::String)
    ls = [strip(l) for l in readlines(f) if !isempty(strip(l))]
    if occursin(r"^#.* prime \d+$", ls[1])          # residues ("# <class> prime p"); rationals of crt6.jl start "# primes ..."
        p = parse(Int, split(ls[1])[end]); p == PRIME || error("$f is a solution mod $p, not mod $PRIME")
        return Fp[Fp(parse(Int, l)) for l in ls[2:end]], nothing
    end
    q = [Rational{BigInt}(eval(Meta.parse(l))) for l in ls if !startswith(l, "#")]
    return Fp[Fp(mod(numerator(x), PRIME)) / Fp(mod(denominator(x), PRIME)) for x in q], q
end

"monomial values and orbit sums of the pivots at a generic eleven-dimensional point"
function mono_orbit7(name::String, mons, reps, seed::Int)
    legs, cs, _ = SYS6[name]; grp = Contact.group_of(cs)
    pt = make_point8(MersenneTwister(seed), legs); st = classical(pt); ev = known_evaluator(pt, st)
    m = Fp[ev([(one(Fp), mm)]) for mm in mons]; pd = cs.eps ? pointdata_eps(pt) : pointdata(pt)
    oc = ORBIT_COLS[](name, pd, reps, grp)
    o = oc === nothing ? Fp[Contact.orbit_sum(p, pd, grp) for p in reps] : oc
    return m, o, ev
end

"""
the ratios as rationals: at one prime by rational_reconstruct (|n|, d below ~3e4); else, with the ratios mod a second
prime (`ratios2`, written by a run at that prime), by Chinese remaindering and crt6.jl's reconstruct
"""
function ratios_rational(r1::Vector{Fp}, ratios2::String)
    r = map(rational_reconstruct, r1)
    all(!isnothing, r) && return Rational{BigInt}.(r)
    ratios2 == "" && error("$(count(isnothing, r)) ratios do not reconstruct at one prime: run at a second prime and pass --ratios2")
    ls = readlines(ratios2); p2 = parse(BigInt, split(ls[1])[end]); r2 = [parse(BigInt, l) for l in ls[2:end] if !isempty(l)]
    a, M = crt([big(PRIME), p2], [BigInt.(getfield.(r1, :v)), r2]); x, n1, L = reconstruct(a, M)
    any(isnothing, x) && error("ratios do not reconstruct from two primes")
    @printf("   ratios from %d and %d: %d directly, common denominator %d\n", PRIME, p2, n1, L)
    return Rational{BigInt}.(x)
end

function covariant7(name::String, solfile::String; ratios2::String = "")
    legs, cs, piv, _ = SYS6[name]; NPT[] = 7; t0 = time()
    allr = all_reps7(name); pv = piv(); reps = allr[pv]
    c, cq = read_solution7(solfile); length(c) == length(pv) || error("$(length(c)) coefficients for $(length(pv)) pivots")
    mons = [pattern_monomial(legs, cs.eps, p) for p in reps]; any(isnothing, mons) && error("a pivot without a covariant monomial")
    rat = Vector{Vector{Fp}}()
    for s in 1:2
        m, o, _ = mono_orbit7(name, mons, reps, 9100 + s)
        any(iszero, o) && error("an orbit sum vanishes at point $s")
        push!(rat, m ./ o); @printf("   point %d: %d monomials and orbit sums  (%.0f s)\n", s, length(mons), time() - t0); flush(stdout)
    end
    rat[1] == rat[2] || error("ratios differ between the points for $(count(rat[1] .!= rat[2])) patterns")
    rf = joinpath(@__DIR__, "ratios_$(name)_p$(PRIME).txt")         # the ratios mod PRIME, for a second prime's reconstruction
    open(rf, "w") do io; println(io, "# $name ratios prime $PRIME"); foreach(x -> println(io, x.v), rat[1]); end
    rq = ratios_rational(rat[1], ratios2)
    out = "basis_$(name)_rat.txt"
    open(joinpath(@__DIR__, out), "w") do io
        println(io, "# $(length(pv)) covariant monomials of $legs (covariant7.jl: pivot patterns as monomials, ratio to the orbit sum at two",
                " generic points), coefficients of the solution $(basename(solfile)) of system7.jl, rational six-field operators",
                cq === nothing ? ", mod $PRIME" : ", exact")
        println(io, "# coefficient  monomial")
        for j in eachindex(pv)
            co = cq === nothing ? "p$(PRIME):$((c[j] * Fp(mod(denominator(rq[j]), PRIME)) / Fp(mod(numerator(rq[j]), PRIME))).v)" : (q = cq[j] / rq[j]; string(numerator(q), "//", denominator(q)))
            println(io, rpad(co, 24), " ", join(mons[j], " "))
        end
    end
    @printf("%s: %d pivots, ratios equal at two generic points: %s  (%.0f s)\nwritten: %s\n", name, length(pv), join(sort(unique(rq)), " "), time() - t0, out)
    return out
end

"at a fresh generic point: the stored operator against the orbit form of the solution, mod PRIME; control: first coefficient + 1"
function check7(name::String, solfile::String; seed::Int = 9301)
    legs, cs, piv, _ = SYS6[name]; NPT[] = 7; pv = piv(); reps = all_reps7(name)[pv]
    c, _ = read_solution7(solfile); file = "basis_$(name)_rat.txt"
    old = get(ENV, "BASIS_x", nothing); ENV["BASIS_x"] = file
    ops = try; cov_operator("x"); finally; old === nothing ? delete!(ENV, "BASIS_x") : (ENV["BASIS_x"] = old); end
    _, o, ev = mono_orbit7(name, Vector{String}[], reps, seed)
    lhs = ev(ops); rhs = sum(c .* o); ops2 = copy(ops); ops2[1] = (ops2[1][1] + one(Fp), ops2[1][2])
    ok = lhs == rhs && !iszero(rhs); ctl = ev(ops2) != rhs
    @printf("%s (%s) at prime %d, point seed %d: covariant operator = orbit form: %s (value %d); control (first coefficient + 1) differs: %s\n",
            name, file, PRIME, seed, ok, lhs.v, ctl)
    return ok && ctl
end

if abspath(PROGRAM_FILE) == @__FILE__
    name = ARGS[1]; sarg(a, d) = (i = findfirst(==(a), ARGS); i === nothing ? d : ARGS[i+1])
    sol = sarg("--sol", "")
    "--check-only" in ARGS || covariant7(name, sol; ratios2 = sarg("--ratios2", ""))
    check7(name, sol; seed = parse(Int, sarg("--seed", "9301"))) || exit(1)
end
