# covrat6.jl -- a six-field class as a covariant operator with exact rational coefficients, from its rational solution on
# the independent orbits (crt6.jl), in the consistent rational set (BASIS_g053 = basis_g053.txt, the rational (0,5,3)).
# As covariant6.jl, but exact: the change from the old pivots to pivots with a covariant monomial is reconstructed as a
# rational matrix T (from the rank runs, mod PRIME), the ratios r_p of monomial to orbit sum as small rationals (two
# generic points, which must agree), and L = sum_p (x_p / r_p) M_p with x = T c written to basis_<class>_rat.txt.
#   julia covrat6.jl <class> --sol RATIONALS [--ranks DIR]      write basis_<class>_rat.txt and check it at PRIME
#   julia covrat6.jl <class> --sol RATIONALS --check-only [--seed S]   check the stored file at PRIME (run at a second
#                                                                and a third prime: CONTACT_PRIME=2147483587, ...)
# When T does not reconstruct at one prime (heights above ~3e4), T is computed at a second prime on the orbits it involves:
#   julia covrat6.jl <class> --subset FILE                       (at 2^31-1) those orbits, for ranks.jl --orbits FILE
#   CONTACT_PRIME=q julia ../contact/ranks.jl <legs> <nd> [eps] --fast --orbits FILE --block B --points N --out DIR
#   CONTACT_PRIME=q julia covrat6.jl <class> --tmod DIR --sub FILE --save-t TQ     T mod q (the new pivots fixed)
#   julia covrat6.jl <class> --sol RATIONALS --t2 TQ              T from both primes by crt6.jl, then as above
# The check: at a fresh generic point the covariant operator equals the orbit form sum_j c_j O_j of the solution on the
# old pivots (no rank data, so it tests T, the ratios and the coefficients at any prime); control: one coefficient + 1.
ENV["EVAL8"] = get(ENV, "EVAL8", "packed")
isdefined(Main, :all_reps6) || include(joinpath(@__DIR__, "covariant6.jl"))
isdefined(Main, :reconstruct) || include(joinpath(@__DIR__, "crt6.jl"))
using Printf, Random

"the rational solution of crt6.jl (one entry per line, pivot order; lines starting with # skipped)"
read_rationals(f) = [Rational{BigInt}(eval(Meta.parse(strip(l)))) for l in eachline(f) if !(startswith(l, "#") || isempty(strip(l)))]
modp(q::Rational{BigInt}) = Fp(mod(numerator(q), PRIME)) / Fp(mod(denominator(q), PRIME))

"T (mod PRIME) with O_pv = O_newp T on the rank points: the old pivots in terms of the new ones"
function pivot_change(name::String, rankdir::String)
    legs, cs, piv, _ = SYS6[name]; reps = all_reps6(name); pv = piv()
    good = [pattern_monomial(legs, cs.eps, p) !== nothing for p in reps]
    rows = rank_rows6(rankdir); gp = [p for p in pv if good[p]]; ord = vcat(gp, [o for o in findall(good) if !(o in gp)])
    M = Fp[Fp(rows[i][o]) for i in eachindex(rows), o in ord]; r, pc = Contact.rank_modp!(copy(M)); r == length(pv) || error("rank $r")
    newp = ord[pc]; n = length(newp)
    A = hcat(Fp[Fp(rows[i][o]) for i in eachindex(rows), o in newp], Fp[Fp(rows[i][o]) for i in eachindex(rows), o in pv])
    R, pcs = rref_modp(A); pcs[1:n] == 1:n || error("new pivots not independent")
    all(iszero, R[n+1:end, :]) || error("old pivots not in the span of the new ones")
    return newp, R[1:n, n+1:end]
end

"""
the orbits that T involves (old pivots and new pivots, `pivot_change` at PRIME) as an orbit file for `ranks.jl --orbits`:
verbatim lines of the class's orbit file, so the signs of the orbit sums agree; the header lists their indices
"""
function subset_orbits(name::String, rankdir::String, out::String)
    legs, cs, piv, _ = SYS6[name]; pv = piv(); newp, _ = pivot_change(name, rankdir); idx = sort(union(pv, newp))
    f = joinpath(@__DIR__, "../contact/orbits", "$(legs)_nd$(cs.nd)$(cs.eps ? "_eps" : "").txt")
    lines = [l for l in eachline(f) if !startswith(l, "#")]
    open(out, "w") do io
        println(io, "# $(basename(f)): the $(length(idx)) orbits of covrat6.jl for $name (old and new pivots), verbatim lines")
        println(io, "# newp ", join(newp, " ")); println(io, "# index ", join(idx, " "))
        foreach(i -> println(io, lines[i]), idx)
    end
    println("written: $out ($(length(idx)) orbits, $(length(newp)) new pivots, $(count(in(Set(pv)), newp)) of them old)")
end

"T mod PRIME from rank rows on the subset orbits of `subfile` (ranks.jl --orbits blocks in `rowsdir`), the new pivots fixed"
function pivot_change_sub(name::String, subfile::String, rowsdir::String)
    pv = SYS6[name][3](); hdr = Dict(split(l)[2] => parse.(Int, split(l)[3:end]) for l in eachline(subfile) if startswith(l, "# newp") || startswith(l, "# index"))
    newp, idx = hdr["newp"], hdr["index"]; pos = Dict(o => j for (j, o) in enumerate(idx)); n = length(newp)
    rows = rank_rows6(rowsdir); all(r -> length(r) == length(idx), rows) || error("rows of $rowsdir are not on the $(length(idx)) subset orbits")
    A = hcat(Fp[Fp(r[pos[o]]) for r in rows, o in newp], Fp[Fp(r[pos[o]]) for r in rows, o in pv])
    R, pcs = rref_modp(A); pcs[1:n] == 1:n || error("new pivots not independent on these rows")
    all(iszero, R[n+1:end, :]) || error("old pivots not in the span of the new ones")
    return newp, R[1:n, n+1:end]
end

"store T mod PRIME (one row of T per line)"
save_t(f, T) = open(f, "w") do io; println(io, "# T prime $PRIME $(size(T, 1)) x $(size(T, 2))"); for i in 1:size(T, 1); println(io, join((x.v for x in T[i, :]), " ")); end; end
function read_t(f)
    ls = readlines(f); p = parse(BigInt, split(ls[1])[4])
    return p, permutedims(reduce(hcat, [parse.(BigInt, split(l)) for l in ls[2:end] if !isempty(l)]))
end

"""
T as rationals: from PRIME alone (rational_reconstruct), or with T mod a second prime (`tfile`, from pivot_change_sub at
that prime) by Chinese remaindering and reconstruct() of crt6.jl; a third prime checks the operator (check_rat)
"""
function rational_t(Tp::Matrix{Fp}, tfile::String)
    if tfile == ""
        T = map(rational_reconstruct, Tp); any(isnothing, T) && error("T does not reconstruct at one prime: $(count(isnothing, T)) entries (use --t2)")
        return Rational{BigInt}.(T)
    end
    p2, T2 = read_t(tfile); size(T2) == size(Tp) || error("T at $p2 has size $(size(T2))")
    a, M = crt([big(PRIME), p2], [vec(BigInt.(getfield.(Tp, :v))), vec(T2)])
    x, n1, L = reconstruct(a, M); any(isnothing, x) && error("T does not reconstruct from two primes: $(count(isnothing, x)) entries")
    @printf("T from %d and %d: %d entries, %d directly, common denominator of the rest %d\n", PRIME, p2, length(x), n1, L)
    return reshape(Rational{BigInt}.(x), size(Tp))
end

function covrat6(name::String, solfile::String, rankdir::String; tfile::String = "")
    legs, cs, piv, _ = SYS6[name]; NPT[] = 6; grp = Contact.group_of(cs); reps = all_reps6(name); t0 = time()
    c = read_rationals(solfile); length(c) == length(piv()) || error("$(length(c)) rationals for $(length(piv())) pivots")
    newp, Tp = pivot_change(name, rankdir)
    T = rational_t(Tp, tfile); Tq = T; x = Tq * c
    mons = [pattern_monomial(legs, cs.eps, reps[o]) for o in newp]
    rat = Vector{Vector{Fp}}()
    for s in 1:2
        pt = make_point8(MersenneTwister(9100 + s), legs); st = classical(pt); ev = known_evaluator(pt, st)
        m = Fp[ev([(one(Fp), mm)]) for mm in mons]; pd = cs.eps ? pointdata_eps(pt) : pointdata(pt)
        o = Fp[Contact.orbit_sum(reps[q], pd, grp) for q in newp]
        push!(rat, [iszero(o[j]) ? zero(Fp) : m[j] / o[j] for j in eachindex(newp)])
    end
    any(iszero, rat[1]) && error("an orbit sum vanishes at the first point")
    rat[1] == rat[2] || error("ratios differ between the points for $(count(rat[1] .!= rat[2])) patterns")
    r = map(rational_reconstruct, rat[1]); any(isnothing, r) && error("ratios do not reconstruct")
    d = x ./ Rational{BigInt}.(r)
    @printf("%s: %d new pivots (%d old kept), T reconstructs (%d non-trivial columns), ratios %s; coefficients: largest numerator %d, common denominator %d  (%.0f s)\n",
            name, length(newp), count(in(Set(piv())), newp), count(j -> count(!iszero, T[:, j]) > 1, 1:size(T, 2)), join(sort(unique(r)), " "),
            maximum(abs.(numerator.(d))), lcm(denominator.(d)), time() - t0)
    open(joinpath(@__DIR__, "basis_$(name)_rat.txt"), "w") do io
        println(io, "# $(length(newp)) covariant monomials of $legs with exact rational coefficients (covrat6.jl): the rational solution $(basename(solfile)) ",
                "(crt6.jl), with BASIS_g053=basis_g053.txt; the same operator at every prime")
        println(io, "# coefficient  monomial")
        for j in eachindex(newp); println(io, rpad(string(numerator(d[j]), "//", denominator(d[j])), 24), " ", join(mons[j], " ")); end
    end
    println("written: basis_$(name)_rat.txt")
end

"at a fresh generic point: the stored rational operator against the orbit form of the rational solution, mod PRIME"
function check_rat(name::String, solfile::String; seed::Int = 9301)
    legs, cs, piv, _ = SYS6[name]; NPT[] = 6; grp = Contact.group_of(cs); reps = all_reps6(name)
    c = modp.(read_rationals(solfile)); ops = cov_operator_file("basis_$(name)_rat.txt")
    pt = make_point8(MersenneTwister(seed), legs); st = classical(pt); ev = known_evaluator(pt, st)
    pd = cs.eps ? pointdata_eps(pt) : pointdata(pt)
    lhs = ev(ops); rhs = sum(c[j] * Contact.orbit_sum(reps[p], pd, grp) for (j, p) in enumerate(piv()))
    ops2 = copy(ops); ops2[1] = (ops2[1][1] + one(Fp), ops2[1][2])
    ok = lhs == rhs && !iszero(rhs); ctl = ev(ops2) != rhs
    @printf("%s at prime %d, point seed %d: covariant operator = orbit form: %s (value %d); control (first coefficient + 1) differs: %s\n",
            name, PRIME, seed, ok, lhs.v, ctl)
    return ok && ctl
end

"the operator of a basis file (rational or p<prime>: coefficients) as cov_operator reads it"
function cov_operator_file(file::String)
    old = get(ENV, "BASIS_x", nothing); ENV["BASIS_x"] = file
    try; return cov_operator("x"); finally; old === nothing ? delete!(ENV, "BASIS_x") : (ENV["BASIS_x"] = old); end
end

if abspath(PROGRAM_FILE) == @__FILE__
    name = ARGS[1]; sarg(a, d) = (i = findfirst(==(a), ARGS); i === nothing ? d : ARGS[i+1])
    get(ENV, "BASIS_g053", "basis_g053.txt") == "basis_g053.txt" || error("covrat6.jl: the rational set needs BASIS_g053=basis_g053.txt")
    sol = sarg("--sol", ""); legs = SYS6[name][1]; rankdir = sarg("--ranks", joinpath(@__DIR__, "../output/ranks6/$legs"))
    if "--subset" in ARGS
        subset_orbits(name, rankdir, sarg("--subset", ""))
    elseif "--tmod" in ARGS
        _, T = pivot_change_sub(name, sarg("--sub", ""), sarg("--tmod", "")); save_t(sarg("--save-t", ""), T)
        println("T mod $PRIME: $(size(T, 1)) x $(size(T, 2)), written to $(sarg("--save-t", ""))")
    else
        "--check-only" in ARGS || covrat6(name, sol, rankdir; tfile = sarg("--t2", ""))
        check_rat(name, sol; seed = parse(Int, sarg("--seed", "9301"))) || exit(1)
    end
end
