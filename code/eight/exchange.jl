# exchange.jl -- the action as monomial files (--action), and small integer kinematic points with the exact amplitude
# value of every operator of the action at them (--points, --values, --rational).  Plain text throughout.
#   point  : n legs, kinds h (graviton) / C (three-form); momenta k_i (lower, all incoming, sum zero, null) in exact
#            rationals with only the first dk components non-zero; polarization vectors (lower): two per graviton,
#            e = e1 e2 + e2 e1 (e1.e2 = 0, k.e1 = k.e2 = 0), three per three-form, c = u1 ^ u2 ^ u3 (six terms, no 1/6).
#   values : at each point, M_tree (Sugra.amplitude), the value of every operator of our eight-derivative action with unit
#            coefficient (multilinear part of int sqrt(-g) O, or int O for an epsilon monomial, on the classical solution,
#            Eight.jl), and the total A8 = sum of coefficient x value.  Computed mod PRIME; rationals by --rational.
#   julia exchange.jl --points DIR [--n 4,5,6]          write DIR/points/<kinds>_d<dk>.txt
#   CONTACT_PRIME=p julia exchange.jl --values DIR [--n 4,5,6] [--only NAME]   DIR/residues/p<p>/<point>.txt
#   julia exchange.jl --rational DIR                    CRT over all primes but the last, reconstruct, verify at the last
#   julia exchange.jl --action DIR                      DIR/action/<op>.txt: every operator as (coefficient, monomial) at PRIME
# The six-field operators are the rational ones that system7.jl loads: basis_g053.txt, basis_g062_rat.txt, basis_g151_rat.txt.
ENV["EVAL8"] = get(ENV, "EVAL8", "packed")
isdefined(Main, :KNOWN7_NAMES) || include(joinpath(@__DIR__, "system7.jl"))
isdefined(Main, :ratrec) || include(joinpath(@__DIR__, "crt6.jl"))
using Printf, Random

const XCONTENTS = Dict(4 => ["hhhh", "hhCC", "hCCC", "CCCC"],
                       5 => ["hhhhh", "hhhhC", "hhhhB", "hhhCC", "hhCCC", "hCCCC", "CCCCC"],
                       6 => ["hhCCCC", "hCCCCC", "CCCCCC"],
                       7 => ["hCCCCCC", "CCCCCCC"])
xdks(n) = n == 7 ? [11, 10, 4, 3] : [11, 10]
const XOPS = vcat(KNOWN7_NAMES)            # the action through six fields, in the order of system7.jl

qdot(a, b) = -a[1] * b[1] + sum(a[i] * b[i] for i in 2:length(a))
qstr(x::Rational{BigInt}) = denominator(x) == 1 ? string(numerator(x)) : string(numerator(x), "/", denominator(x))
qparse(s::AbstractString) = (p = split(replace(s, "//" => "/"), "/"); length(p) == 1 ? parse(BigInt, p[1]) // big(1) : parse(BigInt, p[1]) // parse(BigInt, p[2]))
toFp(x::Rational{BigInt}) = (d = mod(denominator(x), PRIME); iszero(d) && error("denominator divisible by $PRIME");
                             Fp(Int(mod(numerator(x), PRIME))) / Fp(Int(d)))
seed_of(kinds, dk) = 7919 * dk + sum(i * (c == 'h' ? 1 : 2) * 31^i for (i, c) in enumerate(kinds)) % 1_000_003

"integer null vector, non-zero only in the first dk components: (-E, u) with |u|^2 = E^2, small entries"
function int_null(rng, dk::Int)
    R = dk <= 4 ? 5 : 2
    while true
        u = rand(rng, -R:R, dk - 1); s2 = sum(abs2, u); E = isqrt(s2)
        (s2 > 0 && E * E == s2) && return big.(vcat(rand(rng, Bool) ? -E : E, u, zeros(Int, 11 - dk)))
    end
end
prim(v) = (g = foldl(gcd, v); iszero(g) ? v : v .÷ g)
hsize(v) = maximum(abs, v)

"""
small integer point.  Momenta: n - 2 small integer null vectors, the last two (-K - a r, a r) with r a small integer null
vector and a = -K^2 / (2 K.r) an integer (searched), no vanishing invariant of 2..n-2 legs; of 400 such sets the one with
the smallest product of |s_P| (the denominator of the amplitude).  Polarizations made transverse by integer projection
v -> (q.k) v - (v.k) q, e2 -> (e1.e1) e2 - (e2.e1) e1, each divided by its gcd; of 300 draws the smallest.
"""
function xpoint(kinds::String, dk::Int)
    rng = MersenneTwister(seed_of(kinds, dk)); n = length(kinds)
    best = nothing; bcost = Inf; found = 0
    while found < 400
        ks = [int_null(rng, dk) for _ in 1:n-2]; K = sum(ks); r = int_null(rng, dk)
        Kr = qdot(K, r); K2 = qdot(K, K); (iszero(Kr) || iszero(K2)) && continue
        a = -K2 // (2 * Kr); denominator(a) == 1 || continue
        ks = vcat(ks, [-K .- numerator(a) .* r, numerator(a) .* r])
        cost = 0.0; ok = true
        for P in 1:(1 << n) - 2
            m = count_ones(P); (m < 2 || m > n - 2 || 2m > n + (P & 1)) && continue     # each channel once (P or its complement)
            kp = sum(ks[i] for i in 1:n if (P >> (i - 1)) & 1 == 1); sp = qdot(kp, kp)
            iszero(sp) && (ok = false; break); cost += log(abs(Float64(sp)))
        end
        ok || continue
        found += 1; cost < bcost && (best = ks; bcost = cost)
    end
    ks = best
    ri() = big.(rand(rng, -1:1, 11))
    function trv(k)
        q = ri(); while iszero(qdot(q, k)); q = ri(); end
        v = ri(); v = prim(qdot(q, k) .* v .- qdot(v, k) .* q)
        return v
    end
    pick(f) = (c = [f() for _ in 1:300]; c = filter(v -> !all(iszero, v), c); c[argmin(hsize.(c))])
    pols = Vector{Vector{BigInt}}[]
    for i in 1:n
        k = ks[i]
        if kinds[i] == 'h'
            e1 = pick(() -> (v = trv(k); iszero(qdot(v, v)) ? zero(v) : v))
            e2 = pick(() -> (v = trv(k); prim(qdot(e1, e1) .* v .- qdot(v, e1) .* e1)))
            push!(pols, [e1, e2])
        elseif kinds[i] == 'B'                     # B-field C_{mn 10} = u1 ^ u2 ^ y: u1, u2 without a 10-component, u3 = y
            dk <= 10 || error("a B leg needs k_10 = 0")
            z10(v) = (w = copy(v); w[11] = 0; w)
            u1 = pick(() -> z10(trv(k))); u2 = pick(() -> z10(trv(k))); y = zeros(BigInt, 11); y[11] = 1
            push!(pols, [u1, u2, y])
        else
            u1 = pick(() -> trv(k)); u2 = pick(() -> trv(k)); u3 = pick(() -> trv(k))
            push!(pols, [u1, u2, u3])
        end
    end
    for i in 1:n, v in pols[i]; iszero(qdot(v, ks[i])) || error("not transverse"); end
    for i in 1:n; kinds[i] == 'h' && (iszero(qdot(pols[i][1], pols[i][2])) || error("e1.e2 != 0")); end
    all(iszero, sum(ks)) || error("momenta do not sum to zero"); all(iszero(qdot(k, k)) for k in ks) || error("not null")
    return [Rational{BigInt}.(k) for k in ks], [[Rational{BigInt}.(v) for v in vs] for vs in pols]
end

function write_xpoint(dir::String, kinds::String, dk::Int)
    ks, pols = xpoint(kinds, dk); name = "$(kinds)_d$(dk)"; mkpath(joinpath(dir, "points"))
    open(joinpath(dir, "points", name * ".txt"), "w") do io
        println(io, "# point $name: $(length(kinds)) legs $kinds, momenta in the first $dk components (seed $(seed_of(kinds, dk)), exchange.jl)")
        println(io, "# lower indices mu = 0..10, eta = diag(-1,+1,...,+1), all momenta incoming; h: e_{mn} = e1_m e2_n + e2_m e1_n;")
        println(io, "# C: c_{mnr} = sum over permutations s of (u1,u2,u3) of sign(s) s1_m s2_n s3_r (six terms, no 1/6)")
        for (i, c) in enumerate(kinds)
            println(io, "leg $i ", c == 'B' ? "C" : c, c == 'B' ? "   (B-field: u3 along the eleventh direction)" : "")
            println(io, "k  ", join(qstr.(ks[i]), " "))
            for (j, v) in enumerate(pols[i]); println(io, (c == 'h' ? "e$j " : "u$j "), join(qstr.(v), " ")); end
        end
    end
    return name
end

function read_xpoint(f::String)
    kinds = Char[]; ks = Vector{Vector{Rational{BigInt}}}(); pols = Vector{Vector{Vector{Rational{BigInt}}}}()
    for l in eachline(f)
        (startswith(l, "#") || isempty(strip(l))) && continue
        w = split(l)
        if w[1] == "leg"; push!(kinds, w[3][1]); push!(pols, Vector{Rational{BigInt}}[])
        elseif w[1] == "k"; push!(ks, qparse.(w[2:end]))
        else; push!(pols[end], qparse.(w[2:end])); end
    end
    return String(kinds), ks, pols
end

const XVERBOSE = get(ENV, "XVERBOSE", "0") == "1"
"""
can the operator contribute on these legs?  every G, D or C factor takes at least one three-form leg, every R factor a
graviton leg or two three-form legs (the metric current sourced by a pair); necessary, not sufficient (checked on the
first monomial: all monomials of an operator have the same factors)
"""
function reachable(mons, kinds)
    f = [m[1] for m in mons[1][2] if m[1] != 'E']; g = count(in(('G', 'D', 'C')), f); r = count(==('R'), f)
    c = count(==('C'), kinds); h = length(kinds) - c
    return length(f) <= length(kinds) && g <= c && r <= h + (c - g) ÷ 2
end

const XCLASS7 = Dict("hCCCCCC" => "g160", "CCCCCCC" => "g071")
"the pivot monomials of a seven-field class, in the order of its solution (basis_<cls>_rat.txt of covariant7.jl; coefficients ignored)"
class7_monomials(cls) = [String.(split(l)[2:end]) for l in readlines(joinpath(@__DIR__, "basis_$(cls)_rat.txt")) if !(startswith(l, "#") || isempty(strip(l)))]

"the contact amplitudes of the pivot orbits of a seven-field class at a point (the basis of the solution of system7.jl)"
function class7_orbits(cls, pt)
    legs, cs, piv, _ = SYS6[cls]; grp = Contact.group_of(cs)
    reps = [sys_parse_pattern(l) for l in eachline(joinpath(@__DIR__, "../contact/orbits", "$(legs)_nd$(cs.nd)$(cs.eps ? "_eps" : "").txt")) if !startswith(l, "#")][piv()]
    pd = cs.eps ? pointdata_eps(pt) : pointdata(pt)
    oc = ORBIT_COLS[](cls, pd, reps, grp)
    return oc === nothing ? Fp[Contact.orbit_sum(p, pd, grp) for p in reps] : oc
end

"values mod PRIME at one point: (label, residue) for M_tree, every operator, and A8"
function xvalues(f::String)
    kinds, ks, pols = read_xpoint(f); n = length(kinds); NPT[] = n; t0 = time()
    ksF = [toFp.(k) for k in ks]; pt = point_from(kinds, ksF, [[toFp.(v) for v in vs] for vs in pols])
    mt = Sugra.amplitude(pt.ks, pt.es, pt.cs)[1]
    st = classical(pt); ev = known_evaluator(pt, st)
    out = Tuple{String,Fp}[("M_tree", mt)]; tot = zero(Fp)
    for name in XOPS
        fn, w = KNOWN6[name]; mons = fn(); t1 = time()
        v = reachable(mons, kinds) ? ev(mons) : zero(Fp)
        XVERBOSE && @printf("   %-12s %8.1f s  %s\n", name, time() - t1, iszero(v) ? "0" : "non-zero")
        push!(out, (name, v)); tot += fr(w) * v
    end
    if n == 7                                 # the seven-field class (contact only): pivot orbit sums, or monomials with X7MONO=1
        cls = XCLASS7[kinds]; t1 = time()
        if get(ENV, "X7MONO", "0") == "1"     # each pivot monomial with unit coefficient (slow: one evaluator call each)
            for (j, m) in enumerate(class7_monomials(cls)); push!(out, ("$(cls)_$j", ev([(one(Fp), m)]))); end
        else                                  # the pivot orbit sums (FastVal or Contact.orbit_sum): the solution's own basis
            for (j, o) in enumerate(class7_orbits(cls, pt)); push!(out, ("$(cls)_$j", o)); end
        end
        XVERBOSE && @printf("   %-12s %8.1f s\n", cls * " contact", time() - t1)
        push!(out, ("A8_through6", tot))      # A8 = A8_through6 + sum_j c_j <cls>_j, assembled by --rational from coef_<cls>.txt
    else
        push!(out, ("A8", tot))
    end
    if kinds in ("hhhh", "hCCC")             # self-tests: <t8t8R^4> (hhhh), <Lodd> (hCCC) = -192 stu M_tree; control -191
        s = qdot(ksF[1] .+ ksF[2], ksF[1] .+ ksF[2]); t = qdot(ksF[1] .+ ksF[4], ksF[1] .+ ksF[4]); u = qdot(ksF[1] .+ ksF[3], ksF[1] .+ ksF[3])
        op = kinds == "hhhh" ? "t8t8R^4" : "Lodd"; v = out[findfirst(x -> x[1] == op, out)][2]
        @printf("   self-test %s: <%s> = -192 stu M_tree: %s; control -191: %s\n", basename(f), op, v == Fp(-192) * s * t * u * mt, v != Fp(-191) * s * t * u * mt)
    end
    @printf("%s at %d: A8 = %d  (%.0f s)\n", basename(f), PRIME, tot.v, time() - t0); flush(stdout)
    return out
end

function run_values(dir::String, ns, only::String)
    od = joinpath(dir, "residues", "p$(PRIME)"); mkpath(od)
    for f in sort(readdir(joinpath(dir, "points")))
        name = replace(f, ".txt" => ""); kinds = split(name, "_")[1]
        (length(kinds) in ns && (only == "" || only == name)) || continue
        vals = xvalues(joinpath(dir, "points", f))
        open(joinpath(od, f), "w") do io
            println(io, "# $name prime $PRIME"); foreach(((l, v),) -> println(io, replace(l, " " => "_"), " ", v.v), vals)
        end
    end
end

"rationals from the residue files of all primes: CRT over all but the last prime, reconstruct, verify at the last"
function run_rational(dir::String)
    rd = joinpath(dir, "residues"); pdirs = sort(readdir(rd)); vd = joinpath(dir, "values"); mkpath(vd)
    names = sort(unique(vcat([readdir(joinpath(rd, p)) for p in pdirs]...))); bad = 0
    for f in names
        have = [p for p in pdirs if isfile(joinpath(rd, p, f))]
        length(have) >= 2 || (println("$f: residues at $(length(have)) prime(s) only"); bad += 1; continue)
        rows = [[split(l) for l in readlines(joinpath(rd, p, f)) if !startswith(l, "#")] for p in have]
        lab(r) = [join(w[1:end-1], "_") for w in r]; labels = lab(rows[1]); all(lab(r) == labels for r in rows) || error("$f: labels differ between primes")
        ps = [parse(BigInt, p[2:end]) for p in have]; xs = [[parse(BigInt, w[end]) for w in r] for r in rows]
        k7 = split(f, "_")[1]
        if haskey(XCLASS7, k7)                 # seven fields: A8 from the class coefficients, if they are given
            cls = XCLASS7[k7]; cf = joinpath(dir, "coef_$(cls).txt")
            if isfile(cf)
                c = [qparse(strip(l)) for l in readlines(cf) if !(startswith(l, "#") || isempty(strip(l)))]
                jj = [findfirst(==("$(cls)_$j"), labels) for j in eachindex(c)]; any(isnothing, jj) && error("$f: monomial count differs from $cf")
                i0 = findfirst(==("A8_through6"), labels)
                for (q, p) in enumerate(ps)
                    a8 = xs[q][i0] + sum(mod(numerator(c[j]) * invmod(denominator(c[j]), p), p) * xs[q][jj[j]] for j in eachindex(c))
                    push!(xs[q], mod(a8, p))
                end
                push!(labels, "A8")
            end
        end
        a, M = crt(ps[1:end-1], xs[1:end-1]); x, _, _ = reconstruct(a, M; margin = 12)
        ok = all(!isnothing, x) && agree_mod(x, ps[end], xs[end])
        @printf("%-22s primes %d (+1 check): %s\n", f, length(ps) - 1, ok ? "reconstructed, verified" : "NOT reconstructed: more primes")
        ok || (bad += 1; continue)
        open(joinpath(vd, f), "w") do io
            println(io, "# ", replace(f, ".txt" => ""), ": exact values (exchange.jl; reconstructed from primes ", join(ps[1:end-1], ", "),
                    ", verified at ", ps[end], ")")
            println(io, "# M_tree, every operator with unit coefficient, A8 = sum of (coefficient in our action) x value")
            for (l, v) in zip(labels, x); println(io, rpad(l, 14), qstr(v)); end
        end
    end
    println(bad == 0 ? "all points exact" : "$bad point(s) need more primes")
    return bad
end

"every operator of the action through six fields as (coefficient, monomial); coefficients reconstructed from PRIME"
function run_action(dir::String)
    od = joinpath(dir, "action_p$(PRIME)"); mkpath(od)
    open(joinpath(od, "weights.txt"), "w") do io
        println(io, "# operator  weight in our action  (A8 = sum of weight x value)")
        for name in XOPS; println(io, rpad(replace(name, " " => "_"), 14), qstr(Rational{BigInt}(KNOWN6[name][2]))); end
    end
    fname = Dict("t8t8R^4" => "t8t8R4", "E" => "E", "C trR^4" => "C_trR4", "C (trR^2)^2" => "C_trR2sq")
    for name in XOPS
        if name in ("g231", "g142", "g053", "g240", "g151", "g062")              # basis files: copied as they are
            cp(joinpath(@__DIR__, get(ENV, "BASIS_$name", "basis_$name.txt")), joinpath(od, name * ".txt"); force = true); continue
        end
        mons = KNOWN6[name][1](); B = big(isqrt(PRIME ÷ 2))
        open(joinpath(od, get(fname, name, name) * ".txt"), "w") do io
            println(io, "# $name: $(length(mons)) monomials; coefficient (unit operator), monomial")
            for (c, m) in mons
                r = ratrec(big(c.v), big(PRIME), B, B); r === nothing && error("$name: coefficient does not reconstruct")
                println(io, rpad(qstr(r), 22), " ", join(m, " "))
            end
        end
    end
    println("written: $od")
end

if abspath(PROGRAM_FILE) == @__FILE__
    sarg(a, d) = (i = findfirst(==(a), ARGS); i === nothing ? d : ARGS[i+1])
    ns = parse.(Int, split(sarg("--n", "4,5,6"), ","))
    if "--points" in ARGS
        dir = sarg("--points", ""); for n in ns, k in XCONTENTS[n], dk in xdks(n); ('B' in k && dk > 10) && continue; println(write_xpoint(dir, k, dk)); end
    elseif "--values" in ARGS
        run_values(sarg("--values", ""), ns, sarg("--only", ""))
    elseif "--rational" in ARGS
        run_rational(sarg("--rational", "")) == 0 || exit(1)
    elseif "--action" in ARGS
        run_action(sarg("--action", ""))
    end
end
