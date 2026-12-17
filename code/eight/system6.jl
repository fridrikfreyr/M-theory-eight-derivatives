# system6.jl -- the linear system of an n-field class at any multiplicity (written for six points, checked at five).
# The amplitude of the known action (four-field terms, the Chern-Simons term and the covariant five-field operators, all
# with their coefficients, on the classical solution by the graded evaluator nilpotent.jl) plus the unknown contact
# amplitudes of the class (its independent orbits) must lie in the closed space of ../susy/closed6.jl, stored per
# kinematic point by six_r4.jl.  States of the ten-dimensional slice:
#   'n' s       gravitons (eps, eps) on the h legs, B-fields C_{mn 11} = a ^ b on the C legs (rows: (a, b) - (b, a) per B leg)
#   'Q' 1000g+t as 'R' with four Ramond-Ramond legs (4096 + 4096 spinor products; Grassmann sign +1)
#   'R' 1000g+t configuration g: two of the C legs carry pure Ramond-Ramond three-forms u1 ^ u2 ^ u3, the other C legs
#               B-fields; the closed space is evaluated once per configuration on the 64 + 64 spinor products of the two
#               legs (rr_basis of g2r3.jl), and target t is the combination rr_target (as system5.jl, run_system5_rr)
# Per point the space is eliminated (left kernel of its rows); the conditions of all points determine the contact
# coefficients.  Rows and amplitudes are separate tasks; a state is fixed by (class, point, kind, index).
#   julia system6.jl <class> --rows P --kind n|R|Q --from A --to B [--targets T] [--out DIR]   rows (R, Q: configurations A..B)
#   julia system6.jl <class> --amp P --kind n|R|Q --from A --to B [--targets T] [--tfrom T0] [--out DIR]
#                                                                         amplitudes (R: targets T0..T of each configuration)
#   julia system6.jl <class> --merge [--out DIR]                                             solve from all points in DIR
# The stored spaces are read from DIR (six_r4.jl --space P --out DIR, with --n 5 at five points).
isdefined(Main, :merge_six) || include(joinpath(@__DIR__, "six_r4.jl"))
isdefined(Main, :SYSTEMS) || include(joinpath(@__DIR__, "system5.jl"))
isdefined(Main, :class_pivots) || include(joinpath(@__DIR__, "inputs.jl"))
isdefined(Main, :amplitude_pk) || include(joinpath(@__DIR__, "packed.jl"))

"""
evaluator of the known operators: "nil" (nilpotent.jl, dense graded tensors; the default) or "packed" (packed.jl, packed
and sparse; join orders from orders_n<n>.txt when that file exists).  Set by the environment variable EVAL8.
"""
const EVALUATOR = Ref(get(ENV, "EVAL8", "nil"))
const ORDERS_LOADED = Ref(0)
function known_evaluator(pt, st)
    if EVALUATOR[] == "packed"
        n = length(pt.ks); f = joinpath(@__DIR__, "orders_n$(n).txt")
        ORDERS_LOADED[] != n && isfile(f) && (empty!(PK_ORDERS); load_orders(f); ORDERS_LOADED[] = n)
        pf = packed_factors(pt, st)
        return m -> amplitude_pk(pt, st, m; pf = pf)
    end
    EVALUATOR[] == "nil" || error("EVAL8 must be nil or packed")
    nf = nil_factors(pt, st)
    return m -> amplitude_nil(pt, st, m; nf = nf)
end

"""
covariant operator of a five-field class from basis_<name>.txt: coefficients rational, or mod PRIME as p<prime>:<value>.
The environment variable BASIS_<name> names another file in this directory (e.g. BASIS_x=basis_g062_rat.txt for a
file read under another name); system7.jl fixes the files of the rational set.
"""
function cov_operator(name::String)
    file = get(ENV, "BASIS_$name", "basis_$name.txt")
    lines = [split(l) for l in readlines(joinpath(@__DIR__, file)) if !(startswith(l, "#") || isempty(strip(l)))]
    coef(t) = startswith(t, "p") ? (q = split(t[2:end], ":"); parse(Int, q[1]) == PRIME || error("basis_$name: coefficient mod another prime ($t)");
                                    Fp(parse(Int, q[2]))) : fr(Rational{Int}(eval(Meta.parse(t))))
    return [(coef(l[1]), String.(l[2:end])) for l in lines if !iszero(coef(l[1]))]
end

"""
the known action: (name, monomials, coefficient).  t8t8R^4 + E/4 - 4 C[trR^4 - (trR^2)^2/4] + 16 B_(3.2) + 8/3 B_(3.3)
+ L_odd + G^2R^3 + the covariant five-field operators (E with its Ricci terms throughout)
"""
const KNOWN6 = Dict{String,Tuple{Function,Rational{Int}}}(
    "t8t8R^4" => (() -> t8t8_monomials(), 1 // 1), "E" => (() -> [(Fp(c), f) for (c, f) in EULER_FULL], 1 // 4),
    "C trR^4" => (() -> X8_TR4, -4 // 1), "C (trR^2)^2" => (() -> X8_TR22, 1 // 1),
    "B32" => (() -> B32_OP, 16 // 1), "B33" => (() -> [(Fp(c), PPS_DF4[i]) for (i, c) in PPS_33], 8 // 3),
    "Lodd" => (() -> L_ODD, 1 // 1), "G2R3" => (() -> G2R3_COV, 1 // 1),
    "g231" => (() -> cov_operator("g231"), 1 // 1), "g142" => (() -> cov_operator("g142"), 1 // 1), "g053" => (() -> cov_operator("g053"), 1 // 1))

"""
class => (legs, contact class, independent orbits (indices into the orbit representatives), number of orbits (both
functions: the pivot file of inputs.jl is read when needed), known operators).  The five-point entries g231 and g053 run
the whole chain against system5.jl (solution5 of inputs.jl); g053 (CCCCC)
also takes Ramond-Ramond states on four legs ('Q'), a test of their Grassmann sign.  Six fields:
G^4R^2 (hhCCCC) needs every known operator but (0,5,3); (0,6,2) (CCCCCC) every one but G^2R^3 and (2,3,1), which have
too few three-forms (they are listed anyway where cheap: the evaluator returns zero).
(1,5,1) (hCCCCC, parity odd: NS states carry five B-fields) lists every known operator; which are non-zero is measured.
"""
const SYS6 = Dict(
    "g231" => ("hhCCC", Contact.ClassSpec("hhCCC", 1, true), () -> class_pivots("hhCCC"), () -> class_norbits("hhCCC"),
               ["t8t8R^4", "E", "C trR^4", "C (trR^2)^2", "B32", "B33", "Lodd", "G2R3"]),
    "g053" => ("CCCCC", Contact.ClassSpec("CCCCC", 3, true), () -> class_pivots("CCCCC"), () -> class_norbits("CCCCC"), ["B32", "B33", "Lodd"]),
    "g240" => ("hhCCCC", Contact.ClassSpec("hhCCCC", 0, false), () -> class_pivots("hhCCCC"), () -> class_norbits("hhCCCC"),
               ["t8t8R^4", "E", "C trR^4", "C (trR^2)^2", "B32", "B33", "Lodd", "G2R3", "g231", "g142"]),
    "g062" => ("CCCCCC", Contact.ClassSpec("CCCCCC", 2, false), () -> class_pivots("CCCCCC"), () -> class_norbits("CCCCCC"),
               ["t8t8R^4", "E", "C trR^4", "C (trR^2)^2", "B32", "B33", "Lodd", "g142", "g053"]),
    "g151" => ("hCCCCC", Contact.ClassSpec("hCCCCC", 1, true), () -> class_pivots("hCCCCC"), () -> class_norbits("hCCCCC"),
               ["t8t8R^4", "E", "C trR^4", "C (trR^2)^2", "B32", "B33", "Lodd", "G2R3", "g231", "g142", "g053"]))

sysstem(dir, name, P) = joinpath(dir, "sys6_$(name)_n$(NPT[])_p$(PRIME)_P$(P)")

"orbit representative from a line of ../contact/orbits/<class>.txt (as parse_pattern of ../contact/ranks.jl)"
function sys_parse_pattern(l::AbstractString)
    q = [parse.(Int, split(x)[2:end]) for x in split(l, ";")]
    Contact.Pattern([(q[1][i], q[1][i+1]) for i in 1:2:length(q[1])], [(q[2][i], q[2][i+1]) for i in 1:2:length(q[2])],
                    [(q[3][i], q[3][i+1], q[3][i+2]) for i in 1:3:length(q[3])])
end

"the orbit representatives of the class (from the stored orbit file if there is one), those of the independent orbits, and the symmetry group"
function sys_orbits(name::String)
    legs, c, piv, norb, _ = SYS6[name]; grp = Contact.group_of(c)
    f = joinpath(@__DIR__, "../contact/orbits", "$(legs)_nd$(c.nd)$(c.eps ? "_eps" : "").txt")
    reps = isfile(f) ? [sys_parse_pattern(l) for l in eachline(f) if !startswith(l, "#")] : Contact.orbit_representatives(Contact.enumerate_patterns(c), grp)
    length(reps) == norb() || error("orbit enumeration changed: $(length(reps)) orbits, expected $(norb())")
    return reps[piv()], grp
end

"NS state s of point P: null eps on every leg, (a, b) on each C leg"
function sys_state_n(name::String, P::Int, s::Int, ks)
    legs = SYS6[name][1]; rng = MersenneTwister(3_000_017 * P + 7 * s + 1); n = NPT[]
    eps = [null_pol(rng, ks[i]) for i in 1:n]; js = findall(==('C'), legs)
    return js, eps, [(trans_pol(rng, ks[j]), trans_pol(rng, ks[j])) for j in js]
end

"reference vector q of a Ramond-Ramond leg with k.q != 0, redrawn only then (it happens with momenta in few dimensions), so every configuration drawn before is unchanged"
ref_q(rng, k) = (q = rvec(rng, 10); while iszero(mdot(k, q)); q = rvec(rng, 10); end; q)

"""
Ramond-Ramond configuration g of point P: (RR legs (two of the C legs), B legs, null eps per leg, (a, b) per B leg,
reference vectors q and spinor bases of the RR legs).  For hCCCCC leg 2 always carries one RR leg.  When legs 1 and 2 are three-form legs (CCCCCC) they carry the
Ramond-Ramond pair in every configuration: the evaluator's tables depend only on legs 3..n, so the 64 spinor products
then share one table per side and ordering (rows of a configuration 2 x 16 tables instead of 2 x 1024)
"""
function sys_config_R(name::String, P::Int, g::Int, ks)
    legs = SYS6[name][1]; rng = MersenneTwister(5_000_011 * P + 7 * g + 3); n = NPT[]
    eps = [null_pol(rng, ks[i]) for i in 1:n]; cl = findall(==('C'), legs)
    j1 = rand(rng, cl); rr = sort([j1, rand(rng, setdiff(cl, j1))])
    legs[1] == legs[2] == 'C' && (rr = [1, 2])
    legs[1] != 'C' && legs[2] == 'C' && (rr = sort([2, rand(rng, setdiff(cl, [2]))]))   # hCCCCC: one RR leg on the cheap leg 2
    bl = setdiff(cl, rr)
    ab = [(trans_pol(rng, ks[j]), trans_pol(rng, ks[j])) for j in bl]
    qs = [ref_q(rng, ks[rr[q]]) for q in 1:2]; bas = [rr_basis(rng, ks[rr[q]], qs[q]) for q in 1:2]
    return rr, bl, eps, ab, qs, bas
end

"target t of configuration g: three transverse vectors per RR leg and the 8 x 8 coefficients X of each"
function sys_target_R(P::Int, g::Int, t::Int, ks, rr, qs, bas)
    rng = MersenneTwister(7_000_003 * P + 1009 * g + t)
    us = [[trans2(rng, ks[rr[q]], qs[q]) for _ in 1:3] for q in 1:2]
    return us, [rr_target(bas[q][3], us[q]) for q in 1:2]
end

"""
rows of NS states ss (sum over the orderings of each B leg, as six_r4.jl).  All orderings of a state go to the
evaluator in one call: its tables depend only on legs 3..n (one exact product with the functionals per distinct
coordinate vector of those legs, about 2 s at six points) and are cached within a call, so 2^nB orderings cost
2^(B legs among 3..n) tables per side (CCCCCC: 16, not 64)
"""
function sys_rows_n(S, name::String, P::Int, ss, ks)
    js1 = SYS6[name][1]; nB = count(==('C'), js1); V = zeros(Fp, length(ss), length(S.C))
    sgs = vec(collect(Iterators.product(ntuple(_ -> (1, -1), nB)...)))
    for (q0, s) in enumerate(ss)
        js, eps, ab = sys_state_n(name, P, s, ks); L = Any[]; R = Any[]
        for sg in sgs
            l = Any[(:b, e) for e in eps]; r = copy(l)
            for (q, j) in enumerate(js)
                x, y = sg[q] == 1 ? ab[q] : reverse(ab[q]); l[j] = (:b, x); r[j] = (:b, y)
            end
            push!(L, l); push!(R, r)
        end
        W = evaluate_closed_fast(S, L, R)
        for (o, sg) in enumerate(sgs)
            V[q0, :] .+= Fp(prod(sg; init = 1)) .* W[o, :]
        end
    end
    return V
end

"""
one copy (side :L or :R) on product states given by their physical leg states: the independent invariants of a
ClosedSpace (system7.jl adds the adapted coordinates of a ClosedSpace7); and the values sum(M .* C) of a bilinear M in
those coordinates on every basis element
"""
side_vals(S, side::Symbol, sts) = (E = side == :L ? S.EL : S.ER; n = NPT[];
    evaluate_fast(E, [[coords(E.legs[i], st[i]) for i in 1:n] for st in sts])[:, side == :L ? S.colL : S.colR])
pair_all(S, M) = Fp[sum(M .* Cc) for Cc in S.C]

"""
rows of the targets 1..nt of configuration g: per ordering of the B legs the invariants on the 64 left and 64 right
spinor products of the two RR legs, then V[t, c] = -sum (FL' kron(X1, X2) FR) .* C[c] (Grassmann sign of two RR legs)
"""
function sys_rows_R(S, name::String, P::Int, g::Int, nt::Int, ks)
    n = NPT[]; rr, bl, eps, ab, qs, bas = sys_config_R(name, P, g, ks); nB = length(bl)
    cl(E, sts) = [[coords(E.legs[i], st[i]) for i in 1:n] for st in sts]
    FLs = Matrix{Fp}[]; FRs = Matrix{Fp}[]; sgs = Fp[]
    for sg in Iterators.product(ntuple(_ -> (1, -1), nB)...)
        l = Any[(:b, e) for e in eps]; r = copy(l)
        for (q, j) in enumerate(bl)
            x, y = sg[q] == 1 ? ab[q] : reverse(ab[q]); l[j] = (:b, x); r[j] = (:b, y)
        end
        Ls = [(z = copy(l); z[rr[1]] = (:f, bas[1][1][i]); z[rr[2]] = (:f, bas[2][1][k]); z) for i in 1:8 for k in 1:8]
        Rs = [(z = copy(r); z[rr[1]] = (:f, bas[1][2][j]); z[rr[2]] = (:f, bas[2][2][m]); z) for j in 1:8 for m in 1:8]
        push!(FLs, side_vals(S, :L, Ls)); push!(FRs, side_vals(S, :R, Rs))
        push!(sgs, Fp(prod(sg; init = 1)))
    end
    V = zeros(Fp, nt, length(S.C))
    for t in 1:nt
        _, X = sys_target_R(P, g, t, ks, rr, qs, bas); K = kron(X[1], X[2])
        M = sum(sgs[o] .* (permutedims(FLs[o]) * K * FRs[o]) for o in eachindex(sgs))
        V[t, :] = -pair_all(S, M)
    end
    return V
end

"""
Ramond-Ramond configuration on four legs ('Q') g of point P: (RR legs, B legs, null eps per leg, (a, b) per B leg,
reference vectors and spinor bases of the four RR legs).  Some contact terms vanish on every state with 0, 2 or 6
Ramond-Ramond legs (8 of the 348 of CCCCCC); these see them.  When legs 1, 2 are three-form legs they are two of the
four (cheap legs of the evaluator), the other two are drawn among the remaining three-form legs.
"""
function sys_config_Q(name::String, P::Int, g::Int, ks)
    legs = SYS6[name][1]; rng = MersenneTwister(9_000_011 * P + 7 * g + 5); n = NPT[]
    eps = [null_pol(rng, ks[i]) for i in 1:n]; cl = findall(==('C'), legs)
    length(cl) >= 4 || error("sys_config_Q: fewer than four three-form legs")
    rr = legs[1] == legs[2] == 'C' ? sort(vcat([1, 2], shuffle(rng, setdiff(cl, [1, 2]))[1:2])) :
         legs[2] == 'C' ? sort(vcat([2], shuffle(rng, setdiff(cl, [2]))[1:3])) : sort(shuffle(rng, cl)[1:4])   # leg 2 is cheap
    # seven points (closed7.jl: legs 1-3 cheap, one table per state of legs 4-7): legs 2, 3 and two of legs 4-7
    n >= 7 && legs[1] != 'C' && legs[2] == legs[3] == 'C' && (rr = sort(vcat([2, 3], shuffle(rng, setdiff(cl, [2, 3]))[1:2])))
    bl = setdiff(cl, rr)
    ab = [(trans_pol(rng, ks[j]), trans_pol(rng, ks[j])) for j in bl]
    qs = [ref_q(rng, ks[rr[q]]) for q in 1:4]; bas = [rr_basis(rng, ks[rr[q]], qs[q]) for q in 1:4]
    return rr, bl, eps, ab, qs, bas
end

"target t of a four-leg configuration g: three transverse vectors per RR leg and the 8 x 8 coefficients X of each"
function sys_target_Q(P::Int, g::Int, t::Int, ks, rr, qs, bas)
    rng = MersenneTwister(11_000_003 * P + 1009 * g + t)
    us = [[trans2(rng, ks[rr[q]], qs[q]) for _ in 1:3] for q in 1:4]
    return us, [rr_target(bas[q][3], us[q]) for q in 1:4]
end

"""
K' F for K = kron(X1, X2, X3, X4) (8 x 8 each) and F with 4096 rows indexed (i1, i2, i3, i4), i4 fastest: one 8 x 8
product per leg (mode products) instead of the 4096 x 4096 matrix
"""
function kron4t(X, F::Matrix{Fp})
    nc = size(F, 2); T = reshape(F, 8, 8, 8, 8, nc)                 # dims (i4, i3, i2, i1, column)
    for (d, q) in enumerate((4, 3, 2, 1))                           # dimension d carries the index of leg q
        perm = vcat([d], setdiff(1:5, [d])); A = reshape(permutedims(T, perm), 8, :)
        B = reshape(mm_modp(permutedims(X[q]), A), (8, size(T)[setdiff(1:5, [d])]...))
        T = permutedims(B, invperm(perm))
    end
    return reshape(T, 4096, nc)
end

"""
rows of the targets 1..nt of a four-leg configuration g: per ordering of the B legs the invariants on the 4096 left and
4096 right spinor products of the four RR legs, then V[t, c] = +sum (FL' K FR) .* C[c] with K = kron(X1, .., X4):
the Grassmann sign (-1)^(nf(nf-1)/2) of ../susy/closed.jl is +1 for nf = 4 (-1 for the two legs of sys_rows_R)
"""
function sys_rows_Q(S, name::String, P::Int, g::Int, nt::Int, ks; sign::Int = 1)
    n = NPT[]; rr, bl, eps, ab, qs, bas = sys_config_Q(name, P, g, ks); nB = length(bl)
    cl(E, sts) = [[coords(E.legs[i], st[i]) for i in 1:n] for st in sts]
    idx = [(i1, i2, i3, i4) for i1 in 1:8 for i2 in 1:8 for i3 in 1:8 for i4 in 1:8]
    FLs = Matrix{Fp}[]; FRs = Matrix{Fp}[]; sgs = Fp[]
    for sg in Iterators.product(ntuple(_ -> (1, -1), nB)...)
        l = Any[(:b, e) for e in eps]; r = copy(l)
        for (q, j) in enumerate(bl)
            x, y = sg[q] == 1 ? ab[q] : reverse(ab[q]); l[j] = (:b, x); r[j] = (:b, y)
        end
        Ls = [(z = copy(l); for q in 1:4; z[rr[q]] = (:f, bas[q][1][I[q]]); end; z) for I in idx]
        Rs = [(z = copy(r); for q in 1:4; z[rr[q]] = (:f, bas[q][2][I[q]]); end; z) for I in idx]
        push!(FLs, side_vals(S, :L, Ls)); push!(FRs, side_vals(S, :R, Rs))
        push!(sgs, Fp(prod(sg; init = 1)))
    end
    V = zeros(Fp, nt, length(S.C))
    for t in 1:nt
        _, X = sys_target_Q(P, g, t, ks, rr, qs, bas)
        M = sum(sgs[o] .* mm_modp(permutedims(kron4t(X, FLs[o])), FRs[o]) for o in eachindex(sgs))
        V[t, :] = Fp(sign) .* pair_all(S, M)
    end
    return V
end

"skip the epsilon operators on NS states with an even number of B-fields (false: compute them, for the check)"
const SKIP_EPS = Ref(true)

"""
amplitude columns of a state: two-derivative, the known operators (each without its coefficient), the independent
contact orbits; weights 1/2 per graviton and -1 per B-field, none on a Ramond-Ramond leg (as system5.jl); kinds 'n',
'R' (two Ramond-Ramond legs), 'Q' (four)
"""
function sys_amplitudes(name::String, P::Int, kind::Char, idx::Int, ks11, ks, reps, grp, ops)
    legs, c, _, _, _ = SYS6[name]; z = zero(Fp); e11 = vcat(zeros(Fp, 10), one(Fp)); n = NPT[]
    if kind == 'n'
        js, eps, ab = sys_state_n(name, P, idx, ks)
        pols = [i in js ? (x = ab[findfirst(==(i), js)]; [vcat(x[1], z), vcat(x[2], z), e11]) : [vcat(eps[i], z), vcat(eps[i], z)] for i in 1:n]
        nB = length(js)
    else
        g, t = divrem(idx, 1000)
        rr, bl, eps, ab, qs, bas = kind == 'Q' ? sys_config_Q(name, P, g, ks) : sys_config_R(name, P, g, ks)
        us, _ = kind == 'Q' ? sys_target_Q(P, g, t, ks, rr, qs, bas) : sys_target_R(P, g, t, ks, rr, qs, bas)
        pols = [i in rr ? [vcat(u, z) for u in us[findfirst(==(i), rr)]] : i in bl ? (x = ab[findfirst(==(i), bl)]; [vcat(x[1], z), vcat(x[2], z), e11]) :
                [vcat(eps[i], z), vcat(eps[i], z)] for i in 1:n]
        nB = length(bl)
    end
    pt = point_from(legs, ks11, pols); st = classical(pt); w = (Fp(1) / Fp(2))^count(==('h'), legs) * Fp(-1)^nB
    ev = known_evaluator(pt, st)
    # on NS states only the B-fields carry an index along x^11, one each, and x^11 -> -x^11 maps the state to (-1)^nB
    # times itself: an epsilon operator (odd under it) vanishes for even nB (computed: zero, time240 / E26), an operator
    # without epsilon for odd nB (computed: zero, test_system6 S3c)
    skip(m) = kind == 'n' && SKIP_EPS[] && (any(f -> startswith(f, "E:"), m[1][2]) == iseven(nB))
    a = vcat(Fp[amplitude(ks11, pt.es, pt.cs)[1]], Fp[skip(m) ? zero(Fp) : ev(m) for m in ops])
    pd = c.eps ? pointdata_eps(pt) : pointdata(pt)
    oc = ORBIT_COLS[] === nothing ? nothing : ORBIT_COLS[](name, pd, reps, grp)
    append!(a, oc === nothing ? Fp[Contact.orbit_sum(p, pd, grp) for p in reps] : oc)
    return w .* a
end

"""
hook for the orbit columns of sys_amplitudes: nothing (Contact.orbit_sum), or a function (name, pd, reps, grp) returning
the orbit sums or nothing (then Contact.orbit_sum).  system7.jl sets it to FastVal for (0,7,1), whose 260 orbits cost
hours by Contact.orbit_sum and about 20 s by FastVal
"""
const ORBIT_COLS = Ref{Any}(nothing)

function sys_write(f, kind::Char, ids, M)
    open(f * ".part", "w") do io
        for (q, s) in enumerate(ids)
            println(io, kind, " ", s, " ", join((x.v for x in M[q, :]), " "))
        end
    end
    mv(f * ".part", f; force = true)
end

function run_sys_rows(name::String, P::Int, kind::Char, from::Int, to::Int, dir::String; nt::Int = 8)
    t0 = time(); S, ks = load_space(P, dir)
    if kind == 'n'
        V = sys_rows_n(S, name, P, from:to, ks); ids = collect(from:to)
    else
        V = reduce(vcat, [kind == 'Q' ? sys_rows_Q(S, name, P, g, nt, ks) : sys_rows_R(S, name, P, g, nt, ks) for g in from:to])
        ids = [1000g + t for g in from:to for t in 1:nt]
    end
    sys_write(sysstem(dir, name, P) * "_rows_$(kind)$(from)-$(to).txt", kind, ids, V)
    @printf("%s point %d: rows of %d states %c, rank %d   (%.0f s)\n", name, P, length(ids), kind, rank_fp(V), time() - t0); flush(stdout)
end

function run_sys_amp(name::String, P::Int, kind::Char, from::Int, to::Int, dir::String; nt::Int = 8, tfrom::Int = 1)
    t0 = time(); mkpath(dir); ks11, ks = point_ks(P); reps, grp = sys_orbits(name); names = SYS6[name][5]; ops = [KNOWN6[k][1]() for k in names]
    ids = kind == 'n' ? collect(from:to) : [1000g + t for g in from:to for t in tfrom:nt]
    f = sysstem(dir, name, P) * "_amp_$(kind)$(from)-$(to)" * (kind != 'n' && tfrom > 1 ? "_t$(tfrom)-$(nt)" : "") * ".txt"
    open(f * ".part", "w") do io
        for s in ids
            a = sys_amplitudes(name, P, kind, s, ks11, ks, reps, grp, ops)
            println(io, kind, " ", s, " ", join((x.v for x in a), " ")); flush(io)
            @printf("   state %c %d   (%.0f s)\n", kind, s, time() - t0); flush(stdout)
        end
    end
    mv(f * ".part", f; force = true)
end

"""
the column of one known operator `op` alone on states of kind `kind` (same states, weights and ids as run_sys_amp), for
replacing that column at merge time (merge_sys(...; col = op)) when the operator is changed (e.g. a new basis_g053.txt)
"""
function run_sys_col(name::String, P::Int, kind::Char, from::Int, to::Int, dir::String; nt::Int = 8, tfrom::Int = 1, op::String = "g053")
    t0 = time(); mkpath(dir); ks11, ks = point_ks(P); op in SYS6[name][5] || error("$op is not a known operator of $name")
    ops = [KNOWN6[op][1]()]; noreps = Contact.Pattern[]; grp = Contact.group_of(SYS6[name][2])
    ids = kind == 'n' ? collect(from:to) : [1000g + t for g in from:to for t in tfrom:nt]
    f = sysstem(dir, name, P) * "_col_$(op)_$(kind)$(from)-$(to)" * (kind != 'n' && tfrom > 1 ? "_t$(tfrom)-$(nt)" : "") * ".txt"
    open(f * ".part", "w") do io
        for s in ids
            a = sys_amplitudes(name, P, kind, s, ks11, ks, noreps, grp, ops)
            println(io, kind, " ", s, " ", a[2].v); flush(io)
            @printf("   state %c %d   (%.0f s)\n", kind, s, time() - t0); flush(stdout)
        end
    end
    mv(f * ".part", f; force = true)
end

function sys_read(dir, name, infix)
    d = Dict{Tuple{Int,Char,Int},Vector{Fp}}(); pre = "sys6_$(name)_n$(NPT[])_p$(PRIME)_P"
    for f in filter(f -> startswith(f, pre) && occursin(infix, f) && endswith(f, ".txt"), readdir(dir))
        P = parse(Int, match(r"_P(\d+)_", f)[1])
        for l in readlines(joinpath(dir, f))
            x = split(l); d[(P, x[1][1], parse(Int, x[2]))] = Fp.(parse.(Int, x[3:end]))
        end
    end
    return d
end

"""
the system from all states of DIR with a row and amplitudes: per point the conditions N' (columns) with N' V = 0; the
two-derivative amplitude must satisfy them, and the known action (with its coefficients) plus the contact orbits must.
weights: the coefficients of the known operators (a control changes one); flip: kinds whose rows enter with the opposite
sign (a control of the Grassmann sign of the Ramond-Ramond states)
"""
function merge_sys(name::String, dir::String; weights = nothing, flip::String = "", col::String = "")
    names = SYS6[name][5]; nk = length(names); wv = weights === nothing ? [KNOWN6[k][2] for k in names] : weights
    rows = sys_read(dir, name, "_rows_"); amps = sys_read(dir, name, "_amp_")
    for c in filter(!isempty, split(col, ","))      # the columns of the operators in `col` (comma-separated) from their own files (run_sys_col)
        jc = 1 + findfirst(==(c), names); cv = sys_read(dir, name, "_col_$(c)_")
        for t in keys(amps); haskey(cv, t) || error("no column $c for state $t"); amps[t] = copy(amps[t]); amps[t][jc] = cv[t][1]; end
    end
    for t in keys(rows); t[2] in flip && (rows[t] = -rows[t]); end
    tags = sort([t for t in keys(amps) if haskey(rows, t)]); pts = sort(unique(t[1] for t in tags))
    NO = Matrix{Fp}[]; NK = Matrix{Fp}[]; ok2 = true; nst = 0
    for P in pts
        tp = filter(t -> t[1] == P, tags); V = reduce(vcat, [permutedims(rows[t]) for t in tp]); A = reduce(vcat, [permutedims(amps[t]) for t in tp])
        N = permutedims(kernel_modp(permutedims(V))); nst += length(tp)
        ok2 &= all(iszero, N * A[:, 1]); push!(NK, N * A[:, 2:1+nk]); push!(NO, N * A[:, 2+nk:end])
    end
    O = reduce(vcat, NO); K = reduce(vcat, NK); r = rank_fp(O); np = size(O, 2)
    b = K * fr.(wv); cons = rank_fp(hcat(O, b)) == r
    @printf("%s: %d points, %d states, %d conditions; %d independent orbits, rank of the orbits in the conditions %d; two-derivative amplitude in the space: %s\n",
            name, length(pts), nst, size(O, 1), np, r, ok2)
    @printf("   known operators non-zero: %s\n", join(("$(names[j]) $(!all(iszero, K[:, j]))" for j in 1:nk), ", "))
    @printf("   known action + contact terms supersymmetric: %s\n", cons)
    res = Dict{String,Any}("rank" => r, "np" => np, "two" => ok2, "consistent" => cons, "conditions" => size(O, 1))
    if cons && r == np
        R, _ = rref_modp(hcat(O, -b)); res["solution"] = [R[i, end] for i in 1:np]
        res["rational"] = [rational_reconstruct(x) for x in res["solution"]]
        println("   solution on the independent orbits:\n   ", join(string.(res["rational"]), ", "))
    elseif cons
        # rank short: the solutions form an affine family x0 + Z c (Z = kernel of the conditions, np - r columns);
        # x0 sets the free orbits to zero. An orbit is fixed when every kernel vector vanishes on it.
        R, piv = rref_modp(hcat(O, -b)); Z = kernel_modp(O); x0 = zeros(Fp, np)
        for (i, p) in enumerate(piv); p <= np && (x0[p] = R[i, end]); end
        fixed = [j for j in 1:np if all(iszero, Z[j, :])]
        res["particular"] = x0; res["kernel"] = Z; res["fixed"] = fixed
        res["fixed_rational"] = [(j, rational_reconstruct(x0[j])) for j in fixed]
        @printf("   affine family of dimension %d; %d of the %d orbits fixed by the conditions alone\n", np - r, length(fixed), np)
    end
    return res
end

if abspath(PROGRAM_FILE) == @__FILE__
    name = ARGS[1]
    arg(a, d) = (i = findfirst(==(a), ARGS); i === nothing ? d : parse(Int, ARGS[i+1]))
    sarg(a, d) = (i = findfirst(==(a), ARGS); i === nothing ? d : ARGS[i+1])
    dir = sarg("--out", "sys6_$name"); NPT[] = length(SYS6[name][1]); kind = sarg("--kind", "n")[1]
    if "--rows" in ARGS
        run_sys_rows(name, arg("--rows", 1), kind, arg("--from", 1), arg("--to", 1), dir; nt = arg("--targets", 8))
    elseif "--amp" in ARGS
        run_sys_amp(name, arg("--amp", 1), kind, arg("--from", 1), arg("--to", 1), dir; nt = arg("--targets", 8), tfrom = arg("--tfrom", 1))
    elseif "--col" in ARGS
        run_sys_col(name, arg("--col", 1), kind, arg("--from", 1), arg("--to", 1), dir; nt = arg("--targets", 8), tfrom = arg("--tfrom", 1), op = sarg("--op", "g053"))
    elseif "--merge" in ARGS
        res = merge_sys(name, dir; col = sarg("--col-op", ""))
        sv = sarg("--save", "")                         # the unique solution mod PRIME, for crt6.jl
        if sv != "" && haskey(res, "solution")
            open(sv, "w") do io; println(io, "# $name prime $PRIME"); foreach(x -> println(io, x.v), res["solution"]); end
        end
    end
end
