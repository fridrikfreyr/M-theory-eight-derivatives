# sector8.jl -- the eight-field class (0,8,0) G^8 (CCCCCCCC, 147 independent orbits) by weight sectors of the closed
# supersymmetric space at eight points, momenta in three dimensions (little group SO(7)).
# On the product weight states of one sector (left weight mu, right weight -mu; sector_engine.jl) every supersymmetric
# amplitude is a combination of the D_mu sector functionals (rows).  Per state this file computes, mod CONTACT_PRIME:
#   rows     the sector functionals: Grassmann sign x f_L (x) f_R (full sector), or that vector times the basis of the
#            restricted closed space (sector_engine.jl, root conditions) when the sector is not a full product
#   amp2     the two-derivative amplitude (zero in every sector mu != 0: double copy, separately SO(7) x SO(7) invariant)
#   g8       the 147 pivot orbit sums of G^8 (the pivot file of inputs.jl) by FastVal, summed over the decomposable three-form terms of
#            the legs (C terms along k_i dropped; configurations capped by --maxconf)
#   known    the 14 operators of the action through six fields (KNOWN7_NAMES of system7.jl, rational coefficients),
#            each with unit weight, on the classical solution of the state's 11d polarizations (packed evaluator, join
#            orders of orders_n7.txt where tuned: without them (0,5,3) at eight points takes > 87 min and > 8 GiB)
#   m160     the 172 covariant monomials of (1,6,0), basis_g160_rat.txt, each with unit coefficient
#   m071     the 260 covariant monomials of (0,7,1), basis_g071_rat.txt, each with unit coefficient
# The seven-field monomials are stored one by one, so that the total can be reassembled with other coefficients (exact
# rationals) at any prime; --merge uses the coefficients of the basis files (mod 2^31-1 only).
# The total A = sum_k w_k known_k + c160.m160 + c071.m071 + x.g8 must be annihilated by the left kernel of the rows at
# each point; --merge solves for x (the G^8 coefficients on the pivot orbits) when the orbits have rank 147 there.
# States: (point P, index I) -> a fixed random stream, so that every task is reproducible: kinds with --nrr RR legs
# (default 4) at random positions, a uniform product weight state of the sector, NS legs without dilaton content,
# at most --maxconf decomposable G^8 configurations.  Point P at eight points = make_point(P, 8) and copies of rng
# 100 + P, 200 + P (the points of the prototype runs).
#   julia sector8.jl --mu 8,0,0 --point P --state I [--to J] [--nrr 4] [--maxconf 16] [--seed S] [--vis] [--out DIR]
#        one line per state into DIR/sec8_n8_mu<mu>_P<P>_<I>-<J>.txt; --vis: rows and g8 only (visibility, about 1 min)
#   julia sector8.jl --merge DIR[,DIR] [--save FILE] [--select K]
#        --select K: from V (or S) lines, the states of each point that raise the rank of the orbits, plus K more, as
#        Slurm array specs (the full lines are then needed only for those)
# Visibility (2026-12-09): at point 1, 4-RR states with at most 16 configurations saturate at rank 56 (66 states); states
# with 2 RR legs, or more configurations, keep adding conditions; rank 147 on 158 states of points 1, 2. Production:
# --nrr 2,4 --maxconf 64 (README).
# One state, one core (2026-12-09, (8,0,0)): 3900-4600 s, at most 5.9 GB resident (README).
ENV["EVAL8"] = get(ENV, "EVAL8", "packed")
isdefined(Main, :KNOWN7_NAMES) || include(joinpath(@__DIR__, "system7.jl"))
isdefined(Main, :PointW) || include(joinpath(@__DIR__, "sector_engine.jl"))
using Printf, Random, LinearAlgebra, SparseArrays
EVALUATOR[] == "packed" || error("sector8.jl needs EVAL8=packed")

# ---------------------------------------------------------------------------------------------------------------------
# the operators

"monomials of basis_<cls>_rat.txt (in file order) and their coefficients as (prime, residue)"
function seven_basis(cls::String)
    ls = [split(l) for l in readlines(joinpath(@__DIR__, "basis_$(cls)_rat.txt")) if !(startswith(l, "#") || isempty(strip(l)))]
    # a coefficient is a residue p<prime>:<value>, or an exact rational a//b (then reduced mod PRIME, valid at any prime)
    cf(t) = startswith(t, "p") ? (q = split(t[2:end], ":"); (parse(Int, q[1]), parse(Int, q[2]))) :
            (x = Rational{BigInt}(eval(Meta.parse(t))); (PRIME, (Fp(mod(numerator(x), PRIME)) / Fp(mod(denominator(x), PRIME))).v))
    return [String.(l[2:end]) for l in ls], [cf(l[1]) for l in ls]
end
const SEVEN = Dict(c => seven_basis(c) for c in ("g160", "g071"))
length(SEVEN["g160"][1]) == 172 && length(SEVEN["g071"][1]) == 260 || error("seven-field basis files: expected 172 and 260 monomials")
const KNOWN_OPS = Dict{String,Any}()
known_ops() = get!(() -> [KNOWN6[k][1]() for k in KNOWN7_NAMES], KNOWN_OPS, "ops")
known_weights() = Fp[fr(KNOWN6[k][2]) for k in KNOWN7_NAMES]
"coefficient vector mod PRIME of a seven-field class (from its basis file; only at the prime of the file)"
function seven_coefs(cls)
    cs = SEVEN[cls][2]; all(c -> c[1] == PRIME, cs) || error("basis_$(cls)_rat.txt holds coefficients mod $(cs[1][1]), not mod $PRIME")
    return Fp[Fp(c[2]) for c in cs]
end

"the join orders tuned at seven points, when there are none for this multiplicity (trees are keyed by monomial)"
function ensure_orders(n::Int)
    isfile(joinpath(@__DIR__, "orders_n$(n).txt")) && return
    ORDERS_LOADED[] == -7 && return
    load_orders(joinpath(@__DIR__, "orders_n7.txt")); ORDERS_LOADED[] = -7
end

# ---------------------------------------------------------------------------------------------------------------------
# G^8 orbits

struct G8Plans
    reps::Vector{Contact.Pattern}
    grp
    plans
    ide::Int
end
const G8 = Ref{Any}(nothing)
"the 147 pivot plans of FastVal; their stabilizer characters are fixed on a generic configuration of point pt"
function g8_plans(pt::PointW)
    G8[] === nothing || return G8[]
    c = Contact.ClassSpec("CCCCCCCC", 0, false); grp = Contact.group_of(c)
    allreps = [sys_parse_pattern(l) for l in eachline(joinpath(@__DIR__, "../contact/orbits/CCCCCCCC_nd0.txt")) if !startswith(l, "#")]
    length(allreps) == class_norbits("CCCCCCCC") || error("orbit file of CCCCCCCC")
    reps = allreps[class_pivots("CCCCCCCC")]; deg = [x[2] for x in Contact.nodes_of(c)]
    g = G8Plans(reps, grp, [FastVal.orbit_plan(p, grp, deg, 0) for p in reps], FastVal.identity_index(grp))
    rng = MersenneTwister(11)
    g8_cols(g, pointdata(point_from("CCCCCCCC", pt.ks11, [[vcat(rvec(rng, 10), rvec(rng, 1)) for _ in 1:3] for _ in 1:8])))
    G8[] = g
    return g
end
g8_cols(g::G8Plans, pd) = (T = FastVal.fast_tables(pd); Fp[FastVal.fast_orbit_sum(pl, T, g.grp; ide = g.ide) for pl in g.plans])

# ---------------------------------------------------------------------------------------------------------------------
# a point and its sector

struct Sector
    P::Int
    n::Int
    mu::W3
    pt::PointW
    CL::CopyW
    CR::CopyW
    pL::Vector{Tuple{W3,Int,W3,Int}}
    pR::Vector{Tuple{W3,Int,W3,Int}}
    K::Matrix{Fp}                      # basis of the restricted closed space (dL dR x D), identity for a full sector
end

"""
point P with n legs (n = 8: make_point(P, 8); n = 7: make_point(7000 + P, 7), the momenta of system7.jl point P) and
the sector mu.  full = true declares the sector a full product (D = dL dR) and skips the restricted space.
"""
function sector_setup(P::Int, n::Int, mu::W3; full::Bool = false, verbose::Bool = true)
    t0 = time(); NPT[] = n
    pt = make_point(n == 8 ? P : 7000 + P, n)
    CL, _ = build_copy(MersenneTwister(100 + P), pt, :L; verbose = false); CR, _ = build_copy(MersenneTwister(200 + P), pt, :R; verbose = false)
    pL = sector_pairs(CL, mu); pR = sector_pairs(CR, .-mu); dL = length(pL); dR = length(pR)
    (dL == 0 || dR == 0) && error("sector $mu: no functionals")
    if full || dL * dR == 1
        K = Matrix{Fp}(I_fp(dL * dR))
    else
        K, _, _ = restricted_space(MersenneTwister(300 + P), CL, CR, pt, mu; verbose = false)
    end
    verbose && (@printf("point %d (n = %d), sector %s: %d x %d per-copy functionals, D = %d   (%.0f s, maxrss %.2f GB)\n",
                        P, n, string(mu), dL, dR, size(K, 2), time() - t0, Sys.maxrss() / 2^30); flush(stdout))
    return Sector(P, n, mu, pt, CL, CR, pL, pR, K)
end

"rows of a product weight state: Grassmann sign x (f_R (x) f_L, left index fastest) times K"
function sector_rows(S::Sector, jL, jR)
    nf = count(i -> S.pt.par[:L][i][jL[i]] == 1, 1:S.n); sg = Fp(isodd(nf * (nf - 1) ÷ 2) ? -1 : 1)
    v = sg .* kron(copy_vals(S.CR, S.pR, jR), copy_vals(S.CL, S.pL, jL))
    return vec(permutedims(v) * S.K)
end

"number of decomposable G^8 configurations of a state (product over legs of its C terms not along k)"
g8_nconf(S::Sector, jL, jR) = prod(length(dropk(S.pt, i, leg_pol(S.pt, i, jL[i], jR[i])[4])) for i in 1:S.n)

"""
state I of the sector: a fixed random stream from (P, I, seed); kinds with nR in nrr RR legs, a uniform weight state,
NS legs without dilaton content, at most maxconf G^8 configurations (eight points).  Returns kinds, jL, jR, rows, nconf.
"""
function sector_state(S::Sector, I::Int; nrr = [4], maxconf::Int = 16, seed::Int = 0)
    rng = MersenneTwister(1_000_003 * S.P + 7919 * I + 104_729 * seed + 17 * S.n); n = S.n
    for _ in 1:100_000
        nR = rand(rng, nrr); rr = sort(shuffle(rng, 1:n)[1:nR]); kinds = String([i in rr ? 'R' : 'N' for i in 1:n])
        st = sample_state(rng, S.pt, kinds, S.mu); st === nothing && continue
        jL, jR = st
        nconf = n == 8 ? g8_nconf(S, jL, jR) : 0
        nconf > maxconf && continue
        return kinds, jL, jR, sector_rows(S, jL, jR), nconf
    end
    error("sector_state: no state found")
end

# ---------------------------------------------------------------------------------------------------------------------
# the columns of a state

"""
all columns of the state (jL, jR): amp2, g8 (eight points), known (14), m160 (172), m071 (260); vis = true: g8 only.
Keyword arguments of leg_pol (cB, c2, c4) change the polarizations (controls).  Times per part in info.
"""
function state_columns(S::Sector, jL, jR; vis::Bool = false, kw...)
    pt = S.pt; n = S.n; info = Dict{String,Float64}(); t = time()
    Pl = [leg_pol(pt, i, jL[i], jR[i]; kw...) for i in 1:n]
    g8 = Fp[]
    if n == 8
        g = g8_plans(pt); ct = [dropk(pt, i, Pl[i][4]) for i in 1:n]; g8 = zeros(Fp, length(g.plans))
        if all(!isempty, ct)
            for ch in Iterators.product((1:length(x) for x in ct)...)
                coef = prod(ct[i][ch[i]][1] for i in 1:n)
                g8 .+= coef .* g8_cols(g, pointdata(point_from("C"^n, pt.ks11, [ct[i][ch[i]][2] for i in 1:n])))
            end
        end
        info["g8"] = time() - t
    end
    vis && return (a2 = zero(Fp), g8 = g8, known = Fp[], m160 = Fp[], m071 = Fp[], info = info)
    p0 = point_from("h"^n, pt.ks11, [[k, k] for k in pt.ks11])
    for i in 1:n; p0.es[i] .= Pl[i][1]; p0.cs[i] .= Pl[i][2]; end
    t = time(); a2 = amplitude(pt.ks11, p0.es, p0.cs)[1]
    st = classical(p0); ev = known_evaluator(p0, st); ensure_orders(n); info["setup"] = time() - t
    known = Fp[]
    for (k, m) in zip(KNOWN7_NAMES, known_ops()); t = time(); push!(known, ev(m)); info[k] = time() - t; end
    t = time(); m160 = Fp[ev([(one(Fp), m)]) for m in SEVEN["g160"][1]]; info["m160"] = time() - t
    t = time(); m071 = Fp[ev([(one(Fp), m)]) for m in SEVEN["g071"][1]]; info["m071"] = time() - t
    return (a2 = a2, g8 = g8, known = known, m160 = m160, m071 = m071, info = info)
end

vstr(v) = join((x.v for x in v), " ")
"one line: tag P I kinds jL jR nconf | rows | amp2 | g8 | known | m160 | m071 (vis: tag V, rows and g8 only)"
function state_line(S::Sector, I, kinds, jL, jR, rows, nconf, r; vis::Bool = false)
    h = @sprintf("%s %d %d %s %s %s %d", vis ? "V" : "S", S.P, I, kinds, join(jL, ","), join(jR, ","), nconf)
    vis && return string(h, " | ", vstr(rows), " | ", vstr(r.g8))
    return string(h, " | ", vstr(rows), " | ", r.a2.v, " | ", vstr(r.g8), " | ", vstr(r.known), " | ", vstr(r.m160), " | ", vstr(r.m071))
end

"parse a line of state_line (nothing if incomplete)"
function parse_line(l::AbstractString)
    parts = split(l, " | "); h = split(parts[1]); (h[1] in ("S", "V")) || return nothing
    pv(s) = Fp[Fp(parse(Int, x)) for x in split(strip(s))]
    key = (parse(Int, h[2]), h[4], h[5], h[6])
    if h[1] == "V"
        length(parts) == 3 || return nothing
        return (tag = 'V', P = key[1], I = parse(Int, h[3]), key = key, kinds = h[4], rows = pv(parts[2]), g8 = pv(parts[3]))
    end
    length(parts) == 7 || return nothing
    r = (tag = 'S', P = key[1], I = parse(Int, h[3]), key = key, kinds = h[4], rows = pv(parts[2]), a2 = Fp(parse(Int, strip(parts[3]))),
         g8 = pv(parts[4]), known = pv(parts[5]), m160 = pv(parts[6]), m071 = pv(parts[7]))
    (length(r.known) == 14 && length(r.m160) == 172 && length(r.m071) == 260) || return nothing
    return r
end

"states FROM..TO of a sector into one file of DIR"
function run_states(P::Int, n::Int, mu::W3, from::Int, to::Int, dir::String; vis::Bool = false, nrr = [4], maxconf::Int = 16, seed::Int = 0, full::Bool = false)
    t0 = time(); mkpath(dir)
    @printf("sector8: n %d, mu %s, point %d, states %d-%d, nrr %s, maxconf %d, seed %d, vis %s; Julia %s, prime %d, host %s\n",
            n, string(mu), P, from, to, string(nrr), maxconf, seed, vis, VERSION, PRIME, gethostname()); flush(stdout)
    S = sector_setup(P, n, mu; full = full)
    f = joinpath(dir, @sprintf("sec8_n%d_mu%s_P%d_%d-%d%s.txt", n, join(mu, ","), P, from, to, vis ? "_vis" : ""))
    open(f, "w") do io
        for I in from:to
            t = time(); kinds, jL, jR, rows, nconf = sector_state(S, I; nrr = nrr, maxconf = maxconf, seed = seed)
            r = state_columns(S, jL, jR; vis = vis)
            println(io, state_line(S, I, kinds, jL, jR, rows, nconf, r; vis = vis)); flush(io)
            for C in (S.CL, S.CR), H in (C.X, C.Y); empty!(H.cache); end          # the per-state caches of the halves
            parts = join((@sprintf("%s %.0f", k, v) for (k, v) in sort(collect(r.info); by = first)), ", ")
            @printf("state %d %s: rows %s, %d configurations; %s   (%.0f s, maxrss %.2f GB)\n", I, kinds, all(iszero, rows) ? "0" : "non-zero",
                    nconf, parts, time() - t, Sys.maxrss() / 2^30); flush(stdout)
        end
    end
    @printf("done: %s   (%.0f s, maxrss %.2f GB)\n", f, time() - t0, Sys.maxrss() / 2^30)
end

# ---------------------------------------------------------------------------------------------------------------------
# merge

"read the state lines of the files (or of every .txt file of a directory); one line per state (first kept)"
function read_states(paths)
    files = String[]
    for p in paths; isdir(p) ? append!(files, [joinpath(p, f) for f in sort(readdir(p)) if endswith(f, ".txt")]) : push!(files, p); end
    seen = Dict{Any,Any}(); full = Dict{Any,Any}()
    for f in files, l in eachline(f)
        r = parse_line(l); r === nothing && continue
        r.tag == 'S' && !haskey(full, r.key) && (full[r.key] = r)
        haskey(seen, r.key) || (seen[r.key] = r)
    end
    return collect(values(full)), collect(values(seen))
end

"""
conditions of all points: per point the left kernel N of the rows, then N O (orbit columns) and N b with
b = sum_k w_k known_k + c160.m160 + c071.m071 (or the given weights and coefficient vectors).  Returns a Dict.
"""
function merge_states(full; w = known_weights(), c160 = seven_coefs("g160"), c071 = seven_coefs("g071"), verbose::Bool = true)
    pts = sort(unique(r.P for r in full)); NO = Matrix{Fp}[]; Nb = Vector{Fp}[]; nst = 0; two = true; npiv = 0
    for P in pts
        rs = sort([r for r in full if r.P == P]; by = r -> r.I); nst += length(rs)
        V = reduce(vcat, [permutedims(r.rows) for r in rs]); N = permutedims(kernel_modp(permutedims(V)))
        npiv = length(rs[1].g8)
        O = npiv == 0 ? zeros(Fp, length(rs), 0) : reduce(vcat, [permutedims(r.g8) for r in rs])
        b = Fp[sum(w .* r.known) + sum(c160 .* r.m160) + sum(c071 .* r.m071) for r in rs]
        two &= all(r -> iszero(r.a2), rs)
        push!(NO, N * O); push!(Nb, N * b)
    end
    O = reduce(vcat, NO); b = reduce(vcat, Nb); rk = size(O, 2) == 0 ? 0 : rank_fp(O)
    cons = size(O, 2) == 0 ? all(iszero, b) : rank_fp(hcat(O, b)) == rk
    res = Dict{String,Any}("points" => pts, "states" => nst, "conditions" => length(b), "rank" => rk, "npiv" => npiv,
                           "consistent" => cons, "two" => two, "residual_nonzero" => count(!iszero, b))
    if cons && rk == npiv && npiv > 0
        R, _ = rref_modp(hcat(O, -b)); res["solution"] = [R[i, end] for i in 1:npiv]
    end
    verbose && @printf("merge: points %s, %d states, %d conditions; rank of the %d orbits in the conditions %d; consistent %s; two-derivative amplitude zero %s\n",
                       string(pts), nst, length(b), npiv, rk, cons, two)
    return res
end

"visibility of the orbits from rows and g8 columns alone (V and S lines)"
function visibility(lines)
    pts = sort(unique(r.P for r in lines)); NO = Matrix{Fp}[]
    for P in pts
        rs = [r for r in lines if r.P == P]
        V = reduce(vcat, [permutedims(r.rows) for r in rs]); N = permutedims(kernel_modp(permutedims(V)))
        push!(NO, N * reduce(vcat, [permutedims(r.g8) for r in rs]))
    end
    return rank_fp(reduce(vcat, NO)), length(lines)
end

"""
states of each point that raise the rank of the orbits in the conditions, chosen greedily by index from rows and orbit
columns (V or S lines), plus `extra` more states per point for the consistency check; printed as Slurm array specs.
"""
function select_states(lines; extra::Int = 10)
    sel = Dict{Int,Vector{Int}}(); NO = Matrix{Fp}[]; rk = 0
    for P in sort(unique(r.P for r in lines))
        rs = sort([r for r in lines if r.P == P]; by = r -> r.I); keep = Int[]; rest = Int[]
        allunique(r.I for r in rs) || println("point $P: state indices repeat (lines of more than one --nrr/--maxconf/--seed); the array specs are ambiguous")
        for (q, r) in enumerate(rs)
            c = [rs[i] for i in vcat(keep, q)]
            V = reduce(vcat, [permutedims(x.rows) for x in c]); N = permutedims(kernel_modp(permutedims(V)))
            M = reduce(vcat, vcat(NO, [N * reduce(vcat, [permutedims(x.g8) for x in c])]))
            k = size(M, 1) == 0 ? 0 : rank_fp(M)
            # the first state of a point (D = 1) has no condition yet, but is needed: keep it if its rows are non-zero
            if k > rk || (isempty(keep) && !iszero(r.rows)); push!(keep, q); rk = max(rk, k); else push!(rest, q); end
        end
        c = [rs[i] for i in keep]; V = reduce(vcat, [permutedims(x.rows) for x in c])
        push!(NO, permutedims(kernel_modp(permutedims(V))) * reduce(vcat, [permutedims(x.g8) for x in c]))
        sel[P] = sort(vcat([rs[i].I for i in keep], [rs[i].I for i in rest[1:min(extra, length(rest))]]))
        @printf("point %d: %d of %d states raise the rank (now %d); with %d more: --array=%s\n", P, length(keep), length(rs),
                rk, min(extra, length(rest)), join(string.(sel[P]), ","))
    end
    return sel, rk
end

function run_merge(paths; save::String = "", select::Int = -1)
    full, all_ = read_states(paths)
    if !isempty(all_) && !isempty(all_[1].g8)
        rv, nv = visibility(all_); @printf("visibility (rows and orbit columns of %d states): rank %d of 147\n", nv, rv)
        select >= 0 && select_states(all_; extra = select)
    end
    isempty(full) && return
    res = merge_states(full)
    if haskey(res, "solution")
        println("G^8 coefficients on the 147 pivot orbits (mod $PRIME; rational reconstruction):\n   ",
                join(string.(rational_reconstruct.(res["solution"])), ", "))
        if save != ""
            open(save, "w") do io; println(io, "# g080 prime $PRIME"); foreach(x -> println(io, x.v), res["solution"]); end
            println("saved: $save")
        end
    end
    return res
end

if abspath(PROGRAM_FILE) == @__FILE__
    arg(a, d) = (i = findfirst(==(a), ARGS); i === nothing ? d : ARGS[i+1])
    if "--merge" in ARGS
        run_merge(split(arg("--merge", "."), ","); save = arg("--save", ""), select = parse(Int, arg("--select", "-1")))
    else
        mu = Tuple(parse.(Int, split(arg("--mu", "8,0,0"), ",")))::W3
        I0 = parse(Int, arg("--state", "1"))
        run_states(parse(Int, arg("--point", "1")), parse(Int, arg("--n", "8")), mu, I0, parse(Int, arg("--to", string(I0))),
                   arg("--out", "sec8"); vis = "--vis" in ARGS, nrr = parse.(Int, split(arg("--nrr", "4"), ",")),
                   maxconf = parse(Int, arg("--maxconf", "16")), seed = parse(Int, arg("--seed", "0")), full = "--full" in ARGS)
    end
end
