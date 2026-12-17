# six_r4.jl -- the first six-point test, without unknowns: the R^4 terms on six NS states of the ten-dimensional slice.
# As fivegravitons.jl (run_five) one multiplicity higher: graviton states (eps_i, eps_i) on all legs ("g s"), and states
# with one B-field (C_{mn 11}) on a random leg ("b s"), two ("c s"), or Ramond-Ramond product states (u, ut) on two random
# legs ("r s": h_{m 11} and C_{mnp} at once, as make_leg of ../susy/doublecopy.jl); the amplitudes of t8t8R^4, E and the Chern-Simons density X
# (C tr R^4 and C (tr R^2)^2 separately) on the classical solution (amplitude_n.jl) against the closed space
# (closed6.jl). At five points the supersymmetric combinations on these states are t8t8R^4 - E/4 and E - 8 X
# (test_eight.jl E11-E13, E23).  A state is fixed by (point, kind, index) alone, so tasks agree and states can be added.
# The closed space of a point (dimension 322 at six points) is built once and stored (its bilinears, serialized; the
# engines are rebuilt from the same random numbers), and evaluated on any further states.
#   julia six_r4.jl --space P [--g N] [--b M] [--c L] [--r K] [--out DIR]  build and store the space; rows of g 1..N, b 1..M, ...
#   julia six_r4.jl --rows P --kind g|b|c|r --from A --to B [--out DIR]      rows of further states from the stored space
#   julia six_r4.jl --amp P --kind g|b|c|r --block K [--per Q] [--out DIR]     amplitudes of states K Q + 1 ... (K + 1) Q
#   julia six_r4.jl --merge P [--out DIR]                                   ranks and the supersymmetric combinations
#   (--n 5 runs the same chain at five points)
isdefined(Main, :null_pol) || include(joinpath(@__DIR__, "fivegravitons.jl"))
isdefined(Main, :amplitude8n) || include(joinpath(@__DIR__, "amplitude_n.jl"))
isdefined(Main, :amplitude_nil) || include(joinpath(@__DIR__, "nilpotent.jl"))
isdefined(Main, :closed_space6) || include(joinpath(@__DIR__, "../susy/closed6.jl"))
isdefined(Main, :EULER_FULL) || include(joinpath(@__DIR__, "euler_full_data.jl"))
isdefined(Main, :EULER) || include(joinpath(@__DIR__, "euler_data.jl"))
isdefined(Main, :PPS_32) || include(joinpath(@__DIR__, "../contact/pps_data.jl"))
using Serialization

"G^2 R^3 in covariant form, Lovelock scheme (g2r3_cov_lovelock.txt): coefficient and monomial"
const G2R3_COV = [(Fp(numerator(c)) / Fp(denominator(c)), String.(r[2:end])) for (c, r) in
                  ((r = split(l); (parse(Rational{Int}, r[1]), r)) for l in readlines(joinpath(@__DIR__, "g2r3_cov_lovelock.txt")) if !startswith(l, "#"))]
const B32_OP = [(Fp(c), PPS_DF2R2[i]) for (i, c) in PPS_32]
"evaluator of the eight-derivative operators: :nil (graded tensors, nilpotent.jl) or :assign (amplitude8n); equal values"
const EVAL = Ref(:nil)
"columns of the test: amplitudes of these operators (after the two-derivative one)"
const SIX_NAMES = ["t8t8R^4", "E", "C trR^4", "C (trR^2)^2", "B_(3.2)", "G^2R^3"]
"the eleven-dimensional action in these columns: t8t8R^4 + E/4 - 4 C [trR^4 - (trR^2)^2/4] + 16 B_(3.2) + G^2R^3"
const ACTION11 = Fp[1, Fp(1) / Fp(4), -4, 1, 16, 1]

"number of legs: 6; 5 only to run the whole chain against the five-point results (E23 of test_eight.jl)"
const NPT = Ref(6)
"dimension of the subspace of the momenta (10: generic on the slice k^11 = 0; system7.jl sets 3)"
const POINT_DK = Ref(10)
point_ks(P) = (rng = MersenneTwister(7000 + P); ks11 = [Fp.(k) for k in random_kinematics(rng, NPT[], 11; dk = POINT_DK[])]; (ks11, [k[1:10] for k in ks11]))
"another loader of the stored space (P, dir) -> (S, ks), e.g. the seven-point space of system7.jl; nothing: closed6"
const SPACE_LOADER = Ref{Any}(nothing)
stem(dir, P) = joinpath(dir, "six_r4_n$(NPT[])_p$(PRIME)_P$(P)")
space_rng(P) = MersenneTwister(9000 + P)

"""
state (kind, s) of point P: (special legs, null eps per leg, data of each special leg).  Kinds: 'g' gravitons on all
legs, 'b' one B-field, 'c' two B-fields, on random legs, data (a, b) with C_{mn 11} = a ^ b; 'r' Ramond-Ramond product
states on two random legs, data make_leg(rng, k, 'R') = (left gluino, right gluino, eleven-dimensional components)
"""
function six_state(P::Int, kind::Char, s::Int, ks)
    rng = MersenneTwister(1_000_003 * P + 2 * s + (kind == 'g' ? 0 : 1) + (kind == 'c' ? 1_000_000_000 : kind == 'r' ? 2_000_000_000 : 0))
    n = NPT[]; eps = [null_pol(rng, ks[i]) for i in 1:n]
    js = kind == 'g' ? Int[] : kind == 'b' ? [rand(rng, 1:n)] : (j = rand(rng, 1:n); sort([j, rand(rng, setdiff(1:n, j))]))
    kind == 'r' && return (js, eps, [make_leg(rng, ks[j], 'R') for j in js])
    return (js, eps, [(trans_pol(rng, ks[j]), trans_pol(rng, ks[j])) for j in js])
end

"Grassmann sign of the product states with two Ramond-Ramond legs, (-1)^(nf(nf-1)/2) with nf = 2 (as run_closed)"
const RR_SIGN = Ref(Fp(-1))

"values of the closed space on the states (kind, s) for s in ss: one row each (batched, in chunks of 50 states: the
evaluation caches a 256 x 516 table per state, 1 MB, freed after each chunk)"
state_rows(S, P::Int, kind::Char, ss, ks) =
    reduce(vcat, [state_rows_chunk(S, P, kind, c, ks) for c in Iterators.partition(ss, 50)]; init = zeros(Fp, 0, length(S.C)))

function state_rows_chunk(S, P::Int, kind::Char, ss, ks)
    if kind == 'r'
        L = Any[]; R = Any[]
        for s in ss
            js, eps, rr = six_state(P, kind, s, ks); l = Any[(:b, e) for e in eps]; r = copy(l)
            for (q, j) in enumerate(js)
                l[j] = rr[q][1]; r[j] = rr[q][2]
            end
            push!(L, l); push!(R, r)
        end
        return RR_SIGN[] .* evaluate_closed_fast(S, L, R)
    end
    nB = findfirst(==(kind), "gbc") - 1; V = zeros(Fp, length(ss), length(S.C))
    for sg in Iterators.product(ntuple(_ -> (1, -1), nB)...)          # (a, b) - (b, a) on each B leg
        L = Any[]; R = Any[]
        for s in ss
            js, eps, abs = six_state(P, kind, s, ks); l = Any[(:b, e) for e in eps]; r = copy(l)
            for (q, j) in enumerate(js)
                x, y = sg[q] == 1 ? abs[q] : reverse(abs[q]); l[j] = (:b, x); r[j] = (:b, y)
            end
            push!(L, l); push!(R, r)
        end
        V .+= Fp(prod(sg; init = 1)) .* evaluate_closed_fast(S, L, R)
    end
    return V
end

function write_rows(f, kind::Char, ss, V)
    open(f * ".part", "w") do io
        for (q, s) in enumerate(ss)
            println(io, kind, " ", s, " ", join((x.v for x in V[q, :]), " "))
        end
    end
    mv(f * ".part", f; force = true)
end

function run_space(P::Int, dir::String; ng::Int = 40, nb::Int = 20, nc::Int = 0, nr::Int = 0)
    t0 = time(); ks11, ks = point_ks(P); mkpath(dir)
    @printf("point %d: closed space\n", P); flush(stdout)
    S, info = closed_space6(space_rng(P), ks)
    open(stem(dir, P) * "_space.jls.part", "w") do io
        serialize(io, (dim = length(S.C), colL = S.colL, colR = S.colR, C = S.C, witt = info["witt"], algebra = info["algebra"]))
    end
    mv(stem(dir, P) * "_space.jls.part", stem(dir, P) * "_space.jls"; force = true)
    Vg = state_rows(S, P, 'g', 1:ng, ks); write_rows(stem(dir, P) * "_rows_g1-$ng.txt", 'g', 1:ng, Vg)
    Vb = state_rows(S, P, 'b', 1:nb, ks); write_rows(stem(dir, P) * "_rows_b1-$nb.txt", 'b', 1:nb, Vb)
    if nc > 0
        Vc = state_rows(S, P, 'c', 1:nc, ks); write_rows(stem(dir, P) * "_rows_c1-$nc.txt", 'c', 1:nc, Vc)
        @printf("   rank on %d states with two B-fields %d\n", nc, rank_fp(Vc))
    end
    if nr > 0
        Vr = state_rows(S, P, 'r', 1:nr, ks); write_rows(stem(dir, P) * "_rows_r1-$nr.txt", 'r', 1:nr, Vr)
        @printf("   rank on %d Ramond-Ramond states %d\n", nr, rank_fp(Vr))
    end
    @printf("   dimension %d (Witt index %d, algebra %s); rank on %d graviton states %d, on %d B-field states %d, on both %d   (%.0f s)\n",
            length(S.C), info["witt"], string(info["algebra"]), ng, rank_fp(Vg), nb, rank_fp(Vb), rank_fp(vcat(Vg, Vb)), time() - t0)
end

"the stored space of point P with its engines rebuilt"
function load_space(P::Int, dir::String)
    SPACE_LOADER[] === nothing || return SPACE_LOADER[](P, dir)
    ks11, ks = point_ks(P); D = open(deserialize, stem(dir, P) * "_space.jls")
    E, _ = closed_space6(space_rng(P), ks; verbose = false, engines_only = true)
    return ClosedSpace(ks, E.EL, E.ER, D.colL, D.colR, D.C), ks
end

function run_rows(P::Int, kind::Char, ss, dir::String)
    t0 = time(); S, ks = load_space(P, dir)
    V = state_rows(S, P, kind, ss, ks); write_rows(stem(dir, P) * "_rows_$(kind)$(first(ss))-$(last(ss)).txt", kind, ss, V)
    @printf("point %d: rows of %d states %c, rank %d   (%.0f s)\n", P, length(ss), kind, rank_fp(V), time() - t0)
end

"""
amplitude columns of one state: two-derivative, then SIX_NAMES (weights 1/2 per graviton, -1 per B-field, as in
run_five and g2r3.jl).  With fewer than two B-fields the Ricci terms of E vanish (they are proportional to the
field equations, and the Ricci tensor of the solution needs two three-form legs), so E is taken without them (six
monomials), and B_(3.2), G^2R^3 vanish (two G's need two three-form legs): zero is written.
"""
function six_amplitudes(P::Int, kind::Char, s::Int)
    kind == 'r' && return six_amplitudes_rr(P, s)
    ks11, ks = point_ks(P); z = zero(Fp); e11 = vcat(zeros(Fp, 10), one(Fp)); half = Fp(1) / Fp(2); n = NPT[]
    js, eps, abs = six_state(P, kind, s, ks); nB = length(js)
    kinds = join(i in js ? 'C' : 'h' for i in 1:n)
    pols = [i in js ? (ab = abs[findfirst(==(i), js)]; [vcat(ab[1], z), vcat(ab[2], z), e11]) : [vcat(eps[i], z), vcat(eps[i], z)] for i in 1:n]
    pt = point_from(kinds, ks11, pols); st = classical(pt); w = half^(n - nB) * Fp((-1)^nB)
    eu = [(Fp(c), f) for (c, f) in (nB >= 2 ? EULER_FULL : EULER)]
    if EVAL[] == :nil
        nf = nil_factors(pt, st); ev = ops -> amplitude_nil(pt, st, ops; nf = nf)
    else
        ev = ops -> amplitude8n(pt, st, ops)
    end
    a = Fp[amplitude(ks11, pt.es, pt.cs)[1], ev(t8t8_monomials()), ev(eu)]
    append!(a, nB >= 1 ? [ev(X8_TR4), ev(X8_TR22)] : [z, z])
    append!(a, nB >= 2 ? [ev(B32_OP), ev(G2R3_COV)] : [z, z])
    return w .* a
end

"""
the same columns on a Ramond-Ramond state 'r': gravitons e = eps eps, and on the two Ramond-Ramond legs the components
of the product state with the weights of sugra_product (../susy/closed.jl): h_{m 11} / 8 and C_{mnp} / 8 on the same
leg (every amplitude is linear in the pair (e, c) of a leg).  All columns are evaluated (E with its Ricci terms).
Only the graded evaluator: the leg tensors are not built from vectors, which amplitude8n needs.
"""
function six_amplitudes_rr(P::Int, s::Int)
    EVAL[] == :nil || error("Ramond-Ramond states: only the graded evaluator (nilpotent.jl)")
    ks11, ks = point_ks(P); n = NPT[]; js, eps, rr = six_state(P, 'r', s, ks); e8 = Fp(1) / Fp(8)
    es = Matrix{Fp}[]; cs = Array{Fp,3}[]
    for i in 1:n
        if i in js
            comps = rr[findfirst(==(i), js)][3]                     # [((0,1,0), e, 0), ((0,0,1), 0, c)]
            (comps[1][1] == (0, 1, 0) && comps[2][1] == (0, 0, 1)) || error("unexpected components of make_leg")
            push!(es, e8 .* comps[1][2]); push!(cs, e8 .* comps[2][3])
        else
            v = vcat(eps[i], zero(Fp)); push!(es, v * transpose(v)); push!(cs, zeros(Fp, 11, 11, 11))
        end
    end
    pt = Point(join(i in js ? 'R' : 'h' for i in 1:n), ks11, copy(ks11), collect(1:n), [Int[] for _ in 1:n], es, cs)
    st = classical(pt); nf = nil_factors(pt, st); ev = ops -> amplitude_nil(pt, st, ops; nf = nf)
    eu = [(Fp(c), f) for (c, f) in EULER_FULL]
    return Fp[amplitude(ks11, es, cs)[1], ev(t8t8_monomials()), ev(eu), ev(X8_TR4), ev(X8_TR22), ev(B32_OP), ev(G2R3_COV)]
end

function run_amp(P::Int, kind::Char, block::Int, dir::String; per::Int = 1)
    t0 = time(); mkpath(dir); f = stem(dir, P) * "_amp_$(kind)_k$(block)_q$(per).txt"
    open(f * ".part", "w") do io
        for s in block*per+1:(block+1)*per
            a = six_amplitudes(P, kind, s)
            println(io, kind, " ", s, " ", join((x.v for x in a), " ")); flush(io)
            @printf("   state %c %d   (%.0f s)\n", kind, s, time() - t0); flush(stdout)
        end
    end
    mv(f * ".part", f; force = true)
end

"lines 'kind s v1 v2 ...' of all files of point P with the given infix, as a Dict (kind, s) => values"
function read_tagged(dir, P, infix)
    d = Dict{Tuple{Char,Int},Vector{Fp}}(); pre = basename(stem(dir, P)) * infix
    for f in filter(f -> startswith(f, pre) && endswith(f, ".txt"), readdir(dir)), l in readlines(joinpath(dir, f))
        x = split(l); d[(x[1][1], parse(Int, x[2]))] = Fp.(parse.(Int, x[3:end]))
    end
    return d
end

"""
the test on all states with both a row of the space and amplitudes: the space of supersymmetric combinations of the
operator columns that are not identically zero on these states, and whether the eleven-dimensional action lies in it.
flip: kinds whose rows enter with the opposite sign (a control of the Grassmann sign of the Ramond-Ramond states)
"""
function merge_six(P::Int, dir::String; flip::String = "")
    rows = read_tagged(dir, P, "_rows_"); amps = read_tagged(dir, P, "_amp_")
    tags = sort([t for t in keys(amps) if haskey(rows, t)])
    V = reduce(vcat, [Fp(t[1] in flip ? -1 : 1) .* permutedims(rows[t]) for t in tags]); A = reduce(vcat, [permutedims(amps[t]) for t in tags])
    rk(M) = rank_fp(M); r = rk(V)
    @printf("point %d: space of dimension %d; rank on all %d states %d, margin %d\n", P, size(V, 2), length(tags), r, length(tags) - r)
    for k in "gbcr"
        q = findall(t -> t[1] == k, tags); isempty(q) && continue
        @printf("   %c: %d states, rank %d; two-derivative amplitude in the space %s\n", k, length(q), rk(V[q, :]), rk(hcat(V[q, :], A[q, 1])) == rk(V[q, :]))
    end
    @printf("   two-derivative amplitude in the space on all states: %s\n", rk(hcat(V, A[:, 1])) == r)
    cols = A[:, 2:end]; act = findall(c -> any(!iszero, cols[:, c]), 1:size(cols, 2)); names = SIX_NAMES
    @printf("   non-zero columns: %s;  alone in the space: %s\n", join(names[act], ", "), join(["$(names[c]) $(rk(hcat(V, cols[:, c])) == r)" for c in act], ", "))
    K = kernel_modp(hcat(V, cols[:, act])); na = length(act)
    R, piv = rref_modp(Matrix(transpose(K[end-na+1:end, :]))); m = length(piv); R = R[1:m, :]
    @printf("   supersymmetric combinations: %d\n", m)
    for i in 1:m
        println("      ", join(["(" * string(rational_reconstruct(R[i, c])) * ") " * names[act[c]] for c in 1:na], " + "))
    end
    a11 = m > 0 && rk(vcat(R, permutedims(ACTION11[act]))) == m
    @printf("   the eleven-dimensional action t8t8R^4 + E/4 - 4 C[trR^4 - (trR^2)^2/4] + 16 B_(3.2) + G^2R^3 (on these columns) among them: %s\n", a11)
    five = act == 1:4 ? m == 2 && rk(vcat(R, Fp[1 -Fp(1)/Fp(4) 0 0; 0 1 -8 2])) == 2 : missing
    act == 1:4 && @printf("   the same span as at five points (t8t8R^4 - E/4, E - 8 C trR^4 + 2 C (trR^2)^2): %s\n", five)
    return (m = m, R = R, act = act, margin = length(tags) - r, action = a11, five = five)
end

if abspath(PROGRAM_FILE) == @__FILE__
    arg(a, d) = (i = findfirst(==(a), ARGS); i === nothing ? d : parse(Int, ARGS[i+1]))
    sarg(a, d) = (i = findfirst(==(a), ARGS); i === nothing ? d : ARGS[i+1])
    dir = sarg("--out", "six_r4"); NPT[] = arg("--n", 6); kind = sarg("--kind", "g")[1]
    "--assign" in ARGS && (EVAL[] = :assign)
    if "--space" in ARGS
        run_space(arg("--space", 1), dir; ng = arg("--g", 40), nb = arg("--b", 20), nc = arg("--c", 0), nr = arg("--r", 0))
    elseif "--rows" in ARGS
        run_rows(arg("--rows", 1), kind, arg("--from", 1):arg("--to", 1), dir)
    elseif "--amp" in ARGS
        run_amp(arg("--amp", 1), kind, arg("--block", 0), dir; per = arg("--per", 1))
    elseif "--merge" in ARGS
        merge_six(arg("--merge", 1), dir)
    end
end
