# test_packed.jl -- regression script of packed.jl (the eight-derivative evaluator on packed, sparse graded tensors).
#   K1  the join of two packed tensors against the contraction summed over index values, in every join mode
#   K2  the graded compounds Lambda^m of the inverse metric against the graded Leibniz determinant
#   K3  six points: every known operator, packed = nilpotent.jl, on an NS and a Ramond-Ramond state of (1,5,1)
#   K4  the value of a monomial does not depend on the order of the joins
# Every check has a control that fails.  Run in the background (about 24 min on one core, up to 9 GB: nilpotent.jl at six points;
# OPENBLAS_NUM_THREADS=1).
#   julia test_packed.jl
include(joinpath(@__DIR__, "system6.jl"))
const DK6 = POINT_DK[]                    # six points: system6.jl's kinematics; system7.jl sets three-dimensional momenta
include(joinpath(@__DIR__, "system7.jl"))
using Printf, Random
const NP = Ref(0); const NF = Ref(0); t0 = time()
function claim(name, ok)
    ok ? (NP[] += 1) : (NF[] += 1)
    @printf("%s  %s\n", ok ? "PASS" : "FAIL", name); flush(stdout)
end

# ---------------------------------------------------------------------------------------------------------------
# K1: joins against the sum over index values

"random packed tensor: groups of letters, a component on each subset, a fraction `dens` of its packed entries non-zero"
function rand_pt(rng, groups::Vector{String}, subsets::Vector{Int}, dens::Float64)
    gs = [collect(g) for g in groups]; N = prod(pk_dim(length(g)) for g in gs)
    blk = Dict{Int,SparseVector{Fp,Int}}()
    for P in subsets
        idx = sort(unique(rand(rng, 1:N, max(1, round(Int, dens * N)))))
        blk[P] = SparseVector(N, idx, Fp[Fp(rand(rng, 1:PRIME-1)) for _ in idx])
    end
    return PT(gs, Set{Char}(), blk, 1, 0)
end

"component of T on subset P at the index values `val` (letter => 1..11), by its antisymmetry"
function pt_val(T::PT, P::Int, val::Dict{Char,Int})
    haskey(T.blk, P) || return zero(Fp)
    lin = 1; stride = 1; neg = false
    for g in T.groups
        vs = [val[c] for c in g]; allunique(vs) || return zero(Fp)
        for i in eachindex(vs), j in i+1:length(vs); vs[i] > vs[j] && (neg = !neg); end
        lin += (pk_rank(pk_mask(vs)) - 1) * stride; stride *= pk_dim(length(g))
    end
    x = T.blk[P][lin]
    return neg ? -x : x
end

"the contraction of X and Y on subset R at the open index values `val`: the sum over the values of the common letters"
function brute(X::PT, Y::PT, R::Int, val::Dict{Char,Int})
    com = sort(intersect(pt_letters(X), pt_letters(Y))); s = zero(Fp)
    for (P, _) in X.blk, (Q, _) in Y.blk
        (P & Q == 0 && P | Q == R) || continue
        for cv in Iterators.product(ntuple(_ -> 1:PKD, length(com))...)
            v = copy(val); for (c, x) in zip(com, cv); v[c] = x; end
            s += pt_val(X, P, v) * pt_val(Y, Q, v)
        end
    end
    return s
end

"compare join_direct(X, Y) with the brute-force contraction at `ns` random open index values per result subset"
function check_join(rng, X::PT, Y::PT, ns::Int; perturb = false)
    J = join_direct(X, Y, M -> true)
    open = setdiff(union(pt_letters(X), pt_letters(Y)), intersect(pt_letters(X), pt_letters(Y)))
    sort(pt_letters(J)) == sort(open) || return false, 0
    Rs = unique([P | Q for P in keys(X.blk) for Q in keys(Y.blk) if P & Q == 0])
    nz = 0
    for R in Rs, _ in 1:ns
        val = Dict(c => rand(rng, 1:PKD) for c in open)
        a = pt_val(J, R, val); b = brute(X, Y, R, val)
        perturb && !iszero(b) && (b += one(Fp))
        a == b || return false, nz
        nz += !iszero(b)
    end
    return true, nz
end

let rng = MersenneTwister(11)
    # (groups of X, groups of Y, subsets of X, subsets of Y): blocks across groups, a block inside both groups, a
    # scalar result (the lookup side), a four-group split into single letters, three kept letters of a five-group
    cases = [(["ab", "cd"], ["bce", "f"], [1, 2, 3], [4, 2]), (["abc"], ["abd"], [1, 2], [4, 6]), (["ab", "c"], ["abc"], [1, 2, 3], [4, 8]),
             (["abcd"], ["ab", "c", "d"], [1, 2], [4, 8, 12]), (["abcde"], ["ab"], [1, 3], [4, 2]), (["a", "bcde"], ["bc", "ef"], [1], [2, 4])]
    ok = true; nzt = 0
    for (gx, gy, sx, sy) in cases
        X = rand_pt(rng, gx, sx, 0.3); Y = rand_pt(rng, gy, sy, 0.3)
        for mode in (:auto, :rows, :stream, :lookup)
            PK_MODE[] = mode
            r, nz = check_join(rng, X, Y, 6); ok &= r; nzt += nz
            r || @printf("   join %s * %s, mode %s: differs\n", join(gx, "|"), join(gy, "|"), mode)
        end
    end
    PK_MODE[] = :auto
    claim("K1 joins of packed tensors (6 index structures: blocks across groups, inside groups, scalar results, splittings of 4- and 5-groups) equal the sum over index values in all 4 join modes ($nzt non-zero values compared)",
          ok && nzt > 100)
    X = rand_pt(rng, ["ab", "c"], [1, 2], 0.3); Y = rand_pt(rng, ["abc"], [4], 0.3)
    claim("K1b control: the brute-force value plus one is not matched", !check_join(rng, X, Y, 6; perturb = true)[1])
end

# ---------------------------------------------------------------------------------------------------------------
# K2: compounds of the graded inverse metric against the Leibniz formula

"graded product of entries (subset => value), subsets of at most tmax legs"
function gmul(a::Dict{Int,Fp}, b::Dict{Int,Fp}, tmax::Int)
    c = Dict{Int,Fp}()
    for (S, x) in a, (U, y) in b
        (S & U == 0 && count_ones(S | U) <= tmax) || continue
        c[S|U] = get(c, S | U, zero(Fp)) + x * y
    end
    return c
end

permutations_m(m) = m == 1 ? [[1]] : [vcat(p[1:i-1], m, p[i:end]) for p in permutations_m(m - 1) for i in 1:m]
parity_m(σ) = isodd(count(σ[i] > σ[j] for i in eachindex(σ) for j in i+1:length(σ)))

let rng = MersenneTwister(12), tmax = 2
    gi = Dict{Int,Matrix{Fp}}(T => Fp[Fp(rand(rng, 0:PRIME-1)) for _ in 1:PKD, _ in 1:PKD] for T in (0, 1, 2, 4, 3, 5))
    pf = (ginv = gi, lam = Dict{Tuple{Int,Int},Dict{Int,SparseVector{Fp,Int}}}())
    entry(a, b) = Dict{Int,Fp}(T => M[a, b] for (T, M) in gi)
    function leibniz(J, K, m)                     # graded det g^{-1}[J, K]
        tot = Dict{Int,Fp}()
        for σ in permutations_m(m)
            p = Dict(0 => one(Fp))
            for i in 1:m; p = gmul(p, entry(J[i], K[σ[i]]), tmax); end
            sg = parity_m(σ)
            for (T, x) in p; tot[T] = get(tot, T, zero(Fp)) + (sg ? -x : x); end
        end
        return tot
    end
    ok = true; nzt = 0; bad = 0
    for m in 1:3
        L = lambda_m(pf, m, tmax); dm = pk_dim(m)
        for _ in 1:40
            J = sort(randperm(rng, PKD)[1:m]); K = sort(randperm(rng, PKD)[1:m])
            ref = leibniz(J, K, m); i = pk_rank(pk_mask(J)) + dm * (pk_rank(pk_mask(K)) - 1)
            for T in union(keys(ref), keys(L))
                a = haskey(L, T) ? L[T][i] * Fp(factorial(m)) : zero(Fp); b = get(ref, T, zero(Fp))
                ok &= a == b; nzt += !iszero(b)
                # control: Lambda^m with the indices J, K exchanged (g^{-1} is not symmetric here)
                j2 = pk_rank(pk_mask(K)) + dm * (pk_rank(pk_mask(J)) - 1)
                J != K && haskey(L, T) && L[T][j2] * Fp(factorial(m)) != b && (bad += 1)
            end
        end
    end
    claim("K2 Lambda^m (m = 1, 2, 3) of a graded matrix on two-leg subsets equals m! times the graded Leibniz determinant ($nzt non-zero entries)", ok && nzt > 200)
    claim("K2b control: with the two index sets exchanged (non-symmetric matrix) the entries differ", bad > 100)
end

# ---------------------------------------------------------------------------------------------------------------
# states of a class, as sys_amplitudes

"polarizations and point of a state of class `name` at point P (kind 'n' or 'R'), as sys_amplitudes"
function state_point(name, P, kind, idx, ks11, ks)
    legs = SYS6[name][1]; z = zero(Fp); e11 = vcat(zeros(Fp, 10), one(Fp)); n = NPT[]
    if kind == 'n'
        js, eps, ab = sys_state_n(name, P, idx, ks)
        pols = [i in js ? (x = ab[findfirst(==(i), js)]; [vcat(x[1], z), vcat(x[2], z), e11]) : [vcat(eps[i], z), vcat(eps[i], z)] for i in 1:n]
        nB = length(js)
    else
        g, t = divrem(idx, 1000)
        rr, bl, eps, ab, qs, bas = sys_config_R(name, P, g, ks)
        us, _ = sys_target_R(P, g, t, ks, rr, qs, bas)
        pols = [i in rr ? [vcat(u, z) for u in us[findfirst(==(i), rr)]] : i in bl ? (x = ab[findfirst(==(i), bl)]; [vcat(x[1], z), vcat(x[2], z), e11]) :
                [vcat(eps[i], z), vcat(eps[i], z)] for i in 1:n]
        nB = length(bl)
    end
    pt = point_from(legs, ks11, pols)
    return pt, classical(pt), (Fp(1) / Fp(2))^count(==('h'), legs) * Fp(-1)^nB
end


# K3, K4: six points (momenta in ten dimensions, as system6.jl)
let name = "g151"
    NPT[] = 6; POINT_DK[] = DK6; ks11, ks = point_ks(1); ops = SYS6[name][5]
    ok = true; nzt = 0; ctl = false
    for (kind, idx) in (('n', 1), ('R', 1001))
        pt, st, _ = state_point(name, 1, kind, idx, ks11, ks)
        nf = nil_factors(pt, st); pf = packed_factors(pt, st)
        for op in ops
            m = KNOWN6[op][1]()
            a = amplitude_nil(pt, st, m; nf = nf); b = amplitude_pk(pt, st, m; pf = pf)
            ok &= a == b; nzt += !iszero(a)
            a == b || @printf("   %s %c %d: nil %d packed %d\n", op, kind, idx, a.v, b.v)
            # control: the operator without its last monomial
            if op == "g142" && !ctl
                ctl = amplitude_pk(pt, st, m[1:end-1]; pf = pf) != a
            end
        end
        if kind == 'R'
            # K4: one (2,3,1) monomial with the two cheapest join orders of the cost model and the reverse of the first
            m = KNOWN6["g231"][1](); i = findfirst(x -> monomial_nil(x[2], nf) != zero(Fp), m)
            facs = m[i][2]; monomial_pk(facs, pf); (tg, lf, n, F, _) = PK_LAST[]
            trees = Any[last.(pk_order(tg, lf, n, F; kbest = 2)[1])...]; rev(t) = t isa Int ? t : (rev(t[2]), rev(t[1]))
            push!(trees, rev(trees[1]))
            vals = [monomial_pk(facs, pf; tree = t) for t in trees]
            claim("K4 a (2,3,1) monomial on R 1001 at six points has the same non-zero value with 3 join orders ($(join(string.(trees), ", ")))",
                  allequal(vals) && !iszero(vals[1]) && allunique(trees))
        end
    end
    claim("K3 six points, (1,5,1) states n 1 and R 1001: all $(length(ops)) known operators, packed = nilpotent.jl ($nzt non-zero)", ok && nzt >= 6)
    claim("K3b control: the (1,4,2) operator without its last monomial differs from nilpotent.jl's full operator", ctl)
end

@printf("\n%d passed, %d failed (%.0f s)\n", NP[], NF[], time() - t0)
NF[] == 0 || exit(1)
