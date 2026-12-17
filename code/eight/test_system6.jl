# test_system6.jl -- regression script of system6.jl (the system of a class at any multiplicity) and of the pruning of
# nilpotent.jl by three-form legs.  Run in the background (about 45 min on one core, 4 GB; OPENBLAS_NUM_THREADS=1).
#   julia test_system6.jl
include(joinpath(@__DIR__, "system6.jl"))
using Random
const NP = Ref(0); const NF = Ref(0); t0 = time()
function claim(name, ok)
    ok ? (NP[] += 1) : (NF[] += 1)
    @printf("%s  %s\n", ok ? "PASS" : "FAIL", name); flush(stdout)
end

# S1: the whole chain at five points (stored spaces, NS states and Ramond-Ramond configurations, graded evaluator,
# contact orbits, elimination per point) for (2,3,1) against the solution of system5.jl
let dir = mktempdir(), name = "g231"
    NPT[] = 5
    redirect_stdout(devnull) do
        for P in 21:24
            run_space(P, dir; ng = 1, nb = 1)
            run_sys_rows(name, P, 'n', 1, 20, dir); run_sys_rows(name, P, 'R', 1, 2, dir; nt = 8)
            run_sys_amp(name, P, 'n', 1, 20, dir); run_sys_amp(name, P, 'R', 1, 2, dir; nt = 8)
        end
    end
    res = merge_sys(name, dir)
    claim("S1 system6.jl at five points, (2,3,1) on NS and Ramond-Ramond states: orbits of full rank (42) in the conditions, two-derivative amplitude in the space, solution equal to that of system5.jl (its report, solution5)",
          res["rank"] == 42 && res["two"] && haskey(res, "rational") && res["rational"] == solution5("g231"))
    w = [KNOWN6[k][2] for k in SYS6[name][5]]; w[5] = 8 // 1
    claim("S1b control: with the coefficient of B_(3.2) 8 instead of 16 there is no solution", !merge_sys(name, dir; weights = w)["consistent"])
    # S6: one operator column alone (run_sys_col) equals that column of the full amplitudes, and merge_sys(...; col)
    # with it gives the same solution; control: one entry of the column changed leaves no solution
    redirect_stdout(devnull) do
        for P in 21:24; run_sys_col(name, P, 'n', 1, 20, dir; op = "Lodd"); run_sys_col(name, P, 'R', 1, 2, dir; nt = 8, op = "Lodd"); end
    end
    jc = 1 + findfirst(==("Lodd"), SYS6[name][5]); A = sys_read(dir, name, "_amp_"); Cv = sys_read(dir, name, "_col_Lodd_")
    rc = merge_sys(name, dir; col = "Lodd")
    claim("S6 one operator column alone (L_odd) equals that column of the full amplitudes on all $(length(A)) states, and the merge with it gives the same solution",
          keys(A) == keys(Cv) && all(A[t][jc] == Cv[t][1] for t in keys(A)) && any(!iszero, (Cv[t][1] for t in keys(Cv))) &&
          rc["consistent"] && get(rc, "rational", nothing) == solution5("g231"))
    f = first(filter(f -> occursin("_col_Lodd_R", f), readdir(dir))); ls = readlines(joinpath(dir, f)); x = split(ls[1])
    ls[1] = join([x[1], x[2], string(mod(parse(Int, x[3]) + 1, PRIME))], " "); write(joinpath(dir, f), join(ls, "\n") * "\n")
    claim("S6b control: with one entry of the separate column changed there is no solution", !merge_sys(name, dir; col = "Lodd")["consistent"])
    # S4: the rows of NS states with all orderings in one call of the evaluator (shared tables) equal the explicit sum
    S, ks = load_space(21, dir); js1 = SYS6[name][1]; nB = count(==('C'), js1); ss = 1:3; V = zeros(Fp, length(ss), length(S.C)); Vu = copy(V)
    for sg in Iterators.product(ntuple(_ -> (1, -1), nB)...)
        L = Any[]; R = Any[]
        for s in ss
            js, eps, ab = sys_state_n(name, 21, s, ks); l = Any[(:b, e) for e in eps]; r = copy(l)
            for (q, j) in enumerate(js)
                x, y = sg[q] == 1 ? ab[q] : reverse(ab[q]); l[j] = (:b, x); r[j] = (:b, y)
            end
            push!(L, l); push!(R, r)
        end
        E = evaluate_closed_fast(S, L, R); V .+= Fp(prod(sg; init = 1)) .* E; Vu .+= E
    end
    W = sys_rows_n(S, name, 21, ss, ks)
    claim("S4 NS rows, all orderings of the B-fields in one evaluator call, equal the sum over orderings evaluated one by one (five points, three states, 8 orderings)", W == V && any(!iszero, V))
    claim("S4b control: without the signs of the orderings (symmetric instead of antisymmetric B-fields) the rows differ", W != Vu)
    # S5: states with four Ramond-Ramond legs ('Q', Grassmann sign +1) together with two-leg ones ('R'), (0,5,3) at one
    # point: too few states to fix the class, so the claim is on the affine family reported by merge_sys
    n2 = "g053"; sol = [fr(q) for q in solution5(n2)]
    redirect_stdout(devnull) do
        for k in ('R', 'Q'); run_sys_rows(n2, 21, k, 1, 1, dir; nt = 8); run_sys_amp(n2, 21, k, 1, 1, dir; nt = 8); end
    end
    r5 = merge_sys(n2, dir); infam(x) = rank_fp(hcat(r5["kernel"], x - r5["particular"])) == rank_fp(r5["kernel"])
    claim("S5 four-leg Ramond-Ramond states with two-leg ones, (0,5,3) at five points: two-derivative amplitude in the space, conditions consistent, solution of system5.jl (solution5) in the affine family",
          r5["two"] && r5["consistent"] && r5["rank"] > 0 && infam(sol))
    claim("S5b control: with the Grassmann sign of the four-leg states flipped the two-derivative amplitude is not in the space", !merge_sys(n2, dir; flip = "Q")["two"])
    claim("S5c control: the solution shifted by a random vector is not in the family", !infam(sol .+ Fp.(rand(MersenneTwister(5), 1:1000, length(sol)))))
    NPT[] = 6
end

# S2: the pruning of nilpotent.jl by three-form legs leaves every value unchanged (against amplitude8n)
let rng = MersenneTwister(77), ok = true, zero33 = false
    for (legs, m) in [("hhCCC", L_ODD), ("hhCCC", KNOWN6["B33"][1]()), ("hCCCC", KNOWN6["B33"][1]()[1:2]), ("hhhCC", B32_OP[1:3]),
                      ("hhhhC", X8_TR4), ("hhCCC", cov_operator("g231")[1:3]), ("hCCCC", cov_operator("g142")[1:3]),
                      ("CCCCC", cov_operator("g053")[1:3])]
        pt = make_point8(rng, legs); st = classical(pt); a = amplitude_nil(pt, st, m)
        ok &= a == amplitude8n(pt, st, m); legs == "hhCCC" && length(m) == 10 && (zero33 = iszero(a))
    end
    claim("S2 graded evaluator with pruning by three-form legs (and, for epsilon monomials, wedges of disjoint sets only and the cheapest join order) equals amplitude8n (L_odd, B_(3.3), B_(3.2), eps C tr R^4, covariant (2,3,1), (1,4,2), (0,5,3)); B_(3.3) on hhCCC zero", ok && zero33)
end

# S7: the exact modular product of nilpotent.jl (Float64 products of 16-bit halves, one reduction, reused work arrays)
# against Int128 arithmetic, entries up to p - 1 and inner dimension 4096; twice in a row (reused arrays of another
# size in between); control: one entry of A changed changes the product
let rng = MersenneTwister(7), naive(A, B) = [Fp(Int64(mod(sum(Int128(A[i, k].v) * B[k, j].v for k in axes(A, 2)), PRIME)), Val(:raw)) for i in axes(A, 1), j in axes(B, 2)]
    A = [Fp(rand(rng, [0, 1, PRIME - 1, PRIME - 2, rand(rng, 0:PRIME-1)]), Val(:raw)) for _ in 1:7, _ in 1:4096]
    B = [Fp(rand(rng, [0, 1, PRIME - 1, rand(rng, 0:PRIME-1)]), Val(:raw)) for _ in 1:4096, _ in 1:5]
    A[1, :] .= Fp(PRIME - 1, Val(:raw)); B[:, 1] .= Fp(PRIME - 1, Val(:raw))
    M1 = mm_modp(A, B); mm_modp(B, permutedims(B)); M2 = mm_modp(A, B); A2 = copy(A); A2[3, 17] += one(Fp)
    claim("S7 exact modular product (mm_modp, mm_halves) equals Int128 arithmetic, entries up to p - 1, inner dimension 4096, repeated after another size", M1 == naive(A, B) && M2 == M1)
    claim("S7b control: one entry of A changed changes the product", mm_modp(A2, B) != M1)
end

# S8: crt6.jl on planted rationals (denominators 98765 k, k in 1, 2, 3, 4, 6, 12; numerators up to 10^6, ten of them
# up to 3 10^9): two primes give them back (the large ones only through the common denominator), a third agrees;
# controls: one prime does not give them, a changed residue at the third prime disagrees
include(joinpath(@__DIR__, "crt6.jl"))
let rng = MersenneTwister(8), ps = big.([2147483647, 2147483587, 2147483579])
    x = [Rational{BigInt}(rand(rng, i <= 10 ? (-3 * 10^9:3 * 10^9) : (-10^6:10^6)), big(98765) * rand(rng, [1, 2, 3, 4, 6, 12])) for i in 1:300]
    red(p) = [mod(numerator(r) * invmod(denominator(r), p), p) for r in x]
    a, M = crt(ps[1:2], [red(ps[1]), red(ps[2])]); y, n1, L = reconstruct(a, M)
    claim("S8 crt6.jl: 300 planted rationals (denominators about 10^6, ten numerators about 10^9) from two primes ($n1 directly, the rest through the common denominator $L), and they agree at a third prime",
          all(!isnothing, y) && y == x && n1 < 300 && agree_mod(y, ps[3], red(ps[3])))
    y1, _, _ = reconstruct(red(ps[1]), ps[1]); y3 = red(ps[3]); y3[5] = mod(y3[5] + 1, ps[3])
    claim("S8b control: one prime does not give them, and one residue changed at the third prime disagrees", y1 != x && !agree_mod(y, ps[3], y3))
end

# S3: the epsilon operators vanish on six-point NS states with an even number of B-fields (the skip in sys_amplitudes)
let name = "g240", P = 1
    NPT[] = 6; ks11, ks = point_ks(P); reps, grp = sys_orbits(name); names = SYS6[name][5]
    eo = [k for k in names if any(f -> startswith(f, "E:"), KNOWN6[k][1]()[1][2])]
    ops = [KNOWN6[k][1]() for k in names]
    SKIP_EPS[] = false; a = sys_amplitudes(name, P, 'n', 1, ks11, ks, reps, grp, ops); SKIP_EPS[] = true
    b = sys_amplitudes(name, P, 'n', 1, ks11, ks, reps, grp, ops)
    claim("S3 six points, hhCCCC NS state: the epsilon operators ($(join(eo, ", "))) computed are zero, and the columns with the skip are identical", a == b && length(eo) >= 3)
    claim("S3b control: the state is not trivial (two-derivative amplitude, t8t8R^4, B_(3.3), (1,4,2) and contact orbits non-zero)",
          all(!iszero, a[[1, 1 + findfirst(==("t8t8R^4"), names), 1 + findfirst(==("B33"), names), 1 + findfirst(==("g142"), names)]]) && any(!iszero, a[2+length(names):end]))
end

# S3c: the operators without epsilon vanish on six-point NS states with an odd number of B-fields (hCCCCC, five B-fields;
# the skip in sys_amplitudes); computed on every such operator of (1,5,1) and, as the control, on L_odd (with epsilon)
let name = "g151", P = 1
    NPT[] = 6; ks11, ks = point_ks(P); reps, grp = sys_orbits(name)
    ne = [k for k in SYS6[name][5] if !any(f -> startswith(f, "E:"), KNOWN6[k][1]()[1][2])]; ops = [KNOWN6[k][1]() for k in vcat(ne, ["Lodd"])]
    SKIP_EPS[] = false; a = sys_amplitudes(name, P, 'n', 1, ks11, ks, reps, grp, ops); SKIP_EPS[] = true
    b = sys_amplitudes(name, P, 'n', 1, ks11, ks, reps, grp, ops)
    claim("S3c six points, hCCCCC NS state: the operators without epsilon ($(join(ne, ", "))) computed are zero, and the columns with the skip are identical",
          a == b && length(ne) >= 5 && all(iszero, a[2:1+length(ne)]))
    claim("S3d control: the state is not trivial (L_odd, with epsilon, and contact orbits non-zero)", !iszero(a[2+length(ne)]) && any(!iszero, a[3+length(ne):end]))
end

@printf("\n%d claims: %d PASS, %d FAIL   (%.0f s)\n", NP[] + NF[], NP[], NF[], time() - t0)
exit(NF[] == 0 ? 0 : 1)
