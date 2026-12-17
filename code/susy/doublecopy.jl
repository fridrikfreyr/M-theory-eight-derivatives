# The four-point amplitudes of eleven-dimensional supergravity on a ten-dimensional slice of momenta, compared
# with the double copy of ten-dimensional super-Yang-Mills amplitudes (type IIA).  Exact modulo a prime.
#
#   julia doublecopy.jl [--five] [--points N] [--seed S] [--cscoef c]
#
# A leg of the double copy is a product state: NS (eps, epst) with eps.epst = 0, or RR (u, ut) with opposite
# chiralities.  Its eleven-dimensional content is a sum of two fields:
#   NS:  graviton  e = (eps epst + epst eps)/2          and   C_{mn 11} = cB (eps_m epst_n - eps_n epst_m)/2
#   RR:  graviton  e_{m 11} = c2 a_m,  k ^ a = F2       and   C_{mnp} = c4 c_{mnp},  k ^ c = F4
# with F2_{mn} = ut C Gamma_{mn} u,  F4_{mnpq} = ut C Gamma_{mnpq} u.  The constants cB, c2, c4 and the overall
# constant K in  M_sugra = K s12 A(1234) At(1243)  (at five points: K [s12 s34 A(12345) At(21435) + s13 s24 A(13245) At(31425)])  are not assumed: for every monomial cB^a c2^b c4^c the sum of the
# supergravity amplitudes is a column, and the double copy must lie in their span with coefficients that factorize.
include("../sugra/Sugra.jl"); include("../contact/Contact.jl"); include("SYM.jl")
using .Sugra, .Contact, .SYM, Random, Printf
const Q = Rational{BigInt}
const D11 = 11

rvec(rng, n) = Fp.([Sugra.rq(rng, 4) for _ in 1:n])
mdot(a, b) = SYM.mdot(a, b)
lower(m) = m == 1 ? -1 : 1

"left state, right state and the two eleven-dimensional components [(monomial, e, c)] of a leg"
function make_leg(rng, k::Vector{Fp}, kind::Char)
    e11 = zeros(Fp, D11, D11); c11 = zeros(Fp, D11, D11, D11)
    e11b = zeros(Fp, D11, D11); c11b = zeros(Fp, D11, D11, D11)
    q = rvec(rng, 10); kq = mdot(k, q)
    while iszero(kq)                           # small random entries: k.q = 0 happens with momenta in few dimensions
        q = rvec(rng, 10); kq = mdot(k, q)     # (redraws only then: every state drawn before is unchanged)
    end
    if kind == 'N'
        v = rvec(rng, 10); ep = v .- (mdot(v, k) / kq) .* q
        while iszero(mdot(ep, ep))
            v = rvec(rng, 10); ep = v .- (mdot(v, k) / kq) .* q
        end
        w = rvec(rng, 10); et = w .- (mdot(w, k) / kq) .* q
        et = et .- (mdot(et, ep) / mdot(ep, ep)) .* ep
        for m in 1:10, n in 1:10
            e11[m, n] = (ep[m] * et[n] + et[m] * ep[n]) / Fp(2)
            b = (ep[m] * et[n] - et[m] * ep[n]) / Fp(2)
            c11b[m, n, 11] = b; c11b[n, 11, m] = b; c11b[11, m, n] = b
            c11b[n, m, 11] = -b; c11b[m, 11, n] = -b; c11b[11, n, m] = -b
        end
        return (:b, ep), (:b, et), [((1, 0, 0), e11b, c11b), ((0, 0, 0), e11, c11)]
    end
    u = weyl(slash(k, rvec(rng, 32)), +1); ut = weyl(slash(k, rvec(rng, 32)), -1)
    qu = [lower(m) * q[m] for m in 1:10]                                  # q with upper index
    # a_m = - F_{mn} q^n / (k.q),   c_{npr} = q^m F_{mnpr} / (k.q)   (lower indices)
    a = zeros(Fp, 10)
    for m in 1:10, n in 1:10
        m == n && continue
        a[m] -= lower(m) * lower(n) * SYM.cgam(ut, (m, n), u) * qu[n] / kq
    end
    for m in 1:10
        e11[m, 11] = a[m]; e11[11, m] = a[m]
    end
    for n in 1:10, p in n+1:10, r in p+1:10
        x = zero(Fp)
        for m in 1:10
            (m == n || m == p || m == r) && continue
            x += qu[m] * lower(m) * lower(n) * lower(p) * lower(r) * SYM.cgam(ut, (m, n, p, r), u)
        end
        x /= kq
        c11b[n, p, r] = x; c11b[p, r, n] = x; c11b[r, n, p] = x
        c11b[p, n, r] = -x; c11b[n, r, p] = -x; c11b[r, p, n] = -x
    end
    return (:f, u), (:f, ut), [((0, 1, 0), e11, c11), ((0, 0, 1), e11b, c11b)]
end

"double copy and the supergravity amplitudes by monomial, at one random point"
function point(rng, kinds::String; cscoef = 1)
    n = length(kinds)
    ks11 = [Fp.(k) for k in random_kinematics(rng, n, D11; dk = 10)]
    ks = [k[1:10] for k in ks11]
    L = Any[]; R = Any[]; comps = Any[]
    for i in 1:n
        l, r, c = make_leg(rng, ks[i], kinds[i]); push!(L, l); push!(R, r); push!(comps, c)
    end
    s12 = mdot(ks[1] .+ ks[2], ks[1] .+ ks[2])
    nf = count(==('R'), kinds)
    sgn = isodd(nf * (nf - 1) ÷ 2) ? -1 : 1                               # (th1 tht1)(th2 tht2).. -> (th1 th2..)(tht1 tht2..)
    sij(i, j) = mdot(ks[i] .+ ks[j], ks[i] .+ ks[j])
    dc = n == 4 ? sgn * s12 * amp(ks, L, [1, 2, 3, 4]) * amp(ks, R, [1, 2, 4, 3]) :
         sgn * (sij(1, 2) * sij(3, 4) * amp(ks, L, [1, 2, 3, 4, 5]) * amp(ks, R, [2, 1, 4, 3, 5]) +
                sij(1, 3) * sij(2, 4) * amp(ks, L, [1, 3, 2, 4, 5]) * amp(ks, R, [3, 1, 4, 2, 5]))
    sug = Dict{NTuple{3,Int},Fp}()
    for choice in Iterators.product(ntuple(_ -> 1:2, n)...)
        mono = (0, 0, 0); es = Matrix{Fp}[]; cs = Array{Fp,3}[]
        for i in 1:n
            mo, e, c = comps[i][choice[i]]
            mono = mono .+ mo; push!(es, e); push!(cs, c)
        end
        M, _ = amplitude(ks11, es, cs; cscoef = cscoef)
        sug[mono] = get(sug, mono, zero(Fp)) + M
    end
    return dc, sug
end

function run_sector(kinds::String; npts = 12, seed = 1, cscoef = 1)
    rng = MersenneTwister(seed); t0 = time()
    pts = [point(rng, kinds; cscoef = cscoef) for _ in 1:npts]
    monos = sort(collect(keys(pts[1][2])))
    monos = [m for m in monos if any(!iszero(p[2][m]) for p in pts)]
    A = Fp[p[2][m] for p in pts, m in monos]; b = Fp[p[1] for p in pts]
    r, _ = rank_modp!(copy(A)); rb, _ = rank_modp!(hcat(A, b))
    @printf("%s (cscoef %s): %d monomials non-zero, rank %d on %d points, with the double copy appended %d  -> %s   (%.0f s)\n",
            kinds, string(cscoef), length(monos), r, npts, rb, rb == r ? "IN the span" : "NOT in the span", time() - t0)
    out = Dict{NTuple{3,Int},Any}()
    if rb == r && r == length(monos)
        _, rows = rank_modp!(Matrix(transpose(A)))
        x = solve_modp(A[rows, :], b[rows])
        for (i, m) in enumerate(monos)
            rr = rational_reconstruct(x[i]); out[m] = rr
            @printf("   cB^%d c2^%d c4^%d :  %s\n", m[1], m[2], m[3], rr === nothing ? "? ($(x[i]))" : string(rr))
        end
    end
    flush(stdout)
    return rb == r, out
end

function main()
    npts = 12; seed = 1; cs = 1
    for (i, a) in enumerate(ARGS)
        a == "--points" && (npts = parse(Int, ARGS[i+1]))
        a == "--seed" && (seed = parse(Int, ARGS[i+1]))
        a == "--cscoef" && (cs = parse(Int, ARGS[i+1]))
    end
    sectors = "--five" in ARGS ? ("NNNNN", "NNNRR", "RNRNN", "NRRRR", "RRNRR") : ("NNNN", "NNRR", "RRNN", "NRNR", "RNNR", "RRRR")
    for kinds in sectors
        run_sector(kinds; npts = npts, seed = seed, cscoef = cs)
    end
end
isdefined(Main, :TESTING) || main()
