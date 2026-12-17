# integrate.jl -- integrals over R^6 of the 51 M2 _|_ M2 structures on multi-centre harmonic functions, at high precision.
#
# H1 = 1 + sum_a q_a/|y - c_a e|^4,  H2 = 1 + sum_b p_b/|y - d_b e|^4, all centres on one axis e of R^6, so every
# integrand depends on (z, rho) and  int d^6y F = vol(S^4) int dz int_0^oo drho rho^4 F,  vol(S^4) = 8 pi^2/3.
# Structure s (structures51.txt) has the density  H1^(-1-n1) H2^(-1-n2) prod atoms^e  with the nine atoms
# uu uv vv uAu uAv vAv uBu uBv vBv (u = dH1, v = dH2, A = ddH1, B = ddH2); u, v lie in the (z, rho) plane, so the
# chains need only the plane block of the Hessians.
#
# Quadrature: the z axis is cut at the centres; tanh-sinh on finite pieces, exp-sinh on the two half-lines, exp-sinh
# on rho in (0, oo); product rule, step h, nodes kept while the weight exceeds 10^-(prec digits).  The corner
# singularities sit at rule endpoints.  Precision: BigFloat 192 bits (57 digits); the result at h and h/2 is printed
# with their difference.
#
# Usage:  julia --project=scripts/noforce scripts/noforce/integrate.jl CONFIGFILE [h]      (h default 1/16)
#         julia --project=scripts/noforce scripts/noforce/integrate.jl --selftest
# Config file lines:  label  f:z:q  f:z:q ...   (f = 1 or 2, z position on the axis, q > 0 charge; exact rationals ok)

using Printf

setprecision(BigFloat, 192)
const R = BigFloat

function read_structures(path)
    S = Vector{Tuple{Int,Int,Vector{Int}}}()
    for ln in eachline(path)
        startswith(ln, "#") && continue
        t = split(ln)
        push!(S, (parse(Int, t[2]), parse(Int, t[3]), parse.(Int, t[4:12])))
    end
    S
end

const STRUCTS = read_structures(joinpath(@__DIR__, "structures51.txt"))

parseR(s) = occursin("/", s) ? R(parse(BigInt, split(s, "/")[1])) / R(parse(BigInt, split(s, "/")[2])) : R(s)

struct Centre
    f::Int
    z::R
    q::R
end

function parse_config(tokens)
    cs = Centre[]
    for t in tokens
        a = split(t, ":")
        push!(cs, Centre(parse(Int, a[1]), parseR(a[2]), parseR(a[3])))
    end
    cs
end

# one-dimensional double-exponential rules: vector of (x, w)
function rule_finite(a::R, b::R, h::R)
    out = Tuple{R,R}[]
    hp = R(pi) / 2
    tiny = R(10)^(-60)
    k = 0
    while true
        added = false
        for s in (k == 0 ? (1,) : (1, -1))
            t = s * k * h
            u = hp * sinh(t)
            # x - a = (b - a)/(1 + exp(-2u)), b - x = (b - a)/(1 + exp(2u))
            xa = (b - a) / (1 + exp(-2u))
            w = h * (b - a) * hp * cosh(t) / (2 * cosh(u)^2)
            if w > tiny * (b - a) && xa > 0 && xa < b - a
                push!(out, (a + xa, w))
                added = true
            end
        end
        (!added && k > 0) && break
        k += 1
    end
    out
end

function rule_half(a::R, h::R, dir::Int)       # [a, oo) for dir = +1, (-oo, a] for dir = -1
    out = Tuple{R,R}[]
    hp = R(pi) / 2
    tiny = R(10)^(-60)
    k = 0
    while true
        added = false
        for s in (k == 0 ? (1,) : (1, -1))
            t = s * k * h
            e = exp(hp * sinh(t))
            w = h * hp * cosh(t) * e
            if (w > tiny && e < R(10)^60) && e > R(10)^(-60)
                push!(out, (a + dir * e, w))
                added = true
            end
        end
        (!added && k > 0) && break
        k += 1
    end
    out
end

# densities of the 51 structures at (z, rho), times rho^4
function densities!(out::Vector{R}, zbase::R, zoff::R, rho::R, cs::Vector{Centre})
    # dz = (zbase - c.z) + zoff, exact for the centre at zbase
    H = R[1, 1]
    g = [R[0, 0], R[0, 0]]
    M = [R[0 0; 0 0], R[0 0; 0 0]]
    for c in cs
        dz = (zbase - c.z) + zoff
        r2 = dz^2 + rho^2
        ir2 = 1 / r2
        f = c.q * ir2^2
        H[c.f] += f
        gg = -4 * f * ir2
        g[c.f][1] += gg * dz
        g[c.f][2] += gg * rho
        a = 24 * f * ir2^2
        b = -4 * f * ir2
        M[c.f][1, 1] += a * dz * dz + b
        M[c.f][1, 2] += a * dz * rho
        M[c.f][2, 2] += a * rho * rho + b
    end
    for k in 1:2
        M[k][2, 1] = M[k][1, 2]
    end
    u, v = g[1], g[2]
    bil(x, A, y) = x[1] * (A[1, 1] * y[1] + A[1, 2] * y[2]) + x[2] * (A[2, 1] * y[1] + A[2, 2] * y[2])
    at = R[u[1]*u[1]+u[2]*u[2], u[1]*v[1]+u[2]*v[2], v[1]*v[1]+v[2]*v[2],
           bil(u, M[1], u), bil(u, M[1], v), bil(v, M[1], v), bil(u, M[2], u), bil(u, M[2], v), bil(v, M[2], v)]
    iH1, iH2 = 1 / H[1], 1 / H[2]
    r4 = rho^4
    for (k, (n1, n2, e)) in enumerate(STRUCTS)
        val = r4 * iH1^(1 + n1) * iH2^(1 + n2)
        for j in 1:9
            e[j] > 0 && (val *= at[j]^e[j])
        end
        out[k] = val
    end
    out
end

# Decomposition (all radial ranges bounded, every corner singularity at a rule endpoint):
#  far region  |y - cen| > Rout = 2 max(extent, max q^(1/4)): polar about cen, r = Rout e^s, s in [0, oo) (exp-sinh),
#              theta in [0, pi] (tanh-sinh); analytic there (multipole expansion);
#  inner disk  cut by the midplanes between neighbouring centres into pieces, one per centre p_i; polar about p_i,
#              r in [0, r0] (tanh-sinh) and r = r0 e^s, s in [0, log(Rmax(theta)/r0)] (tanh-sinh), Rmax the distance
#              to the midplane or to the circle; theta split at pi/2 and where the midplane meets the circle.
#  dz drho = r dr dtheta, dr = r ds.
function integrate(cs::Vector{Centre}, h::R)
    ps = sort(unique([c.z for c in cs]))
    n = length(ps)
    cen = (ps[1] + ps[end]) / 2
    Rc = (ps[end] - ps[1]) / 2
    tau = maximum(c.q for c in cs)^(R(1) / 4)
    Rout = 2 * max(Rc, tau)
    tot = zeros(R, length(STRUCTS))
    buf = zeros(R, length(STRUCTS))
    hp = R(pi) / 2
    function acc!(zb, zo, rho, w)
        densities!(buf, zb, zo, rho, cs)
        @inbounds for k in eachindex(tot)
            tot[k] += w * buf[k]
        end
    end
    far_s = filter(x -> x[1] < 300, rule_half(R(0), h, +1))
    for (th, wth) in rule_finite(R(0), R(pi), h)
        c, sn = cos(th), sin(th)
        for (s, ws) in far_s
            r = Rout * exp(s)
            acc!(cen, r * c, r * sn, wth * ws * r * r)
        end
    end
    for i in 1:n
        del = ps[i] - cen
        a = i == 1 ? R(Inf) : (ps[i] - ps[i-1]) / 2
        b = i == n ? R(Inf) : (ps[i+1] - ps[i]) / 2
        r0 = isinf(min(a, b)) ? Rout / 4 : min(a, b) / 2
        rcirc = th -> -del * cos(th) + sqrt(Rout^2 - del^2 * sin(th)^2)
        pieces = Tuple{R,R,Function}[]
        if isinf(b)
            push!(pieces, (R(0), hp, rcirc))
        else
            ths = atan(sqrt(Rout^2 - (ps[i] + b - cen)^2), b)
            push!(pieces, (R(0), ths, th -> b / cos(th)))
            push!(pieces, (ths, hp, rcirc))
        end
        if isinf(a)
            push!(pieces, (hp, R(pi), rcirc))
        else
            ths = R(pi) - atan(sqrt(Rout^2 - (ps[i] - a - cen)^2), a)
            push!(pieces, (hp, ths, rcirc))
            push!(pieces, (ths, R(pi), th -> a / (-cos(th))))
        end
        inner = rule_finite(R(0), r0, h)
        for (lo, hi, Rf) in pieces
            for (th, wth) in rule_finite(lo, hi, h)
                c, sn = cos(th), sin(th)
                for (r, wr) in inner
                    acc!(ps[i], r * c, r * sn, wth * wr * r)
                end
                for (s, ws) in rule_finite(R(0), log(Rf(th) / r0), h)
                    r = r0 * exp(s)
                    acc!(ps[i], r * c, r * sn, wth * ws * r * r)
                end
            end
        end
    end
    tot .* (8 * R(pi)^2 / 3)
end

function convergence(cs::Vector{Centre})
    prev = nothing
    for h in (R(1) / 8, R(1) / 16, R(1) / 32)
        t0 = time()
        I = integrate(cs, h)
        if prev !== nothing
            @printf("  h = %s: max rel. change over the 51 structures %.3e  (%.1f s)\n", string(Float64(h)),
                    Float64(maximum(abs.(I .- prev)) / maximum(abs.(I))), time() - t0)
        end
        prev = I
    end
end

# ---------------------------------------------------------------- self test: one centre against the closed form
# H = 1 + q/r^4:  int d^6y H^-9 (u.u)^4 = pi^3 2^16 q^8 (1/2) q^(-17/2) sqrt(pi) Gamma(17/2) / (2 Gamma(9))
function selftest()
    q = R(3) / 2
    exact = R(pi)^3 * 2^16 * q^8 / 2 * q^(-R(17) / 2) * (R(pi) * 2027025 / 256) / (2 * 40320)   # sqrt(pi) Gamma(17/2) = pi 15!!/2^8
    for h in (R(1) / 4, R(1) / 8, R(1) / 16, R(1) / 32)
        t0 = time()
        I = integrate([Centre(1, R(0), q)], h)
        @printf("single centre, h = %s: rel. error of (u.u)^4 H^-9 = %.3e   (%.1f s)\n",
                string(Float64(h)), Float64(abs(I[1] / exact - 1)), time() - t0)
    end
end

function main()
    if length(ARGS) >= 1 && ARGS[1] == "--selftest"
        selftest()
        return
    end
    if length(ARGS) >= 1 && ARGS[1] == "--conv"
        cs = parse_config(ARGS[2:end])
        convergence(cs)
        return
    end
    h = length(ARGS) >= 2 ? parseR(ARGS[2]) : R(1) / 16
    for ln in eachline(ARGS[1])
        (isempty(strip(ln)) || startswith(ln, "#")) && continue
        t = split(ln)
        cs = parse_config(t[2:end])
        t0 = time()
        I1 = integrate(cs, h)
        I2 = integrate(cs, h / 2)
        err = maximum(abs.(I1 .- I2)) / maximum(abs.(I2))
        @printf("CONF %s h=%s maxrel_diff=%.3e time=%.1f\n", t[1], string(Float64(h / 2)), Float64(err), time() - t0)
        println("INT ", t[1], " ", join([@sprintf("%.50e", x) for x in I2], " "))
        flush(stdout)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
