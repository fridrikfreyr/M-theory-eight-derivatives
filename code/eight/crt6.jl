# crt6.jl -- exact rationals of a solution known modulo several primes: Chinese remaindering, then rational
# reconstruction, first with balanced bounds and then through the common denominator of the entries already found; a
# further prime, not used in the reconstruction, verifies the result.
#   julia crt6.jl sol_p1.txt sol_p2.txt [...] [--check sol_p3.txt] [--out rationals.txt]
# Solution files as written by `system6.jl <class> --merge --save FILE`: a line "# <class> prime <p>", then one residue
# per line.  Standard library only (BigInt).
using Printf

function read_sol(f)
    ls = readlines(f); p = parse(BigInt, split(ls[1])[end])
    return p, [parse(BigInt, l) for l in ls[2:end] if !isempty(l)]
end

"x = n/d with |n| <= N, 0 < d <= D and n = d a mod M, or nothing (extended Euclid on (M, a))"
function ratrec(a::BigInt, M::BigInt, N::BigInt, D::BigInt)
    r0, r1 = M, mod(a, M); t0, t1 = big(0), big(1)
    while r1 > N
        q = div(r0, r1); r0, r1 = r1, r0 - q * r1; t0, t1 = t1, t0 - q * t1
    end
    (t1 == 0 || abs(t1) > D || gcd(r1, t1) != 1) && return nothing
    return t1 > 0 ? r1 // t1 : (-r1) // (-t1)
end

"residues mod the product of the primes"
function crt(ps::Vector{BigInt}, xs::Vector{Vector{BigInt}})
    M = big(1); a = zeros(BigInt, length(xs[1]))
    for (p, x) in zip(ps, xs)
        u = invmod(M % p, p); a = [ai + M * mod((xi - ai) * u, p) for (ai, xi) in zip(a, x)]; M *= p
    end
    return mod.(a, M), M
end

"""
rationals from residues a mod M.  A random residue has a fraction n/d with |n| <= N, d <= D with probability about
1.2 N D / M (about 61% at the balanced bound N = D = sqrt(M/2)), so every attempt keeps N D <= M / 2^margin (false
reconstructions about 1.2 2^-margin per entry): pass 1 with N = D = sqrt(M / 2^margin); then, with L the common
denominator of what was found, every remaining entry is tried as (L x) mod M = n/d with d <= dmax, N d <= M / 2^margin,
repeated while L grows.  A further prime must still verify the result.
"""
function reconstruct(a::Vector{BigInt}, M::BigInt; margin::Int = 20, dmax::BigInt = big(100))
    Mm = M >> margin; B = isqrt(Mm)
    x = Union{Nothing,Rational{BigInt}}[ratrec(ai, M, B, B) for ai in a]; n1 = count(!isnothing, x)
    L = big(1)
    while true
        Lnew = foldl(lcm, (denominator(r) for r in x if r !== nothing); init = big(1))
        Lnew == L && break
        L = Lnew
        for i in eachindex(a)
            x[i] === nothing || continue
            r = ratrec(mod(L * a[i], M), M, Mm ÷ dmax, dmax); r === nothing || (x[i] = r / L)
        end
    end
    return x, n1, L
end

"the rationals x reduced mod p agree with the residues y"
agree_mod(x, p::BigInt, y::Vector{BigInt}) = all(r !== nothing && mod(numerator(r) * invmod(denominator(r), p), p) == yi for (r, yi) in zip(x, y))

if abspath(PROGRAM_FILE) == @__FILE__
    sarg(a) = (i = findfirst(==(a), ARGS); i === nothing ? "" : ARGS[i+1])
    chk = sarg("--check"); out = sarg("--out")
    files = [f for (i, f) in enumerate(ARGS) if !startswith(f, "--") && (i == 1 || !(ARGS[i-1] in ("--check", "--out")))]
    sols = read_sol.(files); ps = [s[1] for s in sols]; a, M = crt(ps, [s[2] for s in sols])
    x, n1, L = reconstruct(a, M)
    nr = count(!isnothing, x); hb = maximum((max(abs(numerator(r)), denominator(r)) for r in x if r !== nothing); init = big(0))
    @printf("%d entries, primes %s, modulus %.3e: %d reconstruct directly, %d in all (common denominator %s); largest |numerator| or denominator %s\n",
            length(a), join(string.(ps), ", "), Float64(M), n1, nr, string(L), string(hb))
    if chk != ""
        p3, y = read_sol(chk)
        ok = nr == length(x) && agree_mod(x, p3, y)
        @printf("check at the prime %s: %s\n", string(p3), nr < length(x) ? "not all entries reconstructed" : ok ? "all entries agree" : "DISAGREE")
    end
    if out != "" && nr == length(x)
        open(out, "w") do io; println(io, "# primes ", join(string.(ps), " "), chk == "" ? "" : "; checked at $(chk)"); foreach(r -> println(io, r), x); end
    end
end
