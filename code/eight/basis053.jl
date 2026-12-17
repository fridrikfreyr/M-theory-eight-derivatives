# basis053.jl -- a well-conditioned covariant basis for (0,5,3): from candidate runs of covariant5.jl at two primes (the
# same points), the coordinates of every candidate in the basis of the 72 independent orbits, reconstructed as rationals
# at the first prime and verified at the second; the candidates with all coordinates small ("clean") are kept, a basis
# is chosen among them, and the solution of system5.jl (solution5, exact) is expanded in it in exact rational arithmetic.
#   julia basis053.jl DIRS1 DIRS2 [--bound B] [--write]
#       DIRS1, DIRS2: comma-separated candidate-run directories at 2^31-1 and at 2147483587 (same order, same runs)
#       --bound B: numerator and denominator of a clean coordinate below B (default 4096); --write: basis_g053.txt
isdefined(Main, :COVTYPE) || include(joinpath(@__DIR__, "covariant5.jl"))
using Printf, LinearAlgebra
const P1 = 2147483647; const P2 = 2147483587

"rows (points) of orbit values and candidate values of the runs in `dirs` at prime p, on the blocks present in all"
function load_runs(dirs::Vector{String}, p::Int)
    blk(dir) = Dict(parse(Int, match(r"_c(\d+)\.txt$", f)[1]) => joinpath(dir, f) for f in readdir(dir) if startswith(f, "g053_p$(p)_c") && endswith(f, ".txt"))
    B = [blk(d) for d in dirs]; common = sort(collect(intersect(Set.(keys.(B))...)))
    hd = [split(readlines(first(values(b)))[1]) for b in B]
    runs = [(parse(Int, h[findfirst(==("candidates"), h)+1]), parse(Int, h[findfirst(==("cseed"), h)+1]), "links" in h) for h in hd]
    nO = parse(Int, hd[1][findfirst(==("orbits"), hd[1])+1])
    rows = [reduce(vcat, [(v = parse.(Int, split(readlines(B[i][b])[2])); i == 1 ? v : v[nO+1:end]) for i in eachindex(dirs)]) for b in common]
    return reduce(hcat, rows)', nO, runs, common
end

"solve O X = C mod p for X (O of full column rank), by elimination on [O C] with the arithmetic of the prime p"
function coords_modp(O::AbstractMatrix{Int}, C::AbstractMatrix{Int}, p::Int)
    A = mod.(Int128.(hcat(O, C)), p); m, n = size(A); nO = size(O, 2); r = 0
    for c in 1:nO
        piv = findfirst(i -> A[i, c] != 0, r+1:m); piv === nothing && error("orbit columns not independent")
        piv += r; r += 1; A[[r, piv], :] = A[[piv, r], :]
        inv = invmod(A[r, c], p); A[r, :] = mod.(A[r, :] .* inv, p)
        for i in 1:m
            i != r && A[i, c] != 0 && (A[i, :] = mod.(A[i, :] .- A[i, c] .* A[r, :], p))
        end
    end
    all(iszero, A[nO+1:end, nO+1:end]) || error("candidates not in the span of the orbits")
    return Int.(A[1:nO, nO+1:end])
end

"rational reconstruction of x mod p with |num|, den < bound, or nothing"
function ratrec(x::Integer, p::Integer, bound::Integer)
    r0, r1 = BigInt(p), BigInt(mod(x, p)); s0, s1 = BigInt(0), BigInt(1)
    while r1 >= bound
        q = div(r0, r1); r0, r1 = r1, r0 - q * r1; s0, s1 = s1, s0 - q * s1
    end
    (s1 == 0 || abs(s1) >= bound) && return nothing
    q = r1 // s1; return (abs(numerator(q)) < bound && denominator(q) < bound) ? q : nothing
end
modp(q::Rational, p) = mod(numerator(q) * invmod(mod(denominator(q), p), p), p)

function main(dirs1, dirs2; bound = 4096, write = false)
    M1, nO, runs, b1 = load_runs(dirs1, P1); M2, _, runs2, b2 = load_runs(dirs2, P2)
    runs == runs2 || error("the candidate runs differ between the primes")
    X1 = coords_modp(M1[:, 1:nO], M1[:, nO+1:end], P1); X2 = coords_modp(M2[:, 1:nO], M2[:, nO+1:end], P2)
    cands = reduce(vcat, [candidates("g053"; ncand = nc, cseed = cs, links = lk) for (nc, cs, lk) in runs]); nc = length(cands)
    @printf("points %d (prime 1), %d (prime 2); %d orbits; %d candidates from runs %s\n", length(b1), length(b2), nO, nc, join(string.(runs), " "))
    # coordinates as rationals: reconstructed at prime 1 within the bound, verified at prime 2
    Q = Matrix{Union{Nothing,Rational{BigInt}}}(nothing, nO, nc)
    for j in 1:nc, i in 1:nO
        q = ratrec(X1[i, j], P1, bound); Q[i, j] = (q !== nothing && modp(q, P2) == X2[i, j]) ? q : nothing
    end
    zero_c = [j for j in 1:nc if all(iszero, X1[:, j])]; clean = [j for j in 1:nc if !(j in zero_c) && all(!isnothing, Q[:, j])]
    @printf("identically zero at these points: %d; clean (all %d coordinates rational below %d, verified at the second prime): %d\n", length(zero_c), nO, bound, length(clean))
    for (lab, rng) in (("random", 1:runs[1][1]), ("links", runs[1][1]+1:nc))
        isempty(rng) && continue; cl = filter(j -> j in rng, clean)
        Xr = isempty(cl) ? zeros(Rational{BigInt}, nO, 0) : Rational{BigInt}.(Q[:, cl])
        @printf("   %-6s: %d clean, rank %d\n", lab, length(cl), isempty(cl) ? 0 : rank(Float64.(Xr)))
    end
    isempty(clean) && return
    # exact rank and a basis among the clean candidates (greedy, in order of the largest coordinate size)
    sz(j) = maximum(max(abs(numerator(q)), denominator(q)) for q in Q[:, j])
    order = sort(clean; by = sz); basis = Int[]; R = zeros(Rational{BigInt}, 0, nO)
    for j in order
        v = Rational{BigInt}.(Q[:, j])'; T = vcat(R, v)
        if rank_exact(T) > size(R, 1); R = T; push!(basis, j); end
        length(basis) == nO && break
    end
    @printf("rank of the clean candidates (exact): %d of %d\n", length(basis), nO)
    length(basis) == nO || return
    XB = Rational{BigInt}.(Q[:, basis]); c = Rational{BigInt}.(solution5("g053")); d = XB \ c
    @printf("expansion of the class in the clean basis: denominators %s; largest |numerator| %s\n", sort(unique(denominator.(d))), maximum(abs.(numerator.(d))))
    @printf("check at both primes: X_B d = c mod p1 %s, mod p2 %s\n",
            all(mod.(Int128.(X1[:, basis]) * Int128.(modp.(d, P1)), P1) .== modp.(c, P1)), all(mod.(Int128.(X2[:, basis]) * Int128.(modp.(d, P2)), P2) .== modp.(c, P2)))
    if write
        open(joinpath(@__DIR__, "basis_g053.txt"), "w") do io
            rs = join(["$(r[1]) candidates cseed $(r[2])" * (r[3] ? " (links)" : "") for r in runs], ", ")
            println(io, "# $nO contractions EGGDDD with independent five-point contact amplitudes on CCCCC (covariant5.jl, candidate runs: $rs; basis053.jl, bound $bound:",
                    " clean candidates, coordinates verified at the primes $P1 and $P2), and the coefficients of the class (system5.jl) in them:")
            println(io, "# coefficient  monomial")
            for (k, j) in enumerate(basis); println(io, rpad(string(d[k]), 12), " ", join(cands[j], " ")); end
        end
        println("written: basis_g053.txt")
    end
    return d, cands[basis]
end

"rank of a rational matrix, exactly (fraction-free elimination over Rational{BigInt})"
function rank_exact(A::AbstractMatrix{Rational{BigInt}})
    A = copy(A); m, n = size(A); r = 0
    for c in 1:n
        piv = findfirst(i -> A[i, c] != 0, r+1:m); piv === nothing && continue
        piv += r; r += 1; A[[r, piv], :] = A[[piv, r], :]
        for i in r+1:m
            A[i, c] != 0 && (A[i, :] .-= (A[i, c] / A[r, c]) .* A[r, :])
        end
        r == m && break
    end
    return r
end

if abspath(PROGRAM_FILE) == @__FILE__
    bi = findfirst(==("--bound"), ARGS); bound = bi === nothing ? 4096 : parse(Int, ARGS[bi+1])
    main(String.(split(ARGS[1], ",")), String.(split(ARGS[2], ",")); bound = bound, write = "--write" in ARGS)
end
