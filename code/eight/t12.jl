# t12.jl -- the parity-odd four-field term  eps_11 (nabla G)^3 R  in covariant form.
# Covariant monomials  E:(11 letters) R:abcd D:abcde D:... D:...  (eps with the numerical symbol eps^{0...10} = +1 and
# lower-index tensors on its slots; the other letters contracted with the inverse metric) are evaluated as contact
# amplitudes of one graviton and three three-forms.  Monomials are generated link graph by link graph (how many
# indices each pair of factors shares; no index pair inside a factor), kept when they increase the rank, and the
# target  -192 s t u M_tree(hCCC)  (the normalization of t8t8R^4 + 16 (3.2) + 8/3 (3.3)) is expanded in them.
#   julia t12.jl [--points N] [--seed S] [--tries T]
isdefined(Main, :Eight) || (include(joinpath(@__DIR__, "../sugra/Sugra.jl")); include(joinpath(@__DIR__, "../contact/Contact.jl")); include(joinpath(@__DIR__, "Eight.jl")))
using .Sugra, .Contact, .Eight, Random, Printf

"symmetric link-count matrices for factors of the given degrees, zero diagonal, no links between factors in `nolink`"
function link_graphs_deg(deg::Vector{Int}; nolink = Tuple{Int,Int}[])
    nf = length(deg); out = Matrix{Int}[]; prs = [(f, g) for f in 1:nf for g in f+1:nf if !((f, g) in nolink)]
    function rec(q, L, d)
        if q > length(prs)
            d == deg && push!(out, copy(L)); return
        end
        f, g = prs[q]
        for m in 0:min(deg[f] - d[f], deg[g] - d[g])
            L[f, g] = L[g, f] = m; d[f] += m; d[g] += m
            rec(q + 1, L, d)
            d[f] -= m; d[g] -= m; L[f, g] = L[g, f] = 0
        end
    end
    rec(1, zeros(Int, nf, nf), zeros(Int, nf))
    return out
end

"monomial with the given link counts; the slots of each factor are assigned at random"
function monomial_links(rng, kinds::String, deg::Vector{Int}, L::Matrix{Int})
    nf = length(kinds); free = [shuffle(rng, collect(1:deg[f])) for f in 1:nf]; lab = Dict{Tuple{Int,Int},String}(); c = 0
    letters = [string(x) for x in vcat('a':'z', 'A':'Z')]
    for f in 1:nf, g in f+1:nf, _ in 1:L[f, g]
        c += 1; lab[(f, pop!(free[f]))] = letters[c]; lab[(g, pop!(free[g]))] = letters[c]
    end
    return [string(kinds[f], ':', join(lab[(f, j)] for j in 1:deg[f])) for f in 1:nf]
end

sij(pt, i, j) = Eight.mdot(pt.ks[i] .+ pt.ks[j], pt.ks[i] .+ pt.ks[j])

function run_t12(; npts::Int = 12, seed::Int = 1, tries::Int = 3000, gauge::Bool = true)
    rng = MersenneTwister(seed); t0 = time(); kinds = "ERDDD"; deg = [11, 4, 5, 5, 5]
    pts = [make_point8(rng, "hCCC") for _ in 1:npts]
    target = Fp[Fp(-192) * sij(pt, 1, 2) * sij(pt, 1, 3) * sij(pt, 2, 3) * amplitude(pt.ks, pt.es, pt.cs)[1] for pt in pts]
    graphs = shuffle(rng, link_graphs_deg(deg; nolink = [(1, 1)])); gi = 0
    @printf("%d points, %d link graphs   (%.0f s)\n", npts, length(graphs), time() - t0); flush(stdout)
    rk(M) = rank_modp!(copy(M))[1]
    basis = Vector{String}[]; cols = Vector{Fp}[]; seen = Set{Vector{Fp}}(); ntried = 0; nonzero = 0; gauge_ok = true
    while ntried < tries && !(length(cols) > 0 && rk(hcat(cols..., target)) == length(cols) && length(cols) >= 5)
        gi = gi % length(graphs) + 1; m = monomial_links(rng, kinds, deg, graphs[gi]); ntried += 1
        v = Fp[amplitude8(pt, nothing, [(one(Fp), m)]) for pt in pts]
        all(iszero, v) && continue
        nonzero += 1; (v in seen) && continue; push!(seen, v)
        if rk(hcat(cols..., v)) > length(cols)
            if gauge
                ok = all(iszero(amplitude8(gauge_leg(pts[1], i), nothing, [(one(Fp), m)])) for i in 1:4)
                gauge_ok &= ok
                ok || (@printf("   NOT gauge invariant: %s\n", join(m, " ")); continue)
            end
            push!(basis, m); push!(cols, v)
            @printf("   %2d: %s   (%d tried, %d non-zero, %.0f s)\n", length(basis), join(m, " "), ntried, nonzero, time() - t0); flush(stdout)
        end
    end
    C = reduce(hcat, cols); r = rk(C); rt = rk(hcat(C, target))
    @printf("rank of the covariant monomials %d after %d tries (%d non-zero); target in the span: %s; all kept monomials gauge invariant: %s\n",
            r, ntried, nonzero, rt == r, gauge_ok)
    res = Dict{String,Any}("rank" => r, "in" => rt == r, "basis" => basis, "d" => nothing, "gauge" => gauge_ok)
    if rt == r
        x = solve_cols(C, target); res["d"] = [rational_reconstruct(y) for y in x]
        println("eps (nabla G)^3 R term with <.> = -192 s t u M_tree(hCCC):")
        for (j, m) in enumerate(basis)
            println("   ", lpad(string(res["d"][j]), 10), "   ", join(m, " "))
        end
    end
    return res
end

"x with C x = b over F_p, C of full column rank; nothing if inconsistent"
function solve_cols(C::Matrix{Fp}, b::Vector{Fp})
    M = hcat(copy(C), b); m, n = size(C); r = 0
    for c in 1:n
        i = findfirst(k -> !iszero(M[k, c]), r+1:m); i === nothing && return nothing
        i += r; r += 1; M[r, :], M[i, :] = M[i, :], M[r, :]; M[r, :] .*= inv(M[r, c])
        for k in 1:m
            (k != r && !iszero(M[k, c])) && (M[k, :] .-= M[k, c] .* M[r, :])
        end
    end
    all(iszero, M[n+1:end, end]) || return nothing
    return M[1:n, end]
end

if abspath(PROGRAM_FILE) == @__FILE__
    arg(name, d) = (i = findfirst(==(name), ARGS); i === nothing ? d : parse(Int, ARGS[i+1]))
    run_t12(; npts = arg("--points", 12), seed = arg("--seed", 1), tries = arg("--tries", 3000))
end
