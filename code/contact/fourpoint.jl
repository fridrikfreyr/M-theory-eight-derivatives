# fourpoint.jl -- ranks of the four-point contact amplitudes of each class, exactly mod p, and the test that
# s t u x (two-derivative amplitude) lies in their span.      julia fourpoint.jl [classes...] [--points N] [--seed S]
# Classes: hhhh (R^4), hhCC ((dG)^2 R^2), CCCC ((dG)^4), hCCC (eps (dG)^3 R).
include(joinpath(@__DIR__, "..", "sugra", "Sugra.jl"))
include(joinpath(@__DIR__, "Contact.jl"))
using .Sugra, .Contact, Random, Printf

const Q = Rational{BigInt}
const CLASSES = Dict("hhhh" => ClassSpec("hhhh", 0, false), "hhCC" => ClassSpec("hhCC", 2, false),
                     "CCCC" => ClassSpec("CCCC", 4, false), "hCCC" => ClassSpec("hCCC", 3, true))

"transverse rational vectors for leg k: `nv` of them, mutually orthogonal if `orth`"
function pol_vectors(rng, k::Vector{Q}, nv::Int; orth::Bool)
    D = length(k)
    Pm, _ = Sugra.transverse_projector(rng, k)
    while true
        vs = [transpose(Pm) * [Sugra.rq(rng) for _ in 1:D] for _ in 1:nv]
        if orth                                              # Gram-Schmidt (rational)
            ok = true
            for i in 2:nv, j in 1:i-1
                nj = minkdot(vs[j], vs[j])
                iszero(nj) && (ok = false; break)
                vs[i] = vs[i] .- (minkdot(vs[i], vs[j]) / nj) .* vs[j]
            end
            ok || continue
        end
        return vs
    end
end

"a kinematic point with product polarizations: the data for Contact and the tensors for Sugra, both mod p"
function make_point(rng, c::ClassSpec; D::Int = 11, tree::Bool = true, dk::Int = D)   # dk < D: momenta in a dk-dimensional subspace
    n = length(c.legs)
    ks = random_kinematics(rng, n, D; dk = dk)
    vecs = Vector{Vector{Q}}(); kidx = Int[]; nodevecs = Vector{Vector{Int}}()
    es = [zeros(Q, D, D) for _ in 1:n]; cs = [zeros(Q, D, D, D) for _ in 1:n]
    for i in 1:n
        push!(vecs, ks[i]); ki = length(vecs); push!(kidx, ki)
        if c.legs[i] == 'h'
            e1, e2 = pol_vectors(rng, ks[i], 2; orth = true)          # e = e1 e2 + e2 e1, traceless since e1.e2 = 0
            push!(vecs, e1); push!(vecs, e2)
            push!(nodevecs, [ki, ki + 1]); push!(nodevecs, [ki, ki + 2])
            es[i] = [e1[a] * e2[b] + e2[a] * e1[b] for a in 1:D, b in 1:D]
        else
            u = pol_vectors(rng, ks[i], 3; orth = false)
            append!(vecs, u); push!(nodevecs, [ki, ki + 1, ki + 2, ki + 3])
            for a in 1:D, b in 1:D, d in 1:D                          # c = u1 ^ u2 ^ u3 (unit weight on each of the 6 terms)
                cs[i][a, b, d] = u[1][a] * (u[2][b] * u[3][d] - u[2][d] * u[3][b]) -
                                 u[1][b] * (u[2][a] * u[3][d] - u[2][d] * u[3][a]) +
                                 u[1][d] * (u[2][a] * u[3][b] - u[2][b] * u[3][a])
            end
        end
    end
    nv = length(vecs); nb = c.eps ? D : 0
    gram = zeros(Fp, nv + nb, nv + nb)
    for x in 1:nv, y in 1:nv
        gram[x, y] = Fp(minkdot(vecs[x], vecs[y]))
    end
    if c.eps
        for a in 1:D, x in 1:nv
            gram[nv+a, x] = Fp(vecs[x][a]); gram[x, nv+a] = gram[nv+a, x]
        end
        push!(nodevecs, collect(nv+1:nv+D))
    end
    mand = zeros(Fp, n, n)
    for i in 1:n, j in 1:n
        i != j && (mand[i, j] = Fp(mandelstam(ks, i, j)))
    end
    pd = PointData(gram, nodevecs, kidx, mand)
    tree || return pd, zero(Fp)
    kf = [Fp.(k) for k in ks]; ef = [Fp.(e) for e in es]; cf = [Fp.(x) for x in cs]
    M, _ = amplitude(kf, ef, cf)
    target = M * mand[1, 2] * mand[1, 3] * mand[2, 3]
    return pd, target
end

function run_class(name::String; npts::Int = 0, seed::Int = 1)
    c = CLASSES[name]
    t0 = time()
    pats = enumerate_patterns(c); grp = group_of(c); reps = orbit_representatives(pats, grp)
    @printf("%s: %d labelled patterns, Bose group of order %d, %d orbits  (%.1f s)\n", name, length(pats), length(grp),
            length(reps), time() - t0); flush(stdout)
    rng = MersenneTwister(seed)
    np = npts > 0 ? npts : 60
    M = zeros(Fp, length(reps) + 1, np)                 # last row: the target
    for j in 1:np
        pd, target = make_point(rng, c)
        for (i, p) in enumerate(reps)
            M[i, j] = orbit_sum(p, pd, grp)
        end
        M[end, j] = target
        j % 10 == 0 && (@printf("  point %d  (%.0f s)\n", j, time() - t0); flush(stdout))
    end
    nz = count(i -> any(!iszero, @view M[i, :]), 1:length(reps))
    r, _ = rank_modp!(copy(M[1:end-1, :]))
    rt, _ = rank_modp!(copy(M))
    half = np ÷ 2
    rh, _ = rank_modp!(copy(M[1:end-1, 1:half]))
    @printf("%s: %d orbits non-zero after the Bose sum; rank %d on %d points (rank %d on the first %d); with s t u M_tree appended: rank %d  -> %s\n",
            name, nz, r, np, rh, half, rt, rt == r ? "s t u M_tree IS in the span" : "s t u M_tree is NOT in the span")
    @printf("%s: target non-zero at %d of %d points   (%.0f s)\n", name, count(!iszero, M[end, :]), np, time() - t0)
    # coefficients of s t u M_tree in the basis of the first independent orbits (in the order of enumeration)
    nrep = length(reps)
    _, piv = rank_modp!(Matrix(transpose(M[1:nrep, :])))             # pivot columns of the transpose = independent orbits
    B = M[piv, :]
    _, cols = rank_modp!(copy(B))
    coef = solve_modp(Matrix(transpose(B[:, cols])), M[end, cols])
    resid = count(j -> sum(coef[i] * B[i, j] for i in eachindex(piv)) != M[end, j], 1:np)
    @printf("%s: solved on %d points, verified on all %d: %d mismatches\n", name, length(cols), np, resid)
    nodes = nodes_of(c)
    lab(x) = (nd = nodes[x]; nd[3] == 1 ? "F$(nd[1])" : nd[3] == 2 ? "Fb$(nd[1])" : nd[3] == 3 ? "G$(nd[1])" : "eps")
    for (i, ip) in enumerate(piv)
        p = reps[ip]; rr = rational_reconstruct(coef[i])
        desc = join(vcat(["k$(j)>$(lab(x))" for (x, j) in p.ins], ["s$(a)$(b)" for (a, b) in p.mand],
                         ["$(lab(a))-$(lab(b))" * (m > 1 ? "x$m" : "") for (a, b, m) in p.edges]), " ")
        @printf("COEF %s orbit %d  %s  %s  [%s]\n", name, ip, rr === nothing ? "?" : string(rr), string(coef[i]), desc)
    end
    println(); flush(stdout)
    return r, rt
end

function main()
    names = String[]; npts = 0; seed = 1
    i = 1
    while i <= length(ARGS)
        if ARGS[i] == "--points"; npts = parse(Int, ARGS[i+1]); i += 2
        elseif ARGS[i] == "--seed"; seed = parse(Int, ARGS[i+1]); i += 2
        else push!(names, ARGS[i]); i += 1 end
    end
    isempty(names) && (names = ["hhhh", "hhCC", "CCCC"])
    for nm in names
        run_class(nm; npts = npts, seed = seed)
    end
end
isdefined(Main, :TESTING) || main()
