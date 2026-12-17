# tau_sector.jl -- rank of the G^8 contact amplitudes (class (0,8,0), 240 orbits, rank 147 at generic kinematics) on
# eight three-form states whose polarizations lie on the torus and whose momenta are orthogonal to it, exactly mod p.
#
#   OPENBLAS_NUM_THREADS=1 JULIA_NUM_THREADS=1 nice -n 19 julia tau_sector.jl <scenario> [--points N] [--dk K] [--seed S]
#
# Scenarios (three-form polarization of leg i: c_i = e_a ^ e_b ^ e_c with (a,b,c) torus directions, 1-based in D = 11,
# time = 1, so the last seven directions 5..11 are T^7 and 9..11 a T^3 inside it):
#   same    all eight legs on the 3-cycle (9,10,11): the C-part of tau^8 and of tau^7 taubar (tau = A_{89y} + i Vol);
#           expected rank 1 (every contraction reduces to one Bose-symmetric polynomial)
#   pairs   four different 3-cycles of T^7, two legs on each, every torus direction on four legs: a control that must
#           give rank > 1, so that the rank 1 of `same` is not an artefact of the evaluator (a content in which some
#           torus direction occurs an odd number of times, e.g. the seven lines of the Fano plane plus one, gives 0)
#   generic random transverse polarizations, momenta in dk dimensions: second control (rank grows with the points)
#   int:a,b,...  species of multiplicities a, b, ... (sum 8); each species a random decomposable three-form on T^7
#           (directions 5..11), drawn once and kept at every point, so that only the momenta vary (seeds of one
#           content). Bound: rank <= number of orbits of perfect matchings of the 8 legs under S_a x S_b x ...
#           (int:8 and int:7,1 -> 1; int:6,2 -> 2; int:4,2,2 -> 4)
#   vec:a,b,...  the same, but the first species has one leg-dependent polarization vector in the momentum directions
#           (transverse to its momentum, random at every point), as for a vector C_{mu ab}: control, the bound fails
# Output: the rank of the (orbits x points) matrix on all points and on the first half.
# --fr     also evaluate the orbit sums at the formal Freund--Rubin point, every momentum equal to the unit timelike
#          vector e_0 (so G_i = e_0 ^ c_i, constant), and report the rank with that column added: for `same` an
#          unchanged rank 1 means that the tau-sector row is proportional to the Freund--Rubin values of the G^8
#          contractions (the statement of sec:W4-torus that the G^8 contact amplitudes on T^3 scalars have rank one), with the factor printed
# --frcontrol  with --fr: the Freund--Rubin column built from the `pairs` polarizations instead (control: for `same`
#          the rank must rise to 2)
const TESTING = true
# the contact-amplitude code of the public repository: code/contact/ next to verification/
include(joinpath(@__DIR__, "..", "..", "..", "code", "contact", "ranks.jl"))
using Random, Printf

const PAIRS = [(5, 6, 7), (5, 6, 7), (5, 8, 9), (5, 8, 9), (6, 8, 10), (6, 8, 10), (7, 9, 10), (7, 9, 10)]

unitvec(a; D = 11) = (v = zeros(Q, D); v[a] = 1; v)
"random rational vector in the torus directions 5..11"
torusvec(rng; D = 11) = (v = zeros(Q, D); for a in 5:D; v[a] = Sugra.rq(rng); end; v)
"random rational vector in the momentum directions 1..dk, transverse to k"
function extvec(rng, k; dk)
    while true
        v = zeros(Q, 11); for a in 1:dk; v[a] = Sugra.rq(rng); end
        kv = minkdot(k, v); r = zeros(Q, 11); for a in 1:dk; r[a] = Sugra.rq(rng); end
        kr = minkdot(k, r); iszero(kr) && continue
        return v .- (kv / kr) .* r                                   # k . v = 0
    end
end

"PointData for eight three-forms: momenta in the first dk directions, polarization triples `trip[i]` (or random)"
function torus_point(rng, c::ClassSpec, trip; dk::Int)
    n = length(c.legs); D = 11
    ks = random_kinematics(rng, n, D; dk = dk)
    vecs = Vector{Vector{Q}}(); kidx = Int[]; nodevecs = Vector{Vector{Int}}()
    for i in 1:n
        push!(vecs, ks[i]); ki = length(vecs); push!(kidx, ki)
        u = trip === nothing ? pol_vectors(rng, ks[i], 3; orth = false) :
            trip[i] isa Tuple ? [unitvec(a) for a in trip[i]] :
            trip[i][1] === :ext ? vcat([extvec(rng, ks[i]; dk = dk)], trip[i][2:3]) : trip[i]
        all(iszero(minkdot(ks[i], x)) for x in u) || error("polarization not transverse")
        append!(vecs, u); push!(nodevecs, [ki, ki + 1, ki + 2, ki + 3])
    end
    nv = length(vecs)
    gram = [Fp(minkdot(vecs[x], vecs[y])) for x in 1:nv, y in 1:nv]
    mand = zeros(Fp, n, n)
    for i in 1:n, j in 1:n
        i != j && (mand[i, j] = Fp(mandelstam(ks, i, j)))
    end
    return PointData(gram, nodevecs, kidx, mand)
end

"polarization vectors per leg for int:/vec: contents (fixed for all points; drawn from a separate generator)"
function species_pols(scen, seed)
    mult = parse.(Int, split(scen[5:end], ",")); sum(mult) == 8 || error("multiplicities must add up to 8")
    r = MersenneTwister(1000 + seed); out = Any[]
    for (s, m) in enumerate(mult)
        u = [torusvec(r) for _ in 1:3]
        p = (startswith(scen, "vec:") && s == 1) ? Any[:ext, u[2], u[3]] : u
        append!(out, fill(p, m))
    end
    return out
end

"run one scenario; args as on the command line. Returns (rank, rank on the first half, rank with the FR column or -1)"
function run_scenario(args::Vector{String})
    scen = args[1]
    opt(name, dflt) = (i = findfirst(==(name), args); i === nothing ? dflt : parse(Int, args[i+1]))
    npts = opt("--points", 6); dk = opt("--dk", 4); seed = opt("--seed", 1)
    trip = scen == "same" ? fill((9, 10, 11), 8) : scen == "pairs" ? PAIRS : scen == "generic" ? nothing :
           (startswith(scen, "int:") || startswith(scen, "vec:")) ? species_pols(scen, seed) :
           error("scenario: same | pairs | generic | int:a,b,... | vec:a,b,...")
    c = ClassSpec("CCCCCCCC", 0, false); t0 = time()
    grp = group_of(c); reps = class_reps(c; stream = true); plans = fast_plans(c, reps, grp)
    @printf("scenario %s, dk %d, seed %d: %d orbits (representatives %s), Bose group %d, prime %d  (%.0f s)\n",
            scen, dk, seed, length(reps), reps_checksum(reps), length(grp), PRIME, time() - t0); flush(stdout)
    rng = MersenneTwister(seed); detbuf = UInt32[]
    M = zeros(Fp, length(reps), npts)
    for j in 1:npts
        pd = torus_point(rng, c, trip; dk = dk)
        orbit_column!(view(M, :, j), reps, plans, pd, grp, detbuf)
        @printf("  point %d: %d non-zero orbit sums  (%.0f s)\n", j, count(!iszero, @view M[:, j]), time() - t0); flush(stdout)
    end
    r, _ = rank_modp!(copy(M)); half = npts ÷ 2; rh, _ = rank_modp!(copy(M[:, 1:half]))
    rf = -1
    if "--fr" in args
        trip isa Vector && all(t -> t isa Tuple, trip) || error("--fr needs coordinate polarizations")
        ftrip = "--frcontrol" in args ? PAIRS : trip
        vecs = Vector{Vector{Q}}(); nodevecs = Vector{Vector{Int}}(); kidx = Int[]
        for i in 1:8
            push!(vecs, unitvec(1)); push!(kidx, length(vecs))
            append!(vecs, [unitvec(a) for a in ftrip[i]]); push!(nodevecs, collect(length(vecs)-3:length(vecs)))
        end
        nv = length(vecs); gram = [Fp(minkdot(vecs[x], vecs[y])) for x in 1:nv, y in 1:nv]
        pd = PointData(gram, nodevecs, kidx, zeros(Fp, 8, 8))
        fr = zeros(Fp, length(reps)); orbit_column!(fr, reps, plans, pd, grp, detbuf)
        rf, _ = rank_modp!(hcat(copy(M), fr))
        j = findfirst(!iszero, fr)
        ratio = j === nothing ? "none" : string(M[j, 1] * inv(fr[j]))
        @printf("FR: %d non-zero Freund--Rubin orbit sums; rank with the FR column %d (without %d); point 1 / FR on orbit %s = %s\n",
                count(!iszero, fr), rf, r, string(j), ratio)
        @printf("FR: support of point 1 equals support of FR: %s\n", string(all(i -> iszero(fr[i]) == iszero(M[i, 1]), eachindex(fr))))
    end
    @printf("RESULT scenario %s dk %d: rank %d on %d points, rank %d on the first %d  (%.0f s)\n", scen, dk, r, npts, rh, half, time() - t0)
    flush(stdout)
    return (r = r, rh = rh, rf = rf)
end
abspath(PROGRAM_FILE) == @__FILE__() && run_scenario(ARGS)
