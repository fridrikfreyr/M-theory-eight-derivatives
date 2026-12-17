# lowpoint.jl -- two index-counting claims checked with the contact machinery of Contact.jl (one PASS/FAIL line each).
#   julia lowpoint.jl [--points N] [--control-points M] [--skip-control]
#
# (i)  Four points, class (3,1,1) = hhhC with one extra momentum (eight derivatives: 2+2+2 from the curvatures, 1 from
#      G, 1 extra).  Parity even: the form nodes carry 3*4 + 4 = 16 indices, one is taken by the extra momentum, 15 is
#      odd, so there is no contraction at all.  Parity odd (one epsilon_11): the amplitude is linear in each symmetric
#      graviton polarization e_i, so epsilon takes at most one vector of each graviton, three u's of the three-form and
#      three independent momenta, 9 < 11: every Bose-symmetrized contraction vanishes.  Computed: rank of the orbit
#      sums at generic rational kinematics (expected 0).  Controls: the unsymmetrized pattern values are non-zero (the
#      zero is the Bose sum, not an empty evaluation); with the subgroup without F <-> Fb the rank is non-zero (the
#      zero comes from the symmetry of e_i, as the argument says); the same code gives rank 5 for (1,3,3) = hCCC nd 3
#      with epsilon.
# (ii) Three points: every class with 2 n_R + n_G + n_extra = 8 and three fields (hhh nd 2, hhC nd 3, hCC nd 4,
#      CCC nd 5, each with and without epsilon) has rank 0 on three-point kinematics.  Real Lorentzian three-point
#      kinematics is collinear, so the point is built in F_p directly: k1, k2 null and orthogonal, k3 = -k1-k2,
#      polarizations transverse, e1.e2 = 0 for each graviton (traceless).  Controls on the same points: hhh nd 0
#      (six derivatives, the R^3 structure) and hCC nd 0 (R G G) are non-zero.
#
# Memory: the Julia runtime (about 0.5 GB with Sugra.jl) plus (orbits x points) Fp numbers, at most 3869 x 14 (0.4 MB).
const TESTING = true
include(joinpath(@__DIR__, "fourpoint.jl"))

const NP = Ref(0); const NF = Ref(0)
function claim(name, ok, detail = "")
    ok === true ? (NP[] += 1) : (NF[] += 1)
    @printf("%s  %s  %s\n", ok === true ? "PASS" : "FAIL", name, detail); flush(stdout)
end

"orbit sums of the representatives over the elements `grp` at `npts` points made by `mk(rng)`"
function orbit_matrix(reps, grp, mk, rng, npts)
    M = zeros(Fp, length(reps), npts)
    for j in 1:npts
        pd = mk(rng)
        for (i, p) in enumerate(reps); M[i, j] = orbit_sum(p, pd, grp); end
    end
    return M
end
rank_of(M) = size(M, 1) == 0 ? 0 : rank_modp!(copy(M))[1]
ident(c) = (collect(1:length(c.legs)), collect(1:length(nodes_of(c))))

# ---------------------------------------------------------------------------------------------------------------------
# three-point kinematics in F_p
# ---------------------------------------------------------------------------------------------------------------------
fdot(a, b) = -a[1] * b[1] + sum(a[i] * b[i] for i in 2:length(a))
rf(rng) = Fp(rand(rng, 0:PRIME-1))
"square root in F_p for p = 3 mod 4, or nothing"
function fsqrt(a::Fp)
    PRIME % 4 == 3 || error("fsqrt needs p = 3 mod 4")
    r = Fp(powermod(a.v, (PRIME + 1) ÷ 4, PRIME), Val(:raw)); return r * r == a ? r : nothing
end
"a random null vector over F_p"
function fnull(rng, D)
    while true
        x = [rf(rng) for _ in 2:D]; s = fsqrt(sum(y * y for y in x)); s === nothing && continue
        return vcat(s, x)
    end
end
"a random vector orthogonal to k (k.q != 0 for the random q used)"
function ftransverse(rng, k)
    while true
        v = [rf(rng) for _ in k]; q = [rf(rng) for _ in k]; kq = fdot(k, q); iszero(kq) && continue
        return v .- (fdot(v, k) / kq) .* q
    end
end
"k1, k2 null and orthogonal, generic: k2 = r + lam q with r, q orthogonal to k1, lam a root of (r + lam q)^2 = 0"
function three_momenta(rng, D)
    while true
        k1 = fnull(rng, D); r = ftransverse(rng, k1); q = ftransverse(rng, k1)
        a = fdot(q, q); b = fdot(r, q); c = fdot(r, r); iszero(a) && continue
        s = fsqrt(b * b - a * c); s === nothing && continue
        k2 = r .+ ((-b + s) / a) .* q
        (all(iszero, k2) || all(iszero, k1 .+ k2)) && continue
        return [k1, k2, .-(k1 .+ k2)]
    end
end
"PointData of a three-point class on F_p kinematics (the layout of fourpoint.jl make_point)"
function point3(rng, c::ClassSpec; D = 11)
    ks = three_momenta(rng, D)
    vecs = Vector{Vector{Fp}}(); kidx = Int[]; nodevecs = Vector{Vector{Int}}()
    for i in 1:3
        push!(vecs, ks[i]); ki = length(vecs); push!(kidx, ki)
        if c.legs[i] == 'h'
            e1 = ftransverse(rng, ks[i])
            while iszero(fdot(e1, e1)); e1 = ftransverse(rng, ks[i]); end
            e2 = ftransverse(rng, ks[i]); e2 = e2 .- (fdot(e2, e1) / fdot(e1, e1)) .* e1
            push!(vecs, e1); push!(vecs, e2); push!(nodevecs, [ki, ki + 1]); push!(nodevecs, [ki, ki + 2])
        else
            for _ in 1:3; push!(vecs, ftransverse(rng, ks[i])); end
            push!(nodevecs, [ki, ki + 1, ki + 2, ki + 3])
        end
    end
    nv = length(vecs); nb = c.eps ? D : 0
    gram = zeros(Fp, nv + nb, nv + nb)
    for x in 1:nv, y in 1:nv; gram[x, y] = fdot(vecs[x], vecs[y]); end
    if c.eps
        for a in 1:D, x in 1:nv; gram[nv+a, x] = vecs[x][a]; gram[x, nv+a] = gram[nv+a, x]; end
        push!(nodevecs, collect(nv+1:nv+D))
    end
    mand = zeros(Fp, 3, 3)
    for i in 1:3, j in 1:3
        i != j && (mand[i, j] = fdot(ks[i] .+ ks[j], ks[i] .+ ks[j]))
    end
    return PointData(gram, nodevecs, kidx, mand), ks, vecs
end

# ---------------------------------------------------------------------------------------------------------------------
function main_lowpoint()
    npts = 8; cpts = 14; skipc = "--skip-control" in ARGS
    for (i, a) in enumerate(ARGS)
        a == "--points" && (npts = parse(Int, ARGS[i+1]))
        a == "--control-points" && (cpts = parse(Int, ARGS[i+1]))
    end
    t0 = time()
    @printf("prime %d, %d points per class (control hCCC: %d)\n", PRIME, npts, cpts)

    # ---- (i) four points, hhhC nd 1 ----
    ce = ClassSpec("hhhC", 1, false)
    ne = length(enumerate_patterns(ce))
    claim("L1  hhhC nd 1 without epsilon: no contraction (16 - 1 indices, odd)", ne == 0, "$ne patterns")
    c = ClassSpec("hhhC", 1, true)
    pats = enumerate_patterns(c); grp = group_of(c); reps = orbit_representatives(pats, grp)
    @printf("hhhC nd 1 eps: %d labelled patterns, group of order %d, %d orbits  (%.1f s)\n", length(pats), length(grp),
            length(reps), time() - t0); flush(stdout)
    rng = MersenneTwister(11); mk4 = r -> make_point(r, c; tree = false)[1]
    M = orbit_matrix(reps, grp, mk4, rng, npts)
    nz = count(!iszero, M)
    claim("L2  hhhC nd 1 with epsilon, parity odd (3,1,1): every Bose-symmetrized orbit sum is zero, rank 0",
          nz == 0 && rank_of(M) == 0, "$(length(reps)) orbits x $npts generic points, $nz non-zero entries, rank $(rank_of(M))  ($(round(time() - t0; digits = 1)) s)")
    # control a: the unsymmetrized values are generically non-zero
    pd = make_point(MersenneTwister(12), c; tree = false)[1]; g1 = ident(c)
    nzv = count(p -> !iszero(Contact.value(p, pd, g1...)), reps)
    claim("L2a control: unsymmetrized pattern values non-zero", nzv > 0, "$nzv of $(length(reps)) representatives non-zero at one point")
    # control b: without F <-> Fb in the group the sums do not vanish
    nodes = nodes_of(c)
    sub = [g for g in grp if all(nodes[g[2][x]][3] == nodes[x][3] for x in eachindex(nodes))]
    Ms = orbit_matrix(reps, sub, mk4, MersenneTwister(13), npts); rs = rank_of(Ms)
    claim("L2b control: with the subgroup without F <-> Fb (order $(length(sub))) the rank is non-zero", rs > 0,
          "rank $rs on $npts points")
    # control c: the same code gives rank 5 for (1,3,3)
    if !skipc
        cc = ClassSpec("hCCC", 3, true); t1 = time()
        pc = enumerate_patterns(cc); gc = group_of(cc); rc = orbit_representatives(pc, gc); pc = nothing
        Mc = orbit_matrix(rc, gc, r -> make_point(r, cc; tree = false)[1], MersenneTwister(1), cpts)
        r = rank_of(Mc); rh = rank_of(Mc[:, 1:cpts÷2])
        claim("L3  control: (1,3,3) hCCC nd 3 with epsilon has rank 5, saturated", r == 5 && rh == 5 && r < cpts ÷ 2,
              "$(length(rc)) orbits, rank $r on $cpts points, $rh on the first $(cpts÷2)  ($(round(time() - t1; digits = 1)) s)")
    end

    # ---- (ii) three points ----
    # the F_p kinematics itself
    let ok = true, rng = MersenneTwister(21)
        for _ in 1:5
            pd, ks, vecs = point3(rng, ClassSpec("hhC", 0, false))
            ok &= all(iszero(fdot(ks[i], ks[j])) for i in 1:3, j in 1:3)
            ok &= !iszero(ks[1][1]) && rank_of(reduce(hcat, ks[1:2])) == 2
            ok &= iszero(fdot(vecs[2], vecs[3])) && all(iszero(fdot(vecs[1], vecs[x])) for x in 2:3)  # e1.e2 = 0, transverse
            ok &= all(iszero(fdot(vecs[7], vecs[x])) for x in 8:10)                                    # three-form leg transverse
            ok &= !iszero(fdot(vecs[2], vecs[5])) && !iszero(fdot(vecs[2], ks[2]))                     # generic elsewhere
        end
        claim("L4  three-point F_p kinematics: k_i.k_j = 0, k1, k2 independent, polarizations transverse and traceless", ok)
    end
    for (legs, nd, ctrl) in [("hhh", 2, false), ("hhC", 3, false), ("hCC", 4, false), ("CCC", 5, false),
                             ("hhh", 0, true), ("hCC", 0, true)]
        for eps in (false, true)
            c3 = ClassSpec(legs, nd, eps); t1 = time()
            p3 = enumerate_patterns(c3)
            if isempty(p3)
                ctrl || claim("L5  three points, $legs nd $nd$(eps ? " eps" : ""): no contraction (index parity)", true, "0 patterns")
                continue
            end
            g3 = group_of(c3); r3 = orbit_representatives(p3, g3)
            M3 = orbit_matrix(r3, g3, r -> point3(r, c3)[1], MersenneTwister(31), npts)
            rk = rank_of(M3); rkh = rank_of(M3[:, 1:npts÷2])
            pd3 = point3(MersenneTwister(32), c3)[1]; g1 = ident(c3)
            nzv = count(p -> !iszero(Contact.value(p, pd3, g1...)), r3)
            info = "$(length(p3)) patterns, $(length(r3)) orbits ($nzv non-zero before the Bose sum), rank $rk on $npts points ($rkh on the first $(npts÷2))  ($(round(time() - t1; digits = 1)) s)"
            if ctrl
                claim("L6  control, three points, $legs nd $nd$(eps ? " eps" : ""): non-zero, saturated", rk > 0 && rk == rkh && rk < npts ÷ 2, info)
            else
                claim("L5  three points, $legs nd $nd$(eps ? " eps" : ""), eight derivatives: rank 0", rk == 0, info)
            end
        end
    end
    @printf("\n%d passed, %d failed  (%.0f s)\n", NP[], NF[], time() - t0)
end
abspath(PROGRAM_FILE) == @__FILE__() && main_lowpoint()
