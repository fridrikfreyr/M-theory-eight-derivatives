# Colour-ordered tree amplitudes of ten-dimensional super-Yang-Mills theory, gluons and gluinos, by a
# Berends-Giele recursion on the field equations.  Generic in the number type (rationals, a prime field).
#
# Conventions: eta = diag(-,+,...,+), index 1 is time; vectors carry lower indices.  Real Majorana
# representation, 32 x 32, Gamma^0 antisymmetric, Gamma^i symmetric, C = Gamma^0, so that C Gamma^m is symmetric.
# Action  tr[ -1/4 F^2 - (beta/2) chi^T C Gamma^m D_m chi ],  D = d + [A, . ],  fields ~ exp(k.x) (d -> k, real).
#   Dirac:   kslash chi_P = - sum_{XY=P} ( Aslash_X chi_Y - Aslash_Y chi_X )
#   YM:      k^2 A_P^n   = - sum_{XY=P} ( (k_P.A_X) A_Y^n - (k_P.A_Y) A_X^n + A_X.F_Y^n - A_Y.F_X^n + beta chi_X C Gamma^n chi_Y )
# Gluino polarizations are commuting spinors; the amplitude is the coefficient of the product of their
# Grassmann parameters in ascending order of the leg labels.
module SYM

export GAM, gam, gam11, slash, cbil, weyl, amp, DIM

const DIM = 10

"ten real 32 x 32 gamma matrices as signed permutations (perm, sign): (Gamma v)[i] = sign[i] v[perm[i]]"
function build_gammas()
    I2 = [1 0; 0 1]; X = [0 1; 1 0]; Z = [1 0; 0 -1]; E = [0 1; -1 0]
    P = (I2, X, Z, E)
    strs = [digits(c, base = 4, pad = 5) for c in 0:4^5-1]
    issym(s) = iseven(count(==(3), s))
    anti(a, b) = isodd(count(i -> a[i] != 0 && b[i] != 0 && a[i] != b[i], 1:5))
    chosen = Vector{Vector{Int}}()
    function dfs()
        length(chosen) == 10 && return true
        for s in strs
            all(==(0), s) && continue
            (length(chosen) == 0 ? !issym(s) : issym(s)) || continue
            all(c -> anti(c, s), chosen) || continue
            push!(chosen, s); dfs() && return true; pop!(chosen)
        end
        return false
    end
    dfs() || error("no Majorana representation found")
    mats = [reduce(kron, [P[d+1] for d in s]) for s in chosen]
    return [( [findfirst(!=(0), M[i, :]) for i in 1:32], [M[i, findfirst(!=(0), M[i, :])] for i in 1:32] ) for M in mats]
end

const GAM = build_gammas()

"Gamma^m v (upper index m = 1..10, m = 1 is time)"
gam(m::Int, v::Vector{T}) where {T} = (g = GAM[m]; T[g[2][i] * v[g[1][i]] for i in 1:32])
"Gamma_11 v = Gamma^0 Gamma^1 ... Gamma^9 v"
gam11(v) = foldr(gam, 1:10; init = v)
"v_m Gamma^m chi for a lower-index vector v"
function slash(v::Vector{T}, chi::Vector{T}) where {T}
    out = zeros(T, 32)
    for m in 1:DIM
        iszero(v[m]) && continue
        g = GAM[m]
        @inbounds for i in 1:32
            out[i] += v[m] * g[2][i] * chi[g[1][i]]
        end
    end
    return out
end
"a^T C b"
cdot(a, b) = sum(a[i] * x for (i, x) in enumerate(gam(1, b)))
"a^T C Gamma_n b, as a lower-index vector"
cbil(a::Vector{T}, b::Vector{T}) where {T} = T[(n == 1 ? -1 : 1) * cdot(a, gam(n, b)) for n in 1:DIM]
"a^T C Gamma^{m1} Gamma^{m2} ... b (upper indices)"
cgam(a, ms, b) = cdot(a, foldr(gam, ms; init = b))
"Weyl projection (1 + sgn Gamma_11)/2"
weyl(v::Vector{T}, sgn::Int) where {T} = (v .+ sgn .* gam11(v)) ./ T(2)

mdot(a, b) = -a[1] * b[1] + sum(a[i] * b[i] for i in 2:length(a))

"""
    amp(ks, legs, ord; beta = 1)

Colour-ordered amplitude A(ord[1], ..., ord[n]).  `legs[i]` is `(:b, eps)` (lower-index polarization vector) or
`(:f, u)` (32-component spinor with kslash u = 0).  The last leg of `ord` is taken off the recursion.
"""
function amp(ks::Vector{Vector{T}}, legs, ord::Vector{Int}; beta = 1) where {T}
    n = length(ord); m = n - 1
    A = Dict{Tuple{Int,Int},Vector{T}}(); W = Dict{Tuple{Int,Int},Vector{T}}(); F = Dict{Tuple{Int,Int},Matrix{T}}()
    K = Dict{Tuple{Int,Int},Vector{T}}()
    srcA = zeros(T, DIM); srcW = zeros(T, 32)
    for len in 1:m, i in 1:m-len+1
        j = i + len - 1
        k = sum(ks[ord[l]] for l in i:j); K[(i, j)] = k
        if len == 1
            kind, pol = legs[ord[i]]
            A[(i, j)] = kind == :b ? Vector{T}(pol) : zeros(T, DIM)
            W[(i, j)] = kind == :f ? Vector{T}(pol) : zeros(T, 32)
            a = A[(i, j)]
            F[(i, j)] = T[k[x] * a[y] - k[y] * a[x] for x in 1:DIM, y in 1:DIM]
            continue
        end
        sA = zeros(T, DIM); sW = zeros(T, 32); FF = zeros(T, DIM, DIM)
        for l in i:j-1
            ax = A[(i, l)]; ay = A[(l+1, j)]; wx = W[(i, l)]; wy = W[(l+1, j)]; fx = F[(i, l)]; fy = F[(l+1, j)]
            kax = mdot(k, ax); kay = mdot(k, ay)
            up(v) = T[(x == 1 ? -v[x] : v[x]) for x in 1:DIM]
            axu = up(ax); ayu = up(ay)
            cb = cbil(wx, wy)
            for nn in 1:DIM
                sA[nn] -= kax * ay[nn] - kay * ax[nn] + sum(axu[x] * fy[x, nn] - ayu[x] * fx[x, nn] for x in 1:DIM) + beta * cb[nn]
            end
            sW .-= slash(ax, wy) .- slash(ay, wx)
            for x in 1:DIM, y in 1:DIM
                FF[x, y] += ax[x] * ay[y] - ay[x] * ax[y]
            end
        end
        if len == m
            srcA = sA; srcW = sW
        else
            k2 = mdot(k, k)
            a = sA ./ k2; A[(i, j)] = a
            W[(i, j)] = slash(k, sW) ./ k2
            for x in 1:DIM, y in 1:DIM
                FF[x, y] += k[x] * a[y] - k[y] * a[x]
            end
            F[(i, j)] = FF
        end
    end
    kind, pol = legs[ord[n]]
    M = kind == :b ? -mdot(Vector{T}(pol), srcA) : -beta * cdot(Vector{T}(pol), srcW)
    f = [l for l in ord if legs[l][1] == :f]                              # Grassmann order -> ascending labels
    inv = count(a -> f[a[1]] > f[a[2]], [(x, y) for x in 1:length(f) for y in x+1:length(f)])
    return isodd(inv) ? -M : M
end

end # module
