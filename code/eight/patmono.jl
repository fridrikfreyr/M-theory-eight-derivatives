# patmono.jl -- a contact pattern of ../contact (one orbit representative) as a covariant monomial in the format of
# Eight.jl / nilpotent.jl: a graviton leg is R (slots 1-2 on its F node, 3-4 on its Fb node), a three-form leg G, or
# D = nabla G when a momentum k_j acts on it (derivative slot first), epsilon E.  Edges (A, B, m) share m letters between
# the nodes A and B; an insertion (node A, leg j) shares one letter between node A and the derivative slot of D_j; a
# Mandelstam factor (i, j) one letter between the derivative slots of D_i and D_j.  Defined only when every momentum
# acts on a distinct three-form leg (no nabla R, no nabla nabla G): `pattern_monomial` returns nothing otherwise.
const LETTERS = vcat(collect('a':'z'), collect('A':'Z'))

function pattern_monomial(legs::String, eps::Bool, p)
    n = length(legs); nodes = Tuple{Int,Int}[]           # (leg, kind) kind 1 F, 2 Fb, 3 G, 4 epsilon
    for (i, t) in enumerate(legs); t == 'h' ? (push!(nodes, (i, 1)); push!(nodes, (i, 2))) : push!(nodes, (i, 3)); end
    eps && push!(nodes, (0, 4))
    dlegs = vcat([j for (_, j) in p.ins], [x for pr in p.mand for x in pr])
    (all(j -> legs[j] == 'C', dlegs) && allunique(dlegs)) || return nothing
    slots = Dict{Int,Vector{Char}}(A => Char[] for A in eachindex(nodes)); dslot = Dict{Int,Char}(); nl = 0
    nextl() = (nl += 1; LETTERS[nl])
    for (A, B, m) in p.edges, _ in 1:m
        l = nextl(); push!(slots[A], l); push!(slots[B], l)
    end
    for (A, j) in p.ins; l = nextl(); push!(slots[A], l); dslot[j] = l; end
    for (i, j) in p.mand; l = nextl(); dslot[i] = l; dslot[j] = l; end
    nodeof(i, k) = findfirst(==((i, k)), nodes)
    fac = String[]
    eps && push!(fac, "E:" * String(slots[length(nodes)]))
    for (i, t) in enumerate(legs)
        if t == 'h'
            push!(fac, "R:" * String(vcat(slots[nodeof(i, 1)], slots[nodeof(i, 2)])))
        else
            g = String(slots[nodeof(i, 3)]); push!(fac, haskey(dslot, i) ? "D:" * dslot[i] * g : "G:" * g)
        end
    end
    all(f -> length(f) - 2 == (f[1] == 'E' ? 11 : f[1] == 'D' ? 5 : 4), fac) || error("slot count: $fac")
    return fac
end
