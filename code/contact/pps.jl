# The four-point contact amplitudes of the (DF)^2 R^2 and (DF)^4 terms of Peeters, Plefka, Stern (hep-th/0507178),
# brackets of their (3.2) and (3.3), against s t u times the two-derivative amplitude.  Exact modulo a prime.
#   julia pps.jl [--points N] [--seed S]
# A term O of the Lagrangian contributes the sum of O over the assignments of the legs to its fields, evaluated on
# the linearized fields: R_{abcd} = -1/2 (F_{ab} Fb_{cd} + Fb_{ab} F_{cd}) for e = eps epsb + epsb eps (derivative -> k),
# D_a F_{bcde} = k_a (k ^ u1 ^ u2 ^ u3)_{bcde} with unit weight on each of the 24 terms.
isdefined(Main, :TESTING) || (const TESTING = true)
isdefined(Main, :make_point) || include("fourpoint.jl")
include("pps_data.jl")

"terms (coefficient, vector index per slot) of the field of leg i for a factor of type 'R' or 'D'"
function field_terms(pd, c::ClassSpec, leg::Int)
    nodes = nodes_of(c); out = Tuple{Fp,Vector{Int}}[]
    xs = [x for x in 1:length(nodes) if nodes[x][1] == leg]
    if c.legs[leg] == 'h'
        k = pd.nodevecs[xs[1]][1]; e1 = pd.nodevecs[xs[1]][2]; e2 = pd.nodevecs[xs[2]][2]
        mh = -Fp(1) / Fp(2)
        for (x, y) in ((e1, e2), (e2, e1))
            push!(out, (mh, [k, x, k, y])); push!(out, (-mh, [x, k, k, y]))
            push!(out, (-mh, [k, x, y, k])); push!(out, (mh, [x, k, y, k]))
        end
    else
        v = pd.nodevecs[xs[1]]; k = v[1]
        for p in Contact.perms(collect(1:4))
            push!(out, (Fp(Sugra.permsign(p)), vcat(k, v[p])))
        end
    end
    return out
end

"value of one monomial with its factors assigned to the legs `asg`"
function monomial_value(pd, c::ClassSpec, facs::Vector{String}, asg::Vector{Int})
    terms = [field_terms(pd, c, asg[f]) for f in 1:4]
    pos = Dict{Char,Vector{Tuple{Int,Int}}}()
    for (f, s) in enumerate(facs), (j, ch) in enumerate(s[3:end])
        push!(get!(pos, ch, Tuple{Int,Int}[]), (f, j))
    end
    pairs = collect(values(pos)); g = pd.gram
    inner = [(a, b) for (a, b) in pairs if a[1] == b[1]]                 # contraction inside one factor
    isempty(inner) || return zero(Fp)                                     # none in these bases; guard
    # pairs grouped by the last factor they involve, so that partial products are reused
    lastf = [max(a[1], b[1]) for (a, b) in pairs]
    tot = zero(Fp)
    function rec(f::Int, acc::Fp, sel::Vector{Vector{Int}})
        if f > 4
            tot += acc; return
        end
        for (cf, sl) in terms[f]
            sel[f] = sl; x = acc * cf
            for (q, (a, b)) in enumerate(pairs)
                lastf[q] == f || continue
                x *= g[sel[a[1]][a[2]], sel[b[1]][b[2]]]
                iszero(x) && break
            end
            iszero(x) || rec(f + 1, x, sel)
        end
    end
    rec(1, one(Fp), [Int[] for _ in 1:4])
    return tot
end

"contact amplitude of sum_i coef_i O_i: sum over the assignments of legs to fields of the same type"
function pps_amplitude(pd, c::ClassSpec, basis, coefs)
    hl = [i for i in 1:4 if c.legs[i] == 'h']; cl = [i for i in 1:4 if c.legs[i] == 'C']
    tot = zero(Fp)
    for (n, cf) in coefs
        facs = basis[n]
        rf = [f for f in 1:4 if facs[f][1] == 'R']; df = [f for f in 1:4 if facs[f][1] == 'D']
        for ph in Contact.perms(hl), pc in Contact.perms(cl)
            asg = zeros(Int, 4); asg[rf] .= ph; asg[df] .= pc
            tot += cf * monomial_value(pd, c, facs, asg)
        end
    end
    return tot
end

function run_pps(; npts = 3, seed = 1)
    res = Dict{String,Any}()
    for (name, basis, coefs) in (("hhCC", PPS_DF2R2, PPS_32), ("CCCC", PPS_DF4, PPS_33))
        c = CLASSES[name]; rng = MersenneTwister(seed); t0 = time(); ratios = Any[]
        for j in 1:npts
            pd, target = make_point(rng, c)
            a = pps_amplitude(pd, c, basis, coefs)
            push!(ratios, rational_reconstruct(a / target))
            @printf("%s point %d:  [PPS bracket] / (s t u M_tree) = %s   (%.0f s)\n", name, j, string(ratios[end]), time() - t0); flush(stdout)
        end
        res[name] = ratios
    end
    return res
end

function main_pps()
    npts = 3; seed = 1
    for (i, a) in enumerate(ARGS)
        a == "--points" && (npts = parse(Int, ARGS[i+1]))
        a == "--seed" && (seed = parse(Int, ARGS[i+1]))
    end
    run_pps(; npts = npts, seed = seed)
end
abspath(PROGRAM_FILE) == @__FILE__() && main_pps()
