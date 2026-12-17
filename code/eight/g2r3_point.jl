# g2r3_point.jl -- conversion of a point of Eight.jl to the PointData of ../contact (used by g2r3.jl and covariant.jl)
"the point of Eight.jl in the form used by ../contact (same list of vectors)"
function pointdata(pt::Eight.Point)
    n = length(pt.ks); nv = length(pt.vecs)
    gram = Fp[mdot11(a, b) for a in pt.vecs, b in pt.vecs]; nodevecs = Vector{Int}[]
    for i in 1:n
        k = pt.kid[i]
        if pt.kinds[i] == 'h'
            push!(nodevecs, [k, pt.pol[i][1]]); push!(nodevecs, [k, pt.pol[i][2]])
        else
            push!(nodevecs, vcat(k, pt.pol[i]))
        end
    end
    mand = zeros(Fp, n, n)
    for i in 1:n, j in 1:n
        i != j && (mand[i, j] = mdot11(pt.ks[i] .+ pt.ks[j], pt.ks[i] .+ pt.ks[j]))
    end
    return Contact.PointData(gram, nodevecs, pt.kid, mand)
end
mdot11(a, b) = Eight.mdot(a, b)
