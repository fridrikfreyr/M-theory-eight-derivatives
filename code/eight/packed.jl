# packed.jl -- the amplitude of an eight-derivative operator on the classical solution, as nilpotent.jl, with every tensor
# stored packed by its antisymmetries and sparse, at every stage.
#
# Same quantity as amplitude_nil (nilpotent.jl): the multilinear part, in all n legs, of int sqrt(-g) O on the classical
# solution (int O for epsilon monomials).  Every field is a graded tensor: for each subset P of the legs (a bit mask) the
# P-component.  Here a component is not a dense 11^r array but a sparse vector over packed index groups:
#   * a tensor has a list of groups of index letters; each group is antisymmetric in its letters (a single index is a
#     group of one) and is stored over the sorted k-subsets of 1..11 (C(11, k) values, a k-set as an 11-bit mask);
#     R_{abcd} = ([ab],[cd]) 55 x 55, G_{abcd} = [abcd] 330, nabla_a G_{bcde} = ([a],[bcde]) 11 x 330, C_{abc} = [abc]
#     165, the numerical epsilon = one group of 11 letters (one value);
#   * the value stored for sorted sets S_1, S_2, ... is the component with the sorted values of S_g given to the letters
#     of group g in their order; any other assignment of distinct values is a signed copy;
#   * the component of subset P is a SparseVector{Fp} over the product of the group dimensions (column-major).
# A monomial is a tensor network evaluated by pairwise joins, in the order of PK_ORDERS (tuned, orders_n<n>.txt) or
# else one found by dynamic programming over subsets of its tensors.  A join contracts all common letters at once:
#   * the common letters are split into blocks, letters in the same group on both sides; a block of m letters is
#     antisymmetric on both sides and is summed over sorted m-sets with the factor m!;
#   * a side is flattened, entry by entry, into (kept letters) x (blocks) by hand-coded split tables (each sorted set S
#     of a group -> its splittings into a kept set and block sets, with the sign of the permutation), the leftover
#     letters of a group staying one packed group; column pointers are kept only over the columns that occur;
#   * the product, in the mode that needs least memory (join_direct):
#       - both sides flattened and kept, the result built subset by subset, every entry once (a row of the result
#         accumulated over the kept index of the other side);
#       - or, for a result with few packed components, one side kept flattened, the other streamed subset by subset
#         into one accumulator per result subset (one pass over its entries for all compatible subsets);
#       - or, when one side has every letter contracted and would split into many entries, that side not flattened at
#         all: each split of a streamed entry is mapped to its packed index (union of the block sets per group, with
#         the sign that sorts them) and looked up.
#     No index range of a contraction is ever stored densely; the accumulators are bounded by PK_ACCMAX.
# The inverse metric is not applied by raising slot by slot: all letters of one group contracted through the metric are
# raised together with the graded m-th compound of g^{-1}, Lambda^m[J, J'] = det g^{-1}[J, J'] / m! (packed, sparse,
# from the Laplace expansion of the graded determinant), up to the legs the monomial leaves for it, on the side where
# that splits fewest entries (a group raised whole keeps its packing).  A pair of letters in one factor (traces, only in
# the Euler density) is the contraction with Lambda^m on both groups.
# Subsets that leave too few legs for the factors still to come are dropped as they arise (as nilpotent.jl).
# Checks: test_packed.jl.
#   packed_factors(pt, st)                    the packed graded factors of a state (shared between monomials)
#   amplitude_pk(pt, st, monomials; pf)       as amplitude_nil
isdefined(Main, :Eight) || (include(joinpath(@__DIR__, "../sugra/Sugra.jl")); include(joinpath(@__DIR__, "../contact/Contact.jl")); include(joinpath(@__DIR__, "Eight.jl")))
using .Sugra, .Contact, .Eight, SparseArrays, Printf

const PKD = 11
const PK_SETS = [UInt16[] for _ in 0:PKD]                 # k-sets of 1..11 as masks (bit i-1 for value i), by size
const PK_RANK = zeros(Int32, 1 << PKD)                     # mask -> 1-based position in its size class
for m in 0:(1<<PKD)-1
    k = count_ones(m); push!(PK_SETS[k+1], UInt16(m)); PK_RANK[m+1] = length(PK_SETS[k+1])
end
pk_dim(k::Int) = binomial(PKD, k)
pk_rank(m::Integer) = Int(PK_RANK[m+1])
"sorted values of a mask"
pk_vals(m::Integer) = [i for i in 1:PKD if (m >> (i - 1)) & 1 == 1]
pk_mask(v) = UInt16(sum((1 << (i - 1) for i in v); init = 0))

"a graded packed tensor: groups of letters, letters already raised (or epsilon letters), components by leg subset"
mutable struct PT
    groups::Vector{Vector{Char}}
    raised::Set{Char}
    blk::Dict{Int,SparseVector{Fp,Int}}
    f::Int                       # factors with legs absorbed
    g::Int                       # three-form factors (G, D, C) absorbed
end
pt_dims(T::PT) = [pk_dim(length(g)) for g in T.groups]
pt_letters(T::PT) = reduce(vcat, T.groups; init = Char[])
pt_nnz(T::PT) = sum((nnz(v) for v in values(T.blk)); init = 0)
pt_bytes(T::PT) = sum((16 * nnz(v) for v in values(T.blk)); init = 0)

# ---------------------------------------------------------------------------------------------------------------
# split tables

"""
split table of a group of k letters whose letters belong to parts: `part[i]` (0 = kept, 1.. = blocks, local numbering)
and `ord[i]` (position of letter i in its part's order).  For every sorted k-set S (by rank) the list of splittings into
one set per part, the sorted values of each part given to its letters in its order, with the sign of the permutation
that sorts the resulting sequence.  Stored flat: entries ptr[r]:ptr[r+1]-1, ranks (0-based) per part, sign.
"""
struct SplitTab
    ptr::Vector{Int32}
    rk::Matrix{Int32}            # parts x entries: 0-based rank of the part's set in its size class
    sg::Vector{Int8}
end
const SPLIT = Dict{Tuple{Int,Vector{Int8},Vector{Int8}},SplitTab}()

function split_tab(k::Int, part::Vector{Int8}, ord::Vector{Int8})
    get!(SPLIT, (k, part, ord)) do
        np = Int(maximum(part; init = Int8(0))) + 1
        sz = [count(==(p), part) for p in 0:np-1]
        ptr = Int32[1]; rk = Int32[]; sg = Int8[]
        seq = zeros(Int, k); ms = zeros(UInt16, np)
        for S in PK_SETS[k+1]
            # choose the set of each part from what is left, in order of parts
            function rec(p::Int, rest::UInt16)
                if p == np
                    # sequence of values in letter order
                    for i in 1:k
                        v = pk_vals(ms[part[i]+1]); seq[i] = v[ord[i]]
                    end
                    inv = 0
                    for i in 1:k, j in i+1:k
                        seq[i] > seq[j] && (inv += 1)
                    end
                    append!(rk, Int32[pk_rank(ms[q]) - 1 for q in 1:np]); push!(sg, iseven(inv) ? 1 : -1)
                    return
                end
                # all submasks of rest of size sz[p+1]
                sub = rest
                while true
                    if count_ones(sub) == sz[p+1]
                        ms[p+1] = sub; rec(p + 1, rest & ~sub)
                    end
                    sub == 0 && break
                    sub = (sub - UInt16(1)) & rest
                end
            end
            rec(0, S)
            push!(ptr, Int32(length(sg) + 1))
        end
        SplitTab(ptr, reshape(rk, np, :), sg)
    end
end

# ---------------------------------------------------------------------------------------------------------------
# flattening a tensor into a matrix (kept letters) x (blocks)

"""
layout of one side of a join: for each group of T and each sorted set of the group (by 0-based rank r), the options
optr[g][r+1]:optr[g][r+2]-1, each with its contribution to the row index (kept letters of this side), to the column
index (blocks shared with the other side) and its sign.  Groups without contracted letters have one option.
"""
struct Side
    optr::Vector{Vector{Int32}}
    orow::Vector{Vector{Int}}
    ocol::Vector{Vector{Int}}
    oneg::Vector{Vector{Bool}}
    kept::Vector{Vector{Char}}   # kept groups (in this side's group order)
    nrow::Int
end

function make_side(T::PT, blocks::Vector{Vector{Char}}, cstride::Vector{Int})
    optr = Vector{Int32}[]; orow = Vector{Int}[]; ocol = Vector{Int}[]; oneg = Vector{Bool}[]; kept = Vector{Char}[]; nrow = 1
    bof = Dict{Char,Int}(); for (b, L) in enumerate(blocks), c in L; bof[c] = b; end
    for grp in T.groups
        k = length(grp); bl = unique([bof[c] for c in grp if haskey(bof, c)])   # global blocks met by this group
        kl = [c for c in grp if !haskey(bof, c)]
        part = Int8[haskey(bof, c) ? findfirst(==(bof[c]), bl) : 0 for c in grp]
        ord = Int8[haskey(bof, c) ? findfirst(==(c), blocks[bof[c]]) : findfirst(==(c), kl) for c in grp]
        t = split_tab(k, part, ord)
        rs = isempty(kl) ? 0 : nrow
        cs = [cstride[b] for b in bl]
        ne = length(t.sg)
        push!(optr, t.ptr); push!(oneg, [t.sg[e] < 0 for e in 1:ne])
        push!(orow, [Int(t.rk[1, e]) * rs for e in 1:ne])
        push!(ocol, [sum((Int(t.rk[q+1, e]) * cs[q] for q in eachindex(cs)); init = 0) for e in 1:ne])
        if !isempty(kl)
            push!(kept, kl); nrow *= pk_dim(length(kl))
        end
    end
    return Side(optr, orow, ocol, oneg, kept, nrow)
end

"""
the entries of component v of T as (row, column, value) of the matrix (kept) x (blocks) of side s, values times `fac`
(0-based row and column)
"""
function flatten!(I::Vector{Int}, J::Vector{Int}, V::Vector{Int}, v::SparseVector{Fp,Int}, dims::Vector{Int}, s::Side, fac::Fp)
    ng = length(dims); r = zeros(Int, ng); lo = zeros(Int, ng); hi = zeros(Int, ng); cur = zeros(Int, ng)
    nzi = nonzeros(v); nzx = SparseArrays.nonzeroinds(v)
    optr = s.optr; orow = s.orow; ocol = s.ocol; oneg = s.oneg
    @inbounds for e in eachindex(nzx)
        rem = nzx[e] - 1
        ok = true; brow = 0; bcol = 0; bneg = false; multi = 0
        for g in 1:ng
            rg = rem % dims[g]; rem = div(rem, dims[g])
            l = Int(optr[g][rg+1]); h = Int(optr[g][rg+2]) - 1
            if h < l
                ok = false; break
            elseif h == l
                brow += orow[g][l]; bcol += ocol[g][l]; oneg[g][l] && (bneg = !bneg)
            else
                multi += 1; lo[multi] = l; hi[multi] = h; cur[multi] = l; r[multi] = g
            end
        end
        ok || continue
        val = (nzi[e] * fac).v
        if multi == 0
            push!(I, brow); push!(J, bcol); push!(V, bneg ? (val == 0 ? 0 : PRIME - val) : val)
            continue
        end
        while true
            row = brow; col = bcol; neg = bneg
            for q in 1:multi
                g = r[q]; c = cur[q]
                row += orow[g][c]; col += ocol[g][c]; oneg[g][c] && (neg = !neg)
            end
            push!(I, row); push!(J, col); push!(V, neg ? (val == 0 ? 0 : PRIME - val) : val)
            q = 1
            while q <= multi
                cur[q] += 1
                cur[q] <= hi[q] && break
                cur[q] = lo[q]; q += 1
            end
            q > multi && break
        end
    end
end

"""
compressed (by column) form of entries (row, col, val), 0-based, with `ncol` columns: column pointers (1-based ranges),
rows and values in column order (rows unsorted within a column)
"""
function by_col(I::Vector{Int}, J::Vector{Int}, V::Vector{Int}, ncol::Int)
    n = length(I)
    if ncol <= 2n + 64                       # pointers over all columns: no more than the entries
        ptr = zeros(Int, ncol + 1)
        @inbounds for j in J; ptr[j+2] += 1; end
        ptr[1] = 1
        @inbounds for j in 1:ncol; ptr[j+1] += ptr[j]; end
        pos = copy(ptr); rows = Vector{Int}(undef, n); vals = Vector{Int}(undef, n)
        @inbounds for e in eachindex(I)
            p = pos[J[e]+1]; rows[p] = I[e]; vals[p] = V[e]; pos[J[e]+1] = p + 1
        end
        return Int[], ptr, rows, vals
    end
    # many more columns than entries: the distinct columns (sorted) and pointers over them only
    pm = sortperm(J); uc = Int[]; ptr = Int[]
    @inbounds for (q, e) in enumerate(pm)
        (isempty(uc) || uc[end] != J[e]) && (push!(uc, J[e]); push!(ptr, q))
    end
    push!(ptr, n + 1)
    return uc, ptr, I[pm], V[pm]
end

"work arrays of the join kernel (one process is one thread), grown, never shrunk"
const PK_ACC = Int[]; const PK_MARK = Bool[]; const PK_TOUCH = Int[]

"""
compressed (by row) form of entries (row, col, val), 0-based: the distinct rows in increasing order, row pointers
(1-based ranges) into cols and vals.  Counting sort when the rows span little more than the entries, else a sort.
"""
function by_row(I::Vector{Int}, J::Vector{Int}, V::Vector{Int}, nrow::Int)
    n = length(I)
    if nrow <= 4n
        cnt = zeros(Int, nrow + 1)
        @inbounds for i in I; cnt[i+2] += 1; end
        nu = 0
        @inbounds for r in 1:nrow; cnt[r+1] > 0 && (nu += 1); end
        ur = Vector{Int}(undef, nu); rp = Vector{Int}(undef, nu + 1); u = 0
        cnt[1] = 1
        @inbounds for r in 1:nrow
            if cnt[r+1] > 0
                u += 1; ur[u] = r - 1; rp[u] = cnt[r]
            end
            cnt[r+1] += cnt[r]
        end
        rp[nu+1] = n + 1
        J2 = similar(J); V2 = similar(V)
        @inbounds for e in 1:n
            q = cnt[I[e]+1]; J2[q] = J[e]; V2[q] = V[e]; cnt[I[e]+1] = q + 1
        end
        return ur, rp, J2, V2
    end
    pm = sortperm(I); ur = Int[]; rp = Int[]
    @inbounds for (q, e) in enumerate(pm)
        (isempty(ur) || ur[end] != I[e]) && (push!(ur, I[e]); push!(rp, q))
    end
    push!(rp, n + 1)
    return ur, rp, J[pm], V[pm]
end

"""
one subset R of the result: sum over the pairs (P, Q) with P | Q = R of (row side P) x (column side Q), the row-side
components merged row by row, so that every entry of R is produced once: for each row a dense accumulator over the
kept index of the column side (nc), flushed in increasing order.  Output appended to OI (linear index over (kept C,
kept R), 1-based, increasing) and OV.  Lazy reduction: acc < 2^62 + p is kept by subtracting a multiple of p near 2^62
when acc >= 2^62; a product is below (p - 1)^2 < 2^62 - 2^32, so acc + a b < 2^63 never overflows.
"""
function kernel_R!(OI::Vector{Int}, OV::Vector{Fp}, As::Vector{NTuple{4,Vector{Int}}}, Bs::Vector{NTuple{4,Vector{Int}}}, nc::Int)
    length(PK_ACC) < nc && (resize!(PK_ACC, nc); resize!(PK_MARK, nc); fill!(PK_ACC, 0); fill!(PK_MARK, false))
    acc = PK_ACC; mark = PK_MARK; touch = PK_TOUCH; empty!(touch)
    p = PRIME; M = (Int(2)^62 ÷ p) * p; T62 = Int(2)^62
    np = length(As); cur = ones(Int, np); fl = 0
    @inbounds while true
        row = typemax(Int)
        for i in 1:np
            c = cur[i]; ur = As[i][1]
            c <= length(ur) && ur[c] < row && (row = ur[c])
        end
        row == typemax(Int) && break
        for i in 1:np
            ur, rp, cols, vals = As[i]; c = cur[i]
            (c <= length(ur) && ur[c] == row) || continue
            bcol, bptr, brow, bval = Bs[i]; dense = isempty(bcol)
            for e in rp[c]:rp[c+1]-1
                a = vals[e]; b = cols[e]
                if dense
                    lo = bptr[b+1]; hi = bptr[b+2] - 1
                else
                    k = searchsortedfirst(bcol, b)
                    (k > length(bcol) || bcol[k] != b) && continue
                    lo = bptr[k]; hi = bptr[k+1] - 1
                end
                fl += hi - lo + 1
                for t in lo:hi
                    kc = brow[t]
                    if !mark[kc+1]
                        mark[kc+1] = true; push!(touch, kc)
                    end
                    x = acc[kc+1] + a * bval[t]
                    acc[kc+1] = x >= T62 ? x - M : x
                end
            end
            cur[i] = c + 1
        end
        base = nc * row + 1
        if 8 * length(touch) >= nc
            for kc in 0:nc-1
                mark[kc+1] || continue
                x = acc[kc+1] % p; acc[kc+1] = 0; mark[kc+1] = false
                x != 0 && (push!(OI, base + kc); push!(OV, Fp(x, Val(:raw))))
            end
        else
            sort!(touch)
            for kc in touch
                x = acc[kc+1] % p; acc[kc+1] = 0; mark[kc+1] = false
                x != 0 && (push!(OI, base + kc); push!(OV, Fp(x, Val(:raw))))
            end
        end
        empty!(touch)
    end
    PK_FLOPS[] += fl
    return
end

"result components (len x subsets) up to which a join streams one side into accumulators (see join_direct)"
const PK_ACCMAX = Ref(1 << 22)
"join mode: :auto (by memory), or forced (tests): :rows (both sides kept), :stream (no lookup), :lookup (where possible)"
const PK_MODE = Ref(:auto)

"entries of T after flattening on side s (each entry times its number of splittings)"
function flat_count(T::PT, s::Side)
    dims = pt_dims(T); tot = 0
    for v in values(T.blk)
        @inbounds for i in SparseArrays.nonzeroinds(v)
            rem = i - 1; m = 1
            for g in eachindex(dims)
                rg = rem % dims[g]; rem = div(rem, dims[g])
                m *= Int(s.optr[g][rg+2] - s.optr[g][rg+1])
                m == 0 && break
            end
            tot += m
        end
    end
    return tot
end

"""
the column-side components of the subsets Qs merged by column: (distinct columns, or empty when the pointers run over all
ncol columns; pointers; for each entry the position of its subset in Qs, its kept index, its value)
"""
function merge_cols(Bm, Qs::Vector{Int}, ncol::Int)
    Bs = [Bm[Q] for Q in Qs]; n = sum(length(B[3]) for B in Bs)
    qi = Vector{Int}(undef, n); kc = Vector{Int}(undef, n); vv = Vector{Int}(undef, n)
    if all(B -> isempty(B[1]), Bs)
        ptr = zeros(Int, ncol + 1); ptr[1] = 1
        for B in Bs
            bp = B[2]
            @inbounds for b in 1:ncol; ptr[b+1] += bp[b+1] - bp[b]; end
        end
        @inbounds for b in 1:ncol; ptr[b+1] += ptr[b]; end
        pos = ptr[1:ncol]
        for (i, B) in enumerate(Bs)
            _, bp, br, bv = B
            @inbounds for b in 1:ncol, t in bp[b]:bp[b+1]-1
                p = pos[b]; qi[p] = i; kc[p] = br[t]; vv[p] = bv[t]; pos[b] = p + 1
            end
        end
        return Int[], ptr, qi, kc, vv
    end
    cols = Vector{Int}(undef, n); p = 0
    for (i, B) in enumerate(Bs)
        bc, bp, br, bv = B
        @inbounds for j in 1:length(bp)-1, t in bp[j]:bp[j+1]-1
            p += 1; cols[p] = isempty(bc) ? j - 1 : bc[j]; qi[p] = i; kc[p] = br[t]; vv[p] = bv[t]
        end
    end
    pm = sortperm(cols); uc = Int[]; ptr = Int[]
    @inbounds for (q, e) in enumerate(pm)
        (isempty(uc) || uc[end] != cols[e]) && (push!(uc, cols[e]); push!(ptr, q))
    end
    push!(ptr, n + 1)
    return uc, ptr, qi[pm], kc[pm], vv[pm]
end

"as accum!, against the merged components of several subsets, each with its accumulator: one pass over the entries"
function accum_multi!(accs::Vector{Vector{Int}}, I::Vector{Int}, J::Vector{Int}, V::Vector{Int},
                      Mg::Tuple{Vector{Int},Vector{Int},Vector{Int},Vector{Int},Vector{Int}}, nc::Int)
    bcol, bptr, bq, brow, bval = Mg; dense = isempty(bcol)
    M = (Int(2)^62 ÷ PRIME) * PRIME; T62 = Int(2)^62; fl = 0
    @inbounds for e in eachindex(I)
        b = J[e]
        if dense
            lo = bptr[b+1]; hi = bptr[b+2] - 1
        else
            k = searchsortedfirst(bcol, b)
            (k > length(bcol) || bcol[k] != b) && continue
            lo = bptr[k]; hi = bptr[k+1] - 1
        end
        x0 = V[e]; base = nc * I[e] + 1; fl += hi - lo + 1
        for t in lo:hi
            a = accs[bq[t]]; q = base + brow[t]; x = a[q] + x0 * bval[t]
            a[q] = x >= T62 ? x - M : x
        end
    end
    PK_FLOPS[] += fl
    return
end

"""
accumulate the product of the flattened row-side entries (I, J, V; any order) with one column-side component B into the
dense accumulator a of one result subset (index kc + nc row + 1); lazy reduction as kernel_R!
"""
function accum!(a::Vector{Int}, I::Vector{Int}, J::Vector{Int}, V::Vector{Int}, B::NTuple{4,Vector{Int}}, nc::Int)
    bcol, bptr, brow, bval = B; dense = isempty(bcol)
    M = (Int(2)^62 ÷ PRIME) * PRIME; T62 = Int(2)^62; fl = 0
    @inbounds for e in eachindex(I)
        b = J[e]
        if dense
            lo = bptr[b+1]; hi = bptr[b+2] - 1
        else
            k = searchsortedfirst(bcol, b)
            (k > length(bcol) || bcol[k] != b) && continue
            lo = bptr[k]; hi = bptr[k+1] - 1
        end
        x0 = V[e]; base = nc * I[e] + 1; fl += hi - lo + 1
        for t in lo:hi
            q = base + brow[t]; x = a[q] + x0 * bval[t]
            a[q] = x >= T62 ? x - M : x
        end
    end
    PK_FLOPS[] += fl
    return
end

"signed 1-based index into the lookup side of every flattened entry (by its column J); 0 where the sets of a group overlap"
function lookup_index!(LI::Vector{Int}, J::Vector{Int}, cstride::Vector{Int}, bdim::Vector{Int}, bsz::Vector{Int}, lstr::Vector{Int},
                       lptr::Vector{Int}, lblk::Vector{Int}, lpos::Vector{Int}, dptr::Vector{Int}, dblk::Vector{Int})
    nb = length(bdim); mask = zeros(Int, nb); seq = zeros(Int, PKD); ng = length(lptr) - 1
    @inbounds for e in eachindex(J)
        col = J[e]
        for b in 1:nb
            mask[b] = Int(PK_SETS[bsz[b]+1][(col ÷ cstride[b]) % bdim[b] + 1])
        end
        lin = 1; neg = false; ok = true
        for gi in 1:ng
            U = 0
            for d in dptr[gi]:dptr[gi+1]-1
                m = mask[dblk[d]]
                U & m != 0 && (ok = false; break)
                U |= m
            end
            ok || break
            k = 0
            for j in lptr[gi]:lptr[gi+1]-1
                m = mask[lblk[j]]
                for _ in 2:lpos[j]; m &= m - 1; end
                k += 1; seq[k] = trailing_zeros(m)
            end
            for j in 1:k, j2 in j+1:k
                seq[j] > seq[j2] && (neg = !neg)
            end
            lin += (pk_rank(U) - 1) * lstr[gi]
        end
        LI[e] = ok ? (neg ? -lin : lin) : 0
    end
    return
end

"accumulate V[e] times the entry LI[e] of w (signed index) into a at row I[e]; lazy reduction as kernel_R!"
function lookup_acc!(a::Vector{Int}, I::Vector{Int}, V::Vector{Int}, LI::Vector{Int}, w::SparseVector{Fp,Int})
    wi = SparseArrays.nonzeroinds(w); wv = nonzeros(w); fl = 0
    M = (Int(2)^62 ÷ PRIME) * PRIME; T62 = Int(2)^62
    @inbounds for e in eachindex(LI)
        li = LI[e]; li == 0 && continue
        t = searchsortedfirst(wi, abs(li))
        (t > length(wi) || wi[t] != abs(li)) && continue
        y = wv[t].v; li < 0 && (y = PRIME - y)
        q = I[e] + 1; x = a[q] + V[e] * y
        a[q] = x >= T62 ? x - M : x; fl += 1
    end
    PK_FLOPS[] += fl
    return
end

"""
join of S (streamed, flattened subset by subset on side ss) with L, all of whose letters are contracted, kept packed: the
blocks of a flattened entry of S give, group by group of L, the union of their sets (zero unless disjoint) and the sign
of the permutation that sorts the values in L's letter order; that entry of L is found by binary search.  Result over
the kept groups of S, accumulated per result subset (len x subsets within the streaming bound).
"""
function join_lookup(S::PT, ss::Side, L::PT, blocks::Vector{Vector{Char}}, cstride::Vector{Int}, fac::Fp, keep, len::Int, Rset)
    nb = length(blocks); bdim = [pk_dim(length(b)) for b in blocks]; bsz = [length(b) for b in blocks]
    ldims = pt_dims(L); lstr = cumprod(vcat(1, ldims[1:end-1]))
    # per group gi of L: its letters (block, position in the block's sorted letters) in L's letter order, entries
    # lptr[gi]:lptr[gi+1]-1 of lblk, lpos; its distinct blocks dptr[gi]:dptr[gi+1]-1 of dblk
    lptr = [1]; lblk = Int[]; lpos = Int[]; dptr = [1]; dblk = Int[]
    for g in L.groups
        for c in g
            b = something(findfirst(bl -> c in bl, blocks)); push!(lblk, b); push!(lpos, something(findfirst(==(c), blocks[b])))
        end
        push!(lptr, length(lblk) + 1)
        for b in unique(lblk[lptr[end-1]:end]); push!(dblk, b); end
        push!(dptr, length(dblk) + 1)
    end
    dims = pt_dims(S)
    acc = Dict{Int,Vector{Int}}(R => zeros(Int, len) for R in Rset)
    I = Int[]; J = Int[]; V = Int[]; LI = Int[]
    for (P, v) in S.blk
        time() > PK_DEADLINE[] && throw(PKTimeout())
        Qs = [Q for Q in keys(L.blk) if P & Q == 0 && keep(P | Q)]
        isempty(Qs) && continue
        empty!(I); empty!(J); empty!(V)
        flatten!(I, J, V, v, dims, ss, fac)
        isempty(V) && continue
        resize!(LI, length(J))
        lookup_index!(LI, J, cstride, bdim, bsz, lstr, lptr, lblk, lpos, dptr, dblk)
        for Q in Qs
            lookup_acc!(acc[P | Q], I, V, LI, L.blk[Q])
        end
    end
    res = Dict{Int,SparseVector{Fp,Int}}()
    for (R, a) in acc
        OI = Int[]; OV = Fp[]
        @inbounds for k in eachindex(a)
            x = a[k] % PRIME
            x != 0 && (push!(OI, k); push!(OV, Fp(x, Val(:raw))))
        end
        isempty(OI) || (res[R] = SparseVector(len, OI, OV))
    end
    return res
end

"""
direct join of X and Y: contract all common letters (no metric: the caller has raised what needs it), as blocks of
letters in the same group on both sides.  `keep(M)` selects the leg subsets of the result.  The result's groups are the
kept groups of the column side (the side with fewer kept components), then those of the row side.
"""
function join_direct(X::PT, Y::PT, keep)
    tj = time(); f0 = PK_FLOPS[]
    com = intersect(pt_letters(X), pt_letters(Y))
    gx = Dict(c => i for (i, g) in enumerate(X.groups) for c in g); gy = Dict(c => i for (i, g) in enumerate(Y.groups) for c in g)
    keys_ = sort(unique([(gx[c], gy[c]) for c in com]))
    blocks = Vector{Char}[sort([c for c in com if (gx[c], gy[c]) == k]) for k in keys_]
    cstride = Int[]; ncol = 1
    for b in blocks; push!(cstride, ncol); ncol *= pk_dim(length(b)); end
    fac = prod((Fp(factorial(length(b))) for b in blocks); init = one(Fp))
    sx = make_side(X, blocks, cstride); sy = make_side(Y, blocks, cstride)
    len = sx.nrow * sy.nrow                                     # packed size of one component of the result
    Rset = Set{Int}(P | Q for P in keys(X.blk) for Q in keys(Y.blk) if P & Q == 0 && keep(P | Q))
    # a result with few packed components (len times subsets within PK_ACCMAX): one side streamed subset by subset into
    # an accumulator per result subset, only the side with the smaller flattening kept; otherwise both sides kept,
    # flattened, and the result built subset by subset (every entry once), the row side the one with more kept components
    # memory (numbers): streaming keeps the accumulators, the smaller flattening and one subset of the larger; building
    # the result subset by subset keeps both flattenings (two numbers per entry each)
    fx = flat_count(X, sx); fy = flat_count(Y, sy)
    nbig = fx < fy ? length(Y.blk) : length(X.blk)
    stream = PK_MODE[] == :auto ? (length(Rset) * len <= PK_ACCMAX[] ||
             length(Rset) * len + 2 * min(fx, fy) + 3 * max(fx, fy) ÷ max(nbig, 1) <= 2 * (fx + fy)) : PK_MODE[] != :rows
    # a side with every letter contracted is not flattened at all when the other side is streamed through it
    # (only when that side's flattening is large: a small one is cheaper flattened, with direct column pointers)
    onL = sy.nrow == 1 && (sx.nrow != 1 || fy >= fx)           # Y is the side looked up
    if stream && (sx.nrow == 1 || sy.nrow == 1) && PK_MODE[] != :stream && (PK_MODE[] == :lookup || (onL ? fy : fx) > PK_ACCMAX[])
        S, ss, L = onL ? (X, sx, Y) : (Y, sy, X)
        res = join_lookup(S, ss, L, blocks, cstride, fac, keep, len, Rset)
        PK_LOG[] && @printf("      %.2f s lookup, streamed %d entries: join %s(%d nz) * %s(%d nz) blocks %s -> %s %d nz on %d subsets\n",
            time() - tj, onL ? fx : fy, join(String.(X.groups), "|"), pt_nnz(X), join(String.(Y.groups), "|"), pt_nnz(Y),
            join(String.(blocks), "|"), join(String.(ss.kept), "|"), sum((nnz(v) for v in values(res)); init = 0), length(res))
        return PT(ss.kept, union(X.raised, Y.raised), res, X.f + Y.f, X.g + Y.g)
    end
    swap = stream ? fx < fy : sx.nrow < sy.nrow
    Rt, Ct, sr, sc = swap ? (Y, X, sy, sx) : (X, Y, sx, sy)
    dr = pt_dims(Rt); dc = pt_dims(Ct); nc = sc.nrow
    groups = vcat(sc.kept, sr.kept); raised = union(X.raised, Y.raised)
    # column side: by block, for every subset, built once
    t0 = time()
    Bm = Dict{Int,NTuple{4,Vector{Int}}}()
    I = Int[]; J = Int[]; V = Int[]
    for (Q, v) in Ct.blk
        any(P -> P & Q == 0 && keep(P | Q), keys(Rt.blk)) || continue
        empty!(I); empty!(J); empty!(V)
        flatten!(I, J, V, v, dc, sc, one(Fp))
        isempty(V) && continue
        Bm[Q] = by_col(I, J, V, ncol)
    end
    t0 = pk_tick(:flattenB, t0)
    Am = Dict{Int,NTuple{4,Vector{Int}}}()
    res = Dict{Int,SparseVector{Fp,Int}}(); emitted = 0
    if stream
        acc = Dict{Int,Vector{Int}}(R => zeros(Int, len) for R in Rset)
        for (P, v) in Rt.blk
            time() > PK_DEADLINE[] && throw(PKTimeout())
            Qs = [Q for Q in keys(Bm) if P & Q == 0 && keep(P | Q)]
            isempty(Qs) && continue
            empty!(I); empty!(J); empty!(V)
            flatten!(I, J, V, v, dr, sr, fac)
            isempty(V) && continue
            if length(Qs) == 1
                accum!(acc[P | Qs[1]], I, J, V, Bm[Qs[1]], nc)
            else
                accum_multi!([acc[P | Q] for Q in Qs], I, J, V, merge_cols(Bm, Qs, ncol), nc)
            end
        end
        for (R, a) in acc
            OI = Int[]; OV = Fp[]
            @inbounds for k in eachindex(a)
                x = a[k] % PRIME
                x != 0 && (push!(OI, k); push!(OV, Fp(x, Val(:raw))))
            end
            emitted += length(OI)
            isempty(OI) || (res[R] = SparseVector(len, OI, OV))
        end
        I = Int[]; J = Int[]; V = Int[]
    else
        # row side: by row, for every subset that meets a column-side subset, built once
        for (P, v) in Rt.blk
            any(Q -> P & Q == 0 && keep(P | Q), keys(Bm)) || continue
            empty!(I); empty!(J); empty!(V)
            flatten!(I, J, V, v, dr, sr, fac)
            isempty(V) || (Am[P] = by_row(I, J, V, sr.nrow))
        end
        I = Int[]; J = Int[]; V = Int[]                  # release the work arrays
        t0 = pk_tick(:flattenA, t0)
        # the result, subset by subset: every entry produced once
        pairs = Dict{Int,Vector{Tuple{Int,Int}}}()
        for P in keys(Am), Q in keys(Bm)
            P & Q == 0 && keep(P | Q) && push!(get!(() -> Tuple{Int,Int}[], pairs, P | Q), (P, Q))
        end
        for R in sort!(collect(keys(pairs)))
            time() > PK_DEADLINE[] && throw(PKTimeout())
            prs = pairs[R]
            OI = Int[]; OV = Fp[]
            kernel_R!(OI, OV, [Am[P] for (P, _) in prs], [Bm[Q] for (_, Q) in prs], nc)
            emitted += length(OI); emitted > PK_MAXNNZ[] && throw(PKTimeout())
            isempty(OI) || (res[R] = SparseVector(len, OI, OV))
        end
    end
    pk_tick(:product, t0)
    PK_LOG[] && PK_GCLOG[] && GC.gc()
    PK_LOG[] && @printf("      %.2f s %.1e flops, flattened rows %d cols %d, live %.2f GB: ", time() - tj, PK_FLOPS[] - f0,
                        sum((length(a[3]) for a in values(Am)); init = 0), sum((length(b[3]) for b in values(Bm)); init = 0), Base.gc_live_bytes() / 2^30)
    PK_LOG[] && @printf("      join %s(%d nz, %d sub) * %s(%d nz, %d sub) blocks %s -> %s %d nz on %d subsets  [cols %d x rows %d, contracted %d]\n",
        join(String.(X.groups), "|"), pt_nnz(X), length(X.blk), join(String.(Y.groups), "|"), pt_nnz(Y), length(Y.blk), join(String.(blocks), "|"),
        join(String.(groups), "|"), sum((nnz(v) for v in values(res)); init = 0), length(res), nc, sr.nrow, ncol)
    return PT(groups, raised, res, X.f + Y.f, X.g + Y.g)
end

"rename letters of T (a Dict old => new)"
function pt_rename(T::PT, ren::Dict{Char,Char})
    r(c) = get(ren, c, c)
    return PT([[r(c) for c in g] for g in T.groups], Set(r(c) for c in T.raised), T.blk, T.f, T.g)
end

# ---------------------------------------------------------------------------------------------------------------
# the graded factors and the compounds of the inverse metric

"""
packed graded factors of a state: kind => (component by subset, as a SparseVector over the kind's groups); the graded
inverse metric (subset => 11 x 11) and sqrt(-g); compounds Lambda^m of g^{-1} computed on demand
"""
function packed_factors(pt, st)
    n = length(pt.ks); maxs = n - 3; prs = st.prs
    masks = [P for P in 1:(1<<n)-1 if count_ones(P) <= maxs]
    prk = [pk_rank(pk_mask(p)) for p in prs]                  # pair index of Sugra -> rank of the 2-set
    fac = Dict{Char,Dict{Int,SparseVector{Fp,Int}}}()
    function build(kind::Char)
        get!(fac, kind) do
            F = Dict{Int,SparseVector{Fp,Int}}()
            for P in masks
                I = Int[]; V = Fp[]
                if kind == 'R'
                    Rp = riemann_packed(st, P)
                    for q in axes(Rp, 2), p in axes(Rp, 1)
                        x = Rp[p, q]; iszero(x) && continue
                        push!(I, prk[p] + 55 * (prk[q] - 1)); push!(V, x)
                    end
                    isempty(V) || (F[P] = sparsevec(I, V, 55 * 55))
                elseif kind == 'G' || kind == 'D'
                    st.hasC || continue
                    if kind == 'G'
                        Gm = st.G[P+1]; size(Gm, 1) == length(prs) || continue
                        for S in PK_SETS[5]
                            v = pk_vals(S); x = Gm[st.pr[v[1], v[2]], st.pr[v[3], v[4]]]
                            iszero(x) || (push!(I, pk_rank(S)); push!(V, x))
                        end
                        isempty(V) || (F[P] = sparsevec(I, V, 330))
                    else
                        DG = nablaG_packed(st, P)
                        for a in 1:PKD, S in PK_SETS[5]
                            v = pk_vals(S); x = DG[a][st.pr[v[1], v[2]], st.pr[v[3], v[4]]]
                            iszero(x) || (push!(I, a + 11 * (pk_rank(S) - 1)); push!(V, x))
                        end
                        isempty(V) || (F[P] = sparsevec(I, V, 11 * 330))
                    end
                elseif kind == 'C'
                    st.hasC || continue
                    Cm = st.C[P+1]
                    for S in PK_SETS[4]
                        v = pk_vals(S); x = Cm[v[1], v[2], v[3]]
                        iszero(x) || (push!(I, pk_rank(S)); push!(V, x))
                    end
                    isempty(V) || (F[P] = sparsevec(I, V, 165))
                else
                    error("packed_factors: factor $kind")
                end
            end
            F
        end
    end
    etainv = Fp[a == b ? (a == 1 ? -1 : 1) : 0 for a in 1:PKD, b in 1:PKD]
    ginv = Dict{Int,Matrix{Fp}}(0 => etainv)
    sq = Dict{Int,Fp}(0 => one(Fp))
    for T in 1:(1<<n)-1
        count_ones(T) <= maxs || continue
        all(iszero, st.ginv[T+1]) || (ginv[T] = copy(st.ginv[T+1]))
        iszero(st.s[T+1]) || (sq[T] = st.s[T+1])
    end
    cmask = sum((1 << (i - 1) for i in 1:n if any(!iszero, pt.cs[i])); init = 0)
    return (fac = build, ginv = ginv, sqrtg = sq, n = n, cmask = cmask, lam = Dict{Tuple{Int,Int},Dict{Int,SparseVector{Fp,Int}}}(),
            order = Dict{Vector{String},Any}())
end

"""
graded compound Lambda^m of g^{-1} on leg subsets of at most tmax legs: packed (J, J') -> det g^{-1}[J, J'] / m!, as a
SparseVector over C(11,m)^2 (J first).  Laplace expansion along the largest row of J, with the graded product.
"""
function lambda_m(pf, m::Int, tmax::Int)
    get!(pf.lam, (m, tmax)) do
        g = Dict(T => M for (T, M) in pf.ginv if count_ones(T) <= tmax)
        # Lam[T] as Dict{(maskJ, maskJ'), Fp}, the determinant (not yet divided by m!)
        cur = Dict{Int,Dict{Tuple{UInt16,UInt16},Fp}}()
        for (T, M) in g
            d = Dict{Tuple{UInt16,UInt16},Fp}()
            for b in 1:PKD, a in 1:PKD
                iszero(M[a, b]) || (d[(UInt16(1) << (a - 1), UInt16(1) << (b - 1))] = M[a, b])
            end
            cur[T] = d
        end
        for mm in 2:m
            nxt = Dict{Int,Dict{Tuple{UInt16,UInt16},Fp}}()
            for (T1, d1) in cur, (T2, M) in g
                T1 & T2 == 0 || continue
                T = T1 | T2; count_ones(T) <= tmax || continue
                d = get!(() -> Dict{Tuple{UInt16,UInt16},Fp}(), nxt, T)
                for ((J0, K0), x) in d1
                    top = 16 - leading_zeros(J0)                   # largest value in J0 (1-based)
                    for r in top+1:PKD, c in 1:PKD
                        (K0 >> (c - 1)) & 1 == 1 && continue
                        y = M[r, c]; iszero(y) && continue
                        K = K0 | (UInt16(1) << (c - 1))
                        pos = count_ones(K & ((UInt16(1) << (c - 1)) - UInt16(1))) + 1   # position of c in K
                        z = x * y
                        isodd(mm + pos) && (z = -z)
                        key = (J0 | (UInt16(1) << (r - 1)), K)
                        d[key] = get(d, key, zero(Fp)) + z
                    end
                end
            end
            cur = nxt
        end
        dm = pk_dim(m); inv = one(Fp) / Fp(factorial(m))
        out = Dict{Int,SparseVector{Fp,Int}}()
        for (T, d) in cur
            I = Int[]; V = Fp[]
            for ((J, K), x) in d
                iszero(x) && continue
                push!(I, pk_rank(J) + dm * (pk_rank(K) - 1)); push!(V, x * inv)
            end
            isempty(V) || (out[T] = sparsevec(I, V, dm * dm))
        end
        out
    end
end

"the tensor Lambda^m with letters `a` (first group) and `b` (second group), all raised"
lambda_pt(pf, a::Vector{Char}, b::Vector{Char}, tmax::Int) = PT([a, b], Set(vcat(a, b)), lambda_m(pf, length(a), tmax), 0, 0)

const PK_PLACE = collect('A':'Z')

"""
join with the metric: the common letters lowered on both sides are first raised, each on one side, with Lambda^m on all
such letters of one group at once (a group raised whole keeps its packing; raising part of a group splits it).  Of
four plans (all on X, all on Y, the whole groups of X on X and the rest on Y, and the converse) the one that splits the
fewest entries is taken, then the one that raises the fewest; then the direct join.
"""
function pk_join(pf, X::PT, Y::PT, keep, keepx, keepy, tmax::Int)
    com = intersect(pt_letters(X), pt_letters(Y))
    met = Set(c for c in com if !(c in X.raised) && !(c in Y.raised))
    if !isempty(met)
        nx, ny = pt_nnz(X), pt_nnz(Y)
        function plan(first::PT, other::PT, onlywhole::Bool)
            bl = Tuple{Bool,Vector{Char}}[]; done = Set{Char}()
            for g in first.groups
                b = [c for c in g if c in met]
                (isempty(b) || (onlywhole && length(b) < length(g))) && continue
                push!(bl, (first === X, b)); union!(done, b)
            end
            for g in other.groups
                b = [c for c in g if c in met && !(c in done)]
                isempty(b) || push!(bl, (other === X, b))
            end
            split = sum((onx ? nx : ny for (onx, b) in bl if length(b) < length((onx ? X : Y).groups[findfirst(g -> b[1] in g, (onx ? X : Y).groups)])); init = 0)
            return (split, sum((onx ? nx : ny for (onx, _) in bl); init = 0)), bl
        end
        plans = [plan(X, Y, false), plan(Y, X, false), plan(X, Y, true), plan(Y, X, true)]
        mblocks = plans[argmin([p[1] for p in plans])][2]
        for (onx, b) in mblocks
            ph = PK_PLACE[1:length(b)]; L = lambda_pt(pf, b, ph, tmax)
            ren = Dict(zip(ph, b))
            if onx
                X = pt_rename(join_direct(X, L, keepx), ren); X = PT(X.groups, union(X.raised, b), X.blk, X.f, X.g)
            else
                Y = pt_rename(join_direct(Y, L, keepy), ren); Y = PT(Y.groups, union(Y.raised, b), Y.blk, Y.f, Y.g)
            end
            (isempty(X.blk) || isempty(Y.blk)) && return PT(Vector{Char}[], Set{Char}(), Dict{Int,SparseVector{Fp,Int}}(), X.f + Y.f, X.g + Y.g)
        end
    end
    return join_direct(X, Y, keep)
end

# ---------------------------------------------------------------------------------------------------------------
# monomials

"groups of a factor kind with its letters"
function factor_groups(kind::Char, lab::Vector{Char})
    kind == 'R' && return [lab[1:2], lab[3:4]]
    kind == 'D' && return [lab[1:1], lab[2:5]]
    kind == 'G' && return [lab[1:4]]
    kind == 'C' && return [lab[1:3]]
    error("factor_groups: $kind")
end

"""
order of joins by dynamic programming over subsets of the tensors.  Cost of a join A B = (compatible pairs of leg
subsets) x (entries of A after splitting) x (entries of B after splitting) / (contracted size), with entries = packed size
(product of C(11, open letters) over the groups) times the splitting multiplicity of each group (k open letters of which
m_b go to block b: k! / ((k - sum m_b)! prod m_b!)); the kernel's work is entries of A times entries of B per block.
Returns the tree and its cost; `pk_tree_cost` gives the cost of any tree.
"""
function pk_order(groups::Vector{Vector{Vector{Char}}}, legf::Vector{Int}, n::Int, F::Int; costonly = nothing, kbest::Int = 1)
    nt = length(groups); full = (1 << nt) - 1
    inU(t, U) = (U >> (t - 1)) & 1 == 1
    allc = [c for t in 1:nt for g in groups[t] for c in g]
    owner = Dict{Char,Vector{Tuple{Int,Int}}}()                       # letter -> (tensor, group) of its two occurrences
    for t in 1:nt, (j, g) in enumerate(groups[t]), c in g; push!(get!(() -> Tuple{Int,Int}[], owner, c), (t, j)); end
    isopen(c, U) = count(((t, _),) -> inU(t, U), owner[c]) == 1
    fU(U) = sum((legf[t] for t in 1:nt if inU(t, U)); init = 0)
    cap(U) = (f = fU(U); f == 0 ? 0 : min(n - (F - f), f == 1 ? n - 3 : n))
    function npairs(A, B)
        fa = fU(A); fb = fU(B); ca, cb, cu = cap(A), cap(B), cap(A | B); s = 0.0
        for x in fa:ca, y in fb:cb
            x + y <= cu && (s += binomial(n, x) * binomial(n - x, y))
        end
        return s
    end
    # per side: packed size and splitting multiplicity of the letters shared with the other side
    function side(A, B)
        sz = 1.0; mult = 1.0
        for t in 1:nt
            inU(t, A) || continue
            for g in groups[t]
                op = [c for c in g if isopen(c, A)]; k = length(op); sz *= binomial(PKD, k)
                sh = [c for c in op if any(((u, _),) -> inU(u, B), owner[c])]
                isempty(sh) && continue
                # blocks: shared letters grouped by the group of their other occurrence
                cnt = Dict{Tuple{Int,Int},Int}()
                for c in sh, (u, j) in owner[c]; inU(u, B) && (cnt[(u, j)] = get(cnt, (u, j), 0) + 1); end
                mult *= factorial(k) / (factorial(k - length(sh)) * prod(factorial(m) for m in values(cnt)))
            end
        end
        return sz, mult
    end
    function csize(A, B)
        cnt = Dict{Any,Int}()
        for c in keys(owner)
            o = owner[c]; length(o) == 2 || continue
            (ta, ja), (tb, jb) = o
            if inU(ta, A) && inU(tb, B)
                k = ((ta, ja), (tb, jb)); cnt[k] = get(cnt, k, 0) + 1
            elseif inU(tb, A) && inU(ta, B)
                k = ((tb, jb), (ta, ja)); cnt[k] = get(cnt, k, 0) + 1
            end
        end
        return prod((binomial(PKD, m) for m in values(cnt)); init = 1.0)
    end
    nsub(U) = (f = fU(U); f == 0 ? 1.0 : Float64(sum(binomial(n, x) for x in f:max(f, cap(U)))))
    function kept(A, B)                                             # packed size of the letters of A not shared with B
        s = 1.0
        for t in 1:nt
            inU(t, A) || continue
            for g in groups[t]
                s *= binomial(PKD, count(c -> isopen(c, A) && !any(((u, _),) -> inU(u, B), owner[c]), g))
            end
        end
        return s
    end
    function jcost(A, B)
        sa, ma = side(A, B); sb, mb = side(B, A)
        # row side: the one with more kept components (as join_direct); its entries are split once per subset, the
        # column side's once per subset, and every row entry meets the column entries of its block
        ka, kb = kept(A, B), kept(B, A)
        er, ec = ka >= kb ? (sa * ma, sb * mb) : (sb * mb, sa * ma)
        nr, ncs = ka >= kb ? (nsub(A), nsub(B)) : (nsub(B), nsub(A))
        return nr * er + ncs * ec + npairs(A, B) * er * ec / csize(A, B)
    end
    if costonly !== nothing
        tc(t) = t isa Int ? (0.0, 1 << (t - 1)) : ((c1, U1) = tc(t[1]); (c2, U2) = tc(t[2]); (c1 + c2 + jcost(U1, U2), U1 | U2))
        return tc(costonly)[1]
    end
    # the kbest cheapest trees of every subset (costs add over joins, so the k best of U come from the k best of its parts)
    best = [Tuple{Float64,Any}[] for _ in 1:full]
    for t in 1:nt; best[1<<(t-1)] = [(0.0, t)]; end
    for U in 1:full
        count_ones(U) >= 2 || continue
        cand = Tuple{Float64,Any}[]
        A = (U - 1) & U
        while A > 0
            B = U ⊻ A
            if A < B
                jc = jcost(A, B)
                for (ca, ta) in best[A], (cb, tb) in best[B]
                    push!(cand, (ca + cb + jc, (ta, tb)))
                end
            end
            A = (A - 1) & U
        end
        sort!(cand, by = first); best[U] = cand[1:min(kbest, length(cand))]
    end
    return kbest == 1 ? best[full][1][2] : best[full], best[full][1][1]
end

"a join gave up: the time of the evaluation passed PK_DEADLINE (order tuning only)"
struct PKTimeout <: Exception end
const PK_DEADLINE = Ref(Inf)
const PK_MAXNNZ = Ref(typemax(Int))     # entries a join may emit before it gives up (order tuning only)

"""
tuned join orders: monomial (factors joined by spaces) => tree over the tensors (non-epsilon factors in order, then the
epsilon); read from a file of lines `tree<TAB>monomial` (tune_pk.jl); monomials not listed use the cost model
"""
const PK_ORDERS = Dict{String,Any}()
function load_orders(file::String)
    for l in eachline(file)
        (startswith(l, "#") || isempty(strip(l))) && continue
        t, mono = split(l, '\t')
        occursin(r"^[0-9(), ]+$", t) || error("load_orders: not a tree: $t")
        PK_ORDERS[String(mono)] = eval(Meta.parse(t))
    end
    return length(PK_ORDERS)
end

const PK_LAST = Ref{Any}(nothing)       # (groups, legs, n, F, tree) of the last monomial, for tuning
const PK_STATS = Ref((0, 0))            # (largest nnz of a join result, its subsets), reset by the caller
const PK_TIME = Dict{Symbol,Float64}()  # seconds by stage (flatten, sparse, product, accumulate, raise), for profiling
const PK_LOG = Ref(false)               # print every join
const PK_GCLOG = Ref(false)             # with PK_LOG: a full collection before each line, so that live = what the join holds
const PK_FLOPS = Ref(0)                 # multiply-adds of the join kernel
pk_tick(k::Symbol, t0::Float64) = (PK_TIME[k] = get(PK_TIME, k, 0.0) + time() - t0; time())

"one monomial on the classical solution: the multilinear part in all legs"
function monomial_pk(facs::Vector{String}, pf; sqrtg::Bool = true, tree = nothing)
    n = pf.n; full = (1 << n) - 1
    ie = findfirst(f -> f[1] == 'E', facs)
    fl = [f for f in eachindex(facs) if f != ie]; F = length(fl)
    gk = [facs[f][1] in "GDC" ? 1 : 0 for f in fl]; G = sum(gk)
    G > count_ones(pf.cmask) && return zero(Fp)
    tmax = n - F                                  # legs left for one piece of the metric
    keepfor(f, g) = M -> count_ones(M) <= n - (F - f) && count_ones(pf.cmask & (full ⊻ M)) >= G - g
    ts = PT[]; tgroups = Vector{Vector{Vector{Char}}}(); legf = Int[]
    for f in fl
        kind = facs[f][1]; lab = collect(facs[f][3:end])
        comp = pf.fac(kind); isempty(comp) && return zero(Fp)
        # a letter twice in one factor: the second occurrence renamed, traced with Lambda below
        lab2 = copy(lab); tr = Tuple{Char,Char}[]; ph = 'a'
        for (j, c) in enumerate(lab)
            if count(==(c), lab[1:j-1]) == 1
                p = Char(0x3b1 + length(tr)); lab2[j] = p; push!(tr, (c, p))
            end
        end
        T = PT(factor_groups(kind, lab2), Set{Char}(), comp, 1, kind in "GDC" ? 1 : 0)
        if !isempty(tr)
            g0 = T.groups; gof(c) = findfirst(g -> c in g, g0)
            any(((a, b),) -> gof(a) == gof(b), tr) && return zero(Fp)      # g^{ab} on an antisymmetric pair
            tblocks = [[(a, b) for (a, b) in tr if (gof(a), gof(b)) == k] for k in sort(unique([(gof(a), gof(b)) for (a, b) in tr]))]
            for prs in tblocks
                L = lambda_pt(pf, [a for (a, _) in prs], [b for (_, b) in prs], tmax)
                T = join_direct(T, L, keepfor(1, T.g))
                isempty(T.blk) && return zero(Fp)
            end
        end
        push!(ts, T); push!(tgroups, T.groups); push!(legf, 1)
    end
    if ie !== nothing
        el = collect(facs[ie][3:end])
        E = PT([el], Set(el), Dict(0 => sparsevec([1], [one(Fp)], 1)), 0, 0)
        push!(ts, E); push!(tgroups, E.groups); push!(legf, 0)
    end
    tree === nothing && (tree = get(PK_ORDERS, join(facs, " "), nothing))
    tree === nothing && (tree = get!(() -> pk_order(tgroups, legf, n, F)[1], pf.order, facs))
    PK_LAST[] = (tgroups, legf, n, F, tree)
    function ev(t)
        t isa Int && return ts[t]
        A = ev(t[1]); A === nothing && return nothing
        B = ev(t[2]); B === nothing && return nothing
        f = A.f + B.f; g = A.g + B.g
        J = pk_join(pf, A, B, keepfor(f, g), keepfor(A.f, A.g), keepfor(B.f, B.g), tmax)
        isempty(J.blk) && return nothing
        nz = pt_nnz(J); nz > PK_STATS[][1] && (PK_STATS[] = (nz, length(J.blk)))
        return J
    end
    S = ev(tree)
    S === nothing && return zero(Fp)
    isempty(S.groups) || error("monomial_pk: open letters left $(S.groups)")
    if ie !== nothing
        return haskey(S.blk, full) ? S.blk[full][1] : zero(Fp)
    end
    val = zero(Fp)
    for (M, v) in S.blk
        if sqrtg
            U = full ⊻ M; haskey(pf.sqrtg, U) && (val += v[1] * pf.sqrtg[U])
        else
            M == full && (val += v[1])
        end
    end
    return val
end

"as amplitude_nil: the multilinear part of int sqrt(-g) sum_m c_m O_m on the classical solution (int O for epsilon monomials)"
function amplitude_pk(pt, st, monomials; sqrtg::Bool = true, pf = packed_factors(pt, st))
    tot = zero(Fp)
    for (cf, facs) in monomials
        tot += cf * monomial_pk(facs, pf; sqrtg = sqrtg)
    end
    return tot
end
