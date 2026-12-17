# convert_g231.jl -- block files of g231.jl (V, m2, k32, kodd, 5367 orbits) to the format of system5.jl
# (V, m2, B32, Lodd, B33 = 0, the 42 independent orbits of the pivot file, inputs.jl).  B_(3.3) vanishes on hhCCC (checked per block).
#   julia convert_g231.jl <in dir> <out dir>
include(joinpath(@__DIR__, "../contact/Contact.jl")); include(joinpath(@__DIR__, "inputs.jl"))
indir, outdir = ARGS; mkpath(outdir)
for f in sort(filter(f -> startswith(f, "g231_p") && endswith(f, ".txt"), readdir(indir)))
    lines = readlines(joinpath(indir, f)); h = split(lines[1]); nc = parse(Int, h[findfirst(==("space"), h)+1])
    no = parse(Int, h[findfirst(==("orbits"), h)+1]); no == class_norbits("hhCCC") || error("$f: $no orbits")
    open(joinpath(outdir, f), "w") do io
        println(io, replace(lines[1], "known 3 orbits $no" => "known 4 orbits $(length(class_pivots("hhCCC")))", "# g231" => "# g231 (converted from g231.jl)"))
        for l in lines[2:end]
            x = split(l)
            println(io, join(vcat(x[1:nc+3], ["0"], x[nc+3 .+ class_pivots("hhCCC")]), " "))
        end
    end
end
