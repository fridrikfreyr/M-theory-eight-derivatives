# inputs.jl -- the results of earlier steps that later steps read, from the files the earlier steps write:
#   class_pivots(legs), class_norbits(legs)   the independent contact orbits of a class and its number of orbits, from
#       the pivot file PIVOT_DIR/<class>.txt of ../contact/ranks.jl --merge --save-pivots (Contact.read_pivots); indices
#       into the orbit representatives in the order of ../contact/orbits/<class>.txt (the enumeration for five fields)
#   solution5(name)   the solution of a five-field class on its independent orbits (exact rationals), from the report
#       SOLUTION_DIR/<name>/solution.txt of system5.jl <name> --merge --save
# PIVOT_DIR (default ../output/pivots) and SOLUTION_DIR (default ../../Output) are environment variables.
isdefined(Main, :Contact) || error("inputs.jl: load ../contact/Contact.jl first")

"legs => class tag of the file names (the classes of the derivation)"
const CLASS_TAG = Dict("hhCCC" => "hhCCC_nd1_eps", "hCCCC" => "hCCCC_nd2", "CCCCC" => "CCCCC_nd3_eps",
                       "hhCCCC" => "hhCCCC_nd0", "CCCCCC" => "CCCCCC_nd2", "hCCCCC" => "hCCCCC_nd1_eps",
                       "hCCCCCC" => "hCCCCCC_nd0", "CCCCCCC" => "CCCCCCC_nd1_eps", "CCCCCCCC" => "CCCCCCCC_nd0")
pivot_dir() = get(ENV, "PIVOT_DIR", joinpath(@__DIR__, "../output/pivots"))
const PIVOT_CACHE = Dict{String,Tuple{Vector{Int},Int}}()
"(pivots, number of orbits) of the class with these legs; `dir` another directory of pivot files (not cached)"
function pivot_data(legs::AbstractString; dir::String = "")
    f(d) = Contact.read_pivots(joinpath(d, CLASS_TAG[legs] * ".txt"))
    return dir == "" ? get!(() -> f(pivot_dir()), PIVOT_CACHE, legs) : f(dir)
end
class_pivots(legs::AbstractString; dir::String = "") = pivot_data(legs; dir = dir)[1]
class_norbits(legs::AbstractString; dir::String = "") = pivot_data(legs; dir = dir)[2]

"the file of the solution of a five-field class written by system5.jl --merge --save"
solution_file(name::AbstractString) = (d = get(ENV, "SOLUTION_DIR", ""); d == "" ? joinpath(@__DIR__, "../output/$(name)/solution.txt") : joinpath(d, name, "solution.txt"))
"the solution of a five-field class on its independent orbits, exact rationals, from the report of system5.jl --merge"
function solution5(name::AbstractString; file::String = solution_file(name))
    isfile(file) || error("no solution file $file: it is written by system5.jl $name --merge --out DIR --save FILE")
    ls = readlines(file); i = findfirst(l -> occursin("solution on the independent orbits", l), ls)
    (i === nothing || i == length(ls)) && error("$file: no solution line")
    return [(q = split(strip(x), "//"); length(q) == 1 ? parse(Int, q[1]) // 1 : parse(Int, q[1]) // parse(Int, q[2])) for x in split(ls[i+1], ",")]
end
