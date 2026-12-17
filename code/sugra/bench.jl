# bench.jl -- time and memory of one amplitude against multiplicity and number type.   julia bench.jl [nmax=7]
include(joinpath(@__DIR__, "Sugra.jl"))
using .Sugra, Random, Printf
nmax = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 7
const Q = Rational{BigInt}
setprecision(BigFloat, 256)
function setup(rng, types, D)
    n = length(types)
    ks = random_kinematics(rng, n, D)
    es = [types[i] == 'h' ? random_graviton(rng, ks[i]) : zeros(Q, D, D) for i in 1:n]
    cs = [types[i] == 'C' ? random_threeform(rng, ks[i]) : zeros(Q, D, D, D) for i in 1:n]
    return ks, es, cs
end
to(T, ks, es, cs) = ([T.(k) for k in ks], [T.(e) for e in es], [T.(c) for c in cs])
rng = MersenneTwister(1)
let (ks, es, cs) = setup(rng, "hhCC", 11)                       # compile
    amplitude(to(Float64, ks, es, cs)...); amplitude(to(BigFloat, ks, es, cs)...)
end
@printf("%-10s %-9s %10s %12s %14s\n", "legs", "type", "seconds", "alloc MB", "state MB")
for n in 4:nmax, T in (Float64, BigFloat)
    T == BigFloat && n > 6 && continue
    types = "hh" * "C"^(n - 2)                                   # three-form legs: the expensive sector
    ks, es, cs = setup(rng, types, 11)
    kf, ef, cf = to(T, ks, es, cs)
    stats = @timed amplitude(kf, ef, cf)
    st = stats.value[2]
    @printf("%-10s %-9s %10.3f %12.1f %14.2f\n", types, string(T), stats.time, stats.bytes / 2^20,
            Base.summarysize(st) / 2^20)
    flush(stdout)
end
