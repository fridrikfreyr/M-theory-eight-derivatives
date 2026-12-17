# code/sugra — two-derivative tree amplitudes of 11d supergravity (bosonic), in Julia

`Sugra.jl` computes tree amplitudes of gravitons and three-forms of the two-derivative theory, at any multiplicity, by a
perturbiner: the classical field equations are solved order by order on a sum of plane waves, and the amplitude is the
contraction of the last polarization with the residual of the equations. This is
the base layer of the bootstrap: it supplies the exchange diagrams at five points and beyond, and at four points
$`stu\times`$ the tree amplitude is the target for the eight-derivative contact terms.

Julia standard library only (1.12). Generic in the number type: `Rational{BigInt}` (exact),
`BigFloat`, `Float64`.

## Files

| file | what it is |
|---|---|
| `Sugra.jl` | the module: perturbiner, amplitude, rational kinematics and polarizations, $`t_8`$ and the linearized $`t_8t_8R^4`$ |
| `test_sugra.jl` | regression claims, one PASS/FAIL line each |
| `bench.jl` | time and memory per amplitude against multiplicity and number type |

## Interface

```julia
include("Sugra.jl"); using .Sugra, Random
rng = MersenneTwister(1)
ks = random_kinematics(rng, 5, 11)                 # five massless momenta, sum zero, Rational{BigInt}; dk = 10 keeps them in 10d
es = [random_graviton(rng, k) for k in ks]         # transverse traceless, D x D
cs = [zeros(Rational{BigInt}, 11, 11, 11) for _ in ks]; cs[5] = random_threeform(rng, ks[5]); es[5] .= 0
M, st = amplitude(ks, es, cs; check = true)        # st.maxres, st.maxgauge: field equations and gauges on the currents
```

A leg is a graviton, a three-form, or a superposition. `amplitude(...; last = i)` takes leg `i` off the recursion.
`cscoef`, `stress`, `tracefac` rescale the Chern–Simons coefficient, the $`\tfrac1{12}`$ and the trace term; they are 1 except
in controls.

## Storage and cost

Per multi-particle label (bit mask over the $`n-1`$ legs of the recursion) the state holds, in $`D=11`$: the metric
perturbation and inverse metric (121 numbers each), two Christoffel arrays ($`11^3`$ each), the three-form ($`11^3`$), and four
$`55\times55`$ matrices over ordered index pairs (the second compound of the inverse metric, $`G`$ with indices down, half
raised, and up). That is about 15 000 numbers per label and $`2^{n-1}`$ labels: 15 MB at $`n=8`$ in `Float64`. No dense
$`11^4`$ array is formed anywhere; $`\sqrt{-g}\,G`$ is contracted where it is used. All labels are needed until the top one is
reached, so nothing can be freed during a recursion; a state is garbage once its amplitude is returned.

The time is dominated by the $`3^{n-1}`$ ordered splittings of the labels, each costing a few $`55\times55`$ matrix products.
Measured here (2026-12-03, `bench.jl`, one core, `Float64`, two gravitons and $`n-2`$ three-forms): 2 ms, 8 ms, 0.1 s,
0.1 s and 0.4 s per amplitude at $`n=4,\dots,8`$, with a state of 1.1, 2.2, 4.4, 8.8 and 17.6 MB (doubling per leg, as
counted above). At 256 bits: 0.5 s, 2.6 s, 10 s at $`n=4,5,6`$. The temporaries allocated during one amplitude reach
0.4 GB in total at $`n=8`$ in `Float64`, released as it goes; in-place products would remove most of them and are the first
optimization to make if this layer ever dominates a production run. A process therefore needs well under 1 GB.

## Checks (`test_sugra.jl`)

- G1, G1b: four gravitons in $`D=5,11`$, exact: pure-gauge legs decouple, the result does not depend on the leg taken last,
  the solved currents satisfy the full field equations and stay in de Donder gauge.
- G2: $`M(hhhh)\,stu/(t_8t_8R^4)`$ takes one value at four random points ($`D=6`$ exact, $`D=11`$ at 256 bits).
- G3, G3b: five gravitons exact, six gravitons at 256 bits.
- F1, F2: $`hhCC`$, $`hCCC`$, $`CCCC`$: gauge invariance on every leg, independence of the last leg (this fixes the relative
  normalization $`-\tfrac16`$ of three-form and graviton legs and tests the $`\tfrac1{12}`$), field equations, Lorenz gauge;
  $`hCCC`$ also exact.
- F3: $`hCCC`$ is odd in the Chern–Simons coefficient and vanishes without it; $`CCCC`$ is even and quadratic; $`hhCC`$ is
  independent of it.
- F4, F5: five and six points with three-form legs; momenta restricted to ten dimensions.
- K1–K3: controls. With the stress tensor rescaled the amplitude depends on the leg taken last; with the trace term
  doubled the currents leave the de Donder gauge (the amplitude stays gauge invariant, since the change is equivalent to a
  gauge-invariant exchange term, so only the consistency of the recursion sees it); a non-transverse polarization breaks
  the independence of the last leg.

**Not tested by any of these:** the magnitude of the Chern–Simons coefficient. Gauge invariance and Bose symmetry hold
for any value; it is fixed by supersymmetry, which is tested in `../susy`.
