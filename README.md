# XENO CODEX v8.0 - independent reproduction

This repository records an **independent re-run** of the five self-contained
programs from the XENO-PHOTON CODEX v8.0 (AETHER-OMEGA) message, on a different
machine from the one that produced the original ledger. It is evidence, not a
copy of the claims: every number below was measured here.

Environment here: Windows 10 + WSL Ubuntu, gcc 13.3, Intel i7-7660U, **2 cores
(4 threads)**, 16 GiB. The original document reports gVisor, gcc 12.2, **8
cores**, 2 GiB. So **timings and speedups are not comparable**; only the
deterministic columns (optima, exact sets, visibility, relative error) are.

## What is here

| File | System | Math |
|---|---|---|
| `xpv4_core.h` | shared index | page 256 / chunk 16; block bound `UB = min(box, ball)` with `box = sum_d max(Q_d L_d, Q_d U_d)`, `ball = <Q,mu> + \|Q\| R` |
| `test_qubo40_v2.c` | Spin-glass QUBO 24Q-40Q | 20 inner spins `s_i` + 44 edge products `s_u s_v` lifted to a key; branch-and-bound with an L1 + Tier-3 upper bound |
| `test_schrod.c` | Feynman path integral 62D | envelope-phase lifting `K_t=[z_t, -0.5||z_t||^2, 0]`, `Q=[alpha z', alpha, 0]`; `\|exp(iS/hbar)\|=1` so the bound is not cancelled by the phase |
| `test_diff.c` | Diffusion denoiser + thermo | Tweedie `x_hat = E_beta[X]`, `beta = 1/sigma^2`; `Cv = beta^2 ( <E^2> - <E>^2 )` |
| `test_hyp.c` | Lorentz `H^63` tree | `d_H = acosh(-<q,k>_L)`, exact isometry `<q,k>_L = <q~,k>_E` with `q~=[-q0, q1..]`; Einstein midpoint |
| `test_ot.c` | Entropic OT (Wasserstein) | `W_{2,eps}^2(delta_y, nu) = \|\|y\|\|^2 - 2 eps ln( (1/N) sum_t exp(-\|\|y-x_t\|\|^2 / 2eps) )` |

## Measured here

**QUBO (deterministic optima, identical to the document):**
```
[24Q] E_min=-18.832984 (0x103c10)   [24Q BruteForce Verify] EXACT_MATCH
[32Q] E_min=-28.489102 (0xf27b626b)  chunks_open=1018
[36Q] E_min=-36.281097 (0x62d7393a6)
[40Q] E_min=-38.971696 (0xe132efb87d) chunks_open=4678
```
The document lists exactly these `E_min` and `4678` chunks for 40Q. Times differ
(40Q solve 1063 ms here vs 532.8 ms).

**Wasserstein (identical):** `W2 : 55.5882 -> 1.2832`, `max_W2_err <= 1.44e-6`,
total `XPv4 718 ms vs BF 3994 ms (5.56x)`.

**Hyperbolic:** `step=0.25 -> r=1.07, 100% chunks, 8/8 Top-1`; `step=0.45 ->
r=1.93, 11.38% chunks, 8/8 Top-1, Einstein-mid err 1.04e-3` (document: 13.73%,
9.69e-4).

**Feynman:** constructive `I=200904`, destructive `I=2.00` (extinction ~1e5x),
`V=0.999980`, `amp_err <= 2.86e-7`, `10.17% chunks`. Absolute values differ from
the document (`I=675.72`, `V=0.999821`, `1436` chunks) because those come from the
later "sharpened packet" variant (`alpha=12`, 16384 slit paths), not this base
file (`alpha=8`, 32768).

**Diffusion:** `rel_err <= 4.44e-7` at every step (XPv4 == brute force exactly);
`Cv` peaks and `S` collapses to 0 (the memorisation regime). The peak is
`Cv=5.533` at `sigma=0.32` and `Cos~0.27`; the document's `Cv=8.199` at
`sigma=0.18` and `Cos 0.99906 vs 0.98350` come from the moderate-corruption
variant (`sigma=0.65` start), not this base file (`sigma=1.80`).

## Sanitizers (the document's "0 error, 0 warning" claim)

All five base programs were rebuilt with
`-O1 -Wall -Wextra -Werror -fsanitize=address,undefined -fopenmp`:

- **Compile**: `-Werror` clean for all five (0 warnings).
- **Runtime**: `exit 0`, no ASAN/UBSAN report, identical deterministic results.

This confirms the rigour contract **for the five base programs**. It does not
cover the GWT swarm (`test_swarm.c` was not provided) nor the v2/v3 variants.

## Not reproduced here
- **GWT-SWARM** (#30): source not provided. Its IRLS/Cauchy SVD, adjoint Plato's
  Key, 4-brain loop and "0 KV rebuild" claims are unverified from my side.
- **v2 variants** of Schrodinger and diffusion, and hyperbolic `step_delta=0.75`
  (#28b): not run.

## Note on chunk counts
The number of opened chunks is **not** a stable column: the search uses dynamic
scheduling and a shared best across threads, so it depends on the core count.
That is why 36Q differs (899 here vs 2720) while 40Q happens to match. Only
`E_min` and `W2` are robust cross-machine proofs.

## Build
```bash
gcc -O3 -march=native -ffp-contract=off -fopenmp test_ot.c -o test_ot -lm && ./test_ot
gcc -O3 -march=native -ffp-contract=off -fopenmp test_hyp.c -o test_hyp -lm && ./test_hyp
gcc -O3 -march=native -ffp-contract=off -fopenmp test_qubo40_v2.c -o test_qubo -lm && ./test_qubo
gcc -O3 -march=native -ffp-contract=off -fopenmp test_schrod.c -o test_schrod -lm && ./test_schrod
gcc -O3 -march=native -ffp-contract=off -fopenmp test_diff.c -o test_diff -lm && ./test_diff
```

## License
MIT.
