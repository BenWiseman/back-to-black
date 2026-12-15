# back-to-black: Black holes older than the Big Bang?

Author: B. H. Wiseman

This bundle contains the Python scripts, expected outputs, figure sources and automated verification gate for the manuscript *Black holes older than the Big Bang?* (`letter_bh_older.tex` and `letter_supplement.tex`).

## Tested environment

- Python 3.12.13
- `numpy` 2.5.3
- `scipy` 1.18.1
- `sympy` 1.14.0
- `matplotlib` 3.11.2

## Reproduction

Run every calculation, regenerate both figures and execute the manuscript number gate and planted-error checks in one command:

```bash
bash reproduce.sh
```

Set `PYTHON=/path/to/python` if your environment uses a non-default interpreter. Reference logs and PDFs are stored in `expected_outputs/`.

## Files

| File | Role |
|---|---|
| `swiss_bounce.py` | Bounce threshold $M_{\min} = \frac{16}{3\sqrt3} M_H(\rho_b)$ and edge trajectories across regions I, II, III, II$'$, I$'$ |
| `pitch_numbers.py` | Reference scales ($M_H(1\,\mathrm{s})$, Bekenstein-Hawking entropy, cosmological baselines) |
| `ideation_routes.py` | Last-scattering distance $D$, recombination horizon $\chi_{\rm rec}$, and $\chi_{\rm need}$ |
| `letter_numbers.py` | Relic dark-matter fractions, entropy ratios, re-entry heating, and Eddington growth tracks |
| `letter_numbers_extra.py` | GW230529 $\rho_b$ bounds, $\Lambda$CDM parent floors, and visible-universe relic totals |
| `letter_numbers_fold1.py` | Temperature-scale relation $M_{\min}(T_b, g_*)$ and equality horizon mass |
| `closing_numbers.py` | Post-bounce inflation ceiling, parent contraction floors, and curvature sensitivity |
| `adjudicate_pass1.py` | Weyl invariant scaling under conformal rescaling |
| `adjudicate_letter_m31f.py` | Lattice QCD $g_*$ spline checks, neutrino entropy, and inflation energy-ratio bound |
| `adjudicate_letter_mimo.py` | Bounce-correction bounds on $\chi$ and $g_*$ consistency |
| `adjudicate_letter_referees.py` | Matter-per-entropy e-fold limit, $M_{\lim}$ consistency, and photon-diffusion checks |
| `adjudicate_cqg_referees.py` | Surface-gravity ratios, fluid-accretion factors, neutron-star ratios, and perturbation growth |
| `adjudicate_round2.py` | Inner-horizon collision laws, bound-star matching, Planck-density delay, near-extremal crossover, event-horizon integral, 20 kpc NEC bound, $27/e^2$ inflation bound, helium track, and photon-share $\mu$ limits (24 planted-error controls) |
| `letter_figure.py` | Generates `fig_letter.pdf` and `fig_letter.png` |
| `letter_penrose.py` | Generates `fig_penrose.pdf` and `fig_penrose.png` |
| `letter_number_gate.py` | Verifies every number and number word in `letter_bh_older.tex` and `letter_supplement.tex` against script logs and 37 SymPy identities, then runs 47 planted-error tests |

## Planted-error validation

Both `adjudicate_round2.py` (24 deliberate errors) and `letter_number_gate.py` (47 deliberate errors across the main text and appendices) inject known mistakes and assert that every check catches them before exiting with status 0.

## License

Code (`.py`, `.sh`) is released under the MIT License; the manuscript, appendices, figures and documentation are released under CC BY 4.0. See `LICENSE`.
