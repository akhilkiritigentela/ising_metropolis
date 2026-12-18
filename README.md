# 2D Ising Model with the Metropolis Algorithm

A small learning project: Monte Carlo simulation of the 2D Ising model in Python (NumPy + Matplotlib).
This is my first physics simulation, written to understand how Markov chain Monte Carlo is used to
study phase transitions in many-body systems.

## What it does
- Spins (+1 / -1) on an L x L square lattice with periodic boundaries; nearest-neighbour coupling J = 1, k_B = 1.
- Single-spin-flip **Metropolis** updates: a flip is always accepted if it lowers the energy, and otherwise
  accepted with probability exp(-dE / T).
- For each temperature (T = 1 to 4): equilibrate, then measure
  - magnetization per spin |m|
  - susceptibility
  - energy per spin
  - fraction of accepted flips

## Run it
```
pip install numpy matplotlib
python ising_metropolis.py
```
Takes about 30 seconds. It prints the table of results and saves `ising_results.png`.

## Results (L = 16, 400 equilibration + 800 measurement sweeps per temperature)
![results](ising_results.png)

- |m| is close to 1 at low T and falls steeply near T of about 2.3, then stays small at high T.
- Energy per spin goes from about -2 (all bonds aligned) towards 0 as T increases.
- The susceptibility peaks near the transition. It is noisy because the lattice is small and the run is short.
- The acceptance rate is very low at low T (most proposed flips are rejected) and grows with T.
- The exact critical temperature for an infinite lattice is Tc = 2 / ln(1 + sqrt(2)) = 2.269 (dashed line).

## Limitations
- L = 16 is small, so the transition is smeared out and shifted by finite-size effects. Trying L = 8, 16, 32 shows it sharpen.
- Single-spin updates slow down near Tc (critical slowing down). Cluster algorithms (Wolff, Swendsen-Wang) fix this.
- Statistics are modest (one run, one random seed); there are no error bars yet.

## Possible next steps
- Add error bars (binning or bootstrap) and compare several lattice sizes.
- Implement the Wolff cluster algorithm and compare.
- Explore sampling without detailed balance (Suwa and Todo, arXiv:1007.2262).
