"""
2D Ising model with the Metropolis algorithm.

Spins s = +1 / -1 on an L x L square lattice with periodic boundaries,
energy E = -J * sum over nearest-neighbour pairs of s_i * s_j  (J = 1, k_B = 1).

For each temperature the script equilibrates the lattice, then measures the
magnetization per spin, susceptibility, energy per spin and the fraction of
accepted flips. Results are printed and saved as ising_results.png.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

L = 16  
# lattice is L x L
N = L * L
rng = np.random.default_rng(0)


def sweep(spins, T):
    """One Monte Carlo sweep = N attempted single-spin flips (Metropolis).
    Returns the number of accepted flips."""
    accepted = 0
    for _ in range(N):
        i, j = rng.integers(0, L, size=2)
        nb = (spins[(i + 1) % L, j] + spins[(i - 1) % L, j] +
              spins[i, (j + 1) % L] + spins[i, (j - 1) % L])
        dE = 2 * spins[i, j] * nb          
        # energy change if this spin is flipped
        if dE <= 0 or rng.random() < np.exp(-dE / T):
            spins[i, j] *= -1
            accepted += 1
    return accepted


def energy(spins):
    """Total energy, counting each bond once (right and down neighbours)."""
    return -np.sum(spins * (np.roll(spins, 1, 0) + np.roll(spins, 1, 1)))


temps = np.linspace(1.0, 4.0, 19)
n_eq, n_meas = 400, 800            
# equilibration and measurement sweeps per T
mag, chi, e_avg, acc = [], [], [], []

spins = np.ones((L, L), dtype=int)  
# start fully ordered
for T in temps:
    for _ in range(n_eq):
        sweep(spins, T)
    m_s, e_s, a_s = [], [], 0
    for _ in range(n_meas):
        a_s += sweep(spins, T)
        m_s.append(abs(spins.sum()) / N)
        e_s.append(energy(spins) / N)
    m_s = np.array(m_s)
    mag.append(m_s.mean())
    chi.append(N * (np.mean(m_s ** 2) - m_s.mean() ** 2) / T)
    e_avg.append(np.mean(e_s))
    acc.append(a_s / (n_meas * N))
    print(f"T={T:.2f}  |m|={mag[-1]:.3f}  chi={chi[-1]:.2f}  "
          f"E/N={e_avg[-1]:.3f}  accept={acc[-1]:.3f}")

Tc = 2 / np.log(1 + np.sqrt(2))     
# exact value for an infinite lattice (~2.269)

fig, ax = plt.subplots(1, 4, figsize=(16, 3.8))
data = [(mag, "|m| per spin"), (chi, "susceptibility"),
        (e_avg, "energy per spin"), (acc, "acceptance rate")]
for a, (y, lab) in zip(ax, data):
    a.plot(temps, y, "o-")
    a.axvline(Tc, ls="--", c="gray")
    a.set_xlabel("T")
    a.set_ylabel(lab)
fig.suptitle(f"2D Ising model, Metropolis, L = {L} (dashed line: exact Tc = {Tc:.3f})")
plt.tight_layout()
plt.savefig("ising_results.png", dpi=120)