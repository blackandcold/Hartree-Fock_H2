import argparse
import os

import numpy as np
from scipy.optimize import fmin_powell

from HFSolver import HFSolver


def as_scalar(value):
    return float(np.asarray(value).reshape(-1)[0])


def optimization_function(r_ab, rho, hf_solver):
    return hf_solver.SCF(rho, as_scalar(r_ab))[0]


def main():
    parser = argparse.ArgumentParser(description="Hartree-Fock for H2 molecule")
    parser.add_argument("--r-start", type=float, default=0.5, help="Range start for energy scan")
    parser.add_argument("--r-stop", type=float, default=4.0, help="Range stop for energy scan")
    parser.add_argument("--r-step", type=float, default=0.1, help="Step size for energy scan")
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Show energy vs. R_AB plot",
    )
    args = parser.parse_args()

    # Fixed values that do not change while running the program
    dt = np.float64
    nuclei_positions = [-1, -1, -1, -1, 1, 1, 1, 1]
    # create a 1x8 matrix, for easier use with the indices
    base = [13.00773, 1.962079, 0.444529, 0.1219492] * 2
    number_of_electrons = 2
    break_value = 1e-8
    # hard bound for the SCF loop, to not lock up if it diverges
    maximum_iterations = 200

    hf_solver = HFSolver(base, nuclei_positions, number_of_electrons, break_value, maximum_iterations)

    # equilibrium position in a.u.
    r_ab = 1.3983
    # Guess an initial rho (simple => set to zero)
    rho = np.zeros((len(base), len(base)), dtype=dt)

    energy, rho = hf_solver.SCF(rho, r_ab)
    print(energy)

    r_range = np.arange(args.r_start, args.r_stop, args.r_step)
    energies = [hf_solver.SCF(rho, r)[0] for r in r_range]

    if args.plot:
        cache_root = os.path.join(os.getcwd(), ".cache")
        os.makedirs(cache_root, exist_ok=True)
        os.environ.setdefault("MPLCONFIGDIR", os.path.join(cache_root, "matplotlib"))
        os.environ.setdefault("XDG_CACHE_HOME", cache_root)
        import matplotlib

        matplotlib.use("QtAgg")
        from matplotlib import pyplot as plt
        plt.plot(r_range, energies, "r--")
        plt.xlabel("R_AB")
        plt.ylabel("Energy")
        plt.show()

    # List of minimization algorithms:
    # https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.fmin_powell.html
    # fmin_powell needs a function to minimize that returns one value.
    r_ab_min = fmin_powell(optimization_function, 1.0, args=(rho, hf_solver), disp=False)
    r_ab_min = as_scalar(r_ab_min)
    print("Minimal radius:", r_ab_min)
    energy, _ = hf_solver.SCF(rho, r_ab_min)
    print("Energy at minimal radius:", energy)


if __name__ == "__main__":
    main()
