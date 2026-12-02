#!/usr/bin/env python3
"""
Replicate a periodic fragmented sample (Rockable conf) along x, y and/or z.

The base sample comes from a periodic Neper tessellation converted by tess2rockable.py:
cells crossing a periodic face are not cut, they stick out and fit exactly into the
neighbouring copy. Translating the sample by integer multiples of the period therefore
gives a seamless assembly.

All copies keep the cluster, group and shape (name) of the original fragments, so
apply_particle_sticking glues the copies together at start-up. Particles are written
copy by copy (copy k holds ids [k*N, (k+1)*N) ), which lets post-processing recover the
copy index as floor(id / N).

Usage as a module (see make_block_f3p.py):

    from replicate_periodic import read_tess_period, replicate
    period = read_tess_period("block.tess")
    data = replicate(read_rockable_file("block_sticked.conf"), [nx, ny, 1], period, center=True)

Usage from the command line:

    PYTHONPATH=<exaDEM>/scripts python3 replicate_periodic.py block.tess block_sticked.conf out.conf --nx 4 --ny 2 --center
"""

import argparse
import dataclasses
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lib.data_class import RockableData  # noqa: E402
from lib.io_utils import read_rockable_file, write_rockable_file  # noqa: E402


# READ THE PERIOD OF A NEPER TESSELLATION
# -----------------------------------------------
def read_tess_period(tess_file):
    """
    Read the periodicity of a Neper .tess file.

    The **periodicity / *general section contains two lines:
        px py pz        (0/1 flags, periodic directions)
        Lx Ly Lz        (period lengths)

    Parameters
    ----------
    tess_file : str
        path to the Neper .tess file

    Returns
    ----------
    np.ndarray
        period lengths (Lx, Ly, Lz); 0 in the non-periodic directions
    """
    with open(tess_file, "r") as f:
        in_periodicity = False
        for line in f:
            s = line.strip()
            if s.startswith("**"):
                in_periodicity = s.lower() == "**periodicity"
                continue
            if in_periodicity and s == "*general":
                flags = [int(v) for v in next(f).split()[:3]]
                lengths = [float(v) for v in next(f).split()[:3]]
                period = np.array([L if p else 0.0 for p, L in zip(flags, lengths)])
                if not np.any(period > 0):
                    raise ValueError(f"{tess_file}: no periodic direction")
                return period
    raise ValueError(f"{tess_file}: no **periodicity section (tessellation is not periodic)")


# REPLICATE A ROCKABLE SAMPLE
# -----------------------------------------------
def replicate(data, n, period, center=False):
    """
    Replicate a periodic sample n[0] x n[1] x n[2] times.

    Parameters
    ----------
    data : RockableData
        base sample (read with read_rockable_file)
    n : sequence of 3 int
        number of copies along x, y, z (>= 1)
    period : sequence of 3 float
        period lengths (read_tess_period); a direction with period 0 can only have 1 copy
    center : bool
        if True, the assembly is centred on the base sample along each replicated direction
        (copies at offsets (i - (n-1)/2) * L); directions with a single copy are unchanged.
        If False, copies are at offsets i * L, i = 0..n-1.

    Returns
    ----------
    RockableData
        new data object (the input is not modified); params, interactions and
        stick_distance are kept, particles and n_particles are updated
    """
    n = [int(k) for k in n]
    period = np.asarray(period, dtype=float)
    if len(n) != 3 or len(period) != 3:
        raise ValueError("n and period must have 3 components")
    for d, (k, L) in enumerate(zip(n, period)):
        if k < 1:
            raise ValueError(f"number of copies along {'xyz'[d]} must be >= 1 (got {k})")
        if k > 1 and L <= 0:
            raise ValueError(f"direction {'xyz'[d]} is not periodic: cannot make {k} copies")

    base = data.particles
    if data.n_particles != len(base):
        raise ValueError(f"conf announces {data.n_particles} particles but {len(base)} were read")

    shift0 = np.array([-(k - 1) / 2 * L if center else 0.0 for k, L in zip(n, period)])
    particles = []
    for ix in range(n[0]):
        for iy in range(n[1]):
            for iz in range(n[2]):
                off = shift0 + np.array([ix, iy, iz]) * period
                for p in base:
                    pos = tuple(float(c) for c in np.asarray(p.pos) + off)
                    particles.append(dataclasses.replace(p, pos=pos))

    return RockableData(
        params=dataclasses.replace(data.params, values=dict(data.params.values)),
        interactions=data.interactions,
        particles=particles,
        n_particles=len(particles),
        stick_distance=data.stick_distance,
        time=data.time,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tess_file", help="periodic Neper tessellation (gives the period)")
    parser.add_argument("conf_file", help="base Rockable conf (from tess2rockable.py)")
    parser.add_argument("out_file", help="output Rockable conf")
    parser.add_argument("--nx", type=int, default=1, help="copies along x")
    parser.add_argument("--ny", type=int, default=1, help="copies along y")
    parser.add_argument("--nz", type=int, default=1, help="copies along z")
    parser.add_argument("--center", action="store_true", help="centre the assembly on the base sample")
    args = parser.parse_args()

    period = read_tess_period(args.tess_file)
    data = read_rockable_file(args.conf_file)
    out = replicate(data, [args.nx, args.ny, args.nz], period, center=args.center)
    write_rockable_file(args.out_file, out)
    print(f"period {period.tolist()}: {data.n_particles} x {args.nx} x {args.ny} x {args.nz} "
          f"= {out.n_particles} particles -> {args.out_file}")


if __name__ == "__main__":
    main()
