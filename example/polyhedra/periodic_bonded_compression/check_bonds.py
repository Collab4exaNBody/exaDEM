#!/usr/bin/env python3
"""Checks that no inner bond broke during periodic_bonded_compression.msp (+ its regression file).

The 8 bonded clusters never touch each other: any line in BrokenInterfaces.txt is a spurious rupture caused by
the deformation of the periodic box (missing affine velocity in the bond law).
"""
import argparse
import os
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default=".")
    args = parser.parse_args()
    path = os.path.join(args.dir, "PeriodicBondedCompressionDir", "BrokenInterfaces.txt")
    broken = []
    if os.path.exists(path):
        with open(path) as f:
            broken = [l for l in f if l.split() and l.split()[0].isdigit()]
    for l in broken:
        print("broken bond:", " ".join(l.split()[:3]))
    print(f"{len(broken)} broken bond(s)")
    sys.exit(1 if broken else 0)


if __name__ == "__main__":
    main()
