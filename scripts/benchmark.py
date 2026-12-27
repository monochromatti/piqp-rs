#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "scipy", "piqp==0.8.1"]
# ///
"""Compare this crate with the C++ PIQP on problem files, one at a time.

    uv run scripts/benchmark.py [--set KEY=VALUE]... FILE_OR_DIRECTORY...

The problems are the MATLAB files in `tests/data` of
https://github.com/PREDICT-EPFL/piqp, with the matrices P, A, G and the vectors c,
b, h_l, h_u, x_l, x_u. Both solvers run with their default settings on one thread,
each problem in a new process. A time is the shortest of `--repeat` runs and
covers setup and solve, but not reading the file.
"""

import argparse
import math
import pathlib
import subprocess
import sys
import tempfile

import numpy as np
import scipy.io
import scipy.sparse

ROOT = pathlib.Path(__file__).resolve().parent.parent
BINARY = ROOT / "target/release/examples/benchmark"
SOLVED = "Solved"


def load(path):
    """The matrices and vectors of a MATLAB file, in the order of the solver."""
    data = scipy.io.loadmat(path, spmatrix=False)
    matrices = [scipy.sparse.csc_matrix(data[key]) for key in ("P", "A", "G")]
    for matrix in matrices:
        matrix.sum_duplicates()
    vectors = [data[key] for key in ("c", "b", "h_l", "h_u", "x_l", "x_u")]
    dense = [v.todense() if scipy.sparse.issparse(v) else v for v in vectors]
    return matrices, [np.asarray(v, float).ravel() for v in dense]


def write(path, matrices, vectors):
    """Writes the format that `examples/benchmark.rs` reads."""
    parts = [[matrix.shape[0] for matrix in matrices]]
    for matrix in matrices:
        parts += [[matrix.nnz], matrix.indptr, matrix.indices, matrix.data]
    values = [np.asarray(part, float) for part in parts + vectors]
    np.concatenate(values).astype("<f8").tofile(path)


def solve_upstream(path):
    """Solves with the C++ solver and prints a line like that of the example."""
    import piqp

    (p, a, g), (c, b, h_l, h_u, x_l, x_u) = load(path)
    solver = piqp.SparseSolver()
    solver.settings.compute_timings = True
    solver.settings.num_threads = 1
    equalities = (a, b) if len(b) else (None, None)
    rows = (g, h_l, h_u) if len(h_l) else (None, None, None)
    solver.setup(p, c, *equalities, *rows, x_l, x_u)
    solver.solve()
    info = solver.result.info
    name = info.status.name.removeprefix("PIQP_")
    status = "".join(word.capitalize() for word in name.split("_"))
    errors = (info.primal_res, info.dual_res, info.duality_gap)
    times = (info.setup_time, info.solve_time)
    print("", status, info.iter, repr(info.primal_obj), *errors, *times, sep="\t")


def run(command, limit, repeat):
    """Status, iterations, objective and shortest time of a solver."""
    best = None
    for _ in range(repeat):
        try:
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=limit, check=True
            )
        except subprocess.TimeoutExpired:
            return "Timeout", 0, math.nan, limit
        fields = result.stdout.splitlines()[-1].split("\t")
        seconds = float(fields[7]) + float(fields[8])
        if best is None or seconds < best[3]:
            best = (fields[1], int(fields[2]), float(fields[3]), seconds)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+", type=pathlib.Path)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--time-limit", type=float, default=60, help="seconds per run")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--upstream", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.upstream:
        return solve_upstream(options.paths[0])

    build = ["cargo", "build", "--quiet", "--release", "--example", "benchmark"]
    subprocess.run(build, cwd=ROOT, check=True)
    files = []
    for path in options.paths:
        files += sorted(path.glob("*.mat")) if path.is_dir() else [path]

    print(f"{'problem':22}{'status':>18}{'steps':>6}{'seconds':>10}", end="")
    print(f"{'C++ status':>18}{'steps':>6}{'seconds':>10}")
    ratios, differing, solved = [], [], [0, 0]
    with tempfile.TemporaryDirectory() as directory:
        for file in files:
            converted = pathlib.Path(directory) / f"{file.stem}.qp"
            write(converted, *load(file))
            commands = (
                [BINARY, *options.set, converted],
                [sys.executable, __file__, "--upstream", file],
            )
            results = [run(c, options.time_limit, options.repeat) for c in commands]
            converted.unlink()
            columns = [f"{r[0]:>18}{r[1]:>6}{r[3]:>10.4f}" for r in results]
            print(f"{file.stem:22}{''.join(columns)}", flush=True)
            for i, result in enumerate(results):
                solved[i] += result[0] == SOLVED
            if all(result[0] == SOLVED for result in results):
                (_, _, ours, seconds), (_, _, theirs, reference) = results
                ratios.append(math.log(seconds / reference))
                if abs(ours - theirs) > 1e-6 * max(1, abs(theirs)):
                    differing.append(f"{file.stem}: {ours!r} and {theirs!r}")

    print(f"\nsolved {solved[0]} of {len(files)}, C++ {solved[1]}")
    if ratios:
        mean = math.exp(sum(ratios) / len(ratios))
        faster = sum(ratio < 0 for ratio in ratios)
        print(f"time relative to C++: {mean:.2f} (geometric mean), faster on {faster}")
    print("objectives that differ by more than 1e-6:", *(differing or ["none"]))


if __name__ == "__main__":
    main()
