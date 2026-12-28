# Contributing

Run the checks from the repository root:

```sh
nix develop
cargo fmt --all --check
cargo clippy --all-targets -- -D warnings
cargo nextest run
cargo test --doc
```

`nix build` runs the tests in a clean environment.

Commit messages and the titles of pull requests follow
[Conventional Commits](https://www.conventionalcommits.org), such as
`feat: add warm starts` or `fix: reserve memory for new limits`.

## Structure

The public API is re-exported from `lib.rs`. The implementation is under `src`:

| Module | Responsibility |
| --- | --- |
| `problem`, `sparse` | The problem as the caller states it, and its matrices. |
| `settings` | Accuracy, limits and tuning. |
| `scaled` | The one-sided, equilibrated problem, and errors in the caller's units. |
| `solver` | The iterations, stopping rules and proofs of infeasibility. |
| `solver::start` | The starting point, cold or from a guess. |
| `kkt` | The linear system of a step and its reduction to a sparse matrix. |
| `ldlt` | Sparse factorization by `faer`. |

Each module states its equations in the header. A change to an equation changes
that text too. The names `ρ`, `δ`, `ξ`, `λ`, `ν`, `s` and `z` are those of the
[paper](https://arxiv.org/abs/2304.00290).

`update` and `solve` must not allocate memory. Reserve it in the constructors.

## Tests

Test behavior that a caller can observe, and compare with the optimality
conditions, a value worked out by hand or a proof of infeasibility. Such tests
belong in `tests`. Tests stay in `src` when they need private items.

## Benchmarks

Changes to the iterations or the stopping rules can help one problem and break
another, so run the test sets of the C++ solver before and after:

```sh
git clone https://github.com/PREDICT-EPFL/piqp ../piqp
nix develop -c uv run scripts/benchmark.py ../piqp/tests/data/maros_meszaros
nix develop -c uv run scripts/benchmark.py --time-limit 30 ../piqp/tests/data/netlib/data
nix develop -c uv run scripts/benchmark.py --time-limit 30 ../piqp/tests/data/netlib/infeas
```

`--set KEY=VALUE` changes a setting of this crate. The keys are listed in
`examples/benchmark.rs`. The script installs the C++ solver as a Python package
for comparison. The crate itself does not use it.

`cargo run --release --example predictive_control` compares cold and warm starts
on a sequence of similar problems.
