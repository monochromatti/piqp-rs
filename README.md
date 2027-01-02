# piqp-rs

[![Rust](https://github.com/monochromatti/piqp-rs/actions/workflows/rust.yml/badge.svg)](https://github.com/monochromatti/piqp-rs/actions/workflows/rust.yml)
[![License](https://img.shields.io/badge/license-MIT%20AND%20BSD--2--Clause-blue)](#license)
[![Rust 1.98+](https://img.shields.io/badge/rust-1.98%2B-orange)](rust-toolchain.toml)

An accurate solver for sparse convex quadratic programs, written in Rust.

piqp-rs implements PIQP, the proximal interior-point method of
[Schwan, Jiang, Kuhn and Jones](https://arxiv.org/abs/2304.00290). It solves

```math
\begin{aligned}
\underset{x}{\text{minimize}} \quad & \tfrac{1}{2} x^\top P x + c^\top x \\
\text{subject to} \quad & A x = b, \\
& h_l \le G x \le h_u, \\
& x_l \le x \le x_u,
\end{aligned}
```

where $P$ is positive semidefinite. $P = 0$ gives a linear program.

**[Quick start](#quick-start)** · **[Usage](#usage)** ·
**[Performance](#performance)** · **[Method](#method)** ·
**[Contributing](CONTRIBUTING.md)**

## Features

- **Pure Rust.** There are no bindings to C or C++, and the crate contains no
  `unsafe` code. [`faer`](https://crates.io/crates/faer) orders the sparse
  matrices and multiplies dense blocks.
- **High accuracy.** The default settings ask for errors near $10^{-8}$.
- **Robust.** Constraints may be linearly dependent, and all 138 problems of the
  Maros–Mészáros test set are solved with the default settings.
- **Proofs of infeasibility.** If a problem has no solution, the solver returns
  multipliers or a direction that show why.
- **Repeated solves.** Values, limits and settings can change between solves
  without a new analysis of the problem or new memory.
- **Warm starts.** A solve can start from the last solution or from a guess, which
  saves iterations when a problem differs little from the previous one.

## Quick start

```toml
[dependencies]
piqp = { git = "https://github.com/monochromatti/piqp-rs" }
```

```rust
use piqp::{CscMatrix, Problem, Settings, Solver, Status};

fn main() -> Result<(), piqp::Error> {
    // minimize    3 x₁² + 2 x₂² - x₁ - 4 x₂
    // subject to  x₁ - 2 x₂ = 1
    //             x₁ - x₂ ≤ 0.2,  2 x₁ ≤ -1
    //             -1 ≤ x₁ ≤ 1
    let inf = f64::INFINITY;
    let p = CscMatrix::from_rows(&[[6., 0.], [0., 4.]]);
    let a = CscMatrix::from_rows(&[[1., -2.]]);
    let g = CscMatrix::from_rows(&[[1., -1.], [2., 0.]]);
    let problem = Problem::new(p, vec![-1., -4.])
        .equalities(a, vec![1.])
        .inequalities(g, vec![-inf, -inf], vec![0.2, -1.])
        .bounds(vec![-1., -inf], vec![1., inf]);

    let mut solver = Solver::new(&problem, Settings::default())?;
    let solution = solver.solve();
    assert_eq!(solution.status, Status::Solved);
    println!("{:?}", solution.x); // about [-0.6, -0.8]
    Ok(())
}
```

## Usage

### Reading the result

Check `solution.status` before using the values:

| Status | Meaning |
| --- | --- |
| `Solved` | `x` and the multipliers have the requested accuracy. |
| `PrimalInfeasible` | No point satisfies the constraints. The multipliers prove it. |
| `DualInfeasible` | The objective falls without limit in the direction `x`. |
| `MaxIterations` | The iteration limit was reached. The solution is the last iterate. |
| `TimeLimit` | The deadline passed. The solution is the last iterate. |
| `NumericalFailure` | The linear systems could not be solved accurately enough. |

`solution.info` holds the objectives, the remaining errors and the number of
iterations. `Solution` documents the signs of the multipliers.

### Solving again with new values

`Solver::update` takes a problem with the same pattern of nonzeros. Finite limits
may become infinite and the other way around.

```rust
problem.b[0] = 1.2;
solver.update(&problem)?;
let solution = solver.solve();
```

Neither `update` nor `solve` allocates memory. The one exception is a buffer that
`faer` creates once per thread for large or dense problems.

### Warm starts

With the setting `warm_start`, every solve starts from the last solution:

```rust
let settings = Settings { warm_start: true, ..Settings::default() };
let mut solver = Solver::new(&problem, settings)?;
solver.solve(); // there is no solution yet, so this start is cold
problem.b[0] = 1.2;
solver.update(&problem)?;
solver.solve(); // starts from the first solution
```

Two methods start from a guess of your own, whatever the setting:

```rust
solver.solve_from(&earlier)?; // a `Solution`, with all multipliers
solver.solve_from_x(&x)?; // the variables alone
```

The multipliers matter. Without them, the solver estimates them from `x`, and the
guess saves fewer iterations.

The accuracy is that of a cold start, and so are the tests for infeasibility. If
a warm start gets stuck, the solver starts again from its standard starting
point. The iteration limit covers both attempts. A poor guess can therefore take
more iterations than a cold start.

The example `predictive_control` steers a chain of masses, and solves 200 similar
problems with 450 variables for each row of this table. It shows the mean
iterations and the time per period, including the update:

| Disturbance | Cold start | Last solution | Last solution, moved by one period |
| ---: | ---: | ---: | ---: |
| 0.5 | 8.4, 2.7 ms | 7.2, 2.2 ms | **6.6, 2.0 ms** |
| 0.1 | 6.1, 2.0 ms | **5.0, 1.5 ms** | **5.0, 1.5 ms** |
| 0.01 | 6.0, 1.9 ms | 4.8, 1.5 ms | **4.0, 1.2 ms** |

### Settings

`Settings` documents every field. These matter most:

| Setting | Default | Purpose |
| --- | --- | --- |
| `eps_abs`, `eps_rel` | `1e-8`, `1e-9` | Error allowed in the constraints and the gradient. |
| `eps_gap_abs`, `eps_gap_rel` | `1e-8`, `1e-9` | Difference allowed between the primal and dual objectives. |
| `max_iter` | `250` | Iterations before giving up. |
| `deadline` | `None` | When to give up, checked during setup, iterations and long factorizations. |
| `warm_start` | `false` | Whether `solve` starts from the last solution. |
| `kkt_form` | `Full` | Which multipliers are eliminated from the linear systems. |
| `setup_memory_limit` | `None` | Maximum estimated bytes for KKT pattern assembly. |

`KktForm::Full` is the most accurate form. The others can be faster when each
constraint has few entries, but are less accurate on badly scaled linear
programs.

Each condensed row with `r` stored entries contributes `r(r + 1) / 2` terms.
Use `KktForm::CondenseInequalitiesUpTo(16)`, for example, to condense only
inequality rows with at most 16 stored entries and keep the wider rows explicit.
Set `setup_memory_limit` to reject an over-budget setup with a recoverable
`Error::SetupMemoryLimit` before expanding any pairs. It applies to all KKT forms,
including `Full`. The estimate covers pattern assembly, factor-entry maps and
cached products; it does not include ordering or factorization storage.

## Performance

If you build and run your application on the same machine, you can let Rust
use the CPU instructions available there.

```sh
RUSTFLAGS="-C target-cpu=native" cargo build --release
```

On an Intel Xeon Platinum 8370C, this cut total update and solve time by
[14% across 114 repeated-solve sequences](https://github.com/monochromatti/piqp-rs/issues/18#issuecomment-8275941308).
Results vary by workload and CPU. The binary may fail on processors that
lack instructions used by the build.

The comparison below uses the [C++ solver](https://github.com/PREDICT-EPFL/piqp), version
0.8.1. Both run with their default settings on one thread.

| Test set | Problems | Solved | Solved by C++ | Time relative to C++ |
| --- | ---: | ---: | ---: | ---: |
| Maros–Mészáros (quadratic) | 138 | **138** | **138** | 0.83 |
| Netlib (linear) | 94 | **92** | 86 | 0.88 |

The last column is the geometric mean over the problems that both solve. Problems
that take the C++ solver less than 10 ms take about as long here. Large problems
with much fill in the factorization are often much faster:

| Problem | piqp-rs | C++ |
| --- | ---: | ---: |
| CVXQP3_L | **2.6 s** | 34.3 s |
| CVXQP1_L | **1.9 s** | 26.5 s |
| CONT-300 | **5.7 s** | 19.2 s |
| CONT-200 | **2.1 s** | 6.3 s |
| BOYD2 | **3.2 s** | 3.7 s |

<details>
<summary>Details</summary>

- All 138 quadratic objectives agree with the C++ solver to a relative $10^{-6}$. On
  the linear programs 80bau3b, finnis, pilot and stair the two differ, and
  piqp-rs agrees with the HiGHS solver.
- The linear programs greenbea and pilot87 reach the iteration limit.
- Rounding errors decide the number of iterations of a few hard problems, and
  whether they are solved at all. When `tau` changes by up to 0.0015, 91 or 92
  linear programs are solved, but not always the same ones. Of the quadratic
  programs, BOYD2 is the most sensitive: it takes 82 to 161 iterations.
- Of the 29 infeasible Netlib problems, 26 are recognized as infeasible and one,
  cplex1, as unbounded. The problems cplex2 and gran reach the iteration limit. The
  C++ solver gives the same answers. With a slightly different `tau`, gosh sometimes
  reaches the limit too, and gran is sometimes called unbounded.
- Times were measured once and depend on the machine.
  [CONTRIBUTING.md](CONTRIBUTING.md#benchmarks) shows how to repeat them.

</details>

## Method

Each iteration takes a predictor and a corrector step of an interior-point
method. Proximal terms with the weights $\rho$ and $\delta$ keep the variables and
multipliers near the previous iterates. They make the linear systems solvable
for dependent constraints and for $P = 0$, and their weights shrink as the
solution comes closer. The module headers in `src` state the equations.

The implementation differs from the paper in these points:

- Limits may have two sides, and limits on variables cost no extra unknowns.
- Infeasible and unbounded problems are recognized, each with a proof.
- The starting point keeps the difference between each slack and its multiplier
  and sets their product to the common mean, instead of shifting all by the same
  amount.
- A warm start applies the same map to a guess, as
  [Chen, Goulart and Jones](https://arxiv.org/abs/2512.00693) propose. The product
  is a tenth of the error that the guess leaves in the new problem.
- Steps cover up to 0.99 of the distance to a limit instead of 0.995, and the
  proximal weights shrink faster when an error stalls.
- If a linear system is solved inaccurately, it is factorized with a small
  shift, and conjugate residuals remove the effect.

### Limitations

- All matrices are sparse. The dense and multistage solvers of the C++ project
  have no counterpart here, nor do its derivatives of the solution.
- Factorizations use one thread.
- `P` is not checked for negative curvature.

## Development

Nix supplies Rust and all tools:

```sh
nix develop
cargo nextest run
```

Without Nix, use Rust 1.98 or newer. [CONTRIBUTING.md](CONTRIBUTING.md) describes the
checks, the structure of the code and the benchmarks.

## Citation

The method is the work of the authors of PIQP. If you use it in scientific work,
please cite their paper:

```bibtex
@inproceedings{schwan2023piqp,
  author    = {Schwan, Roland and Jiang, Yuning and Kuhn, Daniel and Jones, Colin N.},
  title     = {{PIQP}: A Proximal Interior-Point Quadratic Programming Solver},
  booktitle = {IEEE Conference on Decision and Control (CDC)},
  year      = {2023},
  pages     = {1088--1093},
  doi       = {10.1109/CDC49753.2023.10383915}
}
```

This project is independent of the authors of PIQP.

## License

The code is available under the [MIT license](LICENSE). The rules for the
proximal weights and the stopping tests draw on the C++ solver, whose
[BSD 2-Clause license](LICENSE-PIQP) applies to them.
