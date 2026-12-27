# piqp-rs

A Rust implementation of PIQP, the proximal interior-point method for convex
quadratic programs by Schwan, Jiang, Kuhn and Jones
([paper](https://arxiv.org/abs/2304.00290),
[C++ solver](https://github.com/PREDICT-EPFL/piqp)). It solves

```text
minimize    ½ xᵀ P x + cᵀ x
subject to  A x = b
            h_lower ≤ G x ≤ h_upper
            x_lower ≤ x ≤ x_upper
```

for sparse matrices and a positive semidefinite `P`, which may be zero. The
constraints may be linearly dependent. The crate is written in Rust without
bindings to C or C++, and uses [`faer`](https://crates.io/crates/faer) to factorize
sparse matrices.

## Quick start

```toml
[dependencies]
piqp = { git = "https://github.com/monochromatti/piqp-rs" }
```

```rust
use piqp::{CscMatrix, Problem, Settings, Solver, Status};

// minimize 3 x₁² + 2 x₂² - x₁ - 4 x₂
// subject to x₁ - 2 x₂ = 1, x₁ - x₂ ≤ 0.2, 2 x₁ ≤ -1, -1 ≤ x₁ ≤ 1
let inf = f64::INFINITY;
let p = CscMatrix::from_rows(&[[6., 0.], [0., 4.]]);
let a = CscMatrix::from_rows(&[[1., -2.]]);
let g = CscMatrix::from_rows(&[[1., -1.], [2., 0.]]);
let mut problem = Problem::new(p, vec![-1., -4.])
    .equalities(a, vec![1.])
    .inequalities(g, vec![-inf, -inf], vec![0.2, -1.])
    .bounds(vec![-1., -inf], vec![1., inf]);

let mut solver = Solver::new(&problem, Settings::default())?;
let solution = solver.solve();
assert_eq!(solution.status, Status::Solved);
println!("{:?}", solution.x); // about [-0.6, -0.8]

// Solve again with other values in the same pattern.
problem.b[0] = 1.2;
solver.update(&problem)?;
solver.solve();
```

Check `solution.status` before using the values. If no point satisfies the
constraints, the status is `PrimalInfeasible` and the multipliers prove it. If
the objective falls without limit, the status is `DualInfeasible` and `x` is the
direction of descent.

`update` accepts new values for every matrix and vector, and finite limits may
become infinite or the reverse. Neither `update` nor `solve` allocates memory,
apart from one buffer per thread that `faer` creates for large or dense problems.

`Settings::kkt_form` selects which multipliers are eliminated before the linear
systems are factorized. The default keeps all of them, which is the most accurate
choice. Eliminating the constraints can be faster when each has few entries.

## Method

Each iteration takes a predictor and a corrector step of an interior-point
method. Proximal terms with the weights `ρ` and `δ` keep the variables and
multipliers near the previous iterates. They make the linear systems solvable
for dependent constraints and for `P = 0`, and their weights shrink as the
solution comes closer. The module headers in `src` state the equations.

The crate differs from the paper in these points:

- Limits may have two sides, and limits on variables cost no extra unknowns.
- Infeasible and unbounded problems are recognized, each with a proof.
- The starting point keeps the difference between each slack and its multiplier
  and sets their product to the common mean, instead of shifting all by the same
  amount.
- Steps cover up to 0.99 of the distance to a limit instead of 0.995, and the
  proximal weights shrink faster when an error stalls.
- If a linear system is solved inaccurately, it is factorized with a small
  shift, and iterative refinement removes the effect.

Some of these follow the C++ solver.

## Results

Both solvers with their default settings, which ask for errors near 10⁻⁸, on one
thread. The reference is the C++ solver, version 0.8.1.

| Problems | Solved | C++ solved | Time relative to C++ |
| --- | --- | --- | --- |
| Maros–Mészáros, 138 quadratic programs | 138 | 138 | 1.19 |
| Netlib, 94 linear programs | 89 | 86 | 1.44 |

The last column is the geometric mean over the problems that both solve, so the
crate is slower on a typical small problem. It is faster on large problems with
much fill in the factorization:

| Problem | Seconds | C++ seconds |
| --- | --- | --- |
| CVXQP1_L | 2.7 | 30.9 |
| CVXQP3_L | 2.5 | 31.4 |
| CONT-300 | 6.9 | 21.9 |
| CONT-200 | 2.9 | 8.2 |
| BOYD2 | 12.5 | 5.3 |

All 138 quadratic objectives agree to a relative 10⁻⁶. Four linear ones do not:
80bau3b, finnis, pilot and stair. There, this crate agrees with the HiGHS solver.
The crate reaches the iteration limit on the linear programs cycle, greenbea,
pilot-ja, pilot-we and pilot87.

Of the 29 infeasible Netlib problems, the crate recognizes 26 as infeasible and
one, cplex1, as unbounded. It reaches the iteration limit on cplex2 and gran. The
C++ solver gives the same answers.

[CONTRIBUTING.md](CONTRIBUTING.md) shows how to repeat the measurements. Times
depend on the machine and were measured once.

## Limits

- All matrices are sparse. The dense and multistage solvers of the C++ project
  have no counterpart here, nor do its derivatives of the solution.
- Factorizations use one thread.
- Every solve starts from the standard starting point, not from the previous
  solution.
- `P` is not checked for negative curvature.
- `set_settings` cannot change `kkt_form`, which needs a new `Solver`.

## Development

Nix supplies Rust and all tools: run `nix develop`, then `cargo nextest run`. See
[CONTRIBUTING.md](CONTRIBUTING.md). Without Nix, use Rust 1.98 or newer.

## License

The code is available under the [MIT license](LICENSE). The rules for the
proximal weights and the stopping tests draw on the C++ solver, whose
[BSD license](LICENSE-PIQP) applies to them.
