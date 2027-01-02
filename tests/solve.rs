//! Solutions are checked against the data of the caller: the optimality
//! conditions, or the proof that no solution exists.

use piqp::{CscMatrix, Error, KktForm, Problem, Settings, Solution, Solver, Status};
use std::time::Instant;

const INF: f64 = f64::INFINITY;
const FORMS: [KktForm; 4] = [
    KktForm::Full,
    KktForm::CondenseEqualities,
    KktForm::CondenseInequalities,
    KktForm::CondenseAll,
];

/// `matrix x`.
fn times(matrix: &CscMatrix, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.; matrix.nrows()];
    matrix.entries().for_each(|(i, j, v)| out[i] += v * x[j]);
    out
}

/// `matrixᵀ y`.
fn transpose_times(matrix: &CscMatrix, y: &[f64]) -> Vec<f64> {
    let mut out = vec![0.; matrix.ncols()];
    matrix.entries().for_each(|(i, j, v)| out[j] += v * y[i]);
    out
}

/// `P x`, of which only the upper triangle counts.
fn curvature(p: &CscMatrix, x: &[f64]) -> Vec<f64> {
    let mut out = vec![0.; x.len()];
    for (i, j, v) in p.entries().filter(|(i, j, _)| i <= j) {
        out[i] += v * x[j];
        if i < j {
            out[j] += v * x[i];
        }
    }
    out
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn largest(values: &[f64]) -> f64 {
    values.iter().fold(0., |max, v| max.max(v.abs()))
}

/// `Aᵀ y + Gᵀ (z_upper - z_lower) + x_upper_z - x_lower_z`.
fn constraint_forces(problem: &Problem, solution: &Solution) -> Vec<f64> {
    let net = |upper: &[f64], lower: &[f64]| -> Vec<f64> {
        upper.iter().zip(lower).map(|(u, l)| u - l).collect()
    };
    let equalities = transpose_times(&problem.a, &solution.y);
    let rows = transpose_times(&problem.g, &net(&solution.z_upper, &solution.z_lower));
    let bounds = net(&solution.x_upper_z, &solution.x_lower_z);
    let sum = equalities.iter().zip(rows).zip(bounds);
    sum.map(|((a, g), x)| a + g + x).collect()
}

/// Checks the optimality conditions of a solved problem.
fn check_optimal(problem: &Problem, solution: &Solution, tolerance: f64) {
    assert_eq!(solution.status, Status::Solved, "{:?}", solution.info);
    let x = &solution.x;
    let px = curvature(&problem.p, x);
    let forces = constraint_forces(problem, solution);
    for j in 0..x.len() {
        let gradient = px[j] + problem.c[j] + forces[j];
        assert!(gradient.abs() < tolerance, "gradient {j}: {gradient}");
    }
    for (i, (ax, b)) in times(&problem.a, x).iter().zip(&problem.b).enumerate() {
        assert!((ax - b).abs() < tolerance, "equality {i}: {ax} != {b}");
    }
    let gx = times(&problem.g, x);
    // A multiplier pushes only where its limit is reached.
    let limits = [
        (&gx, &problem.h_lower, &solution.z_lower, -1.),
        (&gx, &problem.h_upper, &solution.z_upper, 1.),
        (x, &problem.x_lower, &solution.x_lower_z, -1.),
        (x, &problem.x_upper, &solution.x_upper_z, 1.),
    ];
    for (value, limit, z, sign) in limits {
        for i in 0..z.len() {
            assert!(z[i] >= 0., "multiplier {i}: {}", z[i]);
            if limit[i].is_finite() {
                let slack = sign * (limit[i] - value[i]);
                assert!(slack > -tolerance, "limit {i} is exceeded by {slack}");
                let product = slack * z[i];
                assert!(product.abs() < 10. * tolerance, "product {i}: {product}");
            } else {
                assert_eq!(z[i], 0., "an infinite limit has a multiplier");
            }
        }
    }
    let objective = dot(x, &px) / 2. + dot(&problem.c, x);
    let error = (solution.info.primal_objective - objective).abs();
    assert!(error < tolerance * (1. + objective.abs()));
}

/// Checks that the multipliers rule out every point: the constraints imply
/// `0 ≤ value`, but the value is negative.
fn check_infeasible(problem: &Problem, solution: &Solution) {
    assert_eq!(solution.status, Status::PrimalInfeasible);
    let forces = constraint_forces(problem, solution);
    assert!(largest(&forces) < 1e-4, "{forces:?}");
    let mut value = dot(&problem.b, &solution.y);
    for (limit, z, sign) in [
        (&problem.h_lower, &solution.z_lower, -1.),
        (&problem.h_upper, &solution.z_upper, 1.),
        (&problem.x_lower, &solution.x_lower_z, -1.),
        (&problem.x_upper, &solution.x_upper_z, 1.),
    ] {
        for (limit, z) in limit.iter().zip(z) {
            assert!(*z >= 0.);
            if *z > 0. {
                value += sign * limit * z;
            }
        }
    }
    assert!(value < -1e-4, "{value}");
}

/// Checks that `x` is a direction in which every feasible point can move without
/// end while the objective falls.
fn check_unbounded(problem: &Problem, solution: &Solution) {
    assert_eq!(solution.status, Status::DualInfeasible);
    let x = &solution.x;
    assert!((largest(x) - 1.).abs() < 1e-12);
    assert!(largest(&curvature(&problem.p, x)) < 1e-4);
    assert!(dot(&problem.c, x) < -1e-4);
    assert!(largest(&times(&problem.a, x)) < 1e-4);
    let gx = times(&problem.g, x);
    for (value, lower, upper) in [
        (&gx, &problem.h_lower, &problem.h_upper),
        (x, &problem.x_lower, &problem.x_upper),
    ] {
        for i in 0..value.len() {
            assert!(lower[i].is_infinite() || value[i] > -1e-4);
            assert!(upper[i].is_infinite() || value[i] < 1e-4);
        }
    }
}

fn solve(problem: &Problem, kkt_form: KktForm) -> Solution {
    let settings = Settings {
        kkt_form,
        ..Settings::default()
    };
    Solver::new(problem, settings).unwrap().solve().clone()
}

#[test]
fn setup_memory_limit_rejects_wide_condensed_rows_before_expansion() {
    let n = 10_000;
    let wide_row = CscMatrix::from_triplets(1, n, (0..n).map(|j| (0, j, 1.))).unwrap();
    let problem = Problem::new(CscMatrix::zeros(n, n), vec![0.; n]).inequalities(
        wide_row,
        vec![-INF],
        vec![0.],
    );
    let limit_bytes = 2 * 1024 * 1024;
    let settings = Settings {
        kkt_form: KktForm::CondenseInequalities,
        setup_memory_limit: Some(limit_bytes),
        ..Settings::default()
    };

    let error = match Solver::new(&problem, settings) {
        Ok(_) => panic!("the setup memory limit should reject this matrix"),
        Err(error) => error,
    };
    assert!(matches!(
        error,
        Error::SetupMemoryLimit {
            estimated_bytes,
            limit_bytes: found_limit,
        } if estimated_bytes > limit_bytes && found_limit == limit_bytes
    ));
    let selective = Settings {
        kkt_form: KktForm::CondenseInequalitiesUpTo(16),
        ..settings
    };
    assert!(Solver::new(&problem, selective).is_ok());

    assert!(matches!(
        Solver::new(
            &problem,
            Settings {
                kkt_form: KktForm::Full,
                setup_memory_limit: Some(1),
                ..settings
            },
        ),
        Err(Error::SetupMemoryLimit { limit_bytes: 1, .. })
    ));
}

#[test]
fn selective_condensation_preserves_original_rows_after_an_update() {
    let n = 22;
    let p = CscMatrix::from_triplets(n, n, (0..n).map(|j| (j, j, 1.))).unwrap();
    // Interleave explicit rows and condensed rows, including a condensed row
    // wide enough to recompute its products. The first explicit row starts free.
    let entries = [2, 20, 17, 19, 2]
        .into_iter()
        .enumerate()
        .flat_map(|(i, width)| (0..width).map(move |j| (i, j, 1.)));
    let g = CscMatrix::from_triplets(5, n, entries).unwrap();
    let a = CscMatrix::from_triplets(1, n, [(0, n - 1, 1.)]).unwrap();
    let mut problem = Problem::new(p, vec![-1.; n])
        .equalities(a, vec![0.25])
        .inequalities(g, vec![-INF; 5], vec![1.1, INF, 8., 9., 1.]);
    let mut solver = Solver::new(
        &problem,
        Settings {
            kkt_form: KktForm::CondenseInequalitiesUpTo(17),
            warm_start: true,
            always_refine: true,
            ..Settings::default()
        },
    )
    .unwrap();

    let compare = |problem: &Problem, solution: &Solution| {
        check_optimal(problem, solution, 1e-6);
        let full = solve(problem, KktForm::Full);
        assert!((solution.info.primal_objective - full.info.primal_objective).abs() < 1e-6);
    };
    compare(&problem, solver.solve());
    problem.h_upper[1] = 8.2;
    for v in problem.g.values_mut() {
        *v *= 0.99;
    }
    solver.update(&problem).unwrap();
    compare(&problem, solver.solve());

    // Toggle a condensed row without rebuilding its cached products.
    problem.h_upper[4] = INF;
    solver.update(&problem).unwrap();
    compare(&problem, solver.solve());
}

#[test]
fn condensing_a_free_row_does_not_apply_its_overflowing_products() {
    let p = CscMatrix::from_rows(&[[1., 0.], [0., 1.]]);
    let g = CscMatrix::from_rows(&[[1e155, 0.], [1., 1.]]);
    let problem = Problem::new(p, vec![-1.; 2]).inequalities(g, vec![-INF; 2], vec![INF, 1.]);
    for kkt_form in [
        KktForm::CondenseInequalitiesUpTo(1),
        KktForm::CondenseInequalities,
    ] {
        let mut solver = Solver::new(
            &problem,
            Settings {
                kkt_form,
                scaling_iter: 0,
                always_refine: true,
                ..Settings::default()
            },
        )
        .unwrap();
        check_optimal(&problem, solver.solve(), 1e-6);
    }
}

#[test]
fn setup_rejects_a_condensed_row_larger_than_the_factor_index_space() {
    // This row alone contributes more than u32::MAX distinct pattern entries.
    let n = 92_682;
    let g = CscMatrix::from_triplets(1, n, (0..n).map(|j| (0, j, 1.))).unwrap();
    let problem =
        Problem::new(CscMatrix::zeros(n, n), vec![0.; n]).inequalities(g, vec![-INF], vec![1.]);
    let settings = Settings {
        kkt_form: KktForm::CondenseInequalities,
        ..Settings::default()
    };
    assert!(matches!(
        Solver::new(&problem, settings),
        Err(Error::Factorization(_))
    ));
}

/// Repeatable pseudorandom numbers in `[0, 1)`.
struct Random(u64);

impl Random {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as f64 / (1u64 << 31) as f64
    }
    /// A number in `[-1, 1)`.
    fn signed(&mut self) -> f64 {
        2. * self.next() - 1.
    }
    fn matrix(&mut self, rows: usize, columns: usize, density: f64) -> CscMatrix {
        let mut entries = Vec::new();
        for i in 0..rows {
            for j in 0..columns {
                if self.next() < density {
                    entries.push((i, j, self.signed()));
                }
            }
        }
        CscMatrix::from_triplets(rows, columns, entries).unwrap()
    }
}

/// A feasible problem with limits of every kind: absent, on one side, on both
/// sides, and with equal sides. The curvature has rank `n / 2`, and the last
/// equality repeats the first.
fn mixed(seed: u64, n: usize) -> Problem {
    let mut random = Random(seed);
    let half = random.matrix(n / 2, n, 0.3);
    let mut entries = Vec::new();
    for j in 0..n {
        let mut unit = vec![0.; n];
        unit[j] = 1.;
        let column = transpose_times(&half, &times(&half, &unit));
        entries.extend(column.into_iter().enumerate().map(|(i, v)| (i, j, v)));
    }
    let p = CscMatrix::from_triplets(n, n, entries).unwrap();
    let c = (0..n).map(|_| 3. * random.signed()).collect();

    let feasible: Vec<f64> = (0..n).map(|_| random.signed()).collect();
    let equalities = n / 4;
    let unique = random.matrix(equalities, n, 0.3);
    let first = unique.entries().filter(|(i, _, _)| *i == 0);
    let repeated = first.map(|(_, j, v)| (equalities, j, 2. * v));
    let entries = unique.entries().chain(repeated);
    let a = CscMatrix::from_triplets(equalities + 1, n, entries).unwrap();
    let b = times(&a, &feasible);

    let g = random.matrix(n, n, 0.2);
    let mut limits = |values: Vec<f64>, bounded: bool| -> (Vec<f64>, Vec<f64>) {
        let pairs = values.into_iter().enumerate().map(|(i, v)| {
            let (lower, upper) = (v - random.next(), v + random.next());
            match i % 5 {
                0 if !bounded => (-INF, INF),
                1 if !bounded => (lower, INF),
                2 if !bounded => (-INF, upper),
                3 if !bounded => (v, v),
                _ => (lower, upper),
            }
        });
        pairs.unzip()
    };
    let (h_lower, h_upper) = limits(times(&g, &feasible), false);
    // Bounds on all variables ensure that a solution exists.
    let (x_lower, x_upper) = limits(feasible, true);
    Problem::new(p, c)
        .equalities(a, b)
        .inequalities(g, h_lower, h_upper)
        .bounds(x_lower, x_upper)
}

#[test]
fn every_kkt_form_reaches_the_same_optimum() {
    for seed in 0..20 {
        let problem = mixed(seed, 8 + 2 * seed as usize);
        let solutions = FORMS.map(|form| solve(&problem, form));
        for solution in &solutions {
            check_optimal(&problem, solution, 1e-6);
            let (a, b) = (solution.info, solutions[0].info);
            assert!((a.primal_objective - b.primal_objective).abs() < 1e-6);
        }
    }
}

#[test]
fn the_form_of_the_curvature_matrix_does_not_matter() {
    let full = mixed(3, 12);
    let mut upper = full.clone();
    let entries = full.p.entries().filter(|(i, j, _)| i <= j);
    upper.p = CscMatrix::from_triplets(12, 12, entries).unwrap();
    assert_ne!(full.p, upper.p);
    assert_eq!(solve(&full, KktForm::Full), solve(&upper, KktForm::Full));
}

#[test]
fn scaling_does_not_change_the_solution() {
    let problem = mixed(5, 16);
    let expected = solve(&problem, KktForm::Full);
    for (scaling_iter, scale_cost) in [(0, false), (3, true), (10, true)] {
        let settings = Settings {
            scaling_iter,
            scale_cost,
            ..Settings::default()
        };
        let mut solver = Solver::new(&problem, settings).unwrap();
        check_optimal(&problem, solver.solve(), 1e-6);
        let difference = solver.solution().info.primal_objective - expected.info.primal_objective;
        assert!(difference.abs() < 1e-6);
    }
}

#[test]
fn a_feasible_problem_with_a_large_objective_is_not_reported_as_infeasible() {
    // From https://github.com/PREDICT-EPFL/piqp/issues/37.
    let diagonal = [11., 1e7, 11., 1e7, 700., 1000.];
    let p = diagonal.into_iter().enumerate().map(|(i, v)| (i, i, v));
    let a = CscMatrix::from_rows(&[
        [0.9973, -156.3, 0.9973, 154.2, 1., 0.],
        [-1.619, -1.084e4, 1.612, -1.084e4, 0., 1.],
    ]);
    let problem = Problem::new(
        CscMatrix::from_triplets(6, 6, p).unwrap(),
        vec![876.8, 0., 876.8, 0., 0., 0.],
    )
    .equalities(a, vec![757.8, 1.255])
    .bounds(
        vec![-2000., -0.3491, -2000., -0.3491, -INF, -INF],
        vec![-1e-4, 0.3491, -1e-4, 0.3491, INF, INF],
    );
    for scaling_iter in [0, 10] {
        for scale_cost in [false, true] {
            let settings = Settings {
                scaling_iter,
                scale_cost,
                ..Settings::default()
            };
            let mut solver = Solver::new(&problem, settings).unwrap();
            let solution = solver.solve();
            assert_eq!(solution.status, Status::Solved);
            assert!((solution.info.primal_objective / 1.488237e8 - 1.).abs() < 1e-6);
        }
    }
}

#[test]
fn an_unconstrained_minimum_solves_the_linear_system() {
    // P x = -c with P = [4 1; 1 3], c = [-6, -7] gives x = [1, 2].
    let p = CscMatrix::from_rows(&[[4., 1.], [1., 3.]]);
    let problem = Problem::new(p, vec![-6., -7.]);
    let solution = solve(&problem, KktForm::Full);
    check_optimal(&problem, &solution, 1e-7);
    assert!((solution.x[0] - 1.).abs() < 1e-7 && (solution.x[1] - 2.).abs() < 1e-7);
}

#[test]
fn a_linear_program_reaches_its_vertex() {
    // maximize 3 x₁ + 5 x₂ subject to x₁ ≤ 4, 2 x₂ ≤ 12, 3 x₁ + 2 x₂ ≤ 18, x ≥ 0.
    let g = CscMatrix::from_rows(&[[1., 0.], [0., 2.], [3., 2.]]);
    let problem = Problem::new(CscMatrix::zeros(2, 2), vec![-3., -5.])
        .inequalities(g, vec![-INF; 3], vec![4., 12., 18.])
        .bounds(vec![0.; 2], vec![INF; 2]);
    for form in FORMS {
        let solution = solve(&problem, form);
        check_optimal(&problem, &solution, 1e-6);
        assert!((solution.info.primal_objective + 36.).abs() < 1e-6);
        assert!((solution.x[0] - 2.).abs() < 1e-6 && (solution.x[1] - 6.).abs() < 1e-6);
        // The published dual solution of this textbook problem is (0, 3/2, 1).
        for (z, expected) in solution.z_upper.iter().zip([0., 1.5, 1.]) {
            assert!((z - expected).abs() < 1e-6);
        }
    }
}

#[test]
fn a_problem_without_variables_is_solved() {
    let problem = Problem::new(CscMatrix::zeros(0, 0), vec![]);
    for form in FORMS {
        let solution = solve(&problem, form);
        assert_eq!(solution.status, Status::Solved);
        assert_eq!(solution.info.primal_objective, 0.);
    }
}

#[test]
fn contradictory_constraints_are_proven_infeasible() {
    let identity = || CscMatrix::from_rows(&[[1., 0.], [0., 1.]]);
    let sum = || CscMatrix::from_rows(&[[1., 1.]]);
    let free = || Problem::new(identity(), vec![1., -1.]);
    let twice = CscMatrix::from_rows(&[[1., 1.], [2., 2.]]);
    let problems = [
        // Two equalities of the same row.
        free().equalities(twice, vec![1., 3.]),
        // A row whose upper limit is below its lower limit.
        free().inequalities(sum(), vec![2.], vec![1.]),
        // A variable whose upper limit is below its lower limit.
        free().bounds(vec![0., 1.], vec![1., 0.]),
        // x₁ + x₂ = 3 with x ≤ 1.
        free()
            .equalities(sum(), vec![3.])
            .bounds(vec![-INF; 2], vec![1.; 2]),
        // The same without curvature.
        Problem::new(CscMatrix::zeros(2, 2), vec![1., 1.])
            .inequalities(sum(), vec![3.], vec![INF])
            .bounds(vec![0.; 2], vec![1.; 2]),
    ];
    for problem in &problems {
        for form in FORMS {
            check_infeasible(problem, &solve(problem, form));
        }
    }
}

#[test]
fn an_endless_descent_is_reported_with_its_direction() {
    // The objective falls along x₂, which has no curvature.
    let p = CscMatrix::from_rows(&[[2., 0.], [0., 0.]]);
    let sum = CscMatrix::from_rows(&[[1., -1.]]);
    let problems = [
        Problem::new(p, vec![1., -1.]).bounds(vec![0.; 2], vec![INF; 2]),
        // Along x₁ = x₂, which the row allows.
        Problem::new(CscMatrix::zeros(2, 2), vec![-1., 0.])
            .inequalities(sum.clone(), vec![-1.], vec![1.])
            .bounds(vec![0.; 2], vec![INF; 2]),
        Problem::new(CscMatrix::zeros(2, 2), vec![-1., 0.]).equalities(sum, vec![0.]),
    ];
    for problem in &problems {
        for form in FORMS {
            check_unbounded(problem, &solve(problem, form));
        }
    }
}

#[test]
fn an_update_gives_the_solution_of_the_new_problem() {
    let first = mixed(7, 20);
    let mut next = first.clone();
    // Halving the curvature and rows keeps the pattern. The limits move, and
    // some disappear while others appear.
    for matrix in [&mut next.p, &mut next.g] {
        matrix.values_mut().iter_mut().for_each(|v| *v *= 0.5);
    }
    next.c.iter_mut().for_each(|c| *c += 0.3);
    let limits = next.h_lower.iter_mut().zip(&mut next.h_upper);
    for (i, (lower, upper)) in limits.enumerate() {
        match i % 5 {
            0 => (*lower, *upper) = (-3., 3.),
            4 => (*lower, *upper) = (-INF, INF),
            _ => (*lower, *upper) = (0.5 * *lower, 0.5 * *upper),
        }
    }
    next.x_lower.iter_mut().step_by(2).for_each(|v| *v = -10.);
    next.x_upper.iter_mut().step_by(3).for_each(|v| *v = INF);
    // The matrices of the second problem with the vectors of the first.
    let last = Problem {
        p: next.p.clone(),
        a: next.a.clone(),
        g: next.g.clone(),
        ..first.clone()
    };
    for kkt_form in FORMS {
        let settings = Settings {
            kkt_form,
            ..Settings::default()
        };
        let mut solver = Solver::new(&first, settings).unwrap();
        let before = solver.solve().clone();
        solver.update(&next).unwrap();
        check_optimal(&next, solver.solve(), 1e-6);
        // Nothing of the previous problem remains.
        assert_eq!(*solver.solution(), solve(&next, kkt_form));
        solver.update(&last).unwrap();
        assert_eq!(*solver.solve(), solve(&last, kkt_form));
        solver.update(&first).unwrap();
        assert_eq!(*solver.solve(), before);
    }
}

#[test]
fn a_rejected_update_keeps_the_previous_problem() {
    let problem = mixed(2, 10);
    let mut solver = Solver::new(&problem, Settings::default()).unwrap();
    let expected = solver.solve().clone();

    let mut other = problem.clone();
    other.g = CscMatrix::zeros(10, 10);
    other.c[0] = 100.;
    assert_eq!(solver.update(&other), Err(Error::Pattern("G")));
    let mut other = problem.clone();
    other.b[0] = f64::NAN;
    assert!(matches!(solver.update(&other), Err(Error::Value(_))));
    assert_eq!(*solver.solve(), expected);
}

#[test]
fn new_settings_apply_to_the_next_solve() {
    let problem = mixed(6, 16);
    let coarse = Settings {
        eps_abs: 1e-2,
        eps_gap_abs: 1e-2,
        ..Settings::default()
    };
    let mut solver = Solver::new(&problem, coarse).unwrap();
    let few = solver.solve().info.iterations;
    solver.set_settings(Settings::default()).unwrap();
    assert_eq!(*solver.settings(), Settings::default());
    assert_eq!(*solver.solve(), solve(&problem, KktForm::Full));
    assert!(solver.solution().info.iterations > few);

    for (settings, name) in [
        (
            Settings {
                kkt_form: KktForm::CondenseAll,
                ..coarse
            },
            "kkt_form",
        ),
        (
            Settings {
                setup_memory_limit: Some(1),
                ..coarse
            },
            "setup_memory_limit",
        ),
        (
            Settings {
                eps_abs: 0.,
                ..coarse
            },
            "eps_abs",
        ),
    ] {
        let error = solver.set_settings(settings).unwrap_err();
        assert!(matches!(error, Error::Setting(found, _) if found == name));
        assert_eq!(*solver.settings(), Settings::default());
    }
}

#[test]
fn malformed_problems_and_settings_are_rejected() {
    let problem = || Problem::new(CscMatrix::zeros(2, 2), vec![1., 1.]);
    let reject = |problem: Problem| Solver::new(&problem, Settings::default()).err();
    let row = || CscMatrix::from_rows(&[[1., 1.]]);
    assert!(matches!(
        reject(problem().equalities(row(), vec![1., 2.])),
        Some(Error::Dimension {
            found: 1,
            expected: 2,
            ..
        })
    ));
    assert!(matches!(
        reject(problem().inequalities(row(), vec![0.], vec![])),
        Some(Error::Dimension { .. })
    ));
    for lower in [f64::NAN, INF, 1e30] {
        let problem = problem().bounds(vec![lower, 0.], vec![INF; 2]);
        assert!(matches!(reject(problem), Some(Error::Value(_))));
    }
    let settings = Settings {
        tau: 1.,
        ..Settings::default()
    };
    let error = Solver::new(&problem(), settings).err();
    assert!(matches!(error, Some(Error::Setting("tau", _))));
}

#[test]
fn the_iteration_limit_is_respected() {
    let settings = Settings {
        max_iter: 2,
        ..Settings::default()
    };
    let mut solver = Solver::new(&mixed(1, 20), settings).unwrap();
    let solution = solver.solve();
    assert_eq!(solution.status, Status::MaxIterations);
    assert_eq!(solution.info.iterations, 2);
}

#[test]
fn a_solve_ends_at_its_deadline_and_can_go_on_later() {
    let problem = mixed(1, 20);
    let settings = Settings {
        warm_start: true,
        ..Settings::default()
    };
    let expired = Settings {
        deadline: Some(Instant::now()),
        ..settings
    };
    let mut solver = Solver::new(&problem, settings).unwrap();
    solver.set_settings(expired).unwrap();
    let solution = solver.solve();
    assert_eq!(solution.status, Status::TimeLimit);
    assert_eq!(solution.info.iterations, 0);

    // The point where a solve was stopped is no starting point for the next one.
    solver.set_settings(settings).unwrap();
    assert_eq!(*solver.solve(), solve(&problem, KktForm::Full));
}

#[test]
fn a_solve_without_time_keeps_nothing_of_the_last_one() {
    let problem = mixed(1, 20);
    let expired = Settings {
        deadline: Some(Instant::now()),
        ..Settings::default()
    };
    let mut fresh = Solver::new(&problem, Settings::default()).unwrap();
    let mut used = Solver::new(&problem, Settings::default()).unwrap();
    assert!(used.solve().y.iter().any(|y| *y != 0.));
    fresh.set_settings(expired).unwrap();
    used.set_settings(expired).unwrap();
    assert_eq!(*used.solve(), *fresh.solve());
}

#[test]
fn a_setup_ends_at_its_deadline() {
    let expired = Settings {
        deadline: Some(Instant::now()),
        ..Settings::default()
    };
    let solver = Solver::new(&mixed(1, 20), expired);
    assert_eq!(solver.err(), Some(Error::TimeLimit));
}

#[test]
fn a_deadline_applies_to_the_first_linear_system() {
    // A dense objective, whose minimum has equal variables.
    let n = 150;
    let entries = (0..n * n).map(|k| (k / n, k % n, if k / n == k % n { 2. } else { 1. }));
    let p = CscMatrix::from_triplets(n, n, entries).unwrap();
    let problem = Problem::new(p, vec![-1.; n]);
    let mut solver = Solver::new(&problem, Settings::default()).unwrap();
    let expired = Settings {
        deadline: Some(Instant::now()),
        ..Settings::default()
    };
    solver.set_settings(expired).unwrap();
    let solution = solver.solve();
    assert_eq!(solution.status, Status::TimeLimit);
    // Even the first linear system, which would give the starting point, is not solved.
    assert_eq!(solution.x, vec![0.; n]);
    assert_eq!(solution.info.dual_residual, 1.);

    solver.set_settings(Settings::default()).unwrap();
    assert_eq!(*solver.solve(), solve(&problem, KktForm::Full));
}

#[test]
fn solvers_can_move_between_threads() {
    let problem = mixed(4, 12);
    let expected = solve(&problem, KktForm::Full);
    let mut solver = Solver::new(&problem, Settings::default()).unwrap();
    let thread = std::thread::spawn(move || solver.solve().clone());
    assert_eq!(thread.join().unwrap(), expected);
}

/// Changes the costs, and moves the feasible points and thus all limits, by about
/// `size` times their magnitude.
fn change(problem: &Problem, x: &[f64], size: f64, seed: u64) -> Problem {
    let mut random = Random(seed);
    let mut next = problem.clone();
    next.c
        .iter_mut()
        .for_each(|c| *c *= 1. + size * random.signed());
    let shift: Vec<f64> = x.iter().map(|x| size * x * random.signed()).collect();
    let add = |values: &mut [f64], change: &[f64]| {
        values.iter_mut().zip(change).for_each(|(v, d)| *v += d);
    };
    let rows = times(&problem.g, &shift);
    add(&mut next.b, &times(&problem.a, &shift));
    add(&mut next.h_lower, &rows);
    add(&mut next.h_upper, &rows);
    add(&mut next.x_lower, &shift);
    add(&mut next.x_upper, &shift);
    next
}

#[test]
fn a_warm_start_saves_iterations_after_a_small_change() {
    for kkt_form in FORMS {
        let (mut cold, mut from_last, mut from_x) = (0, 0, 0);
        for seed in 0..10 {
            let problem = mixed(seed, 30);
            let settings = Settings {
                kkt_form,
                warm_start: true,
                ..Settings::default()
            };
            let mut solver = Solver::new(&problem, settings).unwrap();
            let last = solver.solve().clone();
            assert_eq!(last, solve(&problem, kkt_form), "the first solve is cold");

            let next = change(&problem, &last.x, 1e-3, seed);
            let expected = solve(&next, kkt_form);
            solver.update(&next).unwrap();
            for (guess, count) in [(None, &mut from_last), (Some(&last.x), &mut from_x)] {
                let solution = match guess {
                    None => solver.solve(),
                    Some(x) => solver.solve_from_x(x).unwrap(),
                };
                check_optimal(&next, solution, 1e-6);
                let error = solution.info.primal_objective - expected.info.primal_objective;
                assert!(error.abs() < 1e-6);
                *count += solution.info.iterations;
            }
            cold += expected.info.iterations;
        }
        assert!(2 * from_last < cold, "{from_last} of {cold}");
        assert!(from_x < cold, "{from_x} of {cold}");
    }
}

#[test]
fn a_warm_start_follows_limits_that_appear_and_disappear() {
    let first = mixed(9, 20);
    let settings = Settings {
        warm_start: true,
        ..Settings::default()
    };
    let mut solver = Solver::new(&first, settings).unwrap();
    solver.solve();
    let mut next = first.clone();
    for (i, (lower, upper)) in next.h_lower.iter_mut().zip(&mut next.h_upper).enumerate() {
        match i % 5 {
            0 => (*lower, *upper) = (-3., 3.),
            4 => (*lower, *upper) = (-INF, INF),
            _ => {}
        }
    }
    for problem in [&next, &first, &next] {
        solver.update(problem).unwrap();
        check_optimal(problem, solver.solve(), 1e-6);
    }
}

#[test]
fn a_poor_guess_does_not_prevent_a_solution() {
    for seed in 0..5 {
        let problem = mixed(seed, 20);
        let mut solver = Solver::new(&problem, Settings::default()).unwrap();
        let solution = solver.solve().clone();
        let mut random = Random(seed);
        let mut junk = solution.clone();
        for values in [
            &mut junk.x,
            &mut junk.y,
            &mut junk.z_lower,
            &mut junk.z_upper,
            &mut junk.x_lower_z,
            &mut junk.x_upper_z,
        ] {
            values.iter_mut().for_each(|v| *v = 1e3 * random.signed());
        }
        check_optimal(&problem, solver.solve_from(&junk).unwrap(), 1e-6);
        check_optimal(&problem, solver.solve_from_x(&junk.x).unwrap(), 1e-6);
    }
}

#[test]
fn a_warm_start_that_gets_stuck_starts_again() {
    // The convex sequence nearest to concave data. Many pairs of slack and
    // multiplier are both close to zero, and without a second start this solve
    // reaches the iteration limit. The bounds are far away. Rounding errors in
    // their multipliers must not hide that the solver is stuck.
    let n = 3000;
    let position = |i: usize| i as f64 / (n - 1) as f64;
    let data = (0..n).map(|i| position(i).sqrt() + 0.1 * (i as f64).sin());
    let identity = CscMatrix::from_triplets(n, n, (0..n).map(|i| (i, i, 1.))).unwrap();
    let curvature = (0..n - 2).flat_map(|i| [(i, i, 1.), (i, i + 1, -2.), (i, i + 2, 1.)]);
    let g = CscMatrix::from_triplets(n - 2, n, curvature).unwrap();
    let mut problem = Problem::new(identity, data.map(|v| -v).collect())
        .inequalities(g, vec![0.; n - 2], vec![INF; n - 2])
        .bounds(vec![-1e6; n], vec![1e6; n]);
    let mut solver = Solver::new(&problem, Settings::default()).unwrap();
    let last = solver.solve().clone();
    for (i, c) in problem.c.iter_mut().enumerate() {
        *c *= 1. + 0.1 * (7. * i as f64).cos();
    }
    solver.update(&problem).unwrap();
    let cold = solver.solve().info;
    let warm = solver.solve_from(&last).unwrap();
    assert_eq!(warm.status, Status::Solved);
    let error = warm.info.primal_objective - cold.primal_objective;
    assert!(error.abs() < 1e-6, "{error}");
    let (steps, limit) = (warm.info.iterations, cold.iterations + 20);
    assert!(cold.iterations < steps && steps < limit, "{steps}");
}

#[test]
fn infeasibility_is_proven_from_a_warm_start() {
    let sum = CscMatrix::from_rows(&[[1., 1.]]);
    let identity = CscMatrix::from_rows(&[[1., 0.], [0., 1.]]);
    let feasible = Problem::new(identity, vec![1., -1.])
        .inequalities(sum, vec![1.], vec![INF])
        .bounds(vec![0.; 2], vec![1.; 2]);
    let mut infeasible = feasible.clone();
    infeasible.h_lower[0] = 3.;
    for kkt_form in FORMS {
        let settings = Settings {
            kkt_form,
            warm_start: true,
            ..Settings::default()
        };
        let mut solver = Solver::new(&feasible, settings).unwrap();
        check_optimal(&feasible, solver.solve(), 1e-6);
        solver.update(&infeasible).unwrap();
        check_infeasible(&infeasible, solver.solve());
        // A proof is no starting point, so this solve is cold.
        solver.update(&feasible).unwrap();
        assert_eq!(*solver.solve(), solve(&feasible, kkt_form));
    }
}

#[test]
fn a_malformed_guess_is_rejected() {
    let problem = mixed(1, 10);
    let mut solver = Solver::new(&problem, Settings::default()).unwrap();
    let solution = solver.solve().clone();
    let error = solver.solve_from_x(&solution.x[1..]).unwrap_err();
    assert!(matches!(
        error,
        Error::Dimension {
            found: 9,
            expected: 10,
            ..
        }
    ));
    let mut guess = solution.clone();
    guess.z_upper.push(0.);
    let error = solver.solve_from(&guess).unwrap_err();
    assert!(matches!(error, Error::Dimension { found: 11, .. }));
    let mut guess = solution.clone();
    guess.y[0] = f64::NAN;
    let error = solver.solve_from(&guess).unwrap_err();
    assert!(matches!(error, Error::Value(_)));
    assert_eq!(*solver.solution(), solution);
}

#[test]
fn a_problem_without_limits_starts_from_a_guess() {
    let p = CscMatrix::from_rows(&[[4., 1.], [1., 3.]]);
    let a = CscMatrix::from_rows(&[[1., 1.]]);
    let problem = Problem::new(p, vec![-6., -7.]).equalities(a, vec![2.]);
    for form in FORMS {
        let expected = solve(&problem, form);
        let settings = Settings {
            kkt_form: form,
            ..Settings::default()
        };
        let mut solver = Solver::new(&problem, settings).unwrap();
        check_optimal(&problem, solver.solve_from_x(&[5., -5.]).unwrap(), 1e-6);
        check_optimal(&problem, solver.solve_from(&expected).unwrap(), 1e-6);
        assert!(solver.solution().info.iterations <= 1);
    }
}

#[test]
fn predicted_updates_follow_limit_identity() {
    let mut problem =
        Problem::new(CscMatrix::from_rows(&[[1.]]), vec![-2.]).bounds(vec![-INF], vec![1.]);
    for kkt_form in FORMS {
        problem.x_lower[0] = -INF;
        problem.x_upper[0] = 1.;
        problem.c[0] = -2.;
        let mut solver = Solver::new(
            &problem,
            Settings {
                warm_start: true,
                kkt_form,
                ..Settings::default()
            },
        )
        .unwrap();
        assert_eq!(solver.solve().status, Status::Solved);
        for (c, lower, upper, expected) in [
            (-2.01, -INF, 1., 1.),
            (2., -1., INF, -1.),
            (-2., -1., INF, 2.),
            (2., -INF, INF, -2.),
            (-2., -1., 1., 1.),
        ] {
            problem.c[0] = c;
            problem.x_lower[0] = lower;
            problem.x_upper[0] = upper;
            solver.update(&problem).unwrap();
            let solution = solver.solve();
            assert_eq!(solution.status, Status::Solved);
            assert!((solution.x[0] - expected).abs() < 1e-6);
        }
    }
}

#[test]
fn repeated_cost_changes_can_finish_without_newton_steps() {
    for kkt_form in FORMS {
        let mut problem = Problem::new(CscMatrix::from_rows(&[[2., 0.], [0., 2.]]), vec![-4., -1.])
            .bounds(vec![-1., -1.], vec![1., 1.]);
        let settings = Settings {
            warm_start: true,
            kkt_form,
            ..Settings::default()
        };
        let mut solver = Solver::new(&problem, settings).unwrap();
        check_optimal(&problem, solver.solve(), 1e-7);
        for i in 1..=20 {
            problem.c[0] = -4.0 + (i as f64) * 0.001;
            problem.c[1] = -1.0 + (i as f64) * 0.002;
            solver.update(&problem).unwrap();
            let result = solver.solve();
            check_optimal(&problem, result, 1e-7);
            assert_eq!(result.info.iterations, 0);
        }
    }
}

#[test]
fn changed_matrices_and_scaling_use_the_supplied_solution_in_new_units() {
    let mut problem = mixed(3, 12);
    let mut settings = Settings {
        warm_start: true,
        ..Settings::default()
    };
    let mut solver = Solver::new(&problem, settings).unwrap();
    check_optimal(&problem, solver.solve(), 1e-6);
    for i in 0..3 {
        let guess = solver.solution().clone();
        match i {
            0 => problem.p.values_mut().iter_mut().for_each(|x| *x *= 1.2),
            1 => settings.scaling_iter = 0,
            _ => {
                settings.scaling_iter = Settings::default().scaling_iter;
                settings.scale_cost = true;
                problem.c[0] = 10.;
            }
        }
        problem.c[0] += 0.03;
        solver.set_settings(settings).unwrap();
        solver.update(&problem).unwrap();
        let mut reference = Solver::new(&problem, settings).unwrap();
        let expected = reference.solve_from(&guess).unwrap();
        let actual = solver.solve();
        check_optimal(&problem, actual, 1e-6);
        assert_eq!(actual, expected);
    }
}

#[test]
fn overflow_in_scaled_rhs_cannot_prove_optimality() {
    let mut problem = Problem::new(CscMatrix::from_rows(&[[1.]]), vec![1.])
        .equalities(CscMatrix::from_rows(&[[0.01]]), vec![0.01])
        .bounds(vec![-INF], vec![2.]);
    let mut solver = Solver::new(
        &problem,
        Settings {
            warm_start: true,
            ..Settings::default()
        },
    )
    .unwrap();
    assert_eq!(solver.solve().status, Status::Solved);
    problem.b[0] = 1e308;
    solver.update(&problem).unwrap();
    assert_ne!(solver.solve().status, Status::Solved);
}

#[test]
fn enabling_refinement_discards_unshifted_factors() {
    let mut problem = Problem::new(CscMatrix::from_rows(&[[2.]]), vec![-1.]);
    let mut settings = Settings {
        warm_start: true,
        ..Settings::default()
    };
    let mut solver = Solver::new(&problem, settings).unwrap();
    let guess = solver.solve().clone();
    assert_eq!(guess.status, Status::Solved);
    settings.always_refine = true;
    solver.set_settings(settings).unwrap();
    problem.c[0] = -1.01;
    solver.update(&problem).unwrap();
    let mut reference = Solver::new(&problem, settings).unwrap();
    let expected = reference.solve_from(&guess).unwrap();
    assert_eq!(expected.status, Status::Solved);
    assert_eq!(solver.solve(), expected);
}

#[test]
fn a_rejected_prediction_restarts_from_the_saved_solution() {
    let mut problem =
        Problem::new(CscMatrix::from_rows(&[[1.]]), vec![-2.]).bounds(vec![-INF], vec![1.]);
    let settings = Settings {
        warm_start: true,
        ..Settings::default()
    };
    let mut solver = Solver::new(&problem, settings).unwrap();
    let guess = solver.solve().clone();
    check_optimal(&problem, &guess, 1e-7);
    // The old linearization keeps x near the upper bound, which is now inactive.
    problem.c[0] = 0.;
    solver.update(&problem).unwrap();
    let mut reference = Solver::new(&problem, settings).unwrap();
    let expected = reference.solve_from(&guess).unwrap();
    let actual = solver.solve();
    check_optimal(&problem, actual, 1e-7);
    assert!(actual.info.iterations > 0);
    assert_eq!(actual, expected);
}

#[test]
fn stationarity_uses_both_halves_of_the_hessian_after_an_update() {
    // Only the mirrored entry leaves a residual. The first row of P x
    // rounds from big + 1 to big, while big + 4 is exactly representable.
    let big = 2_f64.powi(54);
    let mut p = CscMatrix::from_rows(&[[1., 1.], [7., 4.]]);
    let upper_01 = 2; // The (0, 1) entry in column-major order.
    p.values_mut()[upper_01] = 0.;
    let mut problem = Problem::new(p, vec![0.; 2]);
    let settings = Settings {
        max_iter: 0,
        eps_rel: 0.,
        check_duality_gap: false,
        ..Settings::default()
    };
    let mut solver = Solver::new(&problem, settings).unwrap();
    let mut guess = solver.solution().clone();
    guess.x.copy_from_slice(&[big, 1.]);
    problem.p.values_mut()[upper_01] = 1.;
    problem.c.copy_from_slice(&[-big, -big - 4.]);
    solver.update(&problem).unwrap();
    let result = solver.solve_from(&guess).unwrap();
    assert_eq!(result.status, Status::MaxIterations);
    assert_eq!(result.info.dual_residual, 1.);
}

#[test]
fn nested_cancellation_does_not_certify_a_bad_guess() {
    let large = [2_f64.powi(162), 2_f64.powi(108), 2_f64.powi(54)];
    for levels in 1..=large.len() {
        let terms = &large[large.len() - levels..];
        for middle in [1., 0.] {
            let mut y = terms.to_vec();
            y.push(1.);
            y.push(middle - 1.);
            y.extend(terms.iter().map(|v| -v));
            let problem = Problem::new(CscMatrix::from_rows(&[[0.]]), vec![0.]).equalities(
                CscMatrix::from_rows(&vec![[1.]; y.len()]),
                vec![0.; y.len()],
            );
            let settings = Settings {
                max_iter: 0,
                ..Settings::default()
            };
            let mut solver = Solver::new(&problem, settings).unwrap();
            let mut guess = solver.solution().clone();
            guess.y = y;
            let result = solver.solve_from(&guess).unwrap();
            assert_eq!(result.info.dual_residual, middle);
            assert_eq!(
                result.status,
                if middle == 0. {
                    Status::Solved
                } else {
                    Status::MaxIterations
                }
            );
        }
    }
}

#[test]
fn returned_stationarity_agrees_with_the_exact_tolerance_boundary() {
    let problem = Problem::new(CscMatrix::zeros(1, 1), vec![0.])
        .equalities(CscMatrix::from_rows(&[[1.]; 3]), vec![0.; 3]);
    let settings = Settings {
        max_iter: 0,
        scaling_iter: 0,
        eps_abs: 1.,
        eps_rel: 0.,
        ..Settings::default()
    };
    let mut solver = Solver::new(&problem, settings).unwrap();
    let mut guess = solver.solution().clone();
    for (tail, status) in [
        ([0., 0.], Status::Solved),
        ([2_f64.powi(-53), 2_f64.powi(-107)], Status::MaxIterations),
    ] {
        guess.y.copy_from_slice(&[1., tail[0], tail[1]]);
        assert_eq!(solver.solve_from(&guess).unwrap().status, status);
    }
}

#[test]
fn zero_budget_prediction_checks_the_exported_stationarity() {
    let mut problem = Problem::new(CscMatrix::from_rows(&[[1.]]), vec![0.]);
    let settings = Settings {
        warm_start: true,
        max_iter: 0,
        scaling_iter: 0,
        eps_abs: 1.,
        eps_rel: 0.,
        check_duality_gap: false,
        ..Settings::default()
    };
    let mut solver = Solver::new(&problem, settings).unwrap();
    // Build the reusable factors, then supply an exactly representable point.
    let mut guess = solver.solve().clone();
    assert_eq!(guess.status, Status::Solved);
    guess.x[0] = 2_f64.powi(-53);
    assert_eq!(solver.solve_from(&guess).unwrap().status, Status::Solved);

    problem.c[0] = 1_f64.next_down();
    solver.update(&problem).unwrap();
    let on_boundary = solver.solve();
    assert_eq!(on_boundary.status, Status::Solved);
    assert_eq!(on_boundary.x, guess.x);
    assert_eq!(on_boundary.info.iterations, 0);

    problem.c[0] = 1.;
    solver.update(&problem).unwrap();
    let above_boundary = solver.solve();
    assert_eq!(above_boundary.info.dual_residual, 1.);
    assert_eq!(above_boundary.status, Status::MaxIterations);
}
