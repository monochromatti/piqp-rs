//! The interior-point proximal method of multipliers.
//!
//! The method follows Schwan, Jiang, Kuhn and Jones, "PIQP: A Proximal
//! Interior-Point Quadratic Programming Solver" (CDC 2023, arXiv 2304.00290).
//! Comments refer to its equations and algorithms. For the one-sided form
//! `A x = b`, `H x + s = h`, `s ≥ 0`, each iteration takes one Newton step towards
//!
//! ```text
//! P x + c + ρ (x - ξ) + Aᵀ y + Hᵀ z = 0
//! A x - b - δ (y - λ)               = 0
//! H x - h + s - δ (z - ν)           = 0
//! s z                               = σ μ
//! ```
//!
//! The proximal terms pull the iterate towards the centre `(ξ, λ, ν)`. They make
//! the linear system solvable for dependent constraints and for `P = 0`, and they
//! vanish when the centre follows the iterates.

mod start;

use crate::kkt::{KktSystem, Point};
use crate::scaled::{Limit, ScaledProblem, largest};
use crate::{Error, Problem, Settings};
pub use start::{Guess, Multipliers};

/// How a solve ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Status {
    /// The solution has the requested accuracy.
    Solved,
    /// The iteration limit was reached. The solution is the last iterate.
    MaxIterations,
    /// No point satisfies the constraints. The multipliers of the solution prove
    /// it: with `z = z_upper - z_lower` and `w = x_upper_z - x_lower_z`, they give
    /// `Aᵀ y + Gᵀ z + w = 0`, while the same combination of the right-hand sides is
    /// negative. Their largest entry is one.
    ///
    /// The sum is zero only up to rounding errors, so the proof has a finite
    /// reach. It covers at least the points ten times as large as the last
    /// iterate.
    PrimalInfeasible,
    /// The objective falls without limit, if any point satisfies the constraints.
    /// `x` is a direction of such descent, with a largest entry of one.
    DualInfeasible,
    /// The linear systems could not be solved accurately enough.
    NumericalFailure,
}

/// Progress of a solve, in the units of the problem.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Info {
    /// Newton steps taken, including those before a restart.
    pub iterations: usize,
    /// `½ xᵀ P x + cᵀ x`.
    pub primal_objective: f64,
    /// The bound on the objective that the multipliers give.
    pub dual_objective: f64,
    /// Distance between the two objectives.
    pub duality_gap: f64,
    /// Largest violation of a constraint.
    pub primal_residual: f64,
    /// Largest component of the gradient of the Lagrangian.
    pub dual_residual: f64,
    /// Mean product of a slack and its multiplier, in scaled units.
    pub mu: f64,
    /// Weight of the proximal term in the variables.
    pub rho: f64,
    /// Weight of the proximal term in the multipliers.
    pub delta: f64,
}

/// The result of a solve, in the units of the problem.
///
/// The multipliers are not negative, except those of the equalities, and satisfy
/// `P x + c + Aᵀ y + Gᵀ (z_upper - z_lower) + x_upper_z - x_lower_z = 0`. The
/// multiplier of an infinite limit is zero.
#[derive(Clone, Debug, PartialEq)]
pub struct Solution {
    /// How the solve ended. Check this before using the values.
    pub status: Status,
    /// The variables.
    pub x: Vec<f64>,
    /// Multipliers of the equalities.
    pub y: Vec<f64>,
    /// Multipliers of `h_lower ≤ G x`.
    pub z_lower: Vec<f64>,
    /// Multipliers of `G x ≤ h_upper`.
    pub z_upper: Vec<f64>,
    /// Multipliers of `x_lower ≤ x`.
    pub x_lower_z: Vec<f64>,
    /// Multipliers of `x ≤ x_upper`.
    pub x_upper_z: Vec<f64>,
    /// Residuals and objectives at the last iterate.
    pub info: Info,
}

/// The largest terms of the three equations, which scale the relative errors.
#[derive(Clone, Copy, Debug, Default)]
struct Magnitudes {
    primal: f64,
    dual: f64,
    gap: f64,
}

/// A problem prepared for repeated solves.
///
/// Construction scales the problem, chooses an elimination order and allocates
/// all memory. [`update`](Self::update) and [`solve`](Self::solve) allocate
/// nothing, with one exception: for large or dense problems, `faer` creates a
/// buffer for matrix products at the first solve of each thread, and keeps it.
///
/// ```
/// use piqp::{CscMatrix, Problem, Settings, Solver, Status};
///
/// // minimize 3 x₁² + 2 x₂² - x₁ - 4 x₂
/// // subject to x₁ - 2 x₂ = 1, x₁ - x₂ ≤ 0.2, 2 x₁ ≤ -1, -1 ≤ x₁ ≤ 1
/// let inf = f64::INFINITY;
/// let problem = Problem::new(CscMatrix::from_rows(&[[6., 0.], [0., 4.]]), vec![-1., -4.])
///     .equalities(CscMatrix::from_rows(&[[1., -2.]]), vec![1.])
///     .inequalities(
///         CscMatrix::from_rows(&[[1., -1.], [2., 0.]]),
///         vec![-inf, -inf],
///         vec![0.2, -1.],
///     )
///     .bounds(vec![-1., -inf], vec![1., inf]);
/// let mut solver = Solver::new(&problem, Settings::default())?;
/// let solution = solver.solve();
/// assert_eq!(solution.status, Status::Solved);
/// assert!((solution.x[0] + 0.6).abs() < 1e-7 && (solution.x[1] + 0.8).abs() < 1e-7);
/// # Ok::<(), piqp::Error>(())
/// ```
pub struct Solver {
    settings: Settings,
    problem: ScaledProblem,
    kkt: KktSystem,
    solution: Solution,

    /// The iterate `(x, y, z, s)`.
    point: Point,
    /// The proximal centre `(ξ, λ, ν)`. Its slacks are not used.
    centre: Point,
    /// `(-gradient, b - A x, h - H x - s)`: residuals without proximal terms.
    residual: Point,
    /// Right-hand side of the Newton equations.
    rhs: Point,
    step: Point,
    /// The iterate less the centre from which its step started.
    drift: Point,
    /// Values of all rows, and forces on them.
    rows: Vec<f64>,
    info: Info,
    magnitudes: Magnitudes,
    /// Smallest `ρ` and `δ` at present.
    floor: f64,
    /// Whether linear solves are refined.
    refine: bool,
}

/// A residual that shrinks by less than this in one step has stalled.
const PROGRESS: f64 = 0.95;
/// `ρ |x - ξ|` or `δ |y - λ|` from which the proximal terms are too large to be
/// weakened further, because the centre may have no nearby solution.
const FAR_FROM_CENTRE: f64 = 0.9;
/// Steps without a new centre before the proximal terms may become very weak.
const STALLED_STEPS: usize = 7;
/// How much farther out than the iterate a proof of infeasibility must reach.
const PROOF_MARGIN: f64 = 10.;
/// A warm-started solve is stuck when the products `s z` could add up to no more
/// than this share of the duality gap allowed.
const STUCK: f64 = 1e-6;
/// Factorizations with increased `ρ` and `δ` before giving up.
const FACTORIZATIONS: usize = 10;

impl Solver {
    /// Checks and prepares a problem.
    pub fn new(problem: &Problem, settings: Settings) -> Result<Self, Error> {
        settings.validate()?;
        let scaled = ScaledProblem::new(problem, settings.scaling_iter, settings.scale_cost)?;
        let kkt = KktSystem::new(&scaled, settings.kkt_form)?;
        let (n, p, m) = (scaled.n, scaled.p, scaled.m);
        // A clone would not keep the memory reserved for more limits.
        let point = || Point::new(&scaled);
        Ok(Self {
            settings,
            kkt,
            solution: Solution {
                status: Status::MaxIterations,
                x: vec![0.; n],
                y: vec![0.; p],
                z_lower: vec![0.; m],
                z_upper: vec![0.; m],
                x_lower_z: vec![0.; n],
                x_upper_z: vec![0.; n],
                info: Info::default(),
            },
            centre: point(),
            residual: point(),
            rhs: point(),
            step: point(),
            drift: point(),
            point: point(),
            rows: vec![0.; m + n],
            info: Info::default(),
            magnitudes: Magnitudes::default(),
            floor: settings.reg_min,
            refine: false,
            problem: scaled,
        })
    }

    /// Replaces the values of the problem. The dimensions and the patterns of `P`,
    /// `A` and `G` must be those of the first problem. Finite limits may become
    /// infinite and the other way around. After an error, the previous problem
    /// remains.
    pub fn update(&mut self, problem: &Problem) -> Result<(), Error> {
        let Settings {
            scaling_iter,
            scale_cost,
            ..
        } = self.settings;
        self.problem.update(problem, scaling_iter, scale_cost)?;
        for point in [
            &mut self.point,
            &mut self.centre,
            &mut self.residual,
            &mut self.rhs,
            &mut self.step,
            &mut self.drift,
        ] {
            point.resize(&self.problem);
        }
        Ok(())
    }

    /// The settings in use.
    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    /// Changes the settings of later solves. The scaling follows at the next
    /// [`update`](Self::update). `kkt_form` cannot change, because it decides the
    /// pattern of the linear systems.
    pub fn set_settings(&mut self, settings: Settings) -> Result<(), Error> {
        settings.validate()?;
        if settings.kkt_form != self.settings.kkt_form {
            return Err(Error::Setting("kkt_form", "is fixed at construction"));
        }
        self.settings = settings;
        Ok(())
    }

    /// Solves the current problem from the standard starting point. With
    /// [`Settings::warm_start`], starts from the last solution instead, if there is
    /// one.
    pub fn solve(&mut self) -> &Solution {
        let warm = self.settings.warm_start && self.solution.status == Status::Solved;
        if warm {
            Guess::from(&self.solution).load(&self.problem, &mut self.point);
        }
        self.run(warm)
    }

    /// Solves the current problem from a guess, such as the solution of a similar
    /// problem. A close guess saves iterations.
    ///
    /// If the solver gets stuck on the way from the guess, it starts again from the
    /// standard starting point. `max_iter` limits the sum of both attempts, so a
    /// poor guess can take more iterations than [`solve`](Self::solve) and, for
    /// hard problems, reach the limit.
    ///
    /// ```
    /// use piqp::{CscMatrix, Problem, Settings, Solver, Status};
    ///
    /// // minimize ½ x² - x subject to x ≤ 3
    /// let problem = Problem::new(CscMatrix::from_rows(&[[1.]]), vec![-1.])
    ///     .bounds(vec![f64::NEG_INFINITY], vec![3.]);
    /// let mut solver = Solver::new(&problem, Settings::default())?;
    /// let solution = solver.solve_from(&[0.9])?;
    /// assert_eq!(solution.status, Status::Solved);
    /// assert!((solution.x[0] - 1.).abs() < 1e-7);
    /// # Ok::<(), piqp::Error>(())
    /// ```
    pub fn solve_from<'a>(&mut self, guess: impl Into<Guess<'a>>) -> Result<&Solution, Error> {
        let guess = guess.into();
        guess.validate(&self.problem)?;
        guess.load(&self.problem, &mut self.point);
        if guess.multipliers.is_none() {
            self.reset();
            self.estimate_multipliers();
        }
        Ok(self.run(true))
    }

    /// The result of the last solve.
    pub fn solution(&self) -> &Solution {
        &self.solution
    }

    /// Solves from the guess in `point` if `warm`. Without a guess, or if that attempt
    /// fails, solves from the standard starting point.
    ///
    /// The second attempt is needed because `s` and `z` of a pair can both be close
    /// to zero near a guess. If the new solution needs one of them, it may be unable
    /// to grow again. The cold start keeps all pairs away from zero for longer.
    fn run(&mut self, warm: bool) -> &Solution {
        self.info = Info::default();
        let mut status = Status::NumericalFailure;
        if warm {
            self.reset();
            self.warm_start();
            status = self.iterate(warm);
        }
        if status == Status::NumericalFailure {
            self.reset();
            if self.cold_start() {
                status = self.iterate(false);
            }
        }
        self.store(status);
        &self.solution
    }

    /// Restores the first proximal weights and forgets numerical difficulties.
    fn reset(&mut self) {
        self.info = Info {
            iterations: self.info.iterations,
            rho: self.settings.rho_init,
            delta: self.settings.delta_init,
            ..Info::default()
        };
        self.refine = self.settings.always_refine;
        self.floor = self.settings.reg_min;
    }

    /// Algorithm 1 of the paper, from the starting point in `point`. After a warm
    /// start, being stuck counts as a numerical failure.
    fn iterate(&mut self, warm: bool) -> Status {
        let settings = self.settings;
        self.centre.x.copy_from_slice(&self.point.x);
        self.centre_multipliers();
        self.evaluate();

        let limits = self.point.z.len();
        // Steps in which the centre of the variables or multipliers stayed.
        let mut stalled = [0usize; 2];
        let mut previous = self.info;
        let mut steps = 0;
        loop {
            if self.accurate_primal() && self.accurate_dual() && self.accurate_gap() {
                return Status::Solved;
            }
            if steps > 0 {
                if self.primal_infeasible(&previous) {
                    return Status::PrimalInfeasible;
                }
                if self.dual_infeasible(&previous) {
                    return Status::DualInfeasible;
                }
                // A solved subproblem calls for a new centre even if the residuals
                // stall. The steps between centres then tend to a proof of
                // infeasibility.
                self.set_proximal_residual();
                let problem = &self.problem;
                let equalities = problem.equality_norm(&self.rhs.y);
                let primal = equalities.max(problem.limit_norm(&self.rhs.z));
                let dual = problem.dual_norm(&self.rhs.x);
                if primal < 0.1 * self.info.primal_residual {
                    self.centre_multipliers();
                }
                if dual < 0.1 * self.info.dual_residual {
                    self.centre.x.copy_from_slice(&self.point.x);
                }
            }
            if self.info.iterations == settings.max_iter {
                return Status::MaxIterations;
            }
            if warm && steps > 0 && self.stuck(&previous) {
                return Status::NumericalFailure;
            }
            self.info.iterations += 1;
            steps += 1;

            for z in self.point.z.iter_mut().filter(|z| **z < f64::EPSILON) {
                *z += f64::EPSILON;
            }
            let (x_distance, multiplier_distance) = self.distance_from_centre();
            let near = [
                self.info.rho * x_distance < FAR_FROM_CENTRE,
                self.info.delta * multiplier_distance < FAR_FROM_CENTRE,
            ];
            // Give up some stability of the factorization when the centres stay.
            let at_floor = [self.info.rho, self.info.delta].map(|weight| weight == self.floor);
            if self.floor != settings.reg_min_stalled
                && near == [true; 2]
                && (0..2).any(|i| stalled[i] > STALLED_STEPS && at_floor[i])
            {
                self.floor = settings.reg_min_stalled;
                stalled = [0; 2];
            }

            self.info.mu = self.mean_product();
            if !self.with_factorization(Self::newton_step) {
                return Status::NumericalFailure;
            }
            self.move_point();

            // Penalty and estimate updates, Algorithm 2.
            let mu = self.info.mu;
            self.info.mu = self.mean_product();
            let decrease = if limits > 0 {
                ((mu - self.info.mu) / mu).max(0.)
            } else {
                0.9
            };
            previous = self.info;
            self.evaluate();
            let (info, floor) = (self.info, self.floor);
            let weaken = |weight: f64, share: f64| ((1. - share * decrease) * weight).max(floor);
            let early = steps < 5;
            if info.dual_residual < PROGRESS * previous.dual_residual
                || self.accurate_dual()
                || info.rho == settings.reg_min_stalled
            {
                self.centre.x.copy_from_slice(&self.point.x);
                self.info.rho = weaken(info.rho, 1.);
            } else {
                stalled[0] += 1;
                if early || near[0] {
                    self.info.rho = weaken(info.rho, 0.666);
                }
            }
            if info.primal_residual < PROGRESS * previous.primal_residual
                || self.accurate_primal()
                || info.delta == settings.reg_min_stalled
            {
                self.centre_multipliers();
                self.info.delta = weaken(info.delta, 1.);
            } else {
                stalled[1] += 1;
                if early || near[1] {
                    self.info.delta = weaken(info.delta, 0.666);
                }
            }
        }
    }
}

/// The Newton steps.
impl Solver {
    /// Factorizes at the current point and runs `solve`. If either fails, starts
    /// to refine linear solves, and then strengthens the proximal terms.
    fn with_factorization(&mut self, solve: impl Fn(&mut Self) -> bool) -> bool {
        for _ in 0..FACTORIZATIONS {
            let Point { s, z, .. } = &self.point;
            let Info { rho, delta, .. } = self.info;
            if self
                .kkt
                .factorize(&self.problem, rho, delta, s, z, self.refine)
                && solve(self)
            {
                return true;
            }
            if self.refine {
                self.info.rho *= 100.;
                self.info.delta *= 100.;
                self.floor = (10. * self.floor).min(self.settings.eps_abs);
            }
            self.refine = true;
        }
        false
    }

    /// `rhs = residual` plus the forces of the proximal terms.
    fn set_proximal_residual(&mut self) {
        let Info { rho, delta, .. } = self.info;
        let (rhs, residual) = (&mut self.rhs, &self.residual);
        let blocks = [
            (&mut rhs.x, &residual.x, &self.point.x, &self.centre.x, -rho),
            (
                &mut rhs.y,
                &residual.y,
                &self.point.y,
                &self.centre.y,
                delta,
            ),
            (
                &mut rhs.z,
                &residual.z,
                &self.point.z,
                &self.centre.z,
                delta,
            ),
        ];
        for (out, residual, point, centre, weight) in blocks {
            for (((out, r), v), c) in out.iter_mut().zip(residual).zip(point).zip(centre) {
                *out = r + weight * (v - c);
            }
        }
    }

    /// Mehrotra's predictor and corrector: a first step towards `s z = 0` shows how
    /// much the products can shrink and what a linear step leaves of them.
    fn newton_step(&mut self) -> bool {
        self.set_proximal_residual();
        let (s, z) = (&self.point.s, &self.point.z);
        for ((r, s), z) in self.rhs.s.iter_mut().zip(s).zip(z) {
            *r = -s * z;
        }
        if !self.kkt.solve(&self.problem, &self.rhs, &mut self.step) {
            return false;
        }
        if z.is_empty() {
            return true;
        }
        let (ds, dz) = (&self.step.s, &self.step.z);
        let tau = self.settings.tau;
        let (primal, dual) = (longest_step(s, ds, tau), longest_step(z, dz, tau));
        let products = s.iter().zip(ds).zip(z.iter().zip(dz));
        let sum: f64 = products
            .map(|((s, ds), (z, dz))| (s + primal * ds) * (z + dual * dz))
            .sum();
        let mu = self.info.mu;
        let sigma = (sum / z.len() as f64 / mu).clamp(0., 1.).powi(3);
        for ((r, ds), dz) in self.rhs.s.iter_mut().zip(ds).zip(dz) {
            *r += sigma * mu - ds * dz;
        }
        self.kkt.solve(&self.problem, &self.rhs, &mut self.step)
    }

    /// Takes the step, with one length for `(x, s)` and one for `(y, z)`.
    fn move_point(&mut self) {
        let (point, step, tau) = (&mut self.point, &self.step, self.settings.tau);
        let primal = longest_step(&point.s, &step.s, tau);
        let dual = longest_step(&point.z, &step.z, tau);
        let blocks = [
            (&mut point.x, &step.x, primal),
            (&mut point.s, &step.s, primal),
            (&mut point.y, &step.y, dual),
            (&mut point.z, &step.z, dual),
        ];
        for (v, step, length) in blocks {
            v.iter_mut()
                .zip(step)
                .for_each(|(v, step)| *v += length * step);
        }
        let blocks = [
            (&mut self.drift.x, &point.x, &self.centre.x),
            (&mut self.drift.y, &point.y, &self.centre.y),
            (&mut self.drift.z, &point.z, &self.centre.z),
        ];
        for (drift, point, centre) in blocks {
            for ((drift, v), c) in drift.iter_mut().zip(point).zip(centre) {
                *drift = v - c;
            }
        }
    }

    /// `μ = sᵀ z / m`.
    fn mean_product(&self) -> f64 {
        dot(&self.point.s, &self.point.z) / self.point.z.len().max(1) as f64
    }

    fn centre_multipliers(&mut self) {
        self.centre.y.copy_from_slice(&self.point.y);
        self.centre.z.copy_from_slice(&self.point.z);
    }

    /// The largest entries of `x - ξ` and of `(y - λ, z - ν)`.
    fn distance_from_centre(&self) -> (f64, f64) {
        let distance = |a: &[f64], b: &[f64], scale: &dyn Fn(usize) -> f64| {
            let pairs = a.iter().zip(b).enumerate();
            pairs.fold(0f64, |max, (i, (a, b))| max.max((a - b).abs() * scale(i)))
        };
        let (point, centre, problem) = (&self.point, &self.centre, &self.problem);
        let x = distance(&point.x, &centre.x, &|j| problem.x_scale[j]);
        let y = distance(&point.y, &centre.y, &|i| problem.equality_scale[i]);
        let z = distance(&point.z, &centre.z, &|k| {
            problem.row_scale[problem.limits[k].row]
        });
        (x, y.max(z) / problem.cost_scale)
    }
}

/// Residuals, accuracy and the result.
impl Solver {
    fn evaluate(&mut self) {
        let (problem, point, r) = (&self.problem, &self.point, &mut self.residual);
        let forces = &mut self.step.x;

        r.x.fill(0.);
        problem.hessian.add_symmetric_mul(1., &point.x, &mut r.x);
        let quadratic = dot(&point.x, &r.x);
        forces.fill(0.);
        problem.at.add_mul(1., &point.y, forces);
        problem.add_limit_forces(&point.z, &mut self.rows, forces);
        let terms = [&r.x, &problem.c, forces].map(|v| problem.dual_norm(v));
        self.magnitudes.dual = terms.into_iter().fold(0., f64::max);
        for ((r, c), force) in r.x.iter_mut().zip(&problem.c).zip(&*forces) {
            *r = -(*r + c + force);
        }

        r.y.fill(0.);
        problem.at.add_transpose_mul(-1., &point.x, &mut r.y);
        problem.rows(&point.x, &mut self.rows);
        for (r, limit) in r.z.iter_mut().zip(&problem.limits) {
            *r = -limit.sign * self.rows[limit.row];
        }
        let equalities = [&r.y, &problem.b].map(|v| problem.equality_norm(v));
        let limits = [&r.z, &problem.h, &point.s].map(|v| problem.limit_norm(v));
        self.magnitudes.primal = equalities.into_iter().chain(limits).fold(0., f64::max);
        r.y.iter_mut().zip(&problem.b).for_each(|(r, b)| *r += b);
        for ((r, h), s) in r.z.iter_mut().zip(&problem.h).zip(&point.s) {
            *r += h - s;
        }

        // The gap is zero at a solution: xᵀ P x + cᵀ x + bᵀ y + hᵀ z = 0.
        let linear = dot(&problem.c, &point.x);
        let forces = [dot(&problem.b, &point.y), dot(&problem.h, &point.z)];
        let terms = [quadratic, linear, forces[0], forces[1]].map(|v| v / problem.cost_scale);
        self.magnitudes.gap = terms.iter().fold(0., |max, v| max.max(v.abs()));
        let info = &mut self.info;
        info.primal_objective = terms[0] / 2. + terms[1];
        info.dual_objective = -(terms[0] / 2. + terms[2] + terms[3]);
        info.duality_gap = (info.primal_objective - info.dual_objective).abs();
        info.primal_residual = problem.equality_norm(&r.y).max(problem.limit_norm(&r.z));
        info.dual_residual = problem.dual_norm(&r.x);
    }

    fn accurate_primal(&self) -> bool {
        let Settings {
            eps_abs, eps_rel, ..
        } = self.settings;
        self.info.primal_residual <= eps_abs + eps_rel * self.magnitudes.primal
    }
    fn accurate_dual(&self) -> bool {
        let Settings {
            eps_abs, eps_rel, ..
        } = self.settings;
        self.info.dual_residual <= eps_abs + eps_rel * self.magnitudes.dual
    }
    fn accurate_gap(&self) -> bool {
        !self.settings.check_duality_gap || self.info.duality_gap <= self.allowed_gap()
    }
    fn allowed_gap(&self) -> f64 {
        self.settings.eps_gap_abs + self.settings.eps_gap_rel * self.magnitudes.gap
    }

    /// Whether all products `s z` are negligible, and yet the duality gap is not and
    /// falls slowly. Further steps then hardly move the pairs.
    fn stuck(&self, previous: &Info) -> bool {
        let sum = dot(&self.point.s, &self.point.z) / self.problem.cost_scale;
        !self.point.z.is_empty()
            && sum < STUCK * self.allowed_gap()
            && self.info.duality_gap > 0.5 * previous.duality_gap
    }

    /// Whether the change of the multipliers proves by Farkas' lemma that no point
    /// satisfies the constraints. If so, it replaces the multipliers.
    ///
    /// Every `(y, z)` with `z ≥ 0` gives `bᵀ y + hᵀ z ≥ xᵀ r` for all points `x` that
    /// satisfy the constraints, where `r = Aᵀ y + Hᵀ z`. A limit on `x_j` can cancel
    /// `r_j` by a larger multiplier. If the left side is still negative, no point
    /// that is close enough to zero satisfies the constraints. That region must
    /// contain the iterate by a wide margin, or a small `r` proves nothing.
    ///
    /// Multipliers also change much while they converge, so the primal residual must
    /// have stalled.
    fn primal_infeasible(&mut self, previous: &Info) -> bool {
        if self.info.primal_residual < PROGRESS * previous.primal_residual {
            return false;
        }
        let (problem, dy) = (&self.problem, &self.drift.y);
        let Point { x: r, z, .. } = &mut self.rhs;
        for (z, dz) in z.iter_mut().zip(&self.drift.z) {
            *z = dz.max(0.);
        }
        r.fill(0.);
        problem.at.add_mul(1., dy, r);
        problem.add_limit_forces(z, &mut self.rows, r);
        for (limit, z) in problem.limits.iter().zip(z.iter_mut()) {
            if let Some(j) = limit.row.checked_sub(problem.m)
                && limit.sign * r[j] < 0.
            {
                *z -= limit.sign * r[j] / problem.variable_row[j];
                r[j] = 0.;
            }
        }
        // All quantities lack the factor `1/γ` of the unscaled multipliers.
        let y = dy.iter().zip(&problem.equality_scale).map(|(y, e)| y * e);
        let rows = problem
            .limits
            .iter()
            .map(|limit| problem.row_scale[limit.row]);
        let size = largest(y.chain(z.iter().zip(rows).map(|(z, f)| z * f)));
        let error = self.settings.eps_primal_infeasible * size;
        let value = dot(&problem.b, dy) + dot(&problem.h, z);
        // The proof covers all points with `|x_j| ≤ margin (|x_j| + mean |x|)`, where the
        // right side is the iterate, if `xᵀ r > bᵀ y + hᵀ z` there.
        let x = self.point.x.iter().zip(&problem.x_scale);
        let mean = x.map(|(x, d)| (x * d).abs()).sum::<f64>() / problem.n as f64;
        let reach = r.iter().zip(&self.point.x).zip(&problem.x_scale);
        let unproven: f64 = reach
            .map(|((r, x), d)| r.abs() * (x.abs() + mean / d))
            .sum();
        let r = problem.dual_norm(r) * problem.cost_scale;
        if value >= -error || r > error || unproven * PROOF_MARGIN >= -value {
            return false;
        }
        let factor = problem.cost_scale / size;
        for (v, change) in [(&mut self.point.y, dy), (&mut self.point.z, z)] {
            v.iter_mut().zip(change).for_each(|(v, d)| *v = factor * d);
        }
        true
    }

    /// Whether the change of `x` is a direction of endless descent: `P x = 0`,
    /// `cᵀ x < 0`, `A x = 0` and `H x ≤ 0`. If so, it replaces `x`.
    fn dual_infeasible(&mut self, previous: &Info) -> bool {
        if self.info.dual_residual < PROGRESS * previous.dual_residual {
            return false;
        }
        let (problem, dx, work) = (&self.problem, &self.drift.x, &mut self.rhs);
        let size = largest(dx.iter().zip(&problem.x_scale).map(|(x, d)| x * d));
        let error = self.settings.eps_dual_infeasible * size;
        if dot(&problem.c, dx) / problem.cost_scale >= -error {
            return false;
        }
        work.y.fill(0.);
        problem.at.add_transpose_mul(1., dx, &mut work.y);
        if problem.equality_norm(&work.y) > error {
            return false;
        }
        problem.rows(dx, &mut self.rows);
        let rises =
            |&Limit { row, sign }: &Limit| sign * self.rows[row] / problem.row_scale[row] > error;
        if problem.limits.iter().any(rises) {
            return false;
        }
        work.x.fill(0.);
        problem.hessian.add_symmetric_mul(1., dx, &mut work.x);
        if problem.dual_norm(&work.x) > error {
            return false;
        }
        for (x, dx) in self.point.x.iter_mut().zip(dx) {
            *x = dx / size;
        }
        true
    }

    /// Converts the last iterate to the units of the problem.
    fn store(&mut self, status: Status) {
        let (problem, point, out) = (&self.problem, &self.point, &mut self.solution);
        out.status = status;
        out.info = self.info;
        for ((out, x), scale) in out.x.iter_mut().zip(&point.x).zip(&problem.x_scale) {
            *out = x * scale;
        }
        for ((out, y), scale) in out.y.iter_mut().zip(&point.y).zip(&problem.equality_scale) {
            *out = y * scale / problem.cost_scale;
        }
        for z in [
            &mut out.z_lower,
            &mut out.z_upper,
            &mut out.x_lower_z,
            &mut out.x_upper_z,
        ] {
            z.fill(0.);
        }
        for (&Limit { row, sign }, z) in problem.limits.iter().zip(&point.z) {
            let z = z * problem.row_scale[row] / problem.cost_scale;
            match (row.checked_sub(problem.m), sign < 0.) {
                (None, true) => out.z_lower[row] = z,
                (None, false) => out.z_upper[row] = z,
                (Some(j), true) => out.x_lower_z[j] = z,
                (Some(j), false) => out.x_upper_z[j] = z,
            }
        }
    }
}

/// The longest step in `[0, 1]` that keeps the share `1 - tau` of every value.
fn longest_step(values: &[f64], step: &[f64], tau: f64) -> f64 {
    let pairs = values.iter().zip(step);
    pairs.fold(1., |length, (v, dv)| {
        if *dv < 0. {
            length.min(-tau * v / dv)
        } else {
            length
        }
    })
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
