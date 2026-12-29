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
//! The proximal terms pull the iterate towards the center `(ξ, λ, ν)`. They make
//! the linear system solvable for dependent constraints and for `P = 0`, and they
//! vanish when the center follows the iterates.

mod start;

use crate::kkt::KktSystem;
use crate::scaled::{Point, Quality, ScaledProblem, Violation};
use crate::settings::Deadline;
use crate::solution::check_guess;
use crate::vector::{dot, longest_step};
use crate::{Error, Info, Problem, Settings, Solution, Status};
use std::iter::zip;
use std::mem::replace;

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
    /// The proximal center `(ξ, λ, ν)`. Its slacks are not used.
    center: Point,
    /// `(-gradient, b - A x, h - H x - s)`, without proximal terms.
    residual: Point,
    /// The Newton equations and their solution. Work space between the steps.
    rhs: Point,
    step: Point,
    /// Values for each row of `G` and each variable. Work space.
    rows: [Vec<f64>; 2],
    state: State,
}

/// The numbers that change during a solve.
///
/// Pairs belong to the proximal terms of the variables and of the multipliers. The
/// first term delays the dual equation, and the second the primal ones.
#[derive(Clone, Copy)]
struct State {
    iterations: usize,
    /// `ρ` and `δ`.
    weights: [f64; 2],
    /// Smallest `ρ` and `δ` at present.
    floor: f64,
    /// Whether each center is at the iterate.
    centered: [bool; 2],
    /// Steps in which each center stayed.
    stalled: [usize; 2],
    /// Whether linear solves are refined.
    refine: bool,
    /// Inaccurate steps since the last one that reduced an error or `μ`.
    idle: usize,
    quality: Quality,
}

impl State {
    fn new(settings: &Settings, iterations: usize) -> Self {
        Self {
            iterations,
            weights: [settings.rho_init, settings.delta_init],
            floor: settings.reg_min,
            centered: [false; 2],
            stalled: [0; 2],
            refine: settings.always_refine,
            idle: 0,
            quality: Quality::default(),
        }
    }

    /// Updates the penalties, Algorithm 2: weakens the terms in step with `μ`, by less
    /// if their equation makes no progress, and not at all if that would move the
    /// iterate far from the center.
    fn weaken(&mut self, progress: [bool; 2], near: [bool; 2], mu_before: f64) {
        // Without limits, `μ` is zero.
        let decrease = if mu_before > 0. {
            ((mu_before - self.quality.mu) / mu_before).max(0.)
        } else {
            0.9
        };
        for i in 0..2 {
            let share = if progress[i] {
                1.
            } else if near[i] {
                0.666
            } else {
                0.
            };
            self.weights[i] = ((1. - share * decrease) * self.weights[i]).max(self.floor);
            self.stalled[i] += usize::from(!progress[i]);
        }
    }

    /// Brings the terms back to their usual strength if they became very weak and
    /// inaccurate steps lead nowhere.
    fn leave_standstill(&mut self, progress: bool, accurate: bool, usual_floor: f64) {
        if progress {
            self.idle = 0;
        } else if !accurate {
            self.idle += 1;
        }
        if self.idle >= IDLE_STEPS && self.floor < usual_floor {
            self.floor = usual_floor;
            self.stalled = [0; 2];
            self.idle = 0;
        }
    }

    /// Whether a center stays although its term is as weak as allowed.
    fn stalled(&self) -> bool {
        (0..2).any(|i| self.stalled[i] > STALLED_STEPS && self.weights[i] == self.floor)
    }

    fn info(&self) -> Info {
        let (quality, [rho, delta]) = (&self.quality, self.weights);
        Info {
            iterations: self.iterations,
            primal_objective: quality.primal_objective,
            dual_objective: quality.dual_objective,
            duality_gap: quality.gap.size,
            primal_residual: quality.primal.size,
            dual_residual: quality.dual.size,
            mu: quality.mu,
            rho,
            delta,
        }
    }
}

/// An error that shrinks by less than this in one step has stalled.
const PROGRESS: f64 = 0.95;
/// `ρ |x - ξ|` or `δ |y - λ|` from which the proximal terms are too large to be
/// weakened further, because the center may have no nearby solution.
const FAR_FROM_CENTER: f64 = 0.9;
/// Steps without a new center before the proximal terms may become very weak.
const STALLED_STEPS: usize = 7;
/// Inaccurate steps without progress before very weak proximal terms become stronger.
const IDLE_STEPS: usize = 5;
/// A warm-started solve is stuck when the products `s z` add up to no more than
/// this share of the duality gap allowed.
const STUCK: f64 = 1e-6;
/// Factorizations with increased `ρ` and `δ` before giving up.
const FACTORIZATIONS: usize = 10;

impl Solver {
    /// Checks and prepares a problem. Returns [`Error::TimeLimit`] if
    /// [`Settings::deadline`] passes before that is done.
    pub fn new(problem: &Problem, settings: Settings) -> Result<Self, Error> {
        settings.validate()?;
        let deadline = Deadline(settings.deadline);
        deadline.check()?;
        let scaled = ScaledProblem::new(problem, &settings)?;
        let kkt = KktSystem::new(&scaled, settings.kkt_form, deadline)?;
        deadline.check()?;
        // A clone would not keep the memory reserved for more limits.
        let point = || Point::new(&scaled);
        Ok(Self {
            settings,
            kkt,
            solution: Solution::zeros(scaled.n, scaled.p, scaled.m),
            point: point(),
            center: point(),
            residual: point(),
            rhs: point(),
            step: point(),
            rows: [(); 2].map(|_| vec![0.; scaled.m + scaled.n]),
            state: State::new(&settings, 0),
            problem: scaled,
        })
    }

    /// Replaces the values of the problem. The dimensions and the patterns of `P`,
    /// `A` and `G` must be those of the first problem. Finite limits may become
    /// infinite and the other way around. After an error, the previous problem
    /// remains.
    pub fn update(&mut self, problem: &Problem) -> Result<(), Error> {
        self.problem.update(problem, &self.settings)?;
        self.kkt.update(&self.problem);
        for point in [
            &mut self.point,
            &mut self.center,
            &mut self.residual,
            &mut self.rhs,
            &mut self.step,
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
            self.problem.load(&self.solution, &mut self.point);
        }
        self.run(warm)
    }

    /// Solves the current problem from the solution of a similar one. A close guess
    /// saves iterations. To build a guess, clone an earlier solution and change its
    /// values. Its status and `info` do not matter.
    ///
    /// If the solver gets stuck on the way from the guess, it starts again from the
    /// standard starting point. `max_iter` limits the sum of both attempts, so a
    /// poor guess can take more iterations than [`solve`](Self::solve) and, for
    /// hard problems, reach the limit.
    pub fn solve_from(&mut self, guess: &Solution) -> Result<&Solution, Error> {
        let ScaledProblem { n, p, m, .. } = self.problem;
        guess.check_guess(n, p, m)?;
        self.problem.load(guess, &mut self.point);
        Ok(self.run(true))
    }

    /// Like [`solve_from`](Self::solve_from), but from the variables alone. The
    /// solver estimates the multipliers, which costs as much as the standard
    /// starting point. The guess saves fewer iterations than a whole solution.
    ///
    /// ```
    /// use piqp::{CscMatrix, Problem, Settings, Solver, Status};
    ///
    /// // minimize ½ x² - x subject to x ≤ 3
    /// let problem = Problem::new(CscMatrix::from_rows(&[[1.]]), vec![-1.])
    ///     .bounds(vec![f64::NEG_INFINITY], vec![3.]);
    /// let mut solver = Solver::new(&problem, Settings::default())?;
    /// let solution = solver.solve_from_x(&[0.9])?;
    /// assert_eq!(solution.status, Status::Solved);
    /// assert!((solution.x[0] - 1.).abs() < 1e-7);
    /// # Ok::<(), piqp::Error>(())
    /// ```
    pub fn solve_from_x(&mut self, x: &[f64]) -> Result<&Solution, Error> {
        check_guess("length of x in the guess", x, self.problem.n)?;
        self.problem.load_x(x, &mut self.point);
        self.state = State::new(&self.settings, 0);
        self.estimate_multipliers();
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
        let mut status = Status::NumericalFailure;
        self.state = State::new(&self.settings, 0);
        if warm {
            self.warm_start();
            status = self.iterate(warm);
        }
        if status == Status::NumericalFailure {
            self.state = State::new(&self.settings, self.state.iterations);
            status = if self.cold_start() {
                self.iterate(false)
            } else {
                self.evaluate();
                self.failure()
            };
        }
        self.problem.store(&self.point, &mut self.solution);
        self.solution.status = status;
        self.solution.info = self.state.info();
        &self.solution
    }

    /// Algorithm 1 of the paper, from the starting point in `point`. After a warm
    /// start, being stuck counts as a numerical failure.
    fn iterate(&mut self, warm: bool) -> Status {
        let settings = self.settings;
        self.recenter([true; 2]);
        self.evaluate();
        let mut now = self.state.quality;
        if settings.accepts(&now) {
            return Status::Solved;
        }
        for step in 1..=settings.max_iter - self.state.iterations {
            if self.deadline().passed() {
                return Status::TimeLimit;
            }
            self.state.iterations += 1;
            // Keeps divisions by `z` safe. The place matters: the raised products count
            // in the `μ` before the step, but would hide that a warm start is stuck.
            for z in self.point.z.iter_mut().filter(|z| **z < f64::EPSILON) {
                *z += f64::EPSILON;
            }
            let mu = self.point.mean_product();
            let near = self.near_center();
            if near == [true; 2] && self.state.stalled() {
                // Give up some stability of the factorization.
                self.state.floor = settings.reg_min_stalled;
                self.state.stalled = [0; 2];
            }
            if !self.factorized(|solver| solver.newton_step(mu)) {
                self.state.iterations -= 1;
                return self.failure();
            }
            self.move_point();
            self.evaluate();
            let last = replace(&mut now, self.state.quality);
            if settings.accepts(&now) {
                return Status::Solved;
            }
            let fell = |now: Violation, last: Violation| now.size < PROGRESS * last.size;
            let fell = [fell(now.dual, last.dual), fell(now.primal, last.primal)];
            if let Some(status) = self.prove_unsolvable(fell) {
                return status;
            }
            if warm && self.stuck(&last) && self.state.iterations < settings.max_iter {
                return Status::NumericalFailure;
            }

            let accurate = [now.dual, now.primal].map(|error| settings.accurate(error));
            let weakest = self.state.weights.map(|v| v == settings.reg_min_stalled);
            let progress = [0, 1].map(|i| fell[i] || accurate[i] || weakest[i]);
            let near = near.map(|near| near || step < 5);
            let moved = fell != [false; 2] || now.mu < PROGRESS * mu;
            let accurate_step = self.kkt.is_accurate();
            self.state
                .leave_standstill(moved, accurate_step, settings.reg_min);
            self.state.weaken(progress, near, mu);
            self.recenter(progress);
            if progress != [true; 2] {
                // A solved subproblem calls for a new center even if the errors stall.
                // The steps between centers then tend to a proof of infeasibility.
                self.set_proximal_residual();
                let dual = self.problem.dual_norm(&self.rhs.x);
                let primal = self.problem.primal_norm(&self.rhs.y, &self.rhs.z);
                self.recenter([dual < 0.1 * now.dual.size, primal < 0.1 * now.primal.size]);
            }
        }
        Status::MaxIterations
    }

    /// Tests whether the way from the center proves that there is no solution. If
    /// so, the proof replaces the multipliers or the variables.
    ///
    /// Iterates also move far while they converge, so the error that such a problem
    /// cannot reduce must have stalled.
    fn prove_unsolvable(&mut self, [dual_fell, primal_fell]: [bool; 2]) -> Option<Status> {
        if dual_fell && primal_fell {
            return None;
        }
        let settings = &self.settings;
        let tolerance = [settings.eps_primal_infeasible, settings.eps_dual_infeasible];
        let (problem, point) = (&self.problem, &mut self.point);
        let (direction, proof, rows) = (&mut self.step, &mut self.rhs, &mut self.rows[0]);
        direction.set_difference(point, &self.center);
        if !primal_fell && problem.proves_infeasible(direction, &point.x, tolerance[0], proof, rows)
        {
            point.y.copy_from_slice(&proof.y);
            point.z.copy_from_slice(&proof.z);
            return Some(Status::PrimalInfeasible);
        }
        if !dual_fell && problem.proves_unbounded(&direction.x, tolerance[1], proof, rows) {
            point.x.copy_from_slice(&proof.x);
            return Some(Status::DualInfeasible);
        }
        None
    }

    /// Whether all products `s z` are negligible, and yet the duality gap is not and
    /// falls slowly. Further steps then hardly move the pairs.
    fn stuck(&self, last: &Quality) -> bool {
        let now = &self.state.quality;
        let allowed = self.settings.allowed_gap(now);
        // Without active limits, the sum is zero.
        let products = self.problem.products(&self.point);
        products > 0. && products < STUCK * allowed && now.gap.size > 0.5 * last.gap.size
    }

    fn deadline(&self) -> Deadline {
        Deadline(self.settings.deadline)
    }

    /// Why there was no [step](Self::factorized).
    fn failure(&self) -> Status {
        if self.deadline().passed() {
            Status::TimeLimit
        } else {
            Status::NumericalFailure
        }
    }

    /// Factorizes at the current point and runs `solve`. If either fails, starts
    /// to refine linear solves, and then strengthens the proximal terms. Gives up when
    /// the deadline passes, which also ends a factorization.
    fn factorized(&mut self, solve: impl Fn(&mut Self) -> bool) -> bool {
        for _ in 0..FACTORIZATIONS {
            let (weights, refine) = (self.state.weights, self.state.refine);
            let deadline = self.deadline();
            let factorized =
                self.kkt
                    .factorize(&self.problem, &self.point, weights, refine, deadline);
            if factorized && solve(self) {
                return true;
            }
            if deadline.passed() {
                return false;
            }
            if refine {
                self.state.weights = weights.map(|weight| 100. * weight);
                self.state.floor = (10. * self.state.floor).min(self.settings.eps_abs);
            }
            self.state.refine = true;
        }
        false
    }

    /// Mehrotra's predictor and corrector: a first step towards `s z = 0` shows how
    /// much the products can shrink and what a linear step leaves of them.
    fn newton_step(&mut self, mu: f64) -> bool {
        self.set_proximal_residual();
        let Self {
            problem,
            kkt,
            point: Point { s, z, .. },
            rhs,
            step,
            ..
        } = self;
        for (r, (s, z)) in zip(&mut rhs.s, zip(&*s, &*z)) {
            *r = -s * z;
        }
        // An inaccurate first step does not matter, because only the second is taken.
        let last = s.is_empty();
        if !kkt.solve(problem, rhs, last, step) {
            return false;
        }
        if last {
            return true;
        }
        let (ds, dz, tau) = (&step.s, &step.z, self.settings.tau);
        let (a, b) = (longest_step(s, ds, tau), longest_step(z, dz, tau));
        // The mean of `(s + a Δs) (z + b Δz)`
        let products = mu * s.len() as f64 + a * dot(ds, z) + b * dot(s, dz) + a * b * dot(ds, dz);
        let sigma = (products / s.len() as f64 / mu).clamp(0., 1.).powi(3);
        for (r, (ds, dz)) in zip(&mut rhs.s, zip(ds, dz)) {
            *r += sigma * mu - ds * dz;
        }
        kkt.solve(problem, rhs, true, step)
    }

    /// `rhs = residual` plus the forces `-ρ (x - ξ)`, `δ (y - λ)` and `δ (z - ν)`.
    fn set_proximal_residual(&mut self) {
        let ([rho, delta], [x, multipliers]) = (self.state.weights, self.state.centered);
        let (out, r, v, center) = (&mut self.rhs, &self.residual, &self.point, &self.center);
        let blocks = [
            (&mut out.x, &r.x, -rho, &v.x, &center.x, x),
            (&mut out.y, &r.y, delta, &v.y, &center.y, multipliers),
            (&mut out.z, &r.z, delta, &v.z, &center.z, multipliers),
        ];
        for (out, r, weight, v, center, centered) in blocks {
            if centered {
                out.copy_from_slice(r);
                continue;
            }
            for (out, (r, (v, center))) in zip(out, zip(r, zip(v, center))) {
                *out = r + weight * (v - center);
            }
        }
    }

    /// Takes the step, with one length for `(x, s)` and one for `(y, z)`.
    fn move_point(&mut self) {
        let (point, step, tau) = (&mut self.point, &self.step, self.settings.tau);
        let primal = longest_step(&point.s, &step.s, tau);
        let dual = longest_step(&point.z, &step.z, tau);
        self.state.centered = [false; 2];
        let blocks = [
            (&mut point.x, &step.x, primal),
            (&mut point.s, &step.s, primal),
            (&mut point.y, &step.y, dual),
            (&mut point.z, &step.z, dual),
        ];
        for (v, step, length) in blocks {
            for (v, dv) in zip(v, step) {
                *v += length * dv;
            }
        }
    }

    /// Updates the residual and the quality of the current point.
    fn evaluate(&mut self) {
        let (point, residual) = (&self.point, &mut self.residual);
        let (forces, rows) = (&mut self.step.x, &mut self.rows);
        self.state.quality = self.problem.evaluate(point, residual, forces, rows);
    }

    /// Moves the center of the variables or of the multipliers to the iterate.
    fn recenter(&mut self, which: [bool; 2]) {
        let (point, center) = (&self.point, &mut self.center);
        if which[0] {
            center.x.copy_from_slice(&point.x);
        }
        if which[1] {
            center.y.copy_from_slice(&point.y);
            center.z.copy_from_slice(&point.z);
        }
        for (centered, moved) in zip(&mut self.state.centered, which) {
            *centered |= moved;
        }
    }

    /// Whether `ρ |x - ξ|` and `δ |(y - λ, z - ν)|` are small.
    fn near_center(&mut self) -> [bool; 2] {
        if self.state.centered == [true; 2] {
            return [true; 2];
        }
        let ([rho, delta], way) = (self.state.weights, &mut self.rhs);
        way.set_difference(&self.point, &self.center);
        let x = self.problem.x_norm(&way.x);
        let y = self.problem.multiplier_norm(&way.y, &way.z);
        [rho * x < FAR_FROM_CENTER, delta * y < FAR_FROM_CENTER]
    }
}
