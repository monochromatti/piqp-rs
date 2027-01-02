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

use crate::kkt::{KktSystem, Shift, SolveCheck};
use crate::ldlt::FactorError;
use crate::scaled::{
    Point, ProblemChange, Quality, RowBuffers, ScaledProblem, Stationarity, Violation,
};
use crate::settings::ValidatedSettings;
use crate::solution::check_guess;
use crate::vector::{dot, longest_step};
use crate::{Error, Info, Problem, Settings, Solution, Status};
use std::iter::zip;
use std::mem::replace;

impl From<FactorError> for Status {
    fn from(error: FactorError) -> Self {
        match error {
            FactorError::Singular => Self::NumericalFailure,
            FactorError::TimeLimit => Self::TimeLimit,
        }
    }
}

/// Whether a solve starts from the standard starting point or a guess.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Start {
    Cold,
    Warm,
}

enum Guess {
    Supplied,
    PreviousSolution,
}

/// A boolean paired between the two proximal terms: `dual` for the variables (`ρ`,
/// delaying the dual equation) and `primal` for the multipliers (`δ`, delaying
/// the primal equations).
#[derive(Clone, Copy, PartialEq, Eq)]
struct DualPrimal {
    dual: bool,
    primal: bool,
}

impl DualPrimal {
    fn new(dual: bool, primal: bool) -> Self {
        Self { dual, primal }
    }
    fn both(v: bool) -> Self {
        Self { dual: v, primal: v }
    }
}

/// State of one proximal term (`ρ` for variables or `δ` for multipliers).
#[derive(Clone, Copy)]
struct Proximal {
    weight: f64,
    centered: bool,
    stalled: usize,
}

impl Proximal {
    fn new(weight: f64) -> Self {
        Self {
            weight,
            centered: false,
            stalled: 0,
        }
    }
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
    settings: ValidatedSettings,
    problem: ScaledProblem,
    kkt: KktSystem,
    solution: Solution,
    stationarity: Stationarity,

    /// The iterate `(x, y, z, s)`.
    point: Point,
    /// The proximal center `(ξ, λ, ν)`.
    center: Point<()>,
    /// `(-gradient, b - A x, h - H x - s)`, without proximal terms.
    residual: Point<()>,
    /// The Newton equations and their solution. Work space between the steps.
    rhs: Point,
    step: Point,
    /// Values for each row of `G` and each variable. Work space.
    rows: RowBuffers,
    state: State,
    /// Length of the last successful Newton iteration sequence. A prediction
    /// that solves the problem preserves this estimate of the work it saved.
    previous_steps: usize,
}

/// The numbers that change during a solve.
#[derive(Clone, Copy)]
struct State {
    iterations: usize,
    /// Proximal terms for the variables (`ρ`) and the multipliers (`δ`).
    dual: Proximal,
    primal: Proximal,
    /// Smallest `ρ` and `δ` at present.
    floor: f64,
    /// Whether linear solves are refined.
    refine: bool,
    /// Inaccurate steps since the last one that reduced an error or `μ`.
    idle: usize,
    quality: Quality,
}

impl State {
    fn new(settings: &ValidatedSettings, iterations: usize) -> Self {
        Self {
            iterations,
            dual: Proximal::new(settings.rho_init),
            primal: Proximal::new(settings.delta_init),
            floor: settings.reg_min,
            refine: settings.always_refine,
            idle: 0,
            quality: Quality::default(),
        }
    }

    fn shift(&self) -> Shift {
        if self.refine {
            Shift::Small
        } else {
            Shift::None
        }
    }

    /// Updates the penalties, Algorithm 2: weakens the terms in step with `μ`, by less
    /// if their equation makes no progress, and not at all if that would move the
    /// iterate far from the center.
    fn weaken(&mut self, progress: DualPrimal, near: DualPrimal, mu_before: f64) {
        // Without limits, `μ` is zero.
        let decrease = if mu_before > 0. {
            ((mu_before - self.quality.mu) / mu_before).max(0.)
        } else {
            0.9
        };
        for (term, progress, near) in [
            (&mut self.dual, progress.dual, near.dual),
            (&mut self.primal, progress.primal, near.primal),
        ] {
            let share = if progress {
                1.
            } else if near {
                0.666
            } else {
                0.
            };
            term.weight = ((1. - share * decrease) * term.weight).max(self.floor);
            term.stalled += usize::from(!progress);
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
            self.dual.stalled = 0;
            self.primal.stalled = 0;
            self.idle = 0;
        }
    }

    /// Whether a center stays although its term is as weak as allowed.
    fn stalled(&self) -> bool {
        [self.dual, self.primal]
            .iter()
            .any(|p| p.stalled > STALLED_STEPS && p.weight == self.floor)
    }

    fn info(&self) -> Info {
        let q = &self.quality;
        Info {
            iterations: self.iterations,
            primal_objective: q.primal_objective,
            dual_objective: q.dual_objective,
            duality_gap: q.gap.size,
            primal_residual: q.primal.size,
            dual_residual: q.dual.size,
            mu: q.mu,
            rho: self.dual.weight,
            delta: self.primal.weight,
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
        let settings = settings.validate()?;
        let deadline = settings.deadline();
        deadline.check()?;
        let scaled = ScaledProblem::new(problem, &settings)?;
        let kkt = KktSystem::new(
            &scaled,
            settings.kkt_form,
            settings.setup_memory_limit,
            deadline,
        )?;
        deadline.check()?;
        // A clone would not keep the memory reserved for more limits.
        let point = || Point::new(&scaled);
        let pd = || Point::without_slacks(&scaled);
        let rows = scaled.m + scaled.n;
        Ok(Self {
            settings,
            kkt,
            solution: Solution::zeros(scaled.n, scaled.p, scaled.m),
            stationarity: Stationarity::new(&scaled),
            point: point(),
            center: pd(),
            residual: pd(),
            rhs: point(),
            step: point(),
            rows: RowBuffers {
                net: vec![0.; rows],
                values: vec![0.; rows],
            },
            state: State::new(&settings, 0),
            previous_steps: 1,
            problem: scaled,
        })
    }

    /// Replaces the values of the problem. The dimensions and the patterns of `P`,
    /// `A` and `G` must be those of the first problem. Finite limits may become
    /// infinite and the other way around. After an error, the previous problem
    /// remains.
    pub fn update(&mut self, problem: &Problem) -> Result<(), Error> {
        match self.problem.update(problem, &self.settings)? {
            ProblemChange::VectorsOnly => return Ok(()),
            ProblemChange::LimitLayout => self.kkt.invalidate_factors(),
            ProblemChange::Matrices => self.kkt.update_matrices(&self.problem),
        }
        self.previous_steps = 1;
        self.point.resize(&self.problem);
        self.center.resize(&self.problem);
        self.residual.resize(&self.problem);
        self.rhs.resize(&self.problem);
        self.step.resize(&self.problem);
        Ok(())
    }

    /// The settings in use.
    pub fn settings(&self) -> &Settings {
        &self.settings
    }

    /// Changes the settings of later solves. The scaling follows at the next
    /// [`update`](Self::update). `kkt_form` and `setup_memory_limit` cannot change,
    /// because they apply to construction of the linear systems.
    pub fn set_settings(&mut self, settings: Settings) -> Result<(), Error> {
        let settings = settings.validate()?;
        if settings.kkt_form != self.settings.kkt_form {
            return Err(Error::Setting("kkt_form", "is fixed at construction"));
        }
        if settings.setup_memory_limit != self.settings.setup_memory_limit {
            return Err(Error::Setting(
                "setup_memory_limit",
                "is fixed at construction",
            ));
        }
        self.settings = settings;
        Ok(())
    }

    /// Solves the current problem from the standard starting point. With
    /// [`Settings::warm_start`], starts from the last solution instead, if there is
    /// one. If the scaled matrices and which bounds are finite stay the same,
    /// the previous factors can predict a solution even when bound values change.
    /// Prediction passes use linear solves but do not count as Newton steps in
    /// [`Info::iterations`] or [`Settings::max_iter`].
    pub fn solve(&mut self) -> &Solution {
        let previous = self.settings.warm_start && self.solution.status == Status::Solved;
        self.run(previous.then_some(Guess::PreviousSolution))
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
        Ok(self.run(Some(Guess::Supplied)))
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
        Ok(self.run(Some(Guess::Supplied)))
    }

    /// The result of the last solve.
    pub fn solution(&self) -> &Solution {
        &self.solution
    }

    /// Solves from the previous solution or a supplied guess. Without a guess, or if
    /// that attempt fails or gets stuck, solves from the standard starting point.
    ///
    /// The second attempt is needed because `s` and `z` of a pair can both be close
    /// to zero near a guess. If the new solution needs one of them, it may be unable
    /// to grow again. The cold start keeps all pairs away from zero for longer.
    fn run(&mut self, guess: Option<Guess>) -> &Solution {
        self.state = State::new(&self.settings, 0);
        let warm_status = guess.and_then(|guess| self.warm_attempt(guess));
        let status = warm_status.unwrap_or_else(|| {
            self.state = State::new(&self.settings, self.state.iterations);
            match self.cold_start() {
                Ok(()) => self
                    .iterate(Start::Cold)
                    .unwrap_or(Status::NumericalFailure),
                Err(error) => {
                    self.evaluate();
                    error.into()
                }
            }
        });
        self.problem.store(&self.point, &mut self.solution);
        self.solution.status = status;
        self.solution.info = self.state.info();
        &self.solution
    }

    /// Algorithm 1 of the paper, from the starting point in `point`. Returns `None`
    /// when a warm start fails numerically or gets stuck and should retry cold.
    fn iterate(&mut self, start: Start) -> Option<Status> {
        let settings = self.settings;
        self.recenter(DualPrimal::both(true));
        self.evaluate();
        let mut now = self.state.quality;
        if self.current_point_is_solved() {
            return Some(Status::Solved);
        }
        for step in 1..=settings.max_iter - self.state.iterations {
            if settings.deadline().passed() {
                return Some(Status::TimeLimit);
            }
            self.state.iterations += 1;
            // Keeps divisions by `z` safe. The place matters: the raised products count
            // in the `μ` before the step, but would hide that a warm start is stuck.
            for z in self.point.z.iter_mut().filter(|z| **z < f64::EPSILON) {
                *z += f64::EPSILON;
            }
            let mu = self.point.mean_product();
            let near = self.near_center();
            if near == DualPrimal::both(true) && self.state.stalled() {
                // Give up some stability of the factorization.
                self.state.floor = settings.reg_min_stalled;
                self.state.dual.stalled = 0;
                self.state.primal.stalled = 0;
            }
            if let Err(error) = self.retry_factorized(|solver| solver.newton_step(mu)) {
                self.state.iterations -= 1;
                return match (start, error) {
                    (Start::Warm, FactorError::Singular) => None,
                    (_, error) => Some(error.into()),
                };
            }
            self.move_point();
            self.evaluate();
            let last = replace(&mut now, self.state.quality);
            if self.current_point_is_solved() {
                self.previous_steps = step;
                return Some(Status::Solved);
            }
            let fell = |now: Violation, last: Violation| now.size < PROGRESS * last.size;
            let fell = DualPrimal::new(fell(now.dual, last.dual), fell(now.primal, last.primal));
            if let Some(status) = self.prove_unsolvable(fell) {
                return Some(status);
            }
            if start == Start::Warm
                && self.stuck(&last)
                && self.state.iterations < settings.max_iter
            {
                return None;
            }

            let progress = DualPrimal::new(
                fell.dual
                    || settings.accurate(now.dual)
                    || self.state.dual.weight == settings.reg_min_stalled,
                fell.primal
                    || settings.accurate(now.primal)
                    || self.state.primal.weight == settings.reg_min_stalled,
            );
            let near = DualPrimal::new(near.dual || step < 5, near.primal || step < 5);
            let moved = fell.dual || fell.primal || now.mu < PROGRESS * mu;
            self.state
                .leave_standstill(moved, self.kkt.is_accurate(), settings.reg_min);
            self.state.weaken(progress, near, mu);
            self.recenter(progress);
            if progress != DualPrimal::both(true) {
                // A solved subproblem calls for a new center even if the errors stall.
                // The steps between centers then tend to a proof of infeasibility.
                self.set_proximal_residual();
                let dual = self.problem.dual_norm(&self.rhs.x);
                let primal = self.problem.primal_norm(&self.rhs.y, &self.rhs.z);
                self.recenter(DualPrimal::new(
                    dual < 0.1 * now.dual.size,
                    primal < 0.1 * now.primal.size,
                ));
            }
        }
        Some(Status::MaxIterations)
    }

    /// Tests whether the way from the center proves that there is no solution. If
    /// so, the proof replaces the multipliers or the variables.
    ///
    /// Iterates also move far while they converge, so the error that such a problem
    /// cannot reduce must have stalled.
    fn prove_unsolvable(&mut self, fell: DualPrimal) -> Option<Status> {
        if fell.dual && fell.primal {
            return None;
        }
        let s = &self.settings;
        let (problem, point) = (&self.problem, &mut self.point);
        let (dir, proof, rows) = (&mut self.step, &mut self.rhs, &mut self.rows.net);
        dir.set_difference(point, &self.center);
        if !fell.primal
            && problem.proves_infeasible(dir, &point.x, s.eps_primal_infeasible, proof, rows)
        {
            point.y.copy_from_slice(&proof.y);
            point.z.copy_from_slice(&proof.z);
            return Some(Status::PrimalInfeasible);
        }
        if !fell.dual && problem.proves_unbounded(&dir.x, s.eps_dual_infeasible, proof, rows) {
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

    /// Runs `attempt`, which factorizes and solves at the current point. If either
    /// fails, starts to refine linear solves, and then strengthens the proximal
    /// terms. Gives up when the deadline passes, which also ends a factorization.
    pub(super) fn retry_factorized(
        &mut self,
        mut attempt: impl FnMut(&mut Self) -> Result<bool, FactorError>,
    ) -> Result<(), FactorError> {
        for _ in 0..FACTORIZATIONS {
            match attempt(self) {
                Ok(true) => return Ok(()),
                Err(FactorError::TimeLimit) => return Err(FactorError::TimeLimit),
                Ok(false) | Err(FactorError::Singular) => {}
            }
            if self.settings.deadline().passed() {
                return Err(FactorError::TimeLimit);
            }
            if self.state.refine {
                self.state.dual.weight *= 100.;
                self.state.primal.weight *= 100.;
                self.state.floor = (10. * self.state.floor).min(self.settings.eps_abs);
            }
            self.state.refine = true;
        }
        Err(FactorError::Singular)
    }

    /// Mehrotra's predictor and corrector: a first step towards `s z = 0` shows how
    /// much the products can shrink and what a linear step leaves of them.
    fn newton_step(&mut self, mu: f64) -> Result<bool, FactorError> {
        self.set_proximal_residual();
        let Self {
            settings,
            problem,
            kkt,
            point,
            rhs,
            step,
            state,
            ..
        } = self;
        let mut factored = kkt.factorize(
            problem,
            point,
            state.dual.weight,
            state.primal.weight,
            state.shift(),
            settings.deadline(),
        )?;
        let (s, z) = (&point.s, &point.z);
        for (r, (s, z)) in zip(&mut rhs.s, zip(s, z)) {
            *r = -s * z;
        }
        // An inaccurate first step does not matter, because only the second is taken.
        let check = if s.is_empty() {
            SolveCheck::Checked
        } else {
            SolveCheck::Unchecked
        };
        if !factored.solve(problem, rhs, check, step) {
            return Ok(false);
        }
        if s.is_empty() {
            return Ok(true);
        }
        let (ds, dz, tau) = (&step.s, &step.z, settings.tau);
        let (a, b) = (longest_step(s, ds, tau), longest_step(z, dz, tau));
        // The mean of `(s + a Δs) (z + b Δz)`
        let products = mu * s.len() as f64 + a * dot(ds, z) + b * dot(s, dz) + a * b * dot(ds, dz);
        let sigma = (products / s.len() as f64 / mu).clamp(0., 1.).powi(3);
        for (r, (ds, dz)) in zip(&mut rhs.s, zip(ds, dz)) {
            *r += sigma * mu - ds * dz;
        }
        Ok(factored.solve(problem, rhs, SolveCheck::Checked, step))
    }

    /// `rhs = residual` plus the forces `-ρ (x - ξ)`, `δ (y - λ)` and `δ (z - ν)`.
    fn set_proximal_residual(&mut self) {
        let (d, p) = (self.state.dual, self.state.primal);
        let (out, r, v, c) = (&mut self.rhs, &self.residual, &self.point, &self.center);
        let blocks = [
            (&mut out.x, &r.x, -d.weight, &v.x, &c.x, d.centered),
            (&mut out.y, &r.y, p.weight, &v.y, &c.y, p.centered),
            (&mut out.z, &r.z, p.weight, &v.z, &c.z, p.centered),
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
        self.state.dual.centered = false;
        self.state.primal.centered = false;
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

    /// All successful exits check the returned stationarity in caller units.
    fn current_point_is_solved(&mut self) -> bool {
        self.settings
            .meets_primal_and_gap_tolerances(&self.state.quality)
            && self
                .stationarity
                .certifies(&self.problem, &self.point, &self.settings)
    }

    /// Updates the residual and the quality of the current point.
    fn evaluate(&mut self) {
        let (point, residual) = (&self.point, &mut self.residual);
        let (forces, rows) = (&mut self.step.x, &mut self.rows);
        self.state.quality = self.problem.evaluate(
            point,
            residual,
            forces,
            rows,
            &mut self.stationarity,
            &self.settings,
        );
    }

    /// Moves the center of the variables or of the multipliers to the iterate.
    fn recenter(&mut self, which: DualPrimal) {
        let (point, center) = (&self.point, &mut self.center);
        if which.dual {
            center.x.copy_from_slice(&point.x);
        }
        if which.primal {
            center.y.copy_from_slice(&point.y);
            center.z.copy_from_slice(&point.z);
        }
        self.state.dual.centered |= which.dual;
        self.state.primal.centered |= which.primal;
    }

    /// Whether `ρ |x - ξ|` and `δ |(y - λ, z - ν)|` are small.
    fn near_center(&mut self) -> DualPrimal {
        if self.state.dual.centered && self.state.primal.centered {
            return DualPrimal::both(true);
        }
        let way = &mut self.rhs;
        way.set_difference(&self.point, &self.center);
        let x = self.problem.x_norm(&way.x);
        let y = self.problem.multiplier_norm(&way.y, &way.z);
        DualPrimal::new(
            self.state.dual.weight * x < FAR_FROM_CENTER,
            self.state.primal.weight * y < FAR_FROM_CENTER,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CscMatrix;

    #[test]
    fn corrected_gradient_drives_the_scaled_newton_equation() {
        // One equilibration pass makes D = E = 1/2. The middle multiplier
        // contributes 2 to the original gradient, hence -1 to the scaled RHS.
        let problem = Problem::new(CscMatrix::from_rows(&[[0.]]), vec![0.])
            .equalities(CscMatrix::from_rows(&[[4.]; 3]), vec![0.; 3]);
        let settings = Settings {
            scaling_iter: 1,
            ..Settings::default()
        };
        let mut solver = Solver::new(&problem, settings).unwrap();
        let big = 2_f64.powi(54);
        solver.point.y.copy_from_slice(&[big, 1., -big]);
        solver.evaluate();
        assert_eq!(solver.state.quality.dual.size, 2.);
        assert_eq!(solver.residual.x, [-1.]);
    }
}
