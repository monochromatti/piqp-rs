//! Accuracy and tuning of the solver.

use crate::scaled::{Quality, Violation};
use crate::{Error, KktForm};
use std::time::Instant;

/// Accuracy, limits and tuning of a [`Solver`](crate::Solver).
///
/// The defaults ask for high accuracy and suit most problems.
///
/// ```
/// let settings = piqp::Settings { eps_abs: 1e-6, ..Default::default() };
/// ```
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Error allowed in each constraint and in each component of the gradient,
    /// in the units of the problem.
    pub eps_abs: f64,
    /// Error allowed in addition, relative to the largest term of the constraint
    /// or gradient equations.
    pub eps_rel: f64,
    /// Whether to require a small duality gap as well. Without it, the
    /// objective can be inaccurate on badly scaled problems.
    pub check_duality_gap: bool,
    /// Difference allowed between the primal and dual objectives.
    pub eps_gap_abs: f64,
    /// Difference allowed in addition, relative to the largest term of the
    /// objectives.
    pub eps_gap_rel: f64,
    /// Error allowed in a proof that no point satisfies the constraints, relative
    /// to its largest multiplier.
    pub eps_primal_infeasible: f64,
    /// Error allowed in the direction of an endless descent, relative to its
    /// largest component.
    pub eps_dual_infeasible: f64,
    /// Newton steps before giving up.
    pub max_iter: usize,
    /// When to give up. [`Solver::new`](crate::Solver::new) then returns
    /// [`Error::TimeLimit`], and a solve ends with
    /// [`Status::TimeLimit`](crate::Status::TimeLimit).
    ///
    /// The solver looks at the clock between the stages of the setup, before each
    /// Newton step and often within long factorizations. An
    /// [update](crate::Solver::update) is not interrupted.
    pub deadline: Option<Instant>,
    /// Whether [`Solver::solve`](crate::Solver::solve) starts from the last solution.
    /// This saves iterations when a problem differs little from the previous one.
    pub warm_start: bool,
    /// Which multipliers are eliminated from the linear systems.
    pub kkt_form: KktForm,
    /// Maximum estimated memory, in bytes, for KKT pattern assembly.
    ///
    /// All KKT forms are checked after problem scaling and before expanding any row pairs.
    /// The conservative estimate covers pattern assembly, factor-entry maps and cached
    /// products. It excludes scaling, ordering and factorization storage.
    /// `None` disables this check.
    pub setup_memory_limit: Option<usize>,
    /// Passes of Ruiz equilibration. Zero solves the problem unscaled.
    pub scaling_iter: usize,
    /// Whether equilibration also scales the objective.
    pub scale_cost: bool,
    /// First weight `ρ` of the proximal term in the variables.
    pub rho_init: f64,
    /// First weight `δ` of the proximal term in the multipliers.
    pub delta_init: f64,
    /// Smallest `ρ` and `δ` in normal progress.
    pub reg_min: f64,
    /// Smallest `ρ` and `δ` after progress has stalled.
    pub reg_min_stalled: f64,
    /// Share of the distance to the nearest limit `s = 0` or `z = 0` that a step
    /// may cover.
    pub tau: f64,
    /// Whether to refine every linear solve. Otherwise refinement starts after
    /// the first failed factorization.
    pub always_refine: bool,
}

/// The end of [`Settings::deadline`], if there is one.
#[derive(Clone, Copy)]
pub(crate) struct Deadline(pub Option<Instant>);

impl Deadline {
    /// Does not look at the clock without a deadline.
    #[inline]
    pub fn passed(self) -> bool {
        self.0.is_some_and(|end| Instant::now() >= end)
    }

    pub fn check(self) -> Result<(), Error> {
        if self.passed() {
            Err(Error::TimeLimit)
        } else {
            Ok(())
        }
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            eps_abs: 1e-8,
            eps_rel: 1e-9,
            check_duality_gap: true,
            eps_gap_abs: 1e-8,
            eps_gap_rel: 1e-9,
            eps_primal_infeasible: 1e-4,
            eps_dual_infeasible: 1e-4,
            max_iter: 250,
            deadline: None,
            warm_start: false,
            kkt_form: KktForm::Full,
            setup_memory_limit: None,
            scaling_iter: 10,
            scale_cost: false,
            rho_init: 1e-6,
            delta_init: 1e-4,
            reg_min: 1e-10,
            reg_min_stalled: 1e-13,
            tau: 0.99,
            always_refine: false,
        }
    }
}

/// Settings whose values have been checked.
#[derive(Clone, Copy, Debug)]
#[repr(transparent)]
pub(crate) struct ValidatedSettings(Settings);

impl std::ops::Deref for ValidatedSettings {
    type Target = Settings;
    fn deref(&self) -> &Settings {
        &self.0
    }
}

impl ValidatedSettings {
    /// Largest error in units of the corresponding stopping tolerance.
    pub fn error_ratio(&self, q: &Quality) -> f64 {
        let scaled = |v: Violation| v.size / self.allowed(v);
        let gap = if self.check_duality_gap {
            q.gap.size / self.allowed_gap(q)
        } else {
            0.
        };
        crate::vector::largest(&[scaled(q.primal), scaled(q.dual), gap])
    }

    /// Whether the diagnostics are finite and the primal and gap tests pass.
    pub fn meets_primal_and_gap_tolerances(&self, quality: &Quality) -> bool {
        // Scaling finite inputs can overflow. In particular, infinity <= infinity
        // must never count as satisfying a relative tolerance.
        quality.mu.is_finite()
            && quality.primal_objective.is_finite()
            && quality.dual_objective.is_finite()
            && quality.gap.size.is_finite()
            && quality.gap.terms.is_finite()
            && self.accurate(quality.primal)
            && quality.dual.size.is_finite()
            && quality.dual.terms.is_finite()
            && (!self.check_duality_gap || quality.gap.size <= self.allowed_gap(quality))
    }
    pub fn accurate(&self, error: Violation) -> bool {
        error.size.is_finite() && error.terms.is_finite() && error.size <= self.allowed(error)
    }
    pub fn allowed(&self, error: Violation) -> f64 {
        self.eps_abs + self.eps_rel * error.terms
    }
    pub fn allowed_gap(&self, quality: &Quality) -> f64 {
        self.eps_gap_abs + self.eps_gap_rel * quality.gap.terms
    }
    pub fn deadline(&self) -> Deadline {
        Deadline(self.deadline)
    }
}

impl Settings {
    pub(crate) fn validate(self) -> Result<ValidatedSettings, Error> {
        let positive = [
            ("eps_abs", self.eps_abs),
            ("eps_gap_abs", self.eps_gap_abs),
            ("eps_primal_infeasible", self.eps_primal_infeasible),
            ("eps_dual_infeasible", self.eps_dual_infeasible),
            ("rho_init", self.rho_init),
            ("delta_init", self.delta_init),
            ("reg_min", self.reg_min),
            ("reg_min_stalled", self.reg_min_stalled),
            ("tau", self.tau),
        ];
        if let Some((name, _)) = positive.iter().find(|(_, v)| !(*v > 0. && v.is_finite())) {
            return Err(Error::Setting(name, "must be positive and finite"));
        }
        for (name, v) in [("eps_rel", self.eps_rel), ("eps_gap_rel", self.eps_gap_rel)] {
            if !(v >= 0. && v.is_finite()) {
                return Err(Error::Setting(name, "must be finite and not negative"));
            }
        }
        if self.tau >= 1. {
            return Err(Error::Setting("tau", "must be less than one"));
        }
        Ok(ValidatedSettings(self))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prediction_uses_the_enabled_stopping_tolerances() {
        let settings = Settings {
            eps_abs: 1.,
            eps_rel: 0.5,
            eps_gap_abs: 2.,
            eps_gap_rel: 0.5,
            ..Settings::default()
        };
        let q = Quality {
            primal: Violation {
                size: 4.,
                terms: 2.,
            },
            dual: Violation {
                size: 9.,
                terms: 4.,
            },
            gap: Violation {
                size: 20.,
                terms: 6.,
            },
            ..Quality::default()
        };
        assert_eq!(settings.validate().unwrap().error_ratio(&q), 4.);
        let no_gap = Settings {
            check_duality_gap: false,
            ..settings
        }
        .validate()
        .unwrap();
        assert_eq!(no_gap.error_ratio(&q), 3.);
        let q = Quality {
            dual: Violation::default(),
            ..q
        };
        assert_eq!(no_gap.error_ratio(&q), 2.);
    }
}
