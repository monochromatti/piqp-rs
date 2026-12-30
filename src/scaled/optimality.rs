//! The conditions of a solution, and the proofs that there is none.

use super::{LimitTarget, Point, RowBuffers, ScaledProblem, Stationarity, ValidatedSettings};
use crate::vector::{dot, largest};
use std::iter::zip;

/// How much an equation is violated.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Violation {
    pub size: f64,
    /// The largest term of the equation, to which relative errors refer.
    pub terms: f64,
}

/// How close a point is to a solution, in the units of the caller.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Quality {
    pub primal_objective: f64,
    pub dual_objective: f64,
    /// Of `P x + c + Aᵀ y + Hᵀ z = 0`.
    pub dual: Violation,
    /// Of `A x = b` and `H x + s = h`.
    pub primal: Violation,
    /// Of `xᵀ P x + cᵀ x + bᵀ y + hᵀ z = 0`, the difference of the objectives.
    pub gap: Violation,
    /// [`Point::mean_product`], in scaled units.
    pub mu: f64,
}

/// How much farther out than the iterate a proof of infeasibility must reach.
const PROOF_MARGIN: f64 = 10.;

impl ScaledProblem {
    /// Sets `r_x = -(P x + c)` and `r_y = b - A x`, the residuals without multipliers.
    pub fn evaluate_x<S>(&self, x: &[f64], r: &mut Point<S>) {
        r.x.copy_from_slice(&self.c);
        self.hessian.add_symmetric_mul(1., x, &mut r.x);
        r.x.iter_mut().for_each(|r| *r = -*r);
        r.y.copy_from_slice(&self.b);
        self.at.add_transpose_mul(-1., x, &mut r.y);
    }

    /// Sets `r = (-gradient, b - A x, h - H x - s)`. Overwrites `forces`, which is as
    /// long as `x`, and `rows`.
    pub fn evaluate(
        &self,
        v: &Point,
        r: &mut Point<()>,
        forces: &mut [f64],
        rows: &mut RowBuffers,
        stationarity: &mut Stationarity,
        settings: &ValidatedSettings,
    ) -> Quality {
        r.x.fill(0.);
        self.hessian.add_symmetric_mul(1., &v.x, &mut r.x);
        let curvature = dot(&v.x, &r.x);

        // Both products with a matrix take one pass over its entries.
        self.set_row_forces(&v.z, &mut rows.net);
        let (net, net_variables) = rows.net.split_at(self.m);
        let (g_x, values_variables) = rows.values.split_at_mut(self.m);
        for (out, (beta, net)) in zip(&mut *forces, zip(&self.beta, net_variables)) {
            *out = beta * net;
        }
        self.at.mul_both(&v.y, forces, &v.x, &mut r.y);
        self.gt.mul_both(net, forces, &v.x, g_x);
        self.set_variable_values(&v.x, values_variables);
        for (r, value) in zip(&mut r.z, self.limit_values(&rows.values)) {
            *r = value;
        }

        let dual_terms = [self.dual_norm(&r.x), self.size_c, self.dual_norm(forces)];
        let primal_terms = [
            self.primal_norm(&r.y, &r.z),
            self.size_bh,
            self.slack_norm(&v.s),
        ];
        for (r, (c, force)) in zip(&mut r.x, zip(&self.c, &*forces)) {
            *r = -(*r + c + force);
        }
        for (r, b) in zip(&mut r.y, &self.b) {
            *r = b - *r;
        }
        for (r, (h, s)) in zip(&mut r.z, zip(&self.h, &v.s)) {
            *r = h - *r - s;
        }

        let linear = dot(&self.c, &v.x);
        let forces = [dot(&self.b, &v.y), dot(&self.h, &v.z)];
        let terms = [curvature, linear, forces[0], forces[1]].map(|v| v / self.gamma);
        let primal_objective = terms[0] / 2. + terms[1];
        let dual_objective = -(terms[0] / 2. + terms[2] + terms[3]);
        let dual = Violation {
            size: self.dual_norm(&r.x),
            terms: largest(&dual_terms),
        };
        Quality {
            primal_objective,
            dual_objective,
            dual: stationarity.refine(self, v, settings, dual, &mut r.x),
            primal: Violation {
                size: self.primal_norm(&r.y, &r.z),
                terms: largest(&primal_terms),
            },
            gap: Violation {
                size: (primal_objective - dual_objective).abs(),
                terms: largest(&terms),
            },
            mu: v.mean_product(),
        }
    }

    /// `sᵀ z` in the units of the caller, which equals the gap when the other
    /// violations are zero. Leaves out multipliers below `EPSILON`: they are rounding
    /// errors, which a limit far away would magnify.
    pub fn products(&self, v: &Point) -> f64 {
        let pairs = zip(&v.s, &v.z).filter(|(_, z)| **z >= f64::EPSILON);
        pairs.map(|(s, z)| s * z).sum::<f64>() / self.gamma
    }

    /// Whether the multipliers `(y, z)` of a direction prove by Farkas' lemma that no
    /// point satisfies the constraints. If so, `proof` holds them, with a largest
    /// entry of one.
    ///
    /// Every `(y, z)` with `z ≥ 0` gives `bᵀ y + hᵀ z ≥ xᵀ r` for all points `x` that
    /// satisfy the constraints, where `r = Aᵀ y + Hᵀ z`. A limit on `x_j` can cancel
    /// `r_j` by a larger multiplier. If the left side is still negative, no point
    /// that is close enough to zero satisfies the constraints. That region must
    /// contain the given `x` by a wide margin, or a small `r` proves nothing.
    /// Overwrites `rows`, which has one entry for each row.
    pub fn proves_infeasible<A, B>(
        &self,
        direction: &Point<A>,
        x: &[f64],
        tolerance: f64,
        proof: &mut Point<B>,
        rows: &mut [f64],
    ) -> bool {
        let Point { x: r, y, z, .. } = proof;
        y.copy_from_slice(&direction.y);
        for (z, dz) in zip(&mut *z, &direction.z) {
            *z = dz.max(0.);
        }
        self.set_row_forces(z, rows);
        let (net, net_variables) = rows.split_at(self.m);
        for (r, (beta, net)) in zip(&mut *r, zip(&self.beta, net_variables)) {
            *r = beta * net;
        }
        self.at.add_mul(1., y, r);
        self.gt.add_mul(1., net, r);
        for (z, limit) in zip(&mut *z, &self.limits) {
            if let LimitTarget::Variable(j) = limit.target(self.m)
                && limit.sign() * r[j] < 0.
            {
                *z -= limit.sign() * r[j] / self.beta[j];
                r[j] = 0.;
            }
        }
        let size = self.multiplier_norm(y, z);
        let error = tolerance * size;
        let value = (dot(&self.b, y) + dot(&self.h, z)) / self.gamma;
        // `xᵀ r` is at most this for `|x_j|` up to the given one plus the mean.
        let mean = zip(x, &self.d).map(|(x, d)| (x * d).abs()).sum::<f64>() / self.n as f64;
        let reach = zip(&*r, zip(x, &self.d)).map(|(r, (x, d))| r.abs() * (x.abs() + mean / d));
        let reach = reach.sum::<f64>() / self.gamma;
        let proven = value < -error && self.dual_norm(r) <= error && PROOF_MARGIN * reach < -value;
        if proven {
            for v in y.iter_mut().chain(z) {
                *v /= size;
            }
        }
        proven
    }

    /// Whether `x` is a direction of endless descent: `cᵀ x < 0`, `P x = 0`, `A x = 0`
    /// and `H x ≤ 0`. If so, `proof` holds it, with a largest entry of one. Overwrites
    /// `rows`, which has one entry for each row.
    pub fn proves_unbounded<S>(
        &self,
        x: &[f64],
        tolerance: f64,
        proof: &mut Point<S>,
        rows: &mut [f64],
    ) -> bool {
        let size = self.x_norm(x);
        let error = tolerance * size;
        if dot(&self.c, x) / self.gamma >= -error {
            return false;
        }
        let Point { x: px, y: ax, .. } = proof;
        px.fill(0.);
        self.hessian.add_symmetric_mul(1., x, px);
        ax.fill(0.);
        self.at.add_transpose_mul(1., x, ax);
        self.set_row_values(x, rows);
        let mut rises = zip(self.limit_values(rows), &self.limits);
        let proven = self.dual_norm(px) <= error
            && self.equality_norm(ax) <= error
            && rises.all(|(rise, limit)| rise / self.f[limit.row()] <= error);
        if proven {
            for (out, x) in zip(px, x) {
                *out = x / size;
            }
        }
        proven
    }
}
