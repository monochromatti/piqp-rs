//! The conditions of a solution, and the proofs that there is none.

use super::{Point, ScaledProblem};
use crate::sparse::{dot, largest};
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
    /// `sᵀ z`, which equals the gap when the other violations are zero. Leaves out
    /// multipliers below `EPSILON`: they are rounding errors, which a limit far away
    /// would magnify.
    pub products: f64,
    /// [`Point::mean_product`], in scaled units.
    pub mu: f64,
}

/// How much farther out than the iterate a proof of infeasibility must reach.
const PROOF_MARGIN: f64 = 10.;

impl ScaledProblem {
    /// Sets `r_x = -(P x + c)` and `r_y = b - A x`, the residuals without multipliers.
    pub fn evaluate_x(&self, x: &[f64], r: &mut Point) {
        r.x.copy_from_slice(&self.c);
        self.hessian.add_symmetric_mul(1., x, &mut r.x);
        r.x.iter_mut().for_each(|r| *r = -*r);
        r.y.copy_from_slice(&self.b);
        self.at.add_transpose_mul(-1., x, &mut r.y);
    }

    /// Sets `r = (-gradient, b - A x, h - H x - s)`. Overwrites `forces`, which is as
    /// long as `x`.
    pub fn evaluate(&self, v: &Point, r: &mut Point, forces: &mut [f64]) -> Quality {
        let max = |terms: &[f64]| largest(terms.iter().copied());

        r.x.fill(0.);
        self.hessian.add_symmetric_mul(1., &v.x, &mut r.x);
        let curvature = dot(&v.x, &r.x);
        forces.fill(0.);
        self.at.add_mul(1., &v.y, forces);
        self.add_limit_forces(&v.z, forces);
        let dual_terms = [&r.x[..], &self.c, forces].map(|v| self.dual_norm(v));
        for j in 0..self.n {
            r.x[j] = -(r.x[j] + self.c[j] + forces[j]);
        }

        r.y.fill(0.);
        self.at.add_transpose_mul(-1., &v.x, &mut r.y);
        for (r, value) in zip(&mut r.z, self.limit_values(&v.x)) {
            *r = -value;
        }
        let primal_terms = [(&r.y, &r.z), (&self.b, &self.h), (&vec![], &v.s)];
        let primal_terms = primal_terms.map(|(y, z)| self.primal_norm(y, z));
        for i in 0..self.p {
            r.y[i] += self.b[i];
        }
        for k in 0..self.h.len() {
            r.z[k] += self.h[k] - v.s[k];
        }

        let linear = dot(&self.c, &v.x);
        let forces = [dot(&self.b, &v.y), dot(&self.h, &v.z)];
        let terms = [curvature, linear, forces[0], forces[1]].map(|v| v / self.gamma);
        let primal_objective = terms[0] / 2. + terms[1];
        let dual_objective = -(terms[0] / 2. + terms[2] + terms[3]);
        let pairs = zip(&v.s, &v.z).filter(|(_, z)| **z >= f64::EPSILON);
        let products: f64 = pairs.map(|(s, z)| s * z).sum();
        Quality {
            primal_objective,
            dual_objective,
            dual: Violation {
                size: self.dual_norm(&r.x),
                terms: max(&dual_terms),
            },
            primal: Violation {
                size: self.primal_norm(&r.y, &r.z),
                terms: max(&primal_terms),
            },
            gap: Violation {
                size: (primal_objective - dual_objective).abs(),
                terms: max(&terms),
            },
            products: products / self.gamma,
            mu: v.mean_product(),
        }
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
    pub fn proves_infeasible(
        &self,
        direction: &Point,
        x: &[f64],
        tolerance: f64,
        proof: &mut Point,
    ) -> bool {
        let Point { x: r, y, z, .. } = proof;
        y.copy_from_slice(&direction.y);
        for (z, dz) in zip(&mut *z, &direction.z) {
            *z = dz.max(0.);
        }
        r.fill(0.);
        self.at.add_mul(1., y, r);
        self.add_limit_forces(z, r);
        for (z, limit) in zip(&mut *z, &self.limits) {
            if let Some(j) = limit.row.checked_sub(self.m)
                && limit.sign * r[j] < 0.
            {
                *z -= limit.sign * r[j] / self.beta()[j];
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
    /// and `H x ≤ 0`. If so, `proof` holds it, with a largest entry of one.
    pub fn proves_unbounded(&self, x: &[f64], tolerance: f64, proof: &mut Point) -> bool {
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
        let mut rises = zip(self.limit_values(x), &self.limits);
        let proven = self.dual_norm(px) <= error
            && self.primal_norm(ax, &[]) <= error
            && rises.all(|(rise, limit)| rise / self.f[limit.row] <= error);
        if proven {
            for (out, x) in zip(px, x) {
                *out = x / size;
            }
        }
        proven
    }
}
