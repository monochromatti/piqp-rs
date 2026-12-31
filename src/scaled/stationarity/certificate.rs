//! A fast forward-error bound for dot products of the exported values.
//!
//! The bound assumes IEEE binary64 operations, rounded to nearest with
//! gradual underflow. An inconclusive interval goes to exact arithmetic.

use super::{Row, exact};
use crate::settings::ValidatedSettings;
use crate::vector::larger;

#[derive(Default)]
struct Dot {
    sum: f64,
    mass: f64,
    count: usize,
}

impl Dot {
    fn add(&mut self, x: f64) {
        self.sum += x;
        self.mass += x.abs();
        self.count += 1;
    }

    fn joined(self, right: Self) -> Self {
        Self {
            sum: self.sum + right.sum,
            mass: self.mass + right.mass,
            count: self.count + right.count + 1,
        }
    }
}

pub(super) fn certifies<P, F, Rows>(
    rows: impl Fn() -> Rows,
    settings: &ValidatedSettings,
    cost_norm: f64,
) -> bool
where
    Rows: Iterator<Item = Row<P, F>>,
    P: Iterator<Item = (f64, f64)>,
    F: Iterator<Item = (f64, f64)>,
{
    bounded(rows(), settings, cost_norm)
        .unwrap_or_else(|| exact::certifies(rows(), settings.eps_abs, settings.eps_rel))
}

fn bounded<P, F>(
    rows: impl Iterator<Item = Row<P, F>>,
    settings: &ValidatedSettings,
    cost_norm: f64,
) -> Option<bool>
where
    P: Iterator<Item = (f64, f64)>,
    F: Iterator<Item = (f64, f64)>,
{
    let (mut size, mut reference, mut mass, mut count) = (0., cost_norm, 0., 0);
    for row in rows {
        let (mut px, mut force, mut c) = (Dot::default(), Dot::default(), Dot::default());
        for (a, x) in row.curvature {
            px.add(a * x);
        }
        for value in row.bounds {
            force.add(value);
        }
        for (a, y) in row.force {
            force.add(a * y);
        }
        c.add(row.cost);
        reference = larger(reference, larger(px.sum.abs(), force.sum.abs()));
        let gradient = px.joined(c).joined(force);
        size = larger(size, gradient.sum.abs());
        mass = larger(mass, gradient.mass);
        count = count.max(gradient.count);
    }
    if !size.is_finite()
        || !reference.is_finite()
        || !mass.is_finite()
        || count as u64 > (1_u64 << 50)
    {
        return None;
    }

    // For k rounded additions and unit roundoff u, let gamma = k*u/(1-k*u).
    // The absolute sum of rounded products is at most mass/(1-gamma).
    // Each product differs from its rounded value by at most 2*u times
    // its rounded magnitude plus one smallest subnormal. Additions in
    // the subnormal range are exact. Since k*u <= 1/8, we have
    // (gamma + 2*u)/(1-gamma) <= (k+2)*2*u.
    // The largest row count and mass also bound the component sums.
    let k = count as f64;
    let product_error = (k * f64::from_bits(1)).next_up();
    let error = (((k + 2.) * f64::EPSILON * mass).next_up() + product_error).next_up();

    let smaller = |v: f64| (v - error).next_down().max(0.);
    let greater = |v: f64| (v + error).next_up();
    let reference_lo = smaller(reference).max(cost_norm);
    let reference_hi = greater(reference);
    let (allowed_lo, allowed_hi) = if settings.eps_rel == 0. {
        (settings.eps_abs, settings.eps_abs)
    } else {
        (
            (settings.eps_abs + (settings.eps_rel * reference_lo).next_down().max(0.)).next_down(),
            (settings.eps_abs + (settings.eps_rel * reference_hi).next_up()).next_up(),
        )
    };
    if greater(size) <= allowed_lo {
        Some(true)
    } else if smaller(size) > allowed_hi {
        Some(false)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Settings;

    #[test]
    fn conclusive_bounds_agree_with_exact_comparisons() {
        let big = 2_f64.powi(400);
        let rows = || {
            [Row {
                cost: 0.,
                bounds: [0.; 2],
                curvature: [(big, 1.)].into_iter(),
                force: [(-big, 1. - 2_f64.powi(-40))].into_iter(),
            }]
            .into_iter()
        };
        for (relative_exponent, accepted) in [(-35, true), (-45, false)] {
            let settings = Settings {
                eps_rel: 2_f64.powi(relative_exponent),
                ..Settings::default()
            }
            .validate()
            .unwrap();
            assert_eq!(bounded(rows(), &settings, 0.), Some(accepted));
            assert_eq!(
                exact::certifies(rows(), settings.eps_abs, settings.eps_rel),
                accepted
            );
        }
    }
}
