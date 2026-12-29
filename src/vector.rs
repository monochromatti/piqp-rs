//! Products, norms and step lengths of vectors.
//!
//! The order of a sum of floating-point numbers matters, so the compiler does not
//! change it. These functions keep a few independent partial results instead, which
//! it can compute at the same time.

use std::iter::zip;

const LANES: usize = 4;

/// Combines the elements of `a` and `b`, which are equally long, into partial
/// results.
#[inline(always)]
fn fold<T: Copy>(a: &[f64], b: &[f64], start: T, step: impl Fn(T, f64, f64) -> T) -> [T; LANES] {
    debug_assert_eq!(a.len(), b.len());
    let mut parts = [start; LANES];
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
    for (a, b) in zip(a, b) {
        for i in 0..LANES {
            parts[i] = step(parts[i], a[i], b[i]);
        }
    }
    for (i, (a, b)) in zip(a_rest, b_rest).enumerate() {
        parts[i] = step(parts[i], *a, *b);
    }
    parts
}

pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let [p, q, r, s] = fold(a, b, 0., |sum, a, b| sum + a * b);
    (p + q) + (r + s)
}

/// The larger number. NaN if one is NaN.
#[inline(always)]
pub(crate) fn larger(max: f64, v: f64) -> f64 {
    if (v > max) | v.is_nan() { v } else { max }
}

/// The largest absolute value of a product `a_i b_i`. NaN if one is NaN.
pub(crate) fn largest_product(a: &[f64], b: &[f64]) -> f64 {
    let parts = fold(a, b, 0., |max, a, b| larger(max, (a * b).abs()));
    parts.into_iter().fold(0., larger)
}

/// The largest absolute value. NaN if a value is NaN.
pub(crate) fn largest(v: &[f64]) -> f64 {
    let parts = fold(v, v, 0., |max, v, _| larger(max, v.abs()));
    parts.into_iter().fold(0., larger)
}

pub(crate) fn all_finite(v: &[f64]) -> bool {
    // A sum is finite only if all its terms are.
    let [p, q, r, s] = fold(v, v, 0., |sum, v, _| sum + v);
    (p + q + r + s).is_finite()
}

/// The longest step in `[0, 1]` that keeps the share `1 - tau` of every value. The
/// values must not be negative.
pub(crate) fn longest_step(values: &[f64], step: &[f64], tau: f64) -> f64 {
    // The smallest `v / -dv` with `dv < 0`, as a fraction. Comparing the products
    // `v / -dv < n / d` avoids a division for each value.
    let parts = fold(values, step, (1., 0.), |(n, d), v, dv| {
        let shorter = v * d < n * -dv;
        (if shorter { v } else { n }, if shorter { -dv } else { d })
    });
    let parts = parts.into_iter().map(|(n, d)| tau * n / d);
    parts.fold(1., f64::min)
}

/// `out = a - b`.
pub(crate) fn subtract(out: &mut [f64], a: &[f64], b: &[f64]) {
    debug_assert_eq!(out.len(), a.len());
    debug_assert_eq!(a.len(), b.len());
    for (out, (a, b)) in zip(out, zip(a, b)) {
        *out = a - b;
    }
}

/// `out += factor * v`.
pub(crate) fn add_scaled(out: &mut [f64], factor: f64, v: &[f64]) {
    debug_assert_eq!(out.len(), v.len());
    for (out, v) in zip(out, v) {
        *out += factor * v;
    }
}

/// `v *= factor`.
pub(crate) fn scale(v: &mut [f64], factor: f64) {
    for v in v {
        *v *= factor;
    }
}

/// `v *= factors`, element by element.
pub(crate) fn multiply(v: &mut [f64], factors: &[f64]) {
    debug_assert_eq!(v.len(), factors.len());
    for (v, factor) in zip(v, factors) {
        *v *= factor;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lengths around a multiple of the number of partial results.
    const LENGTHS: [usize; 5] = [0, 1, 4, 7, 9];

    #[test]
    fn every_position_counts() {
        for n in LENGTHS {
            assert_eq!(dot(&vec![2.; n], &vec![3.; n]), 6. * n as f64);
            for i in 0..n {
                let mut v = vec![1.; n];
                v[i] = -5.;
                assert_eq!(largest(&v), 5.);
                assert_eq!(largest_product(&v, &vec![2.; n]), 10.);
                assert_eq!(longest_step(&vec![1.; n], &v, 0.5), 0.1);
                assert!(all_finite(&v));
                for bad in [f64::NAN, f64::INFINITY] {
                    v[i] = bad;
                    assert!(!all_finite(&v));
                    assert!(!largest(&v).is_finite());
                }
            }
        }
    }

    #[test]
    fn steps_away_from_the_limits_are_not_shortened() {
        assert_eq!(longest_step(&[], &[], 0.99), 1.);
        assert_eq!(longest_step(&[1., 2.], &[3., 0.], 0.99), 1.);
        assert_eq!(longest_step(&[1., 2.], &[-0.5, 1.], 0.99), 1.);
        assert_eq!(longest_step(&[0., 2.], &[-0.5, 1.], 0.99), 0.);
    }
}
