//! Integer arithmetic on the grid of binary64 products.
//!
//! A finite binary64 number is an integer times 2⁻¹⁰⁷⁴ and has magnitude
//! below 2¹⁰²⁴. Products therefore use the grid 2⁻²¹⁴⁸. Multiplying
//! the reference norm by the relative tolerance uses 2⁻³²²². Allow three
//! binary64 factors, a signed sum of up to eight machine-sized counts of
//! terms, and round the storage to whole words.

use super::Row;
use bnum::{Int, Uint, cast::As};

const SHIFT: u32 = 1074;
const BYTES: usize = (3 * (1024 + SHIFT as usize) + usize::BITS as usize + 4).div_ceil(64) * 8;

type Signed = Int<BYTES>;
type Magnitude = Uint<BYTES>;

/// A finite binary64 value as mantissa × 2^(shift − 1074).
fn decode(value: f64) -> Option<(i64, u32)> {
    let bits = value.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as u32;
    if exponent == 0x7ff {
        return None;
    }
    let fraction = bits & ((1 << 52) - 1);
    let mantissa = (fraction | (u64::from(exponent != 0) << 52)) as i64;
    Some((
        if value.is_sign_negative() {
            -mantissa
        } else {
            mantissa
        },
        exponent.saturating_sub(1),
    ))
}

fn dot(terms: impl Iterator<Item = (f64, f64)>) -> Option<Signed> {
    let mut sum = Signed::default();
    for (a, b) in terms {
        let (a, x) = decode(a)?;
        let (b, y) = decode(b)?;
        let product = i128::from(a) * i128::from(b);
        if product != 0 {
            sum += product.as_::<Signed>() << (x + y);
        }
    }
    Some(sum)
}

fn scalar(value: f64, extra_shift: u32) -> Signed {
    let (mantissa, shift) = decode(value).expect("costs and tolerances are finite");
    mantissa.as_::<Signed>() << (shift + extra_shift)
}

/// Compares exact norms in the common grid of the two sides of the tolerance.
pub(super) fn certifies<P, F>(rows: impl Iterator<Item = Row<P, F>>, abs: f64, rel: f64) -> bool
where
    P: Iterator<Item = (f64, f64)>,
    F: Iterator<Item = (f64, f64)>,
{
    let mut size = Magnitude::default();
    let mut reference = Magnitude::default();
    for row in rows {
        let (Some(px), Some(f)) = (dot(row.curvature), dot(row.force)) else {
            return false;
        };
        let c = scalar(row.cost, SHIFT);
        let f = f + scalar(row.bounds[0], SHIFT) + scalar(row.bounds[1], SHIFT);
        size = size.max((px + f + c).unsigned_abs());
        reference = reference
            .max(px.unsigned_abs())
            .max(f.unsigned_abs())
            .max(c.unsigned_abs());
    }
    let (relative, shift) = decode(rel).expect("relative tolerance is finite");
    let allowance = scalar(abs, 2 * SHIFT).unsigned_abs()
        + ((reference * relative.as_::<Magnitude>()) << shift);
    size << SHIFT <= allowance
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn products_below_the_binary64_grid_count_at_the_boundary() {
        let tiny = f64::from_bits(1);
        let row = |third| Row {
            cost: 0.,
            bounds: [0.; 2],
            curvature: [(tiny, 0.5), (tiny, 0.5)].into_iter(),
            force: [(tiny, third)].into_iter(),
        };
        assert!(certifies([row(0.)].into_iter(), tiny, 0.));
        assert!(!certifies([row(tiny)].into_iter(), tiny, 0.));
    }

    #[test]
    fn products_above_the_binary64_range_can_cancel() {
        let row = |force| Row {
            cost: 0.,
            bounds: [0.; 2],
            curvature: [(f64::MAX, f64::MAX)].into_iter(),
            force: [(f64::MAX, force)].into_iter(),
        };
        assert!(certifies([row(-f64::MAX)].into_iter(), 1e-8, 0.));
        assert!(!certifies([row(0.)].into_iter(), f64::MAX, 0.));
    }

    #[test]
    fn the_relative_allowance_uses_the_largest_component_across_rows() {
        let big = 2_f64.powi(600);
        let large = || Row {
            cost: 0.,
            bounds: [0.; 2],
            curvature: [(big, big)].into_iter(),
            force: [(big, -big)].into_iter(),
        };
        let small = |cost| Row {
            cost,
            bounds: [0.; 2],
            curvature: [(0., 0.)].into_iter(),
            force: [(0., 0.)].into_iter(),
        };
        // 2⁻¹⁰⁷⁴ × 2¹²⁰⁰ = 2¹²⁶ even though neither an exact product of
        // size 2¹²⁰⁰ nor the intermediate reference norm fits a binary64.
        let rel = f64::from_bits(1);
        assert!(certifies(
            [large(), small(2_f64.powi(126))].into_iter(),
            rel,
            rel
        ));
        assert!(!certifies(
            [large(), small(2_f64.powi(126).next_up())].into_iter(),
            rel,
            rel
        ));
    }
}
