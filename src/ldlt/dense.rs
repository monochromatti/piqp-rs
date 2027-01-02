//! Operations on one block of a factor.
//!
//! A block with `w` columns and `r` rows below them is a matrix of `w + r` rows, stored by
//! columns. Its factorization is
//!
//! ```text
//! [ A ]   [ L ]
//! [ B ] = [ M ] D Lᵀ,
//! ```
//!
//! with a unit lower triangle `L` and a diagonal `D`, whose inverse takes the place of the
//! diagonal of `L`. The part above the diagonal is not used. The elimination first leaves
//! `U = M D` and `L D`, from which the changes `U D⁻¹ Uᵀ` of the rest of the matrix follow
//! without a division, and [`scale`] turns them into `M` and `L`.
//!
//! Few columns take short loops, which the compiler unrolls for a literal number of
//! columns. For many columns, `faer` computes the products.

use super::FactorError;
use crate::settings::Deadline;
use faer::linalg::matmul::matmul;
use faer::{Accum, MatMut, MatRef, Par};
use std::array::from_fn;

/// The largest number of columns with unrolled loops. The solves take wider blocks in
/// groups of as many.
pub(super) const NARROW: usize = 4;
/// Number of columns updated together by the preceding panels.
const PANEL: usize = 16;
/// The columns that one [`outer_product`] gives at most.
pub(super) const TARGETS: usize = 32;

/// Sets the first `targets` columns of `out` to those of `U D⁻¹ Uᵀ`, where `U` are the
/// rows from `first` on of the first `width` columns of a block. `out` has as many rows
/// as `U`.
pub(super) fn outer_product(
    block: &[f64],
    width: usize,
    height: usize,
    first: usize,
    targets: usize,
    scaled: &mut [f64],
    out: &mut [f64],
) {
    let rows = height - first;
    for (j, scaled) in scaled.chunks_exact_mut(targets).take(width).enumerate() {
        let column = &block[j * height..][..height];
        for (scaled, u) in scaled.iter_mut().zip(&column[first..]) {
            *scaled = column[j] * u;
        }
    }
    matmul(
        MatMut::from_column_major_slice_mut(&mut out[..rows * targets], rows, targets),
        Accum::Replace,
        MatRef::from_column_major_slice_with_stride(&block[first..], rows, width, height),
        MatRef::from_column_major_slice(&scaled[..targets * width], targets, width).transpose(),
        1.,
        Par::Seq,
    );
}

/// `out -= factor * v`.
#[inline(always)]
fn subtract_scaled(out: &mut [f64], factor: f64, v: &[f64]) {
    for (out, v) in out.iter_mut().zip(v) {
        *out -= factor * v;
    }
}

/// Eliminates the columns of a block, after adding `shift` to the size of each pivot.
pub(super) fn eliminate(
    block: &mut [f64],
    width: usize,
    height: usize,
    shift: f64,
    scaled: &mut [f64],
    work: &mut [f64],
    deadline: Deadline,
) -> Result<(), FactorError> {
    let mut regular = true;
    for start in (0..width).step_by(PANEL) {
        let end = (start + PANEL).min(width);
        if start > 0 {
            if deadline.passed() {
                return Err(FactorError::TimeLimit);
            }
            let (left, panel) = block.split_at_mut(start * height);
            let (rows, targets) = (height - start, end - start);
            outer_product(left, start, height, start, targets, scaled, work);
            for q in 0..targets {
                let changed = &mut panel[q * height + start + q..][..rows - q];
                for (changed, change) in changed.iter_mut().zip(&work[q * rows + q..]) {
                    *changed -= change;
                }
            }
        }
        regular &= eliminate_pairs(block, height, shift, start, end);
    }
    regular.then_some(()).ok_or(FactorError::Singular)
}

/// Eliminate each pair, including the first pivot’s effect on the second.
/// Apply both changes to the rest of the panel in pivot order, in one pass.
fn eliminate_pairs(
    block: &mut [f64],
    height: usize,
    shift: f64,
    mut start: usize,
    end: usize,
) -> bool {
    let mut regular = true;
    while end - start > 2 {
        let next = start + 2;
        regular &= eliminate_panel(block, height, shift, start, next);
        let (left, right) = block.split_at_mut(next * height);
        let [a, b] = columns(&left[start * height..], height, height);
        for (k, changed) in (next..end).zip(right.chunks_exact_mut(height)) {
            let x = a[k] * a[start];
            let y = b[k] * b[start + 1];
            for i in k..height {
                changed[i] = changed[i] - x * a[i] - y * b[i];
            }
        }
        start = next;
    }
    regular & eliminate_panel(block, height, shift, start, end)
}

/// Eliminates the columns from `start` to `end`, which the earlier ones have changed.
#[inline(always)]
pub(super) fn eliminate_panel(
    block: &mut [f64],
    height: usize,
    shift: f64,
    start: usize,
    end: usize,
) -> bool {
    let mut regular = true;
    for j in start..end {
        let (left, right) = block.split_at_mut((j + 1) * height);
        let column = &mut left[j * height..];
        let inverse = 1. / (column[j] + shift.copysign(column[j]));
        regular &= inverse.is_finite() && inverse != 0.;
        for (k, changed) in (j + 1..end).zip(right.chunks_exact_mut(height)) {
            subtract_scaled(&mut changed[k..], column[k] * inverse, &column[k..]);
        }
        column[j] = inverse;
    }
    regular
}

/// Divides the columns of an eliminated block by their pivots.
#[inline(always)]
pub(super) fn scale(block: &mut [f64], width: usize, height: usize) {
    for j in 0..width {
        let column = &mut block[j * height..][..height];
        let inverse = column[j];
        for v in &mut column[j + 1..] {
            *v *= inverse;
        }
    }
}

/// The first elements of `W` columns of a block.
#[inline(always)]
pub(super) fn columns<const W: usize>(block: &[f64], height: usize, rows: usize) -> [&[f64]; W] {
    from_fn(|j| &block[j * height..][..rows])
}

/// The product of row `i` of some columns with `y`.
#[inline(always)]
pub(super) fn row_product<const W: usize>(m: [&[f64]; W], i: usize, y: &[f64; W]) -> f64 {
    let first = m[0][i] * y[0];
    (1..W).fold(first, |sum, j| sum + m[j][i] * y[j])
}

/// Solves with `W` columns of `L` and subtracts the products with the rows below. The
/// block starts at the first of their pivots, as does `x`.
#[inline(always)]
pub(super) fn substitute<const W: usize>(block: &[f64], height: usize, x: &mut [f64]) {
    let l: [&[f64]; W] = columns(block, height, x.len());
    let (y, rest) = x
        .split_first_chunk_mut::<W>()
        .expect("a pivot for each column");
    for j in 0..W {
        for i in j + 1..W {
            y[i] -= l[j][i] * y[j];
        }
    }
    let m = l.map(|column| &column[W..]);
    for (i, x) in rest.iter_mut().enumerate() {
        *x -= row_product(m, i, y);
    }
}

/// Subtracts the products with the rows below and solves with `W` rows of `Lᵀ`.
#[inline(always)]
pub(super) fn substitute_back<const W: usize>(block: &[f64], height: usize, x: &mut [f64]) {
    let l: [&[f64]; W] = columns(block, height, x.len());
    let (y, rest) = x.split_at_mut(W);
    let m = l.map(|column| &column[W..]);
    let mut sums = [0.; W];
    for (i, x) in rest.iter().enumerate() {
        for j in 0..W {
            sums[j] += m[j][i] * x;
        }
    }
    for j in (0..W).rev() {
        y[j] -= sums[j];
        for i in j + 1..W {
            y[j] -= l[j][i] * y[i];
        }
    }
}

/// Solves with all columns of a wide block.
pub(super) fn substitute_wide(block: &[f64], width: usize, x: &mut [f64]) {
    let (height, grouped) = (x.len(), width - width % NARROW);
    for j in (0..grouped).step_by(NARROW) {
        substitute::<NARROW>(&block[j * height + j..], height, &mut x[j..]);
    }
    for j in grouped..width {
        substitute::<1>(&block[j * height + j..], height, &mut x[j..]);
    }
}

/// The same with the transposed block.
pub(super) fn substitute_back_wide(block: &[f64], width: usize, x: &mut [f64]) {
    let (height, grouped) = (x.len(), width - width % NARROW);
    for j in (grouped..width).rev() {
        substitute_back::<1>(&block[j * height + j..], height, &mut x[j..]);
    }
    for j in (0..grouped).step_by(NARROW).rev() {
        substitute_back::<NARROW>(&block[j * height + j..], height, &mut x[j..]);
    }
}

#[test]
fn paired_updates_preserve_the_order_of_subtractions() {
    for start in [0, PANEL] {
        for width in 1..=PANEL {
            let end = start + width;
            let height = end + 7;
            let mut block = vec![0.; height * end];
            for j in start..end {
                for i in j..height {
                    block[j * height + i] = ((i + 3 * j) % 11) as f64 / 13.;
                }
                block[j * height + j] = if j % 2 == 0 { 10. } else { -10. };
            }
            for shift in [0., 1e-8] {
                let mut expected = block.clone();
                let mut actual = block.clone();
                assert!(eliminate_panel(&mut expected, height, shift, start, end));
                assert!(eliminate_pairs(&mut actual, height, shift, start, end));
                assert_eq!(actual, expected);
            }
        }
    }
}

#[test]
fn singular_pivot_in_a_pair_or_the_tail() {
    for pivot in [1, 4] {
        for shift in [0., 1e-8] {
            let mut block = [0.; 25];
            for j in 0..5 {
                block[j * 5 + j] = if j == pivot { 0. } else { 1. };
            }
            assert_eq!(eliminate_pairs(&mut block, 5, shift, 0, 5), shift > 0.);
        }
    }
}
