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
//! The functions take the numbers of rows and columns as arguments and are always inlined,
//! so that literals give loops of a fixed length.

use pulp::{Arch, Simd, WithSimd};

/// The columns that are eliminated one by one before the later ones change.
const PANEL: usize = 16;
/// The columns that one [`OuterProduct`] changes at most.
pub(super) const TARGETS: usize = 64;
/// The factors that it adds in one pass, whose packed copy stays in a fast cache.
const PASS: usize = 192;
/// Numbers in the longest strip of rows: three of the longest SIMD vectors.
const STRIP: usize = 24;
/// Work space for an [`OuterProduct`].
pub(super) struct Packed {
    rows: Vec<f64>,
    columns: Vec<f64>,
}

impl Packed {
    /// For blocks of at most this many columns.
    pub fn new(width: usize) -> Self {
        let pass = width.min(PASS);
        Self {
            rows: vec![0.; STRIP * pass],
            columns: vec![0.; TARGETS * pass],
        }
    }
}

/// Adds `a bᵀ` to four columns of `out`, `height` apart, for a strip of `a` with at most
/// three vectors of rows. `b` holds the four factors of each column of `a`.
#[inline(always)]
fn add_strip<S: Simd>(
    simd: S,
    a: &[f64],
    stride: usize,
    rows: usize,
    b: &[f64],
    out: &mut [f64],
    height: usize,
) {
    #[inline(always)]
    fn add<S: Simd, const N: usize>(
        simd: S,
        a: &[f64],
        stride: usize,
        rows: usize,
        b: &[f64],
        out: &mut [f64],
        height: usize,
    ) {
        let last = (N - 1) * S::F64_LANES;
        let mut sums = [[simd.splat_f64s(0.); N]; 4];
        for (k, b) in b.as_chunks::<4>().0.iter().enumerate() {
            let column = &a[k * stride..][..rows];
            let (whole, _) = S::as_simd_f64s(&column[..last]);
            let mut x = [simd.partial_load_f64s(&column[last..]); N];
            x[..N - 1].copy_from_slice(&whole[..N - 1]);
            for (sums, b) in sums.iter_mut().zip(b) {
                let b = simd.splat_f64s(*b);
                for i in 0..N {
                    sums[i] = simd.mul_add_e_f64s(x[i], b, sums[i]);
                }
            }
        }
        for (q, sums) in sums.iter().enumerate() {
            let out = &mut out[q * height..][..rows];
            for (out, sum) in out.chunks_mut(S::F64_LANES).zip(sums) {
                let old = simd.partial_load_f64s(out);
                simd.partial_store_f64s(out, simd.add_f64s(old, *sum));
            }
        }
    }
    match rows.div_ceil(S::F64_LANES) {
        1 => add::<S, 1>(simd, a, stride, rows, b, out, height),
        2 => add::<S, 2>(simd, a, stride, rows, b, out, height),
        _ => add::<S, 3>(simd, a, stride, rows, b, out, height),
    }
}

/// Sets the lower triangle of the first `targets` columns of `out` to those of
/// `U D⁻¹ Uᵀ`, where `U` are the rows from `first` on of the first `width` columns of a
/// block. `out` has as many rows as `U`.
pub(super) struct OuterProduct<'a> {
    pub block: &'a [f64],
    pub width: usize,
    pub height: usize,
    pub first: usize,
    pub targets: usize,
    pub packed: &'a mut Packed,
    pub out: &'a mut [f64],
}

impl OuterProduct<'_> {
    pub fn compute(self) {
        Arch::new().dispatch(self);
    }
}

impl WithSimd for OuterProduct<'_> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) {
        let Self {
            block,
            width,
            height,
            first,
            targets,
            packed,
            out,
        } = self;
        let rows = height - first;
        let strip = 3 * S::F64_LANES;
        let groups = targets.div_ceil(4);
        out[..4 * groups * rows].fill(0.);
        for start in (0..width).step_by(PASS) {
            let pass = (width - start).min(PASS);
            // `D⁻¹ Uᵀ` for the target columns, in groups of four.
            for k in 0..pass {
                let column = &block[(start + k) * height..][..height];
                let inverse = column[start + k];
                for (group, m) in column[first..first + targets].chunks(4).enumerate() {
                    let to = &mut packed.columns[4 * (group * pass + k)..][..4];
                    to.fill(0.);
                    for (to, m) in to.iter_mut().zip(m) {
                        *to = inverse * m;
                    }
                }
            }
            // A copy without gaps pays off if it is used often.
            let copy = pass >= 24 && targets > 8;
            for low in (0..rows).step_by(strip) {
                let length = (rows - low).min(strip);
                let from = &block[start * height + first + low..];
                let (a, stride) = if copy {
                    for (k, to) in packed.rows.chunks_exact_mut(length).take(pass).enumerate() {
                        to.copy_from_slice(&from[k * height..][..length]);
                    }
                    (&packed.rows[..], length)
                } else {
                    (from, height)
                };
                for group in 0..groups.min((low + length).div_ceil(4)) {
                    let b = &packed.columns[4 * group * pass..][..4 * pass];
                    let out = &mut out[4 * group * rows + low..];
                    add_strip(simd, a, stride, length, b, out, rows);
                }
            }
        }
    }
}

/// Runs a function compiled for the vectors that the processor has.
fn vectorized<R>(function: impl FnOnce() -> R) -> R {
    Arch::new().dispatch(function)
}

/// `out -= factor * v`.
#[inline(always)]
fn subtract_scaled(out: &mut [f64], factor: f64, v: &[f64]) {
    for (out, v) in out.iter_mut().zip(v) {
        *out -= factor * v;
    }
}

/// Eliminates the columns of a block. Returns whether all pivots are regular.
pub(super) fn eliminate(
    block: &mut [f64],
    width: usize,
    height: usize,
    packed: &mut Packed,
    work: &mut [f64],
) -> bool {
    let mut regular = true;
    for start in (0..width).step_by(PANEL) {
        let end = (start + PANEL).min(width);
        if start > 0 {
            let (left, panel) = block.split_at_mut(start * height);
            let (rows, targets) = (height - start, end - start);
            let product = OuterProduct {
                block: left,
                width: start,
                height,
                first: start,
                targets,
                packed,
                out: work,
            };
            product.compute();
            for q in 0..targets {
                let changed = &mut panel[q * height + start + q..][..rows - q];
                for (changed, change) in changed.iter_mut().zip(&work[q * rows + q..]) {
                    *changed -= change;
                }
            }
        }
        regular &= vectorized(
            #[inline(always)]
            || eliminate_panel(block, height, start, end),
        );
    }
    regular
}

/// Eliminates the columns from `start` to `end`, which the earlier ones have changed.
#[inline(always)]
pub(super) fn eliminate_panel(block: &mut [f64], height: usize, start: usize, end: usize) -> bool {
    let mut regular = true;
    for j in start..end {
        let (left, right) = block.split_at_mut((j + 1) * height);
        let column = &mut left[j * height..];
        let inverse = 1. / column[j];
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

/// Solves with `L`.
#[inline(always)]
pub(super) fn substitute(block: &[f64], height: usize, x: &mut [f64]) {
    for j in 0..x.len() {
        for i in j + 1..x.len() {
            x[i] -= block[j * height + i] * x[j];
        }
    }
}

/// Solves with `Lᵀ`.
#[inline(always)]
pub(super) fn substitute_back(block: &[f64], height: usize, x: &mut [f64]) {
    for j in (0..x.len()).rev() {
        for i in j + 1..x.len() {
            x[j] -= block[j * height + i] * x[i];
        }
    }
}

/// Four columns of a block, from the row `first` on.
#[inline(always)]
fn four(block: &[f64], height: usize, j: usize, first: usize) -> [&[f64]; 4] {
    [0, 1, 2, 3].map(|k| &block[(j + k) * height + first..][..height - first])
}

/// Solves with the unit lower triangle of a block for the first elements of `x`, and
/// subtracts the products with the other rows from the rest.
pub(super) fn substitute_wide(block: &[f64], width: usize, x: &mut [f64]) {
    vectorized(
        #[inline(always)]
        || {
            let height = x.len();
            let mut j = 0;
            while j + 4 <= width {
                let [a, b, c, d] = four(block, height, j, j);
                let (now, later) = x[j..].split_at_mut(4);
                let p = now[0];
                let q = now[1] - a[1] * p;
                let r = now[2] - a[2] * p - b[2] * q;
                let s = now[3] - a[3] * p - b[3] * q - c[3] * r;
                now.copy_from_slice(&[p, q, r, s]);
                let length = later.len();
                let [a, b, c, d] = [a, b, c, d].map(|v| &v[4..][..length]);
                for i in 0..length {
                    later[i] -= a[i] * p + b[i] * q + c[i] * r + d[i] * s;
                }
                j += 4;
            }
            for j in j..width {
                let (now, later) = x[j..].split_at_mut(1);
                subtract_scaled(later, now[0], &block[j * height + j + 1..]);
            }
        },
    );
}

/// Subtracts the products with the transposed rows below from the first elements of
/// `x`, and solves with the transposed unit triangle.
pub(super) fn substitute_back_wide(block: &[f64], width: usize, x: &mut [f64]) {
    vectorized(
        #[inline(always)]
        || {
            let height = x.len();
            let mut end = width;
            while !end.is_multiple_of(4) {
                end -= 1;
                let (now, later) = x[end..].split_at_mut(1);
                let column = &block[end * height + end + 1..][..later.len()];
                now[0] -= products([column], later)[0];
            }
            while end > 0 {
                end -= 4;
                let (now, later) = x[end..].split_at_mut(4);
                let [a, b, c, d] = four(block, height, end, end);
                let sums = products([a, b, c, d].map(|v| &v[4..]), later);
                let s = now[3] - sums[3];
                let r = now[2] - sums[2] - c[3] * s;
                let q = now[1] - sums[1] - b[3] * s - b[2] * r;
                let p = now[0] - sums[0] - a[3] * s - a[2] * r - a[1] * q;
                now.copy_from_slice(&[p, q, r, s]);
            }
        },
    );
}

/// The scalar products of several vectors with `x`.
#[inline(always)]
fn products<const N: usize>(columns: [&[f64]; N], x: &[f64]) -> [f64; N] {
    const LANES: usize = 8;
    let columns = columns.map(|v| &v[..x.len()]);
    let mut parts = [[0.; LANES]; N];
    let (chunks, rest) = x.as_chunks::<LANES>();
    for (k, x) in chunks.iter().enumerate() {
        for (parts, column) in parts.iter_mut().zip(columns) {
            let v = &column[LANES * k..][..LANES];
            for i in 0..LANES {
                parts[i] += v[i] * x[i];
            }
        }
    }
    let done = LANES * chunks.len();
    let mut sums = parts.map(|parts| parts.iter().sum());
    for (sum, column) in sums.iter_mut().zip(columns) {
        for (v, x) in column[done..].iter().zip(rest) {
            *sum += v * x;
        }
    }
    sums
}
