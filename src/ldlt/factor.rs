//! Factorization and solves, block by block.
//!
//! Eliminating the columns of a [block](super::dense) changes the entry of each pair
//! `a ≥ b` of the rows below by
//!
//! ```text
//! K_ab -= Σ U_ak U_bk / D_k,    U = M D.
//! ```
//!
//! The pattern stays the same, so the places of these entries are found once. They are
//! the sum of two numbers: where column `b` starts in the block that contains it, and the
//! place of row `a` there, which all of these columns share.
//!
//! A block changes only higher ones in the elimination tree. Those of equal height and
//! shape thus form a [`Run`] whose members do not depend on each other. Every loop within
//! a run has a count that depends only on the shape. The processor thus neither
//! mispredicts the end of each short loop nor waits for the pivot of the previous block.

use super::dense::{self, NARROW, TARGETS, columns, row_product};
use super::pattern::{Pattern, Shape, inverse};
use super::{EntryPlace, FactorError, ValuesMut};
use crate::Error;
use crate::settings::Deadline;
use std::array::from_fn;
use std::iter::zip;

/// Neighbouring blocks of equal height and shape.
struct Run {
    shape: Shape,
    /// The number of blocks.
    count: usize,
    first: Start,
}

/// Where the columns, entries and rows of a block start.
#[derive(Clone, Copy)]
struct Start {
    column: usize,
    entries: usize,
    rows: usize,
}

/// The column of a later block that a row of this one belongs to.
#[derive(Clone, Copy, Default)]
struct Target {
    /// Where its entries start.
    entries: u32,
    /// Where the places in it of this row and all later ones start.
    places: u32,
}

pub(super) struct Factor {
    /// The place in the original matrix of each column.
    order: Vec<u32>,
    runs: Vec<Run>,
    /// The rows below each block, increasing.
    rows: Vec<u32>,
    targets: Vec<Target>,
    places: Vec<u32>,
    /// The entries by blocks. Holds the matrix before the factorization, and `L`, `M` and
    /// `D⁻¹` after it.
    values: Vec<f64>,
    /// Work space for `D⁻¹ Uᵀ`, for the products of a wide block and for a solution.
    scaled: Vec<f64>,
    work: Vec<f64>,
    x: Vec<f64>,
}

/// From this number of rows below a block on, looking at the clock takes little of the
/// time that its elimination does.
const LONG: usize = 128;

/// Calls a function of [`Run`] with the width and the length of its blocks. Literals for
/// small shapes let the compiler unroll the loops.
macro_rules! with_shape {
    ($run:expr, $narrow:ident($($argument:expr),*), $wide:expr) => {
        match ($run.shape.width, $run.shape.length) {
            (1, 0) => $run.$narrow::<1>(0, $($argument),*),
            (1, 1) => $run.$narrow::<1>(1, $($argument),*),
            (1, 2) => $run.$narrow::<1>(2, $($argument),*),
            (1, 3) => $run.$narrow::<1>(3, $($argument),*),
            (1, 4) => $run.$narrow::<1>(4, $($argument),*),
            (1, 5) => $run.$narrow::<1>(5, $($argument),*),
            (1, 6) => $run.$narrow::<1>(6, $($argument),*),
            (1, length) => $run.$narrow::<1>(length, $($argument),*),
            (2, length) => $run.$narrow::<2>(length, $($argument),*),
            (3, length) => $run.$narrow::<3>(length, $($argument),*),
            (4, length) => $run.$narrow::<4>(length, $($argument),*),
            _ => $wide,
        }
    };
}

impl Factor {
    /// Prepares the factorization, and finds the place among the values of each entry
    /// `(i, j)` of the original matrix.
    pub fn new(
        pattern: Pattern,
        entries: impl Iterator<Item = (usize, usize)>,
    ) -> Result<(Self, Vec<EntryPlace>), Error> {
        let Pattern {
            order,
            blocks,
            rows,
        } = pattern;
        let mut runs: Vec<Run> = Vec::new();
        let mut starts = Vec::with_capacity(blocks.len());
        let mut block_of = Vec::with_capacity(order.len());
        let mut next = Start {
            column: 0,
            entries: 0,
            rows: 0,
        };
        for (b, &shape) in blocks.iter().enumerate() {
            match runs.last_mut() {
                Some(run) if run.shape == shape => run.count += 1,
                _ => runs.push(Run {
                    shape,
                    count: 1,
                    first: next,
                }),
            }
            starts.push(next);
            block_of.extend((0..shape.width).map(|_| b));
            next.column += shape.width;
            next.entries += shape.entries();
            next.rows += shape.length;
        }
        let size = next.entries;
        if u32::try_from(size).is_err() {
            let message = "the factor has more than 2³² entries";
            return Err(Error::Factorization(message.into()));
        }

        let rows_of = |b: usize| &rows[starts[b].rows..][..blocks[b].length];
        let start_of = |column: usize| {
            let b = block_of[column];
            starts[b].entries + (column - starts[b].column) * blocks[b].rows()
        };
        let rank = inverse(&order);
        let place = |(i, j): (usize, usize)| {
            let (i, j) = (rank[i] as usize, rank[j] as usize);
            let (row, column) = (i.max(j), i.min(j));
            let b = block_of[column];
            let within = if row < starts[b].column + blocks[b].width {
                row - starts[b].column
            } else {
                let k = rows_of(b).binary_search(&(row as u32));
                blocks[b].width + k.expect("L contains the pattern of the matrix")
            };
            EntryPlace((start_of(column) + within) as u32)
        };
        let entries = entries.map(place).collect();

        let mut targets = Vec::with_capacity(rows.len());
        let mut places = Vec::with_capacity(rows.len());
        for b in 0..blocks.len() {
            let mut own = rows_of(b);
            while let Some(&row) = own.first() {
                let changed = block_of[row as usize];
                let (first, width) = (starts[changed].column as u32, blocks[changed].width);
                let columns = own.partition_point(|&row| row < first + width as u32);
                for (k, &row) in own[..columns].iter().enumerate() {
                    targets.push(Target {
                        entries: start_of(row as usize) as u32,
                        places: (places.len() + k) as u32,
                    });
                }
                places.extend(own[..columns].iter().map(|row| row - first));
                let mut below = zip(width as u32.., rows_of(changed));
                for row in &own[columns..] {
                    let found = below.find(|(_, other)| *other == row);
                    places.push(found.expect("the parent contains the rows of a block").0);
                }
                own = &own[columns..];
            }
            // There can be more places than entries, since blocks may share a target.
            if u32::try_from(places.len()).is_err() {
                let message = "the factor has more than 2³² changes of a block by another";
                return Err(Error::Factorization(message.into()));
            }
        }
        let wide = || blocks.iter().filter(|shape| shape.width > NARROW);
        let width = wide().map(|shape| shape.width).max().unwrap_or(0);
        let height = wide().map(Shape::rows).max().unwrap_or(0);
        let factor = Self {
            runs,
            rows,
            targets,
            places,
            values: vec![0.; size],
            scaled: vec![0.; TARGETS * width],
            work: vec![0.; TARGETS * height],
            x: vec![0.; order.len()],
            order,
        };
        Ok((factor, entries))
    }

    /// Approximate work of eliminating each column and of a full solve.
    /// For d entries below a pivot, scale d entries and update d(d+1)/2
    /// pairs. Both triangular substitutions touch d entries apiece.
    pub fn work(&self) -> (f64, f64) {
        let (mut factor, mut solve) = (0., 0.);
        for run in &self.runs {
            for d in run.shape.length..run.shape.rows() {
                let d = d as f64;
                factor += run.count as f64 * (1. + d + d * (d + 1.));
                solve += run.count as f64 * (1. + 4. * d);
            }
        }
        (factor, solve)
    }

    /// Zeroes all stored entries and returns a view indexed by [`EntryPlace`].
    pub fn clear_values(&mut self, deadline: Deadline) -> Result<ValuesMut<'_>, FactorError> {
        // This takes long for a large factor, above all the first time.
        for part in self.values.chunks_mut(1 << 20) {
            if deadline.passed() {
                return Err(FactorError::TimeLimit);
            }
            part.fill(0.);
        }
        Ok(ValuesMut(&mut self.values))
    }

    /// Adds `shift` to the size of each pivot.
    pub fn factorize(&mut self, shift: f64, deadline: Deadline) -> Result<(), FactorError> {
        let Self {
            runs,
            targets,
            places,
            values,
            scaled,
            work,
            ..
        } = self;
        runs.iter().try_for_each(|run| {
            with_shape!(
                run,
                eliminate(values, targets, places, shift, deadline),
                run.eliminate_wide(values, targets, places, shift, [scaled, work], deadline)
            )
        })
    }

    /// Replaces the right-hand side `b` by the solution.
    pub fn solve(&mut self, b: &mut [f64]) {
        let Self {
            order,
            runs,
            rows,
            values,
            work,
            x,
            ..
        } = self;
        for (x, &j) in zip(&mut *x, &*order) {
            *x = b[j as usize];
        }
        for run in runs.iter() {
            with_shape!(
                run,
                substitute(values, rows, x),
                run.substitute_wide(values, rows, x, work)
            );
        }
        for run in runs.iter().rev() {
            with_shape!(
                run,
                substitute_back(values, rows, x),
                run.substitute_back_wide(values, rows, x, work)
            );
        }
        for (x, &j) in zip(&*x, &*order) {
            b[j as usize] = *x;
        }
    }
}

/// Subtracts the changes of one column from the entries behind `end`.
#[inline(always)]
fn subtract(
    later: &mut [f64],
    end: usize,
    target: Target,
    places: &[u32],
    changes: impl ExactSizeIterator<Item = f64>,
) {
    let places = &places[target.places as usize..][..changes.len()];
    let column = &mut later[target.entries as usize - end..];
    for (&place, change) in zip(places, changes) {
        column[place as usize] -= change;
    }
}

impl Run {
    fn starts(&self) -> impl Iterator<Item = Start> + use<> {
        let (first, shape) = (self.first, self.shape);
        (0..self.count).map(move |k| Start {
            column: first.column + k * shape.width,
            entries: first.entries + k * shape.entries(),
            rows: first.rows + k * shape.length,
        })
    }

    /// Factorizes the blocks and subtracts their products from the later ones.
    #[inline(always)]
    fn eliminate<const W: usize>(
        &self,
        length: usize,
        values: &mut [f64],
        targets: &[Target],
        places: &[u32],
        shift: f64,
        deadline: Deadline,
    ) -> Result<(), FactorError> {
        let height = W + length;
        let mut regular = true;
        for start in self.starts() {
            if length >= LONG && deadline.passed() {
                return Err(FactorError::TimeLimit);
            }
            let end = start.entries + W * height;
            let (block, later) = values[start.entries..].split_at_mut(W * height);
            regular &= dense::eliminate_panel(block, height, shift, 0, W);
            let targets = &targets[start.rows..][..length];
            for b in 0..length {
                let u = columns::<W>(&block[W + b..], height, length - b);
                let factors = from_fn(|j| u[j][0] * block[j * height + j]);
                let changes = (0..length - b).map(|a| row_product(u, a, &factors));
                subtract(later, end, targets[b], places, changes);
            }
            dense::scale(block, W, height);
        }
        regular.then_some(()).ok_or(FactorError::Singular)
    }

    /// The same with buffered products, which are faster for many columns.
    fn eliminate_wide(
        &self,
        values: &mut [f64],
        targets: &[Target],
        places: &[u32],
        shift: f64,
        [scaled, work]: [&mut [f64]; 2],
        deadline: Deadline,
    ) -> Result<(), FactorError> {
        let Shape { width, length, .. } = self.shape;
        let height = width + length;
        for start in self.starts() {
            let end = start.entries + width * height;
            let (block, later) = values[start.entries..].split_at_mut(width * height);
            dense::eliminate(block, width, height, shift, scaled, work, deadline)?;
            let targets = &targets[start.rows..][..length];
            for (group, targets) in targets.chunks(TARGETS).enumerate() {
                if length >= LONG && deadline.passed() {
                    return Err(FactorError::TimeLimit);
                }
                let first = width + group * TARGETS;
                let count = targets.len();
                dense::outer_product(block, width, height, first, count, scaled, work);
                let changes = work.chunks_exact(height - first);
                for (b, (changes, &target)) in zip(changes, targets).enumerate() {
                    subtract(later, end, target, places, changes[b..].iter().copied());
                }
            }
            dense::scale(block, width, height);
        }
        Ok(())
    }

    /// Solves with `L` and subtracts the products with `M` from the later rows.
    #[inline(always)]
    fn substitute<const W: usize>(
        &self,
        length: usize,
        values: &[f64],
        rows: &[u32],
        x: &mut [f64],
    ) {
        let height = W + length;
        for start in self.starts() {
            let block = &values[start.entries..][..W * height];
            let mut y: [f64; W] = from_fn(|j| x[start.column + j]);
            if W > 1 {
                dense::substitute::<W>(block, height, &mut y);
                x[start.column..][..W].copy_from_slice(&y);
            }
            let m = columns::<W>(&block[W..], height, length);
            for (a, &row) in rows[start.rows..][..length].iter().enumerate() {
                x[row as usize] -= row_product(m, a, &y);
            }
        }
    }

    fn substitute_wide(&self, values: &[f64], rows: &[u32], x: &mut [f64], work: &mut [f64]) {
        let Shape { width, length, .. } = self.shape;
        for start in self.starts() {
            let block = &values[start.entries..][..self.shape.entries()];
            let y = &mut work[..width + length];
            let own = &mut x[start.column..][..width];
            y[..width].copy_from_slice(own);
            y[width..].fill(0.);
            dense::substitute_wide(block, width, y);
            own.copy_from_slice(&y[..width]);
            for (change, &row) in zip(&y[width..], &rows[start.rows..]) {
                x[row as usize] += change;
            }
        }
    }

    /// Solves with `D`, `Mᵀ` and `Lᵀ`.
    #[inline(always)]
    fn substitute_back<const W: usize>(
        &self,
        length: usize,
        values: &[f64],
        rows: &[u32],
        x: &mut [f64],
    ) {
        let height = W + length;
        for start in self.starts() {
            let block = &values[start.entries..][..W * height];
            let mut y: [f64; W] = from_fn(|j| x[start.column + j] * block[j * height + j]);
            let m = columns::<W>(&block[W..], height, length);
            for (a, &row) in rows[start.rows..][..length].iter().enumerate() {
                let x = x[row as usize];
                for j in 0..W {
                    y[j] -= m[j][a] * x;
                }
            }
            dense::substitute_back::<W>(block, height, &mut y);
            x[start.column..][..W].copy_from_slice(&y);
        }
    }

    fn substitute_back_wide(&self, values: &[f64], rows: &[u32], x: &mut [f64], work: &mut [f64]) {
        let Shape { width, length, .. } = self.shape;
        for start in self.starts() {
            let block = &values[start.entries..][..self.shape.entries()];
            let y = &mut work[..width + length];
            for (j, y) in y[..width].iter_mut().enumerate() {
                *y = x[start.column + j] * block[j * (width + length) + j];
            }
            for (y, &row) in zip(&mut y[width..], &rows[start.rows..]) {
                *y = x[row as usize];
            }
            dense::substitute_back_wide(block, width, y);
            x[start.column..][..width].copy_from_slice(&y[..width]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    /// The factor of a full matrix, divided into blocks of the given widths, with the
    /// values of `n I + 1 1ᵀ`.
    fn full(widths: &[usize]) -> Factor {
        let n: usize = widths.iter().sum();
        let (mut blocks, mut rows, mut end) = (Vec::new(), Vec::new(), 0);
        for (height, &width) in widths.iter().enumerate() {
            end += width;
            rows.extend(end as u32..n as u32);
            blocks.push(Shape {
                height,
                width,
                length: n - end,
            });
        }
        let pattern = Pattern {
            order: (0..n as u32).collect(),
            blocks,
            rows,
        };
        let entries = (0..n).flat_map(|j| (0..=j).map(move |i| (i, j)));
        let (mut factor, places) = Factor::new(pattern, entries.clone()).unwrap();
        let mut values = factor.clear_values(Deadline(None)).unwrap();
        for (place, (i, j)) in zip(places, entries) {
            values[place] = if i == j { n as f64 + 1. } else { 1. };
        }
        factor
    }

    #[test]
    fn long_eliminations_end_at_the_deadline() {
        let expired = Deadline(Some(Instant::now()));
        // Only the first block of each is long enough to look at the clock: a narrow and
        // a wide one with many rows below them, and one with several panels.
        let short = [10; 13];
        let after = |width| [&[width][..], &short].concat();
        for widths in [after(1), after(10), vec![40]] {
            assert_eq!(
                full(&widths).factorize(0., expired),
                Err(FactorError::TimeLimit),
                "{widths:?}"
            );

            let mut factor = full(&widths);
            assert_eq!(factor.factorize(0., Deadline(None)), Ok(()));
            // The sum of each row is `2 n`.
            let n = factor.x.len();
            let mut x = vec![2. * n as f64; n];
            factor.solve(&mut x);
            assert!(x.iter().all(|x| (x - 1.).abs() < 1e-13), "{widths:?}");
        }
        // Short ones do not look at it.
        assert_eq!(full(&short[1..]).factorize(0., expired), Ok(()));
    }
}
