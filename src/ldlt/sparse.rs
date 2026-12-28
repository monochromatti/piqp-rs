//! Factorization of matrices whose factor has few entries in each column.
//!
//! With `d` the pivot of a column and `u` its entries below, eliminating it changes the
//! columns to its right by
//!
//! ```text
//! L_ab -= u_a u_b / d,    then    l = u / d.
//! ```
//!
//! For short columns, finding `L_ab` takes longer than changing it. The pattern
//! stays the same, so all these places are found once and stored. In long columns, many
//! of them follow each other, and only the segments are stored.
//!
//! The columns are sorted by their height in the elimination tree, which is the
//! longest way up from a leaf, and then by their number of entries. A column changes
//! only higher ones. Those of equal height and length thus form a [`Run`] whose
//! columns do not depend on each other. One loop with a fixed count of operations
//! serves the whole run, so the processor neither mispredicts the end of each short
//! column nor waits for the pivot of the previous one.

use crate::sparse::sorted_by_key;
use std::iter::zip;
use std::ops::Range;

/// Neighbouring columns with the same number of entries below the diagonal.
struct Run {
    columns: Range<usize>,
    length: usize,
    /// Where the entries and the targets of its first column start.
    entries: usize,
    targets: usize,
}

/// The number of entries up to which a column has a list of targets.
const LISTED: usize = 40;

pub(crate) struct SparseFactors {
    /// The place in the original matrix of each column.
    order: Vec<u32>,
    runs: Vec<Run>,
    /// The row of each entry below the diagonal, increasing in each column.
    rows: Vec<u32>,
    /// The entry that each product `u_a u_b` with `a < b` of a column changes. In
    /// columns with more than [`LISTED`] entries, the length and the first target of
    /// each segment.
    targets: Vec<u32>,
    /// The entries below the diagonal by columns, then the diagonal. Holds the matrix
    /// before the factorization, and `L` and `D⁻¹` after it.
    values: Vec<f64>,
    work: Vec<f64>,
}

/// Runs a kernel on every column of a run. A literal length lets the compiler
/// unroll the loops over the entries.
macro_rules! with_length {
    ($length:expr, $kernel:expr) => {
        match $length {
            0 => $kernel(0),
            1 => $kernel(1),
            2 => $kernel(2),
            3 => $kernel(3),
            4 => $kernel(4),
            5 => $kernel(5),
            6 => $kernel(6),
            length => $kernel(length),
        }
    };
}

/// The number of products `u_a u_b` with `a < b`.
fn pairs(length: usize) -> usize {
    length * length.saturating_sub(1) / 2
}

impl SparseFactors {
    /// Prepares the factorization from the pattern of `L`, which includes the
    /// diagonal. `order` gives the place in the original matrix of each column.
    pub fn new(order: &[u32], col_ptr: &[u32], row_idx: &[u32]) -> Self {
        let n = order.len();
        let below = |j: usize| &row_idx[col_ptr[j] as usize + 1..col_ptr[j + 1] as usize];
        // The first entry below the diagonal is the parent in the elimination tree.
        let mut height = vec![0u32; n];
        for j in 0..n {
            if let Some(&parent) = below(j).iter().min() {
                let above = height[j] + 1;
                let parent = &mut height[parent as usize];
                *parent = above.max(*parent);
            }
        }
        let by_length = sorted_by_key(0..n, n, |j| below(j).len());
        let sorted = sorted_by_key(by_length.into_iter(), n, |j| height[j] as usize);
        let mut rank = vec![0u32; n];
        for (new, &old) in sorted.iter().enumerate() {
            rank[old] = new as u32;
        }

        let mut rows = Vec::with_capacity(row_idx.len() - n);
        let mut start = Vec::with_capacity(n + 1);
        let mut runs: Vec<Run> = Vec::new();
        let mut last_height = 0;
        for (k, &old) in sorted.iter().enumerate() {
            let entries = rows.len();
            start.push(entries);
            rows.extend(below(old).iter().map(|&i| rank[i as usize]));
            rows[entries..].sort_unstable();
            let (length, height) = (rows.len() - entries, height[old]);
            match runs.last_mut() {
                Some(run) if run.length == length && last_height == height => {
                    run.columns.end += 1;
                }
                _ => runs.push(Run {
                    columns: k..k + 1,
                    length,
                    entries,
                    targets: 0,
                }),
            }
            last_height = height;
        }
        start.push(rows.len());

        let listed = runs.iter().filter(|run| run.length <= LISTED);
        let listed = listed.map(|run| run.columns.len() * pairs(run.length));
        let mut targets = Vec::with_capacity(listed.sum());
        for run in &mut runs {
            run.targets = targets.len();
            for entries in run.columns.clone().map(|k| start[k]..start[k + 1]) {
                for a in entries.clone() {
                    // Column `rows[a]` of `L` contains all later rows of this one.
                    let mut place = start[rows[a] as usize];
                    let mut later = &rows[a + 1..entries.end];
                    while let Some(&row) = later.first() {
                        while rows[place] != row {
                            place += 1;
                        }
                        let mut length = 1;
                        if run.length > LISTED {
                            let pairs = zip(later, &rows[place..]);
                            length = pairs.take_while(|(a, b)| a == b).count();
                            targets.push(length as u32);
                        }
                        targets.push(place as u32);
                        place += length;
                        later = &later[length..];
                    }
                }
            }
        }
        Self {
            order: sorted.iter().map(|&j| order[j]).collect(),
            runs,
            targets,
            values: vec![0.; rows.len() + n],
            rows,
            work: vec![0.; n],
        }
    }

    pub fn values_mut(&mut self) -> &mut [f64] {
        &mut self.values
    }

    /// The place among the values of each entry `(i, j)` of the original matrix.
    pub fn places(&self, entries: impl Iterator<Item = (usize, usize)>) -> Vec<u32> {
        let n = self.order.len();
        let mut rank = vec![0; n];
        for (new, &old) in self.order.iter().enumerate() {
            rank[old as usize] = new;
        }
        let mut start = vec![0; n];
        for run in &self.runs {
            for (k, j) in run.columns.clone().enumerate() {
                start[j] = run.entries + k * run.length;
            }
        }
        let place = |(i, j): (usize, usize)| {
            let (row, column) = (rank[i].max(rank[j]), rank[i].min(rank[j]));
            let place = if row == column {
                self.rows.len() + row
            } else {
                let rows = &self.rows[start[column]..];
                let k = rows.iter().position(|&r| r as usize == row);
                start[column] + k.expect("L contains the pattern of the matrix")
            };
            place as u32
        };
        entries.map(place).collect()
    }

    /// Returns false if a pivot is zero or not finite.
    pub fn factorize(&mut self) -> bool {
        let (entries, diagonal) = self.values.split_at_mut(self.rows.len());
        let (rows, targets) = (&self.rows[..], &self.targets[..]);
        let mut regular = true;
        for run in &self.runs {
            if run.length > LISTED {
                regular &= run.eliminate_segments(entries, diagonal, rows, targets);
                continue;
            }
            with_length!(run.length, |length| regular &=
                run.eliminate(length, entries, diagonal, rows, targets));
        }
        regular
    }

    /// Replaces the right-hand side `b` by the solution.
    pub fn solve(&mut self, b: &mut [f64]) {
        let (entries, inverse) = self.values.split_at(self.rows.len());
        let (rows, x) = (&self.rows[..], &mut self.work[..]);
        for (x, &j) in x.iter_mut().zip(&self.order) {
            *x = b[j as usize];
        }
        for run in &self.runs {
            with_length!(run.length, |length| run
                .substitute(length, entries, rows, x));
        }
        for run in self.runs.iter().rev() {
            with_length!(run.length, |length| run
                .substitute_back(length, entries, inverse, rows, x));
        }
        for (x, &j) in x.iter().zip(&self.order) {
            b[j as usize] = *x;
        }
    }
}

impl Run {
    #[inline(always)]
    fn eliminate(
        &self,
        length: usize,
        entries: &mut [f64],
        diagonal: &mut [f64],
        rows: &[u32],
        targets: &[u32],
    ) -> bool {
        // Columns of a run change only entries behind it.
        let end = self.entries + self.columns.len() * length;
        let (entries, later) = entries[self.entries..].split_at_mut(end - self.entries);
        let rows = &rows[self.entries..end];
        let mut regular = true;
        for (k, j) in self.columns.clone().enumerate() {
            let inverse = 1. / diagonal[j];
            regular &= inverse.is_finite() && inverse != 0.;
            diagonal[j] = inverse;
            let u = &mut entries[k * length..][..length];
            let rows = &rows[k * length..][..length];
            let targets = &targets[self.targets + k * pairs(length)..][..pairs(length)];
            let mut product = 0;
            for a in 0..length {
                let l = u[a] * inverse;
                diagonal[rows[a] as usize] -= l * u[a];
                for b in a + 1..length {
                    later[targets[product] as usize - end] -= l * u[b];
                    product += 1;
                }
                u[a] = l;
            }
        }
        regular
    }

    /// The same for columns with segments of targets.
    fn eliminate_segments(
        &self,
        entries: &mut [f64],
        diagonal: &mut [f64],
        rows: &[u32],
        targets: &[u32],
    ) -> bool {
        let mut segments = targets[self.targets..].as_chunks().0.iter();
        let mut regular = true;
        for (k, j) in self.columns.clone().enumerate() {
            let inverse = 1. / diagonal[j];
            regular &= inverse.is_finite() && inverse != 0.;
            diagonal[j] = inverse;
            let start = self.entries + k * self.length;
            let (u, later) = entries[start..].split_at_mut(self.length);
            let rows = &rows[start..][..self.length];
            for (a, &row) in rows.iter().enumerate() {
                let l = u[a] * inverse;
                diagonal[row as usize] -= l * u[a];
                let mut factors = &u[a + 1..];
                while !factors.is_empty() {
                    let &[length, target] = segments.next().expect("all products have a target");
                    let (now, next) = factors.split_at(length as usize);
                    let changed = &mut later[target as usize - start - self.length..];
                    for (changed, u) in zip(changed, now) {
                        *changed -= l * u;
                    }
                    factors = next;
                }
                u[a] = l;
            }
        }
        regular
    }

    /// Solves with the columns of `L`.
    #[inline(always)]
    fn substitute(&self, length: usize, entries: &[f64], rows: &[u32], x: &mut [f64]) {
        for (k, j) in self.columns.clone().enumerate() {
            let start = self.entries + k * length;
            let (l, rows) = (&entries[start..][..length], &rows[start..][..length]);
            let xj = x[j];
            for a in 0..length {
                x[rows[a] as usize] -= l[a] * xj;
            }
        }
    }

    /// Solves with `D` and the columns of `L`, now rows of `Lᵀ`.
    #[inline(always)]
    fn substitute_back(
        &self,
        length: usize,
        entries: &[f64],
        inverse: &[f64],
        rows: &[u32],
        x: &mut [f64],
    ) {
        for (k, j) in self.columns.clone().enumerate() {
            let start = self.entries + k * length;
            let (l, rows) = (&entries[start..][..length], &rows[start..][..length]);
            let mut xj = x[j] * inverse[j];
            for a in 0..length {
                xj -= l[a] * x[rows[a] as usize];
            }
            x[j] = xj;
        }
    }
}
