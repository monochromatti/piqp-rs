//! Build the symbolic KKT matrix one column at a time, then locate its terms in the factor.

use super::Elimination;
use crate::Error;
use crate::ldlt::{EntryPlace, Ldlt, check_pattern_size};
use crate::scaled::ScaledProblem;
use crate::settings::Deadline;
use crate::sparse::UpperPattern;
use std::alloc::Layout;
use std::iter::zip;
use std::ops::Range;

pub(super) struct Assembly {
    pub factors: Ldlt,
    pub hessian: Vec<EntryPlace>,
    pub blocks: [Vec<EntryPlace>; 2],
    pub diagonal: Vec<EntryPlace>,
    pub cached: [usize; 2],
    pub swaps: Vec<(usize, usize)>,
}

#[derive(Default)]
struct Counts {
    terms: usize,
    cached: usize,
    kept_rows: usize,
    kept_entries: usize,
    condensed_entries: usize,
}

impl Counts {
    fn new(rows: &[usize], elimination: Elimination, deadline: Deadline) -> Result<Self, Error> {
        let mut counts = Self::default();
        for w in rows.windows(2) {
            deadline.check()?;
            let width = w[1] - w[0];
            let terms = if elimination.eliminates(width) {
                // Every pair in a single row is a distinct pattern entry.
                let terms = usize::try_from(triangular(width)).map_err(|_| size_overflow())?;
                check_pattern_size(terms)?;
                check_array::<usize>(terms)?;
                counts.condensed_entries += width;
                if elimination.caches(width) {
                    counts.cached = add(counts.cached, terms)?;
                }
                terms
            } else {
                counts.kept_rows += 1;
                counts.kept_entries += width;
                width
            };
            counts.terms = add(counts.terms, terms)?;
        }
        Ok(counts)
    }
}

/// Either an explicit row or the prefix of a condensed row for one variable.
/// In both cases the destinations occupy consecutive slots within its block.
#[derive(Clone, Default)]
struct RowTerms {
    block: usize,
    entries: Range<usize>,
    first_term: usize,
}

struct Columns<'a> {
    problem: &'a ScaledProblem,
    prefix_ptr: Vec<usize>,
    prefixes: Vec<RowTerms>,
    kept: Vec<RowTerms>,
}

impl Columns<'_> {
    /// Visits `(matrix row, output slice, index within that slice)` in a KKT column.
    fn visit(
        &self,
        j: usize,
        deadline: Deadline,
        mut add: impl FnMut(usize, usize, usize) -> Result<(), Error>,
    ) -> Result<(), Error> {
        deadline.check()?;
        let rows = [&self.problem.at, &self.problem.gt];
        if j < self.problem.n {
            let p = &self.problem.hessian;
            let entries = p.col_ptr()[j]..p.col_ptr()[j + 1];
            for k in entries {
                add(p.row_idx()[k], 0, k)?;
            }
            let starts = self.prefix_ptr.get(j..j + 2).unwrap_or(&[0, 0]);
            let mut since_check = 0;
            for prefix in &self.prefixes[starts[0]..starts[1]] {
                let indices = &rows[prefix.block].row_idx()[prefix.entries.clone()];
                let mut term = prefix.first_term..;
                for chunk in indices.chunks(16_384) {
                    since_check += chunk.len();
                    if since_check >= 16_384 {
                        deadline.check()?;
                        since_check = chunk.len();
                    }
                    for (&i, k) in zip(chunk, &mut term) {
                        add(i, prefix.block + 1, k)?;
                    }
                }
            }
        } else {
            let row = &self.kept[j - self.problem.n];
            let indices = &rows[row.block].row_idx()[row.entries.clone()];
            for (&i, k) in zip(indices, row.first_term..) {
                add(i, row.block + 1, k)?;
            }
        }
        add(j, 3, j)
    }

    fn pattern(
        &self,
        dimension: usize,
        deadline: Deadline,
    ) -> Result<(Vec<usize>, Vec<usize>), Error> {
        let mut seen = vec![usize::MAX; dimension];
        let mut col_ptr = Vec::with_capacity(dimension + 1);
        let mut row_idx = Vec::new();
        for j in 0..dimension {
            let start = row_idx.len();
            col_ptr.push(start);
            self.visit(j, deadline, |i, _, _| {
                if seen[i] != j {
                    seen[i] = j;
                    check_pattern_size(add(row_idx.len(), 1)?)?;
                    if row_idx.len() == row_idx.capacity() {
                        row_idx.try_reserve(1).map_err(|_| {
                            Error::Factorization("could not grow the KKT pattern".into())
                        })?;
                    }
                    row_idx.push(i);
                }
                Ok(())
            })?;
            row_idx[start..].sort_unstable();
        }
        col_ptr.push(row_idx.len());
        row_idx.shrink_to_fit();
        Ok((col_ptr, row_idx))
    }
}

impl Assembly {
    pub fn new(
        problem: &ScaledProblem,
        eliminate: [Elimination; 2],
        multiplier_starts: [usize; 2],
        memory_limit: Option<usize>,
        deadline: Deadline,
    ) -> Result<Self, Error> {
        let rows = [&problem.at, &problem.gt];
        let counts = [
            Counts::new(rows[0].col_ptr(), eliminate[0], deadline)?,
            Counts::new(rows[1].col_ptr(), eliminate[1], deadline)?,
        ];
        let kept = add(counts[0].kept_rows, counts[1].kept_rows)?;
        let dimension = add(problem.n, kept)?;
        let lengths = [
            problem.hessian.nnz(),
            counts[0].terms,
            counts[1].terms,
            dimension,
        ];
        check_pattern_size(dimension)?;
        if let Some(limit_bytes) = memory_limit {
            let estimated_bytes = estimate(problem.n, lengths, &counts);
            if estimated_bytes > limit_bytes as u128 {
                return Err(Error::SetupMemoryLimit {
                    estimated_bytes: usize::try_from(estimated_bytes).unwrap_or(usize::MAX),
                    limit_bytes,
                });
            }
        }

        let condensed = add(counts[0].condensed_entries, counts[1].condensed_entries)?;
        for len in lengths {
            check_array::<EntryPlace>(len)?;
        }
        check_array::<f64>(counts[0].cached)?;
        check_array::<f64>(counts[1].cached)?;
        check_array::<RowTerms>(condensed.max(kept))?;
        check_array::<usize>(add(dimension, 1)?)?;
        let mut prefix_ptr = Vec::new();
        if condensed != 0 {
            // Count the prefixes in each variable column, then use their starts
            // as write cursors. At the end the cursors are the column ends.
            prefix_ptr.resize(problem.n + 1, 0);
            for (rows, elimination) in zip(rows, eliminate) {
                for w in rows.col_ptr().windows(2) {
                    deadline.check()?;
                    if elimination.eliminates(w[1] - w[0]) {
                        for &j in &rows.row_idx()[w[0]..w[1]] {
                            prefix_ptr[j + 1] += 1;
                        }
                    }
                }
            }
            let mut start = 0;
            for count in &mut prefix_ptr[1..] {
                let next = start + *count;
                *count = start;
                start = next;
            }
        }
        let mut columns = Columns {
            problem,
            prefix_ptr,
            prefixes: vec![RowTerms::default(); condensed],
            kept: Vec::with_capacity(kept),
        };
        let mut swaps = Vec::new();
        for (block, (rows, elimination)) in zip(rows, eliminate).enumerate() {
            let mut first_term = 0;
            let multipliers = problem.n + multiplier_starts[block]..;
            for (multiplier, w) in zip(multipliers, rows.col_ptr().windows(2)) {
                deadline.check()?;
                let entries = w[0]..w[1];
                if elimination.eliminates(entries.len()) {
                    for k in entries.clone() {
                        let j = rows.row_idx()[k];
                        let cursor = &mut columns.prefix_ptr[j + 1];
                        columns.prefixes[*cursor] = RowTerms {
                            block,
                            entries: entries.start..k + 1,
                            first_term,
                        };
                        *cursor += 1;
                        first_term += k + 1 - entries.start;
                    }
                } else {
                    let packed = problem.n + columns.kept.len();
                    if packed != multiplier {
                        swaps.push((packed, multiplier));
                    }
                    let width = entries.len();
                    columns.kept.push(RowTerms {
                        block,
                        first_term,
                        entries,
                    });
                    first_term += width;
                }
            }
            debug_assert_eq!(first_term, counts[block].terms);
        }

        let (col_ptr, row_idx) = columns.pattern(dimension, deadline)?;
        let pattern = UpperPattern {
            col_ptr: &col_ptr,
            row_idx: &row_idx,
        };
        let (factors, unique_places) = Ldlt::new(&pattern, deadline)?;
        deadline.check()?;
        let mut places = lengths.map(|len| vec![EntryPlace::default(); len]);
        let mut lookup = vec![EntryPlace::default(); dimension];
        for (j, w) in col_ptr.windows(2).enumerate() {
            let entries = w[0]..w[1];
            for (&i, &place) in zip(&row_idx[entries.clone()], &unique_places[entries]) {
                lookup[i] = place;
            }
            columns.visit(j, deadline, |i, block, k| {
                places[block][k] = lookup[i];
                Ok(())
            })?;
        }
        let [hessian, equalities, inequalities, diagonal] = places;
        Ok(Self {
            factors,
            hessian,
            blocks: [equalities, inequalities],
            diagonal,
            cached: counts.map(|c| c.cached),
            swaps,
        })
    }
}

/// Estimate assembly workspace (excluding ordering and factorization) and retained
/// maps/products without enumerating any of the condensed pairs.
fn estimate(n: usize, lengths: [usize; 4], counts: &[Counts; 2]) -> u128 {
    let terms: u128 = lengths.into_iter().map(|len| len as u128).sum();
    let sum = |field: fn(&Counts) -> usize| counts.iter().map(|c| field(c) as u128).sum::<u128>();
    let explicit = sum(|c| c.kept_entries) + sum(|c| c.kept_rows);
    let unique = terms.min(triangular(n) + explicit).min(u32::MAX as u128);
    let arrays = [
        (terms, size_of::<EntryPlace>()),
        (sum(|c| c.cached), size_of::<f64>()),
        // The unique row-index vector grows geometrically; also allow for its map.
        (unique, 2 * (size_of::<usize>() + size_of::<EntryPlace>())),
        (
            lengths[3] as u128 + 1,
            2 * size_of::<usize>() + size_of::<EntryPlace>(),
        ),
        (
            if counts.iter().any(|c| c.condensed_entries != 0) {
                n as u128 + 1
            } else {
                0
            },
            size_of::<usize>(),
        ),
        (sum(|c| c.condensed_entries), size_of::<RowTerms>()),
        (
            sum(|c| c.kept_rows),
            size_of::<RowTerms>() + 4 * size_of::<(usize, usize)>(),
        ),
    ];
    arrays
        .into_iter()
        .map(|(len, width)| len * width as u128)
        .sum()
}

fn triangular(width: usize) -> u128 {
    let width = width as u128;
    width * (width + 1) / 2
}

fn add(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_add(b).ok_or_else(size_overflow)
}

fn check_array<T>(len: usize) -> Result<(), Error> {
    Layout::array::<T>(len).map(|_| ()).map_err(|_| {
        Error::Factorization("KKT setup array exceeds the allocation size limit".into())
    })
}

fn size_overflow() -> Error {
    Error::Factorization("KKT setup size overflows usize".into())
}
