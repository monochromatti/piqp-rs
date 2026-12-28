//! The elimination order.
//!
//! Eliminating a node of the graph of a matrix connects all its neighbours. An order
//! of approximate minimum degree (AMD; Amestoy, Davis and Duff, 1996) keeps these new
//! connections few. `faer` finds one, but its time grows with the square of the
//! number of rows in which a variable appears.
//!
//! In some problems, many rows limit the same few variables. Eliminating one of these
//! rows connects the variables, and eliminating the others then adds nothing. All of
//! them can go first, which leaves a smaller graph for AMD. Rows that differ from
//! their neighbours stay in it: to eliminate all rows first would lose accuracy, as
//! with [`KktForm::CondenseAll`](crate::KktForm::CondenseAll).

use crate::Error;
use crate::sparse::CscMatrix;
use faer::dyn_stack::{MemBuffer, MemStack};
use faer::sparse::SymbolicSparseColMatRef;
use faer::sparse::linalg::amd;

/// A group of `c` rows leaves if it has at most this times `c` variables. Their new
/// connections then do not outnumber those of the rows by much.
const VARIABLES_PER_ROW: usize = 4;

/// Chooses the order for a symmetric matrix, given by its upper triangle.
pub(super) fn elimination_order(upper: &CscMatrix) -> Result<Vec<u32>, Error> {
    let n = upper.ncols();
    let rows = |j: usize| &upper.row_idx()[upper.col_ptr()[j]..upper.col_ptr()[j + 1]];
    let neighbours = |j: usize| rows(j).strip_suffix(&[j]).unwrap_or(rows(j));

    // The column of a node without later neighbours holds all of them. Two such nodes
    // are not neighbours.
    let mut last = vec![true; n];
    for j in 0..n {
        neighbours(j).iter().for_each(|&i| last[i] = false);
    }
    let same = |&i: &usize, &j: &usize| last[i] && last[j] && neighbours(i) == neighbours(j);
    let nodes: Vec<usize> = (0..n).collect();
    let (mut first, mut rest, mut edges) = (Vec::new(), Vec::new(), Vec::new());
    for group in nodes.chunk_by(same) {
        let around = neighbours(group[0]);
        if group.len() > 1 && around.len() <= VARIABLES_PER_ROW * group.len() {
            first.extend(group.iter().map(|&j| j as u32));
            for (k, &j) in around.iter().enumerate() {
                edges.extend(around[..k].iter().map(|&i| (i, j)));
            }
        } else {
            rest.extend(group);
        }
    }
    if first.is_empty() {
        return minimum_degree(upper);
    }

    // The others keep their sequence in the smaller graph.
    let mut rank = vec![0; n];
    for (k, &j) in rest.iter().enumerate() {
        rank[j] = k;
        edges.extend(neighbours(j).iter().map(|&i| (i, j)));
    }
    for (i, j) in &mut edges {
        (*i, *j) = (rank[*i], rank[*j]);
    }
    let (graph, _) = CscMatrix::from_places(rest.len(), rest.len(), edges);
    first.extend(
        minimum_degree(&graph)?
            .iter()
            .map(|&k| rest[k as usize] as u32),
    );
    Ok(first)
}

/// The order of approximate minimum degree for a graph, given by one direction of
/// each edge. Entries on the diagonal do not matter.
fn minimum_degree(graph: &CscMatrix) -> Result<Vec<u32>, Error> {
    let n = graph.ncols();
    let narrow = |v: &[usize]| -> Vec<u32> { v.iter().map(|&i| i as u32).collect() };
    let (col_ptr, row_idx) = (narrow(graph.col_ptr()), narrow(graph.row_idx()));
    let pattern = SymbolicSparseColMatRef::new_checked(n, n, &col_ptr, None, &row_idx);
    let mut work = MemBuffer::new(amd::order_scratch::<u32>(n, row_idx.len()));
    let (mut order, mut inverse) = (vec![0; n], vec![0; n]);
    let stack = MemStack::new(&mut work);
    amd::order(
        &mut order,
        &mut inverse,
        pattern,
        amd::Control::default(),
        stack,
    )
    .map_err(|error| Error::Factorization(error.to_string()))?;
    Ok(order)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn order(n: usize, edges: &[(usize, usize)]) -> Vec<u32> {
        let (upper, _) = CscMatrix::from_places(n, n, edges.to_vec());
        let order = elimination_order(&upper).unwrap();
        let mut sorted = order.clone();
        sorted.sort_unstable();
        assert!(sorted.into_iter().eq(0..n as u32), "{order:?}");
        order
    }

    #[test]
    fn every_node_has_one_place() {
        assert!(order(0, &[]).is_empty());
        order(3, &[]);
        order(4, &[(0, 0), (0, 1), (1, 1), (0, 3), (2, 3)]);
        // All nodes but one go first.
        order(4, &[(0, 1), (0, 2), (0, 3)]);
    }

    #[test]
    fn repeated_rows_go_first() {
        // Rows 5 and 6 limit the variables 0 to 3, and row 4 also limits none.
        let rows = |r| (0..4).map(move |j| (j, r));
        let edges: Vec<_> = rows(5).chain(rows(6)).collect();
        assert_eq!(order(7, &edges)[..2], [5, 6]);
        // One row alone is left to AMD, which starts with the variables.
        assert_ne!(order(5, &rows(4).collect::<Vec<_>>())[0], 4);
    }
}
