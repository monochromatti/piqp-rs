//! Repeated solves run inside control loops, where memory allocation is not
//! acceptable. This file holds one test only, because the count covers the whole
//! process.

use piqp::{CscMatrix, KktForm, Problem, Settings, Solver, Status};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

static ALLOCATIONS: AtomicUsize = AtomicUsize::new(0);

struct Counting;

// SAFETY: every call goes to the system allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// A chain of `n` variables whose neighbours may differ by at most one. With
/// `dense`, the curvature couples all variables. The matrix is then large and full
/// enough for the factorization to work on dense blocks.
fn chain(n: usize, dense: bool, upper: f64, singleton: bool) -> Problem {
    let mut entries: Vec<_> = (0..n).map(|j| (j, j, 2.)).collect();
    if dense {
        entries.extend((0..n).flat_map(|j| (0..j).map(move |i| (i, j, 1.))));
    }
    let p = CscMatrix::from_triplets(n, n, entries).unwrap();
    let c = (0..n).map(|j| 9. * (j as f64).sin()).collect();
    let offset = usize::from(singleton);
    let differences = (0..n - 1).flat_map(|i| [(i + offset, i, -1.), (i + offset, i + 1, 1.)]);
    let rows = n - 1 + offset;
    let singleton = singleton.then_some((0, 0, 1.));
    let g = CscMatrix::from_triplets(rows, n, singleton.into_iter().chain(differences)).unwrap();
    let a = CscMatrix::from_triplets(1, n, (0..n).map(|j| (0, j, 1.))).unwrap();
    Problem::new(p, c)
        .equalities(a, vec![1.])
        .inequalities(g, vec![-1.; rows], vec![1.; rows])
        .bounds(vec![-2.; n], vec![upper; n])
}

#[test]
fn updates_and_solves_allocate_nothing() {
    let forms = [
        KktForm::CondenseInequalitiesUpTo(1),
        KktForm::Full,
        KktForm::CondenseEqualities,
        KktForm::CondenseInequalities,
        KktForm::CondenseAll,
    ];
    // Products of dense blocks use a buffer that is created once per thread.
    let dense = chain(300, true, 1.5, false);
    let mut solver = Solver::new(&dense, Settings::default()).unwrap();
    assert_eq!(solver.solve().status, Status::Solved);

    for (n, dense) in [(80, false), (300, true)] {
        for kkt_form in forms {
            let selective = kkt_form == KktForm::CondenseInequalitiesUpTo(1);
            for always_refine in [false, true] {
                // The first problem has fewer limits than the second.
                let first = chain(n, dense, f64::INFINITY, selective);
                let second = chain(n, dense, 1.5, selective);
                let settings = Settings {
                    kkt_form,
                    always_refine,
                    ..Settings::default()
                };
                let mut solver = Solver::new(&first, settings).unwrap();
                let guess = vec![0.; n];
                let warm = Settings {
                    warm_start: true,
                    ..settings
                };
                let mut nearby = first.clone();
                nearby.c[0] += 0.0001;
                let before = ALLOCATIONS.load(Ordering::Relaxed);
                let solved = [
                    solver.solve().status,
                    {
                        solver.update(&second).unwrap();
                        solver.solve().status
                    },
                    solver.solve_from_x(&guess).unwrap().status,
                    {
                        solver.set_settings(warm).unwrap();
                        solver.update(&first).unwrap();
                        solver.solve().status
                    },
                    {
                        solver.update(&nearby).unwrap();
                        solver.solve().status
                    },
                ];
                let after = ALLOCATIONS.load(Ordering::Relaxed);
                assert_eq!(solved, [Status::Solved; 5]);
                assert_eq!(after - before, 0, "{kkt_form:?}, dense {dense}");
            }
        }
    }

    // An exact equality at the tolerance cannot be decided by the fast bound.
    let problem = Problem::new(CscMatrix::zeros(1, 1), vec![0.])
        .equalities(CscMatrix::from_rows(&[[1.]]), vec![0.]);
    let settings = Settings {
        max_iter: 0,
        eps_abs: 1.,
        eps_rel: 0.,
        ..Settings::default()
    };
    let mut solver = Solver::new(&problem, settings).unwrap();
    let mut guess = solver.solution().clone();
    guess.y[0] = 1.;
    let before = ALLOCATIONS.load(Ordering::Relaxed);
    let status = solver.solve_from(&guess).unwrap().status;
    assert_eq!(ALLOCATIONS.load(Ordering::Relaxed) - before, 0);
    assert_eq!(status, Status::Solved);
}
