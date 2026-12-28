//! Steers a chain of masses against random disturbances, with and without warm
//! starts.
//!
//! ```sh
//! cargo run --release --example predictive_control
//! ```
//!
//! Springs connect the masses to their neighbors and to two walls, and a force of
//! limited size acts between each pair of masses (Wang and Boyd, "Fast model
//! predictive control using online optimization", 2010). In every period, the
//! controller minimizes the sum of squared states and forces over a horizon,
//! applies the first forces and measures the new state. Consecutive problems
//! differ only in the measured state, which enters `b`.

use piqp::{CscMatrix, Problem, Settings, Solution, Solver, Status};
use std::time::{Duration, Instant};

const MASSES: usize = 6;
const FORCES: usize = MASSES / 2;
/// Positions and velocities.
const STATES: usize = 2 * MASSES;
/// Periods that the controller looks ahead.
const HORIZON: usize = 30;
const PERIODS: usize = 200;
/// Length of a period, in units of `√(mass / stiffness)`.
const PERIOD: f64 = 0.5;

/// The states follow from the previous states and the forces.
struct Dynamics {
    states: [[f64; STATES]; STATES],
    forces: [[f64; FORCES]; STATES],
}

fn main() -> Result<(), piqp::Error> {
    let dynamics = Dynamics::new();
    println!("disturbance  start    iterations  microseconds");
    for disturbance in [0.5, 0.1, 0.01] {
        for start in ["cold", "warm", "shifted"] {
            let (iterations, time) = simulate(&dynamics, disturbance, start)?;
            let mean = iterations as f64 / PERIODS as f64;
            let time = time.as_secs_f64() / PERIODS as f64 * 1e6;
            println!("{disturbance:<11}  {start:<7}  {mean:>10.1}  {time:>12.0}");
        }
    }
    Ok(())
}

/// Runs the controlled chain. Returns the iterations and time of all solves.
fn simulate(
    dynamics: &Dynamics,
    disturbance: f64,
    start: &str,
) -> Result<(usize, Duration), piqp::Error> {
    let mut problem = dynamics.problem()?;
    let settings = Settings {
        warm_start: start == "warm",
        ..Settings::default()
    };
    let mut solver = Solver::new(&problem, settings)?;
    let mut guess = solver.solve().clone();
    let mut state = [0.; STATES];
    let mut random = 1u64;
    let (mut iterations, mut time) = (0, Duration::ZERO);
    for _ in 0..PERIODS {
        problem.b[..STATES].copy_from_slice(&dynamics.advance(&state, &[0.; FORCES]));
        let clock = Instant::now();
        solver.update(&problem)?;
        let solution = if start == "shifted" {
            solver.solve_from(&guess)?
        } else {
            solver.solve()
        };
        time += clock.elapsed();
        iterations += solution.info.iterations;
        assert_eq!(solution.status, Status::Solved);

        let forces = &solution.x[HORIZON * STATES..][..FORCES];
        state = dynamics.advance(&state, forces);
        for velocity in &mut state[MASSES..] {
            // A linear congruential generator gives repeatable numbers in [-1, 1).
            random = random
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            *velocity += disturbance * ((random >> 33) as f64 / (1u64 << 30) as f64 - 1.);
        }
        guess.clone_from(solution);
        shift(&mut guess);
    }
    Ok((iterations, time))
}

/// Moves a plan forward by one period. The last period stays the same.
fn shift(plan: &mut Solution) {
    for variables in [&mut plan.x, &mut plan.x_lower_z, &mut plan.x_upper_z] {
        let (states, forces) = variables.split_at_mut(HORIZON * STATES);
        states.copy_within(STATES.., 0);
        forces.copy_within(FORCES.., 0);
    }
    plan.y.copy_within(STATES.., 0);
}

impl Dynamics {
    /// Integrates the motion over one period with constant forces.
    fn new() -> Self {
        let unit = |i: usize, j: usize| f64::from(u8::from(i == j));
        let mut out = Self {
            states: [[0.; STATES]; STATES],
            forces: [[0.; FORCES]; STATES],
        };
        for j in 0..STATES + FORCES {
            let mut state = std::array::from_fn(|i| unit(i, j));
            let forces = std::array::from_fn(|k| unit(STATES + k, j));
            let steps = 1000;
            for _ in 0..steps {
                state = midpoint(&state, &forces, PERIOD / steps as f64);
            }
            for (i, value) in state.into_iter().enumerate() {
                if j < STATES {
                    out.states[i][j] = value;
                } else {
                    out.forces[i][j - STATES] = value;
                }
            }
        }
        out
    }

    fn advance(&self, state: &[f64; STATES], forces: &[f64]) -> [f64; STATES] {
        let dot = |row: &[f64], v: &[f64]| -> f64 { row.iter().zip(v).map(|(a, b)| a * b).sum() };
        std::array::from_fn(|i| dot(&self.states[i], state) + dot(&self.forces[i], forces))
    }

    /// The variables are the states of all periods, and then the forces.
    fn problem(&self) -> Result<Problem, piqp::Error> {
        let n = HORIZON * (STATES + FORCES);
        let mut entries = Vec::new();
        for period in 0..HORIZON {
            for i in 0..STATES {
                let row = period * STATES + i;
                entries.push((row, row, 1.));
                if period > 0 {
                    let previous = (period - 1) * STATES;
                    entries.extend((0..STATES).map(|j| (row, previous + j, -self.states[i][j])));
                }
                let first = HORIZON * STATES + period * FORCES;
                entries.extend((0..FORCES).map(|j| (row, first + j, -self.forces[i][j])));
            }
        }
        let a = CscMatrix::from_triplets(HORIZON * STATES, n, entries)?;
        let identity = CscMatrix::from_triplets(n, n, (0..n).map(|j| (j, j, 1.)))?;
        let limit = |j| if j < HORIZON * STATES { 4. } else { 0.5 };
        Ok(Problem::new(identity, vec![0.; n])
            .equalities(a, vec![0.; HORIZON * STATES])
            .bounds(
                (0..n).map(|j| -limit(j)).collect(),
                (0..n).map(limit).collect(),
            ))
    }
}

/// One step of the midpoint rule.
fn midpoint(state: &[f64; STATES], forces: &[f64; FORCES], step: f64) -> [f64; STATES] {
    let slope = |state: &[f64; STATES]| -> [f64; STATES] {
        std::array::from_fn(|i| {
            let Some(mass) = i.checked_sub(MASSES) else {
                return state[MASSES + i];
            };
            let left = if mass > 0 { state[mass - 1] } else { 0. };
            let right = if mass + 1 < MASSES {
                state[mass + 1]
            } else {
                0.
            };
            let push = if mass % 2 == 0 { 1. } else { -1. };
            left + right - 2. * state[mass] + push * forces[mass / 2]
        })
    };
    let first = slope(state);
    let middle = std::array::from_fn(|i| state[i] + 0.5 * step * first[i]);
    let second = slope(&middle);
    std::array::from_fn(|i| state[i] + step * second[i])
}
