use symrs_core::{Expr, Symbol};

use super::super::expressions::{
    add, complement, exp, int, log, mul, positive, pow, probability, rat, real, sqrt, sub,
};
use super::{CumulantGeneratingFunction, LargeDeviationError, reject_tilt};

/// Limiting scaled CGF of the time average of a state reward in a two-state CTMC.
/// `rates = [q01, q10]` are strictly positive. Tilting adds `t * diag(rewards)`
/// to the generator. The returned value is the larger real eigenvalue.
pub fn ctmc_occupation_cgf(
    tilt: Symbol,
    rates: [Expr; 2],
    rewards: [Expr; 2],
) -> Result<CumulantGeneratingFunction, LargeDeviationError> {
    let [u, v] = tilt_rewards(&tilt, &rates, rewards)?;
    let [a, b] = switching(rates, false)?;
    let value = larger_eigenvalue(sub(u, a.clone()), sub(v, b.clone()), mul([a, b]));
    Ok(CumulantGeneratingFunction::certified(tilt, value))
}

/// Limiting scaled CGF of the empirical average of a state reward in a two-state
/// DTMC. `switching_probabilities = [p01, p10]` are in `(0, 1]`. Uses arrival-state
/// rewards: the tilted matrix is `P * diag(exp(t * rewards))`. The result is the
/// logarithm of its Perron root, also for the period-two chain.
pub fn dtmc_occupation_cgf(
    tilt: Symbol,
    switching_probabilities: [Expr; 2],
    rewards: [Expr; 2],
) -> Result<CumulantGeneratingFunction, LargeDeviationError> {
    let [u, v] = tilt_rewards(&tilt, &switching_probabilities, rewards)?.map(exp);
    let [a, b] = switching(switching_probabilities, true)?;
    let value = larger_eigenvalue(
        mul([complement(a.clone()), u.clone()]),
        mul([complement(b.clone()), v.clone()]),
        mul([a, b, u, v]),
    );
    Ok(CumulantGeneratingFunction::certified(tilt, log(value)))
}

fn tilt_rewards(
    tilt: &Symbol,
    switching: &[Expr; 2],
    [first, second]: [Expr; 2],
) -> Result<[Expr; 2], LargeDeviationError> {
    for value in switching.iter().chain([&first, &second]) {
        reject_tilt(value, tilt)?;
    }
    let t = real(Expr::symbol(tilt.name()))?;
    Ok([mul([t.clone(), real(first)?]), mul([t, real(second)?])])
}

fn switching(
    [forward, reverse]: [Expr; 2],
    discrete: bool,
) -> Result<[Expr; 2], LargeDeviationError> {
    let validate = |value| {
        let value = if discrete { probability(value)? } else { value };
        positive(value, "switching rate or probability")
    };
    Ok([validate(forward)?, validate(reverse)?])
}

fn larger_eigenvalue(a: Expr, d: Expr, off_diagonal_product: Expr) -> Expr {
    let discriminant = add([
        pow(sub(a.clone(), d.clone()), 2),
        mul([int(4), off_diagonal_product]),
    ]);
    mul([rat(1, 2), add([a, d, sqrt(discriminant)])])
}
