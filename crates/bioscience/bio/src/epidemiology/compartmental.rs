//! Abstract normalized compartmental examples, with `S` eliminated by conservation.
//! Rates are exact expressions independent of the state coordinates.

use symrs::{Expr, Symbol};

use super::dynamics::{independent_of, subtract, symbol};
use super::{CompartmentalModel, DynamicsError};

/// Closed SIS dynamics on the unit simplex; the sole independent coordinate is `I`.
///
/// # Errors
/// Rejects a rate depending on the state.
pub fn sis(
    infected: &Symbol,
    contact: &Expr,
    recovery: &Expr,
) -> Result<CompartmentalModel, DynamicsError> {
    let states = std::slice::from_ref(infected);
    let parameters = [contact.clone(), recovery.clone()];
    independent_of(states, &parameters)?;
    let i = symbol(infected);
    let s = subtract(Expr::integer(1), i.clone());
    Ok(CompartmentalModel::new(
        &[],
        states,
        &[],
        &[Expr::mul([contact.clone(), s.clone(), i.clone()])],
        &[Expr::mul([recovery.clone(), i])],
    )?
    .with_nonnegative_constraints(parameters.into_iter().chain([s])))
}

/// SIR with balanced population turnover on the unit simplex, in state order `(R, I)`.
/// The disease-free point uses `R = 0`.
///
/// # Errors
/// Rejects dependent rates or duplicate state coordinates.
pub fn sir(
    recovered: &Symbol,
    infected: &Symbol,
    contact: &Expr,
    recovery: &Expr,
    turnover: &Expr,
) -> Result<CompartmentalModel, DynamicsError> {
    let parameters = [contact.clone(), recovery.clone(), turnover.clone()];
    independent_of(&[recovered.clone(), infected.clone()], &parameters)?;
    let r = symbol(recovered);
    let i = symbol(infected);
    let s = subtract(Expr::integer(1), Expr::add([r.clone(), i.clone()]));
    let recovered_field = subtract(
        Expr::mul([recovery.clone(), i.clone()]),
        Expr::mul([turnover.clone(), r]),
    );
    Ok(CompartmentalModel::new(
        std::slice::from_ref(recovered),
        std::slice::from_ref(infected),
        &[recovered_field],
        &[Expr::mul([contact.clone(), s.clone(), i.clone()])],
        &[Expr::mul([
            Expr::add([recovery.clone(), turnover.clone()]),
            i,
        ])],
    )?
    .with_nonnegative_constraints(parameters.into_iter().chain([s])))
}

/// Exact rates of the abstract SEIR example, ordered by biological compartment.
#[derive(Clone, Debug)]
pub struct SeirRates {
    /// New appearance coefficient in the exposed compartment.
    pub contact: Expr,
    /// Outflow coefficient from exposed to infectious.
    pub progression: Expr,
    /// Outflow coefficient from infectious to recovered.
    pub recovery: Expr,
    /// Balanced population turnover coefficient.
    pub turnover: Expr,
}

/// SEIR with balanced population turnover on the unit simplex, in state order `(R, E, I)`.
/// The disease-free point uses `R = 0`.
///
/// # Errors
/// Rejects dependent rates or duplicate state coordinates.
pub fn seir(
    recovered: &Symbol,
    exposed: &Symbol,
    infected: &Symbol,
    rates: &SeirRates,
) -> Result<CompartmentalModel, DynamicsError> {
    let SeirRates {
        contact,
        progression,
        recovery,
        turnover,
    } = rates;
    let parameters = [
        contact.clone(),
        progression.clone(),
        recovery.clone(),
        turnover.clone(),
    ];
    let infectious_states = [exposed.clone(), infected.clone()];
    independent_of(
        &[recovered.clone(), exposed.clone(), infected.clone()],
        &parameters,
    )?;
    let r = symbol(recovered);
    let e = symbol(exposed);
    let i = symbol(infected);
    let s = subtract(
        Expr::integer(1),
        Expr::add([r.clone(), e.clone(), i.clone()]),
    );
    let recovered_field = subtract(
        Expr::mul([recovery.clone(), i.clone()]),
        Expr::mul([turnover.clone(), r]),
    );
    let exposed_out = Expr::mul([
        Expr::add([progression.clone(), turnover.clone()]),
        e.clone(),
    ]);
    let infected_out = subtract(
        Expr::mul([Expr::add([recovery.clone(), turnover.clone()]), i.clone()]),
        Expr::mul([progression.clone(), e]),
    );
    Ok(CompartmentalModel::new(
        std::slice::from_ref(recovered),
        &infectious_states,
        &[recovered_field],
        &[Expr::mul([contact.clone(), s.clone(), i]), Expr::integer(0)],
        &[exposed_out, infected_out],
    )?
    .with_nonnegative_constraints(parameters.into_iter().chain([s])))
}
