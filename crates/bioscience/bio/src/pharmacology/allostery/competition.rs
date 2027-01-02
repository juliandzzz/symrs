//! Exact competition for one mutually exclusive binding site.

use symrs::Expr;

use crate::ScalarDomain::{Nonnegative, Positive};

use super::{Result, restrict_expr};

/// One ligand competing for the site, specified by free concentration and dissociation constant.
#[derive(Clone, Copy, Debug)]
pub struct CompetitiveLigand<'a> {
    pub concentration: &'a Expr,
    pub dissociation_constant: &'a Expr,
}

/// Exact binding fractions. Bound fractions correspond to input order.
#[derive(Clone, Debug)]
pub struct CompetitiveOccupancy {
    pub unbound: Expr,
    pub bound: Vec<Expr>,
}

/// For `r_i = x_i/K_i`, returns free fraction `1/(1+Σ r_i)` and
/// individual bound fractions `r_i/(1+Σ r_i)`. Empty input is fully unbound.
/// This is single-site exclusion, not independent binding or multisite competition.
///
/// # Errors
/// Rejects known nonphysical concentrations or dissociation constants, or
/// failed expression construction. Symbolic inputs retain their domain guards.
pub fn competitive_occupancy(ligands: &[CompetitiveLigand<'_>]) -> Result<CompetitiveOccupancy> {
    let weights = ligands
        .iter()
        .map(|ligand| {
            let x = restrict_expr(
                ligand.concentration,
                "free ligand concentration",
                Nonnegative,
            )?;
            let kd = restrict_expr(
                ligand.dissociation_constant,
                "dissociation constant",
                Positive,
            )?;
            Ok(x * Expr::pow(kd, -1)?)
        })
        .collect::<Result<Vec<_>>>()?;
    let partition = weights
        .iter()
        .fold(Expr::integer(1), |sum, weight| sum + weight);
    let unbound = Expr::pow(partition, -1)?;
    let bound = weights
        .into_iter()
        .map(|weight| weight * &unbound)
        .collect();
    Ok(CompetitiveOccupancy { unbound, bound })
}
