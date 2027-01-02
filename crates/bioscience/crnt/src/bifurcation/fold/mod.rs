use symrs::math::SymbolicMatrixLimits;
use symrs::real_geometry::formula::RealFormula;
use symrs::{Expr, Symbol, SymbolicExprMatrix, differentiate};

use crate::CrntError;
use crate::network::ReactionNetwork;

pub(super) fn conditions(
    network: &ReactionNetwork,
    rate: &Symbol,
    limits: SymbolicMatrixLimits,
) -> Result<RealFormula, CrntError> {
    let space = network.stoichiometric_space(limits)?;
    let rank = space.dimension();
    if rank == 0 {
        return Ok(RealFormula::False);
    }
    let jacobian = space.restrict(&network.jacobian_with_limits(limits)?, limits)?;
    let det = jacobian.determinant_with_limits(limits)?;
    let adjugate = jacobian.adjugate_with_limits(limits)?;
    let trace = Expr::add(diagonal(&adjugate)?);
    let odes = network.mass_action_odes()?;
    let parameter_derivatives = SymbolicExprMatrix::from_rows_with_limits(
        space
            .pivot_indices()
            .iter()
            .map(|&row| Ok(vec![differentiate(&odes[row], rate)?]))
            .collect::<Result<Vec<_>, CrntError>>()?,
        limits,
    )?;
    let transverse = adjugate.mul_with_limits(&parameter_derivatives, limits)?;
    let basis = space.tangent_basis(limits)?;
    let gradient = SymbolicExprMatrix::from_rows_with_limits(
        vec![
            network
                .species()
                .map(|species| differentiate(&det, species.symbol()))
                .collect::<Result<_, _>>()?,
        ],
        limits,
    )?;
    // At a simple zero eigenvalue adj(J) is a nonzero multiple of v wᵀ.
    // D_(Bv) det(J) is then the quadratic fold contraction up to a nonzero factor.
    let quadratic = gradient
        .mul_with_limits(&basis, limits)?
        .mul_with_limits(&adjugate, limits)?;
    let zero = Expr::integer(0);
    Ok(RealFormula::and_all([
        RealFormula::expr_eq(&det, &zero)?,
        RealFormula::expr_ne(&trace, &zero)?,
        any_nonzero(&transverse)?,
        any_nonzero(&quadratic)?,
    ]))
}

fn diagonal(matrix: &SymbolicExprMatrix) -> Result<Vec<Expr>, CrntError> {
    (0..matrix.rows())
        .map(|i| Ok(matrix.entry(i, i)?))
        .collect()
}

fn any_nonzero(matrix: &SymbolicExprMatrix) -> Result<RealFormula, CrntError> {
    Ok(RealFormula::or_all(
        matrix
            .iter_stored()
            .map(|(_, _, entry)| RealFormula::expr_ne(entry, &Expr::integer(0)))
            .collect::<Result<Vec<_>, _>>()?,
    ))
}
