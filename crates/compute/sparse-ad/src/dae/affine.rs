//! Guarded exact affine elimination over real scalar expressions.

use symrs::math::simplify::{BridgeError, ExprFieldBridge};
use symrs::math::{SymbolicMatrixError, SymbolicMatrixLimits, is_zero_expression};
use symrs::{DomainCondition, Expr, ExprError, SymbolicExprMatrix};

/// Embed opaque real function values in the rational-function field, then restore them,
/// including in the exact nonsingularity conditions. This proves a solution on its guard,
/// without asserting analytical independence between the restored function values.
pub fn solve_regular_affine<E>(
    matrix: Vec<Vec<Expr>>,
    rhs: Vec<Expr>,
    limits: SymbolicMatrixLimits,
) -> Result<SymbolicExprMatrix, E>
where
    E: From<ExprError> + From<SymbolicMatrixError>,
{
    let expressions = matrix.iter().flatten().chain(&rhs);
    let bridge_error = |error| -> E {
        match error {
            BridgeError::Expression(e) => e.into(),
            BridgeError::Cancelled(e) => SymbolicMatrixError::Cancelled(e).into(),
            BridgeError::Rational(e) => SymbolicMatrixError::RationalFunction(e).into(),
            BridgeError::Limit { .. } | BridgeError::OpaqueAtom(_) => {
                unreachable!("unbounded opaque bridge")
            }
        }
    };
    let mut bridge = ExprFieldBridge::default();
    bridge.reserve_symbols(expressions.flat_map(Expr::free_symbols_iter).cloned());
    let mut encode = |expr: &Expr| bridge.protect_expr(expr).map_err(bridge_error);
    let rows = matrix
        .iter()
        .map(|row| row.iter().map(&mut encode).collect::<Result<_, _>>())
        .collect::<Result<_, _>>()?;
    let rhs = rhs
        .iter()
        .map(|entry| encode(entry).map(|encoded| vec![encoded]))
        .collect::<Result<_, _>>()?;
    let mass = SymbolicExprMatrix::from_rows_with_limits(rows, limits)?;
    let rhs = SymbolicExprMatrix::from_rows_with_limits(rhs, limits)?;
    let solved = mass.solve_with_limits(&rhs, limits)?;
    let rows = (0..solved.rows()).map(|i| {
        let entry = bridge.restore_expr(&solved.entry(i, 0)?).map_err(bridge_error)?;
        if entry.domain_conditions().iter().any(|guard| matches!(guard, DomainCondition::NonZero(value) if is_zero_expression(value))) {
            return Err(SymbolicMatrixError::Underdetermined.into());
        }
        Ok(vec![entry])
    }).collect::<Result<_, E>>()?;
    Ok(SymbolicExprMatrix::from_rows_with_limits(rows, limits)?)
}
