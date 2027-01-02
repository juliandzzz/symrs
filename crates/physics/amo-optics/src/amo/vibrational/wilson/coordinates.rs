use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap};

use symrs::math::{
    REAL_ARCTAN2_DERIVATIVE_DOMAIN_PREDICATE, SymbolicExprMatrix, SymbolicMatrixLimits,
};
use symrs_core::{DomainCondition, Expr, Symbol};
use symrs_sparse_ad::ad::sparse_jacobian;

use super::super::domain::{check_guards, sign};
use super::super::geometry::{Cartesian, CoordinateForm, InternalCoordinate};
use super::super::{Result, VibrationalError};

/// Evaluates the exact Wilson B matrix at `positions`, with atom-major XYZ columns.
///
/// The local algebraic primitives are differentiated with sparse symbolic AD.
/// For angles their derivatives are composed with `d Arg(x + iy)`, avoiding an
/// unguarded branch derivative. A principal torsion is not differentiable at ±π.
pub fn wilson_b(
    coordinates: &[InternalCoordinate],
    positions: &[Cartesian],
) -> Result<SymbolicExprMatrix> {
    let columns = positions
        .len()
        .checked_mul(3)
        .ok_or(VibrationalError::Limit("Cartesian columns"))?;
    let limits = SymbolicMatrixLimits::default();
    if coordinates.is_empty() || positions.is_empty() {
        return Err(VibrationalError::InvalidInput(
            "Wilson B requires sites and internal coordinates",
        ));
    }
    if columns > limits.max_columns || coordinates.len() > limits.max_rows {
        return Err(VibrationalError::Limit("Wilson B matrix shape"));
    }
    let mut entries = Vec::new();
    for (row, coordinate) in coordinates.iter().enumerate() {
        entries.extend(
            derivative_row(coordinate, positions)?
                .into_iter()
                .map(|(col, value)| (row, col, value)),
        );
    }
    Ok(SymbolicExprMatrix::from_triplets(
        coordinates.len(),
        columns,
        entries,
    )?)
}

fn derivative_row(
    coordinate: &InternalCoordinate,
    positions: &[Cartesian],
) -> Result<BTreeMap<usize, Expr>> {
    let actual = coordinate.form(positions, true)?;
    let atoms = coordinate.indices();
    let local = match coordinate {
        InternalCoordinate::Bond(_) => InternalCoordinate::Bond([0, 1]),
        InternalCoordinate::Angle(_) => InternalCoordinate::Angle([0, 1, 2]),
        InternalCoordinate::Torsion(_) => InternalCoordinate::Torsion([0, 1, 2, 3]),
        InternalCoordinate::LinearBend { direction, .. } => InternalCoordinate::LinearBend {
            atoms: [0, 1, 2],
            direction: direction.clone(),
        },
    };
    let mut variables = Vec::with_capacity(3 * atoms.len());
    let mut replacements = HashMap::new();
    let mut candidates = (0..).map(|i| Symbol::new(format!("__wilson_cartesian_{i}")));
    let generic: Vec<Cartesian> = atoms
        .iter()
        .map(|&atom| {
            std::array::from_fn(|i| {
                let symbol = candidates
                    .find(|symbol| {
                        !matches!(coordinate, InternalCoordinate::LinearBend { direction, .. }
                    if direction.iter().any(|entry| entry.contains_symbol(symbol)))
                    })
                    .expect("finitely many symbols can conflict");
                variables.push(symbol.clone());
                replacements.insert(symbol.clone(), positions[atom][i].clone());
                Expr::symbol(symbol.name())
            })
        })
        .collect();
    let differentiate = |expressions: &[Expr]| -> Result<Vec<BTreeMap<usize, Expr>>> {
        let derivatives = sparse_jacobian(expressions, &variables)?;
        let pattern = derivatives.pattern();
        pattern
            .row_offsets()
            .windows(2)
            .map(|bounds| {
                (bounds[0]..bounds[1])
                    .map(|offset| {
                        let col = pattern.column_indices()[offset];
                        let value = symrs_core::traversal::substitute_symbols(
                            &derivatives.values()[offset],
                            &replacements,
                            |name, args| Ok(Expr::apply(name, args)),
                        )?;
                        Ok((3 * atoms[col / 3] + col % 3, check_guards(value)?))
                    })
                    .collect()
            })
            .collect()
    };
    match (actual, local.form(&generic, true)?) {
        (CoordinateForm::Scalar(value), CoordinateForm::Scalar(form)) => {
            let mut rows = differentiate(&[form])?;
            let mut row = rows.pop().expect("one differentiated scalar");
            let column = 3 * atoms[0];
            let guard_value = row.entry(column).or_insert_with(|| Expr::integer(0));
            *guard_value = check_guards(
                guard_value.with_conditions(value.domain_conditions().iter().cloned()),
            )?;
            Ok(row)
        }
        (CoordinateForm::Polar { x, y }, CoordinateForm::Polar { x: fx, y: fy }) => {
            let premise = polar_derivative_domain(&x, &y)?;
            let mut rows = differentiate(&[fx, fy])?.into_iter();
            let mut dx = rows.next().expect("polar x row");
            let dy = rows.next().expect("polar y row");
            for value in dx.values_mut() {
                *value = &(-&y) * &*value;
            }
            for (column, value) in dy {
                *dx.entry(column).or_insert_with(|| Expr::integer(0)) += &x * &value;
            }
            let radius_squared = x.pow_i64(2)? + y.pow_i64(2)?;
            dx.entry(3 * atoms[0]).or_insert_with(|| Expr::integer(0));
            dx.into_iter()
                .map(|(col, value)| {
                    Ok((
                        col,
                        check_guards(value.div(&radius_squared)?.with_conditions(premise.clone()))?,
                    ))
                })
                .collect()
        }
        _ => unreachable!("reindexing preserves the coordinate form"),
    }
}

fn polar_derivative_domain(x: &Expr, y: &Expr) -> Result<Option<DomainCondition>> {
    match (sign(&x.without_conditions()), sign(&y.without_conditions())) {
        (_, Some(Ordering::Less | Ordering::Greater)) | (Some(Ordering::Greater), _) => Ok(None),
        (Some(Ordering::Less | Ordering::Equal), Some(Ordering::Equal)) => Err(
            VibrationalError::InvalidInput("principal torsion is on its branch cut"),
        ),
        _ => Ok(Some(DomainCondition::predicate(
            REAL_ARCTAN2_DERIVATIVE_DOMAIN_PREDICATE,
            [x.without_conditions(), y.without_conditions()],
        ))),
    }
}
