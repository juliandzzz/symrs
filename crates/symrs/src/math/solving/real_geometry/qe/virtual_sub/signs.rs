//! Section signs and lexicographic signs on adjacent open sectors.
use super::test_points::TestPoint;
use crate::Polynomial;
use crate::math::solving::real_geometry::formula::{Matrix, PolyConstraint, RelationOp};
use crate::math::solving::real_geometry::limits::{GeometryError, Work};
use crate::math::solving::real_geometry::polynomials::scale;
use num_rational::BigRational;
use std::collections::BTreeMap;

pub(super) fn substitute_atom(
    atom: &PolyConstraint,
    parts: &BTreeMap<u32, Polynomial>,
    point: TestPoint<'_>,
    work: &mut Work,
) -> Result<Matrix, GeometryError> {
    use RelationOp::{Eq, Ge, Gt, Le, Lt, Ne};
    let op = atom.relation();
    let degree = parts.last_key_value().map_or(0, |(&d, _)| d);
    if degree == 0 {
        return Ok(Matrix::atom(atom.polynomial().clone(), op));
    }
    if let TestPoint::At(root, minus) = point {
        return root.compare(parts, op, minus, work);
    }
    if matches!(op, Eq | Ne) {
        // A polynomial vanishes throughout an open sector iff it is nullified.
        let nullified = Matrix::and_all(parts.values().map(|p| Matrix::atom(p.clone(), Eq)));
        return Ok(if op == Eq {
            nullified
        } else {
            nullified.negated()
        });
    }
    let strict = if matches!(op, Gt | Ge) { Gt } else { Lt };
    let mut cases = Vec::new();
    let mut prefix = Matrix::Constant(true);
    // The highest nonzero coefficient controls -∞. Immediately to the
    // right of a root, use the first nonzero Taylor coefficient.
    let mut derivative = parts.clone();
    for order in 0..=degree {
        work.step(1)?;
        let mut compare = |relation| match point {
            TestPoint::NegativeInfinity => {
                let k = degree - order;
                let coefficient = parts.get(&k).cloned().unwrap_or_else(Polynomial::zero);
                Ok(Matrix::atom(
                    if k.is_multiple_of(2) {
                        coefficient
                    } else {
                        -coefficient
                    },
                    relation,
                ))
            }
            TestPoint::RightOf(root, minus) => root.compare(&derivative, relation, minus, work),
            TestPoint::At(..) => unreachable!("sections handled above"),
        };
        let sign = compare(strict)?;
        cases.push(Matrix::and_all([prefix.clone(), sign]));
        prefix = Matrix::and_all([prefix, compare(Eq)?]);
        if matches!(prefix, Matrix::Constant(false)) {
            break;
        }
        if matches!(point, TestPoint::RightOf(..)) {
            derivative = derivative
                .into_iter()
                .filter(|(k, _)| *k != 0)
                .map(|(k, p)| {
                    let value = scale(&p, &BigRational::from_integer(k.into()));
                    work.validate_polynomial(&value)?;
                    Ok((k - 1, value))
                })
                .collect::<Result<_, GeometryError>>()?;
        }
    }
    if matches!(op, Ge | Le) {
        cases.push(prefix);
    }
    Ok(Matrix::or_all(cases))
}
