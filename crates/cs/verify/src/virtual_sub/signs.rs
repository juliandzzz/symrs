//! Algebraic sign elimination and the lexicographic signs of open sectors.

use std::cmp::Ordering;

use symrs::Polynomial;
use symrs::math::real_geometry::formula::{PolyConstraint, RealFormula, RelationOp};

use super::Result;
use super::polynomials::{Work, constant_sign, polynomial_cost, truth};
use super::test_points::{Branch, Radical, Root, TestPoint};

pub(super) fn substitute_atom(
    atom: &PolyConstraint,
    parts: &[Polynomial],
    point: TestPoint<'_>,
    work: &mut Work,
) -> Result<RealFormula> {
    let op = relation(atom);
    if let [constant] = parts {
        return work.compare(constant, op);
    }
    if let TestPoint::At(root) = point {
        return at_root(parts, root, work)?.compare(op, work);
    }

    if matches!(op, RelationOp::Eq | RelationOp::Ne) {
        // A polynomial vanishes throughout an open sector iff it is nullified.
        let mut equalities = Vec::new();
        for part in parts {
            let equal = work.compare(part, RelationOp::Eq)?;
            if matches!(equal, RealFormula::False) {
                return Ok(truth(op == RelationOp::Ne));
            }
            equalities.push(equal);
        }
        let nullified = RealFormula::and_all(equalities);
        return Ok(if op == RelationOp::Eq {
            nullified
        } else {
            !nullified
        });
    }

    match point {
        TestPoint::NegativeInfinity => {
            lexicographic_sign(0, parts.len(), op, work, &mut |i, work| {
                let degree = parts.len() - 1 - i;
                work.charge(polynomial_cost(&parts[degree]))?;
                let signed = if degree.is_multiple_of(2) {
                    parts[degree].clone()
                } else {
                    -&parts[degree]
                };
                Ok(Value {
                    plain: signed,
                    radical: None,
                })
            })
        }
        TestPoint::RightOf(root) => {
            lexicographic_sign(0, parts.len(), op, work, &mut |order, work| {
                if order == 0 {
                    return at_root(parts, root, work);
                }
                let mut binomial = 1;
                let mut taylor = Vec::with_capacity(parts.len() - order);
                for (degree, part) in parts.iter().enumerate().skip(order) {
                    taylor.push(work.scale(part, binomial as i32)?);
                    binomial = binomial * (degree + 1) / (degree + 1 - order);
                }
                at_root(&taylor, root, work)
            })
        }
        TestPoint::At(_) => unreachable!("sections handled above"),
    }
}

fn relation(atom: &PolyConstraint) -> RelationOp {
    use Ordering::*;
    use RelationOp::*;
    match (atom.holds(Less), atom.holds(Equal), atom.holds(Greater)) {
        (false, true, false) => Eq,
        (true, false, true) => Ne,
        (true, false, false) => Lt,
        (true, true, false) => Le,
        (false, false, true) => Gt,
        (false, true, true) => Ge,
        _ => unreachable!("one of the six polynomial relations"),
    }
}

fn lexicographic_sign<'a>(
    index: usize,
    len: usize,
    op: RelationOp,
    work: &mut Work,
    value_at: &mut impl FnMut(usize, &mut Work) -> Result<Value<'a>>,
) -> Result<RealFormula> {
    use RealFormula::{False, True};
    if index == len {
        return Ok(truth(op.holds(Ordering::Equal)));
    }
    let value = value_at(index, work)?;
    let zero = value.compare(RelationOp::Eq, work)?;
    if matches!(zero, True) {
        return lexicographic_sign(index + 1, len, op, work, value_at);
    }
    let strict = match op {
        RelationOp::Lt | RelationOp::Le => RelationOp::Lt,
        RelationOp::Gt | RelationOp::Ge => RelationOp::Gt,
        _ => unreachable!("lexicographic order is needed only for inequalities"),
    };
    let holds = value.compare(strict, work)?;
    if matches!(zero, False) || matches!(holds, True) {
        return Ok(holds);
    }
    let tail = lexicographic_sign(index + 1, len, op, work, value_at)?;
    Ok(RealFormula::or_all([
        holds,
        RealFormula::and_all([zero, tail]),
    ]))
}

/// The value sign is the sign of `plain + coefficient * sqrt(discriminant)`.
struct Value<'a> {
    plain: Polynomial,
    radical: Option<(Polynomial, &'a Polynomial)>,
}

impl Value<'_> {
    fn compare(&self, op: RelationOp, work: &mut Work) -> Result<RealFormula> {
        let Some((coefficient, discriminant)) = &self.radical else {
            return work.compare(&self.plain, op);
        };
        if coefficient.is_zero() {
            return work.compare(&self.plain, op);
        }
        compare_radical(&self.plain, coefficient, discriminant, op, work)
    }
}

fn at_root<'a>(parts: &[Polynomial], root: &'a Root, work: &mut Work) -> Result<Value<'a>> {
    let Root {
        numerator,
        denominator,
        radical,
        ..
    } = root;
    let radical = radical.as_ref().filter(|r| !r.discriminant.is_zero());
    let (leading, rest) = parts
        .split_last()
        .expect("polynomial coefficient vector is nonempty");
    work.charge(polynomial_cost(leading))?;
    let mut plain = leading.clone();
    let mut sqrt = Polynomial::zero();
    let mut power = Polynomial::one();

    // Homogeneous Horner: multiply a pair by n ± sqrt(D), then add p_i d^k.
    for part in rest.iter().rev() {
        power = work.mul(&power, denominator)?;
        let scaled = work.mul(part, &power)?;
        let n_plain = work.mul(numerator, &plain)?;
        let next_plain = work.add(&n_plain, &scaled)?;
        if let Some(Radical {
            discriminant,
            branch,
        }) = radical
        {
            let d_sqrt = work.mul(discriminant, &sqrt)?;
            let n_sqrt = work.mul(numerator, &sqrt)?;
            let signed_sum = match branch {
                Branch::Plus => Work::add,
                Branch::Minus => Work::sub,
            };
            sqrt = signed_sum(work, &n_sqrt, &plain)?;
            plain = signed_sum(work, &next_plain, &d_sqrt)?;
        } else {
            plain = next_plain;
        }
    }

    // Multiplying by an even power of the nonzero denominator preserves signs.
    if !rest.len().is_multiple_of(2) {
        match constant_sign(denominator) {
            Some(Ordering::Greater) => {}
            Some(Ordering::Less) => {
                plain = -plain;
                sqrt = -sqrt;
            }
            Some(Ordering::Equal) => unreachable!("guarded root denominator is nonzero"),
            None => {
                plain = work.mul(&plain, denominator)?;
                if radical.is_some() {
                    sqrt = work.mul(&sqrt, denominator)?;
                }
            }
        }
    }
    Ok(Value {
        plain,
        radical: radical.map(|r| (sqrt, &r.discriminant)),
    })
}

fn compare_radical(
    a: &Polynomial,
    b: &Polynomial,
    d: &Polynomial,
    op: RelationOp,
    work: &mut Work,
) -> Result<RealFormula> {
    use RelationOp::*;
    if a.is_zero() {
        let positive_disc = work.compare(d, Gt)?;
        let nonzero = RealFormula::and_all([
            positive_disc,
            work.compare(
                b,
                match op {
                    Eq | Ne => Ne,
                    Lt | Ge => Lt,
                    Gt | Le => Gt,
                },
            )?,
        ]);
        return Ok(if matches!(op, Eq | Ge | Le) {
            !nonzero
        } else {
            nonzero
        });
    }

    // Squaring is valid only for comparisons between terms of opposite sign.
    let a_sq = work.mul(a, a)?;
    let b_sq = work.mul(b, b)?;
    let b_sq_d = work.mul(&b_sq, d)?;
    let difference = work.sub(&a_sq, &b_sq_d)?;
    let delta = &difference;
    let test = match op {
        Eq | Ne => RealFormula::or_all([
            RealFormula::and_all([
                work.compare(a, Eq)?,
                RealFormula::or_all([work.compare(b, Eq)?, work.compare(d, Eq)?]),
            ]),
            RealFormula::and_all([
                RealFormula::or_all([
                    RealFormula::and_all([work.compare(a, Gt)?, work.compare(b, Lt)?]),
                    RealFormula::and_all([work.compare(a, Lt)?, work.compare(b, Gt)?]),
                ]),
                work.compare(delta, Eq)?,
            ]),
        ]),
        Gt | Le => signed_radical(a, b, d, delta, Gt, Ge, work)?,
        Lt | Ge => signed_radical(a, b, d, delta, Lt, Le, work)?,
    };
    Ok(if matches!(op, Ne | Le | Ge) {
        !test
    } else {
        test
    })
}

fn signed_radical(
    a: &Polynomial,
    b: &Polynomial,
    d: &Polynomial,
    difference: &Polynomial,
    strict: RelationOp,
    weak: RelationOp,
    work: &mut Work,
) -> Result<RealFormula> {
    use RelationOp::{Gt, Lt};
    Ok(RealFormula::or_all([
        RealFormula::and_all([
            work.compare(a, strict)?,
            RealFormula::or_all([work.compare(b, weak)?, work.compare(difference, Gt)?]),
        ]),
        RealFormula::and_all([
            work.compare(d, Gt)?,
            work.compare(b, strict)?,
            RealFormula::or_all([work.compare(a, weak)?, work.compare(difference, Lt)?]),
        ]),
    ]))
}
