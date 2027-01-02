//! Closed-form and equality-pivot shortcuts for prenex QE.
use std::collections::BTreeSet;

use num_rational::BigRational;
use num_traits::{One, Signed};

use crate::{Polynomial, Symbol};

use super::super::decide_via_cad;
use super::roots::{Root, discriminant};
use super::substitute;
use super::test_points::{TestPoint, TestSet};
use crate::math::solving::real_geometry::formula::{Matrix, Quantifier, RelationOp};
use crate::math::solving::real_geometry::limits::{GeometryError, Work};
use crate::math::solving::real_geometry::polynomials::{
    add, coefficients, constant_value, degree, multiply, scale, support,
};
use crate::math::solving::real_geometry::sos::{QuadraticCompletion, is_nonnegative_quadratic};

pub(in super::super) fn eliminate(
    quantifier: &Quantifier,
    matrix: &Matrix,
    work: &mut Work,
) -> Result<Option<Matrix>, GeometryError> {
    crate::check_cancelled()?;
    let variable = quantifier.variable();
    match (quantifier, matrix) {
        (_, Matrix::Atom(atom)) => {
            let universal = matches!(quantifier, Quantifier::ForAll(_));
            let relation = if universal {
                atom.relation().complement()
            } else {
                atom.relation()
            };
            let exists = match degree(atom.polynomial(), variable) {
                0..=2 => atom_exists(atom.polynomial(), relation, variable, work)?,
                4 => {
                    let Some(result) =
                        shifted_square_exists(atom.polynomial(), relation, variable, work)?
                    else {
                        return Ok(None);
                    };
                    result
                }
                _ => return Ok(None),
            };
            Ok(Some(if universal { exists.negated() } else { exists }))
        }
        (Quantifier::Exists(_), Matrix::And(terms)) => guarded_exists(terms, variable, work),
        (Quantifier::ForAll(_), Matrix::Or(terms)) => {
            let negated: Vec<Matrix> = terms.iter().cloned().map(Matrix::negated).collect();
            Ok(guarded_exists(&negated, variable, work)?.map(Matrix::negated))
        }
        _ => Ok(None),
    }
}

// For constant nonzero leading coefficient a, recover p/a = (x² + bx + c)² + r.
// Its image is a closed ray; its minimum occurs at a zero of the quadratic
// if available, and at its vertex otherwise. This avoids CAD on the parameters.
fn shifted_square_exists(
    polynomial: &Polynomial,
    relation: RelationOp,
    variable: &Symbol,
    work: &mut Work,
) -> Result<Option<Matrix>, GeometryError> {
    use RelationOp::{Eq, Ge, Gt, Le, Lt, Ne};

    let mut coeffs = coefficients(polynomial, variable);
    let Some(leading) = constant_value(&coeffs.remove(&4).expect("quartic leading coefficient"))
    else {
        return Ok(None);
    };
    let reciprocal = leading.recip();
    let mut normalized = |exponent| {
        scale(
            &coeffs.remove(&exponent).unwrap_or_else(Polynomial::zero),
            &reciprocal,
        )
    };
    let half = BigRational::new(1.into(), 2.into());
    let b = scale(&normalized(3), &half);
    let b_squared = multiply(&b, &b, work)?;
    let c = scale(
        &add(
            &normalized(2),
            &scale(&b_squared, &-BigRational::one()),
            work,
        )?,
        &half,
    );
    let bc = multiply(&b, &c, work)?;
    if normalized(1) != scale(&bc, &BigRational::from_integer(2.into())) {
        return Ok(None);
    }

    let relation = if leading.is_negative() {
        match relation {
            Lt => Gt,
            Le => Ge,
            Gt => Lt,
            Ge => Le,
            Eq | Ne => relation,
        }
    } else {
        relation
    };
    let test = match relation {
        Gt | Ge | Ne => return Ok(Some(Matrix::Constant(true))),
        Lt => Lt,
        Le | Eq => Le,
    };
    let c_squared = multiply(&c, &c, work)?;
    let residual = add(
        &normalized(0),
        &scale(&c_squared, &-BigRational::one()),
        work,
    )?;
    let vertex = add(
        &c,
        &scale(&b_squared, &BigRational::new((-1).into(), 4.into())),
        work,
    )?;
    if is_nonnegative_quadratic(&scale(&vertex, &-BigRational::one()), work)? {
        return Ok(Some(Matrix::atom(residual, test)));
    }
    let at_vertex = add(&residual, &multiply(&vertex, &vertex, work)?, work)?;
    Ok(Some(Matrix::or_all([
        Matrix::and_all([
            Matrix::atom(vertex.clone(), Le),
            Matrix::atom(residual, test),
        ]),
        Matrix::and_all([Matrix::atom(vertex, Gt), Matrix::atom(at_vertex, test)]),
    ])))
}

fn atom_exists(
    polynomial: &Polynomial,
    relation: RelationOp,
    variable: &Symbol,
    work: &mut Work,
) -> Result<Matrix, GeometryError> {
    use RelationOp::{Eq, Ge, Gt, Le, Lt, Ne};
    let mut coefficients = coefficients(polynomial, variable);
    let a = coefficients.remove(&2).unwrap_or_else(Polynomial::zero);
    let b = coefficients.remove(&1).unwrap_or_else(Polynomial::zero);
    let c = coefficients.remove(&0).unwrap_or_else(Polynomial::zero);
    let disc = discriminant(&a, &b, &c, work)?;
    let atom = Matrix::atom;
    let quadratic = match relation {
        Eq => Matrix::and_all([atom(a.clone(), Ne), atom(disc, Ge)]),
        Ne => atom(a.clone(), Ne),
        Lt | Le => Matrix::or_all([
            atom(a.clone(), Lt),
            Matrix::and_all([
                atom(a.clone(), Gt),
                atom(disc, if relation == Lt { Gt } else { Ge }),
            ]),
        ]),
        Gt | Ge => Matrix::or_all([
            atom(a.clone(), Gt),
            Matrix::and_all([
                atom(a.clone(), Lt),
                atom(disc, if relation == Gt { Gt } else { Ge }),
            ]),
        ]),
    };
    let linear_or_constant = Matrix::and_all([
        atom(a, Eq),
        Matrix::or_all([atom(b, Ne), atom(c, relation)]),
    ]);
    Ok(Matrix::or_all([quadratic, linear_or_constant]))
}

fn guarded_exists(
    terms: &[Matrix],
    variable: &Symbol,
    work: &mut Work,
) -> Result<Option<Matrix>, GeometryError> {
    for (pivot, term) in terms.iter().enumerate() {
        crate::check_cancelled()?;
        let Matrix::Atom(atom) = term else {
            continue;
        };
        if atom.relation() != RelationOp::Eq {
            continue;
        }
        let coefficients = coefficients(atom.polynomial(), variable);
        let (&degree, leading) = coefficients.last_key_value().expect("nonconstant atom");
        if !(1..=2).contains(&degree) {
            continue;
        }
        let leading_is_constant = constant_value(leading).is_some();
        let coefficient = |i| {
            coefficients
                .get(&i)
                .cloned()
                .unwrap_or_else(Polynomial::zero)
        };
        let degenerate_branch = if leading_is_constant {
            None
        } else if leading_zero_impossible(leading, terms, pivot, variable, work)? {
            Some(Matrix::Constant(false))
        } else if !remaining_terms_mention(terms, pivot, variable) {
            let branch = if degree == 1 {
                Matrix::and_all([
                    Matrix::atom(leading.clone(), RelationOp::Eq),
                    Matrix::atom(coefficient(0), RelationOp::Eq),
                ])
            } else {
                let b = coefficient(1);
                let c = coefficient(0);
                Matrix::and_all([
                    Matrix::atom(leading.clone(), RelationOp::Eq),
                    Matrix::or_all([
                        Matrix::atom(b, RelationOp::Ne),
                        Matrix::atom(c, RelationOp::Eq),
                    ]),
                ])
            };
            let rest = terms
                .iter()
                .enumerate()
                .filter(|(index, _)| *index != pivot)
                .map(|(_, item)| item.clone());
            Some(Matrix::and_all(std::iter::once(branch).chain(rest)))
        } else {
            continue;
        };
        let root = if degree == 1 {
            Root::linear(leading, &coefficient(0))
        } else {
            Root::quadratic(leading, &coefficient(1), &coefficient(0), work)?
        };
        // The pivot forces a section, so even higher-degree side conditions
        // need only be evaluated, never factored or used to generate sectors.
        let rest = Matrix::and_all(
            terms
                .iter()
                .enumerate()
                .filter(|(index, _)| *index != pivot)
                .map(|(_, term)| term.clone()),
        );
        let mut tests = TestSet::default();
        for event in super::Walk::new(&rest) {
            if let super::Visit::Enter(Matrix::Atom(atom), _) = event {
                tests.cache(atom.polynomial(), variable, work)?;
            }
        }
        let mut branches = Vec::new();
        for &minus in root.branches() {
            branches.push(substitute(
                &rest,
                &tests,
                TestPoint::At(&root, minus),
                work,
            )?);
        }
        let radicand_guard = root
            .radicand
            .map_or(Matrix::Constant(true), |p| Matrix::atom(p, RelationOp::Ge));
        let leading_guard = if leading_is_constant {
            Matrix::Constant(true)
        } else {
            Matrix::atom(leading.clone(), RelationOp::Ne)
        };
        let main_branch =
            Matrix::and_all([leading_guard, radicand_guard, Matrix::or_all(branches)]);
        let result = match degenerate_branch {
            Some(degenerate) => Matrix::or_all([main_branch, degenerate]),
            None => main_branch,
        };
        return Ok(Some(result));
    }
    Ok(orthant_contradiction(terms, variable, work)?.then_some(Matrix::Constant(false)))
}

// In an orthant, monomials with even powers on unrestricted coordinates
// are nonnegative. A square completion can expose two such coefficient sums.
fn orthant_contradiction(
    terms: &[Matrix],
    variable: &Symbol,
    work: &mut Work,
) -> Result<bool, GeometryError> {
    let nonnegative: BTreeSet<_> = terms
        .iter()
        .filter_map(|term| {
            let Matrix::Atom(atom) = term else {
                return None;
            };
            let polynomial = atom.polynomial();
            let [name] = polynomial.variables() else {
                return None;
            };
            let mut monomials = polynomial.terms();
            let ([1], coefficient) = monomials.next()? else {
                return None;
            };
            if monomials.next().is_some() {
                return None;
            }
            let lower_bound = match atom.relation() {
                RelationOp::Ge | RelationOp::Gt => coefficient.is_positive(),
                RelationOp::Le | RelationOp::Lt => coefficient.is_negative(),
                _ => false,
            };
            lower_bound.then_some(name)
        })
        .collect();
    if nonnegative.is_empty() || nonnegative.contains(variable) {
        return Ok(false);
    }
    let positive_terms = |poly: &Polynomial| {
        poly.terms().all(|(powers, coefficient)| {
            coefficient.is_positive()
                && powers
                    .iter()
                    .zip(poly.variables())
                    .all(|(exponent, symbol)| {
                        exponent.is_multiple_of(2) || nonnegative.contains(symbol)
                    })
        })
    };
    for term in terms {
        crate::check_cancelled()?;
        let Matrix::Atom(atom) = term else {
            continue;
        };
        let p = atom.polynomial();
        if !matches!(atom.relation(), RelationOp::Lt | RelationOp::Gt) || degree(p, variable) != 2 {
            continue;
        }
        let negated;
        let target = if atom.relation() == RelationOp::Gt {
            negated = scale(p, &-BigRational::one());
            &negated
        } else {
            p
        };
        if let Some(split) = QuadraticCompletion::extract_with_work(target, variable, work)?
            && positive_terms(&split.weight)
            && positive_terms(&split.remainder)
        {
            return Ok(true);
        }
    }
    Ok(false)
}

fn remaining_terms_mention(terms: &[Matrix], pivot: usize, variable: &Symbol) -> bool {
    terms
        .iter()
        .enumerate()
        .filter(|(index, _)| *index != pivot)
        .any(|(_, term)| term.free_variables().contains(variable))
}

fn leading_zero_impossible(
    leading: &Polynomial,
    terms: &[Matrix],
    pivot: usize,
    variable: &Symbol,
    work: &mut Work,
) -> Result<bool, GeometryError> {
    let vars = support(leading);
    if vars.is_empty() {
        return Ok(false);
    }
    let mut relevant = vec![Matrix::atom(leading.clone(), RelationOp::Eq)];
    for (index, term) in terms.iter().enumerate() {
        if index == pivot {
            continue;
        }
        let term_vars = term.free_variables();
        if !term_vars.contains(variable) && term_vars.is_subset(&vars) {
            relevant.push(term.clone());
        }
    }
    if relevant.len() == 1 {
        return Ok(false);
    }
    let prefix: Vec<Quantifier> = vars.into_iter().map(Quantifier::Exists).collect();
    let conjunction = Matrix::and_all(relevant);
    Ok(decide_via_cad(prefix, &conjunction, None, work)?.is_false())
}
