use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use crate::{Polynomial, Symbol};

use super::super::formula::{Matrix, PolyConstraint, Quantifier, RelationOp};
use super::super::limits::{GeometryError, Work};
use super::super::polynomials::{
    add, coefficients, constant, constant_value, degree, from_terms, multiply, scale, support,
};
use super::super::sos::is_nonnegative_quadratic;
use super::decide_via_cad;

pub(super) fn eliminate(
    quantifier: &Quantifier,
    matrix: &Matrix,
    work: &mut Work,
) -> Result<Option<Matrix>, GeometryError> {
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
        } else if leading_zero_impossible(leading, terms, pivot, variable, work) {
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
        let (numerator, denominator, radicand) = if degree == 1 {
            (
                scale(&coefficient(0), &-BigRational::one()),
                leading.clone(),
                None,
            )
        } else {
            let a = coefficient(2);
            let b = coefficient(1);
            let c = coefficient(0);
            if b.is_zero() {
                if let Some((scalar, sqrt_monomial)) = positive_monomial_square(&a) {
                    let denom = scale(&sqrt_monomial, &scalar);
                    let rad = scale(&c, &-scalar);
                    (Polynomial::zero(), denom, Some(rad))
                } else {
                    let rad = scale(&multiply(&a, &c, work)?, &-BigRational::one());
                    (Polynomial::zero(), a, Some(rad))
                }
            } else {
                let radicand = discriminant(&a, &b, &c, work)?;
                (
                    scale(&b, &-BigRational::one()),
                    scale(&a, &BigRational::from_integer(2.into())),
                    Some(radicand),
                )
            }
        };
        let root = VirtualRoot {
            variable,
            numerator,
            denominator,
            radicand,
        };
        let mut branches = Vec::new();
        let signs: &[bool] = if root.radicand.is_some() {
            &[false, true]
        } else {
            &[false]
        };
        for &minus in signs {
            let tests = terms
                .iter()
                .enumerate()
                .filter(|(index, _)| *index != pivot)
                .map(|(_, term)| root.evaluate(term, minus, work))
                .collect::<Result<Vec<_>, _>>()?;
            branches.push(Matrix::and_all(tests));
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
    Ok(None)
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
) -> bool {
    let vars = support(leading);
    if vars.is_empty() || vars.len() > 2 {
        return false;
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
        return false;
    }
    let prefix: Vec<Quantifier> = vars.into_iter().map(Quantifier::Exists).collect();
    let conjunction = Matrix::and_all(relevant);
    decide_via_cad(prefix, &conjunction, work).is_ok_and(|decision| decision.is_false())
}

fn positive_monomial_square(polynomial: &Polynomial) -> Option<(BigRational, Polynomial)> {
    let mut terms = polynomial.terms();
    let (powers, coeff) = terms.next()?;
    if terms.next().is_some() || !coeff.is_positive() {
        return None;
    }
    if powers.iter().any(|&p| p % 2 != 0) {
        return None;
    }
    let half_powers: Vec<u32> = powers.iter().map(|&p| p / 2).collect();
    let root_monomial = from_terms(polynomial.variables(), [(half_powers, BigRational::one())]);
    Some((coeff.clone(), root_monomial))
}

fn monomial_quotient(dividend: &Polynomial, divisor: &Polynomial) -> Option<Polynomial> {
    if dividend.is_zero() {
        return Some(Polynomial::zero());
    }
    let mut div_terms = divisor.terms();
    let (div_powers, div_coeff) = div_terms.next()?;
    if div_terms.next().is_some() || div_coeff.is_zero() {
        return None;
    }
    let mut needed = Vec::new();
    for (var, &power) in divisor.variables().iter().zip(div_powers) {
        if power != 0 {
            let idx = dividend.variables().binary_search(var).ok()?;
            needed.push((idx, power));
        }
    }
    let inv_coeff = div_coeff.recip();
    let mut out_terms = Vec::new();
    for (powers, coeff) in dividend.terms() {
        let mut next_powers = powers.to_vec();
        for &(idx, sub) in &needed {
            if next_powers[idx] < sub {
                return None;
            }
            next_powers[idx] -= sub;
        }
        out_terms.push((next_powers, coeff * &inv_coeff));
    }
    Some(from_terms(dividend.variables(), out_terms))
}

struct VirtualRoot<'a> {
    variable: &'a Symbol,
    numerator: Polynomial,
    denominator: Polynomial,
    radicand: Option<Polynomial>,
}

impl VirtualRoot<'_> {
    fn evaluate(
        &self,
        formula: &Matrix,
        minus: bool,
        work: &mut Work,
    ) -> Result<Matrix, GeometryError> {
        work.step(1)?;
        match formula {
            Matrix::Atom(atom) => self.evaluate_atom(atom, minus, work),
            Matrix::And(terms) | Matrix::Or(terms) => {
                let tests = terms
                    .iter()
                    .map(|term| self.evaluate(term, minus, work))
                    .collect::<Result<Vec<_>, _>>()?;
                Ok(if matches!(formula, Matrix::And(_)) {
                    Matrix::and_all(tests)
                } else {
                    Matrix::or_all(tests)
                })
            }
            Matrix::Constant(_) => Ok(formula.clone()),
        }
    }

    fn evaluate_atom(
        &self,
        atom: &PolyConstraint,
        minus: bool,
        work: &mut Work,
    ) -> Result<Matrix, GeometryError> {
        let polynomial = atom.polynomial();
        let d = degree(polynomial, self.variable);
        if d == 0 {
            return Ok(Matrix::Atom(atom.clone()));
        }
        let coefficients = coefficients(polynomial, self.variable);
        if d == 1
            && let Some(c1) = coefficients.get(&1)
            && let Some(q1) = monomial_quotient(c1, &self.denominator)
        {
            let c0 = coefficients
                .get(&0)
                .cloned()
                .unwrap_or_else(Polynomial::zero);
            let rational = add(&multiply(&q1, &self.numerator, work)?, &c0, work)?;
            let mut radical = if self.radicand.is_some() {
                q1
            } else {
                Polynomial::zero()
            };
            if minus {
                radical = scale(&radical, &-BigRational::one());
            }
            return match &self.radicand {
                Some(discriminant) => {
                    radical_test(rational, radical, discriminant, atom.relation(), work)
                }
                None => Ok(Matrix::atom(rational, atom.relation())),
            };
        }
        let mut rational = coefficients[&d].clone();
        let mut radical = Polynomial::zero();
        let mut denominator_power = constant(BigRational::one());
        for index in (0..d).rev() {
            let next_rational = multiply(&rational, &self.numerator, work)?;
            if let Some(discriminant) = &self.radicand {
                let correction = multiply(&radical, discriminant, work)?;
                let next_radical = multiply(&radical, &self.numerator, work)?;
                radical = add(&rational, &next_radical, work)?;
                rational = add(&next_rational, &correction, work)?;
            } else {
                rational = next_rational;
            }
            denominator_power = multiply(&denominator_power, &self.denominator, work)?;
            if let Some(coefficient) = coefficients.get(&index) {
                let scaled = multiply(coefficient, &denominator_power, work)?;
                rational = add(&rational, &scaled, work)?;
            }
        }
        let minus_one = -BigRational::one();
        if minus {
            radical = scale(&radical, &minus_one);
        }
        let odd_degree = d % 2 == 1;
        if !odd_degree {
            return self.finish_evaluated(rational, radical, atom.relation(), work);
        }
        if let Some(denom_const) = constant_value(&self.denominator) {
            if denom_const.is_negative() {
                rational = scale(&rational, &minus_one);
                radical = scale(&radical, &minus_one);
            }
            return self.finish_evaluated(rational, radical, atom.relation(), work);
        }
        let pos_branch = Matrix::and_all([
            Matrix::atom(self.denominator.clone(), RelationOp::Gt),
            self.finish_evaluated(rational.clone(), radical.clone(), atom.relation(), work)?,
        ]);
        let neg_branch = Matrix::and_all([
            Matrix::atom(self.denominator.clone(), RelationOp::Lt),
            self.finish_evaluated(
                scale(&rational, &minus_one),
                scale(&radical, &minus_one),
                atom.relation(),
                work,
            )?,
        ]);
        Ok(Matrix::or_all([pos_branch, neg_branch]))
    }

    fn finish_evaluated(
        &self,
        rational: Polynomial,
        radical: Polynomial,
        relation: RelationOp,
        work: &mut Work,
    ) -> Result<Matrix, GeometryError> {
        match &self.radicand {
            Some(discriminant) => radical_test(rational, radical, discriminant, relation, work),
            None => Ok(Matrix::atom(rational, relation)),
        }
    }
}

fn discriminant(
    a: &Polynomial,
    b: &Polynomial,
    c: &Polynomial,
    work: &mut Work,
) -> Result<Polynomial, GeometryError> {
    let squared = multiply(b, b, work)?;
    let product = multiply(a, c, work)?;
    add(
        &squared,
        &scale(&product, &BigRational::from_integer((-4).into())),
        work,
    )
}

fn radical_test(
    u: Polynomial,
    v: Polynomial,
    d: &Polynomial,
    relation: RelationOp,
    work: &mut Work,
) -> Result<Matrix, GeometryError> {
    use RelationOp::{Eq, Gt, Lt};
    if v.is_zero() || d.is_zero() {
        return Ok(Matrix::atom(u, relation));
    }
    let u_squared = multiply(&u, &u, work)?;
    let v_squared = multiply(&v, &v, work)?;
    let product = multiply(d, &v_squared, work)?;
    let n = add(&u_squared, &scale(&product, &-BigRational::one()), work)?;
    let greater = |u: &Polynomial, v: &Polynomial| {
        let atom = Matrix::atom;
        Matrix::or_all([
            Matrix::and_all([
                atom(u.clone(), Gt),
                Matrix::or_all([atom(v.clone(), RelationOp::Ge), atom(n.clone(), Gt)]),
            ]),
            Matrix::and_all([
                atom(v.clone(), Gt),
                atom(d.clone(), Gt),
                Matrix::or_all([atom(u.clone(), RelationOp::Ge), atom(n.clone(), Lt)]),
            ]),
        ])
    };
    match relation {
        Gt => Ok(greater(&u, &v)),
        Lt => Ok(greater(
            &scale(&u, &-BigRational::one()),
            &scale(&v, &-BigRational::one()),
        )),
        RelationOp::Le | RelationOp::Ge => {
            let complement = if relation == RelationOp::Le {
                greater(&u, &v)
            } else {
                greater(
                    &scale(&u, &-BigRational::one()),
                    &scale(&v, &-BigRational::one()),
                )
            };
            Ok(complement.negated())
        }
        Eq | RelationOp::Ne => {
            let product = multiply(&u, &v, work)?;
            let equal =
                Matrix::and_all([Matrix::atom(n, Eq), Matrix::atom(product, RelationOp::Le)]);
            Ok(if relation == Eq {
                equal
            } else {
                equal.negated()
            })
        }
    }
}
