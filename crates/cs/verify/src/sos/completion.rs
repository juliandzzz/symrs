//! Sparse certificates for polynomial weights in the original generator ring.

use std::collections::BTreeSet;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::real_geometry::{
    CadLimits, GeometryError,
    sos::{QuadraticCompletion, WeightedSquare},
};
use symrs::{Polynomial, Symbol};

use crate::polynomial::Work;

use super::basis::{
    Terms, add_powers, degree, polynomial_degree, polynomial_from_terms, rational, subtract_powers,
    terms_in,
};
use super::{Result, SosCertificate, SosError, rounding};

/// Block zero is the free SOS; block i+1 multiplies the original guard i.
pub(super) struct Completion<'a> {
    variables: &'a [Symbol],
    guards: &'a [Polynomial],
    factors: Vec<Terms>,
    limit: usize,
}

type Row = (usize, WeightedSquare);

impl<'a> Completion<'a> {
    pub(super) fn new(variables: &'a [Symbol], guards: &'a [Polynomial], limit: usize) -> Self {
        let one = Terms::from([(vec![0; variables.len()], BigRational::one())]);
        let factors = std::iter::once(one)
            .chain(guards.iter().map(|g| terms_in(g, variables)))
            .collect();
        Self {
            variables,
            guards,
            factors,
            limit,
        }
    }

    /// Eliminate a free coordinate x over the coefficient ring. Each completed row
    /// belongs to its original generator block, not necessarily the free SOS.
    pub(super) fn fixed_rows(
        &self,
        mut residual: Terms,
        axes: &[bool],
        work: &mut Work,
    ) -> Result<Option<(Vec<SosCertificate>, Terms)>> {
        let variables = self.variables;
        let bound = degree(&residual);
        let mut rows = Vec::new();
        for (i, &axis) in axes.iter().enumerate() {
            if !axis || residual.is_empty() {
                continue;
            }
            work.charge(residual.len())?;
            if residual.keys().any(|powers| powers[i] > 2) {
                continue;
            }
            let coefficient = |power| {
                residual
                    .iter()
                    .filter(|(p, _)| p[i] == power)
                    .map(|(p, c)| {
                        let mut powers = p.clone();
                        powers[i] = 0;
                        (powers, c.clone())
                    })
                    .collect::<Terms>()
            };
            let diagonal = coefficient(2);
            if diagonal.is_empty() {
                continue;
            }
            let Some(pivot) = self.pivot(&variables[i], &diagonal, &coefficient(1), work)? else {
                continue;
            };
            for (index, (scale, base)) in &pivot {
                let guard = index.checked_sub(1).map(|j| &self.guards[j]);
                let degree_left = bound.saturating_sub(guard.map_or(0, polynomial_degree));
                if polynomial_degree(base) > degree_left / 2 {
                    return Ok(None);
                }
                let square = work.mul(base, base)?;
                let mut term = work.scale(&square, scale.clone())?;
                if let Some(g) = guard {
                    term = work.mul(&term, g)?;
                }
                for (powers, c) in terms_in(&term, variables) {
                    subtract_term(&mut residual, powers, c, work)?;
                }
                work.check_term_count(residual.len())?;
            }
            rows.extend(pivot);
        }
        if !residual.is_empty()
            && let Some(tail) = self.split(&residual, work)?
        {
            rows.extend(tail);
            residual.clear();
        }
        if rows.is_empty() {
            return Ok(None);
        }
        Ok(Some((self.certificates(rows)?, residual)))
    }

    /// The reciprocal quadratic completion can succeed when a forward Schur
    /// quotient has a pole: it splits at the constant rather than leading term.
    pub(super) fn reverse(
        &self,
        polynomial: &Polynomial,
        axes: &[bool],
        work: &mut Work,
    ) -> Result<Option<Vec<SosCertificate>>> {
        for (variable, &axis) in self.variables.iter().zip(axes) {
            if !axis {
                continue;
            }
            work.charge(polynomial.term_count())?;
            let split =
                match QuadraticCompletion::extract(polynomial, variable, CadLimits::default()) {
                    Ok(Some(split)) => split,
                    Err(GeometryError::Cancelled(e)) => return Err(e.into()),
                    _ => continue,
                };
            work.validate(&split.base)?;
            work.validate(&split.weight)?;
            work.validate(&split.remainder)?;
            let Some(mut rows) = self.split(&terms_in(&split.weight, self.variables), work)? else {
                continue;
            };
            let Some(tail) = self.split(&terms_in(&split.remainder, self.variables), work)? else {
                continue;
            };
            for (_, (_, base)) in &mut rows {
                *base = work.mul(base, &split.base)?;
            }
            rows.extend(tail);
            return Ok(Some(self.certificates(rows)?));
        }
        Ok(None)
    }

    /// Complete a*x² + b*x. A polynomial shift b/(2a) lifts every row of a.
    /// Otherwise, if a = g*c*m², only b/(2*g*c*m) needs to be polynomial.
    fn pivot(
        &self,
        variable: &Symbol,
        diagonal: &Terms,
        linear: &Terms,
        work: &mut Work,
    ) -> Result<Option<Vec<Row>>> {
        let shift = |divisor: &Terms, work: &mut Work| -> Result<Option<Polynomial>> {
            let Some(mut q) = exact_quotient(linear, divisor, work)? else {
                return Ok(None);
            };
            let two = rational(2);
            for c in q.values_mut() {
                *c /= &two;
                work.check_coefficient(c)?;
            }
            Ok(Some(polynomial_from_terms(self.variables, q)?))
        };
        let x = work.monomial(std::slice::from_ref(variable), &[1])?;
        if let Some(tail) = shift(diagonal, work)? {
            let Some(mut rows) = self.split(diagonal, work)? else {
                return Ok(None);
            };
            let row = work.add(&x, &tail)?;
            for (_, (_, m)) in &mut rows {
                *m = work.mul(m, &row)?;
            }
            return Ok(Some(rows));
        }
        for (index, factor) in self.factors.iter().enumerate() {
            let Some(q) = sos_quotient(diagonal, factor, work)? else {
                continue;
            };
            let Some((scale, m)) = square_root(&q, self.limit, work)? else {
                continue;
            };
            let divisor = exact_quotient(diagonal, &m, work)?.expect("m divides g*c*m²");
            let Some(tail) = shift(&divisor, work)? else {
                continue;
            };
            let leading = work.mul(&polynomial_from_terms(self.variables, m)?, &x)?;
            let row = work.add(&leading, &tail)?;
            return Ok(Some(vec![(index, (scale, row))]));
        }
        Ok(None)
    }

    /// Prove w = sum g_i c_ij m_ij² without requiring g_i to be a monomial.
    fn split(&self, weight: &Terms, work: &mut Work) -> Result<Option<Vec<Row>>> {
        if weight.is_empty() {
            return Ok(Some(Vec::new()));
        }
        for (index, factor) in self.factors.iter().enumerate().skip(1) {
            if let Some(q) = sos_quotient(weight, factor, work)?
                && let Some(squares) = self.squares(&q, work)?
            {
                return Ok(Some(squares.into_iter().map(|s| (index, s)).collect()));
            }
        }
        if let Some(squares) = self.squares(weight, work)? {
            return Ok(Some(squares.into_iter().map(|s| (0, s)).collect()));
        }
        // A sum can belong to the module even if no single guard divides it.
        let mut rows = Vec::new();
        for (powers, coefficient) in weight {
            work.charge(self.factors.len().saturating_mul(powers.len()))?;
            let Some((index, scale, half)) = self.factors.iter().enumerate().find_map(|(i, g)| {
                let (factor, scale) = g.first_key_value()?;
                if g.len() != 1 || scale.is_positive() != coefficient.is_positive() {
                    return None;
                }
                let difference = subtract_powers(powers, factor)?;
                Some((i, scale, half_powers(&difference)?))
            }) else {
                return Ok(None);
            };
            let root = work.monomial(self.variables, &half)?;
            rows.push((index, (coefficient / scale, root)));
        }
        Ok(Some(rows))
    }

    fn squares(&self, weight: &Terms, work: &mut Work) -> Result<Option<Vec<WeightedSquare>>> {
        if !degree(weight).is_multiple_of(2) {
            return Ok(None);
        }
        // A diagonal proof should not expand the formal square root of e.g.
        // t^N + t^(N-2) + 1 in descending powers of t.
        let basis: Vec<_> = weight
            .iter()
            .filter(|(_, c)| c.is_positive())
            .filter_map(|(p, _)| half_powers(p))
            .collect();
        if basis.len() == weight.len() && basis.len() <= self.limit {
            let squares = weight
                .values()
                .zip(basis)
                .map(|(c, p)| Ok((c.clone(), work.monomial(self.variables, &p)?)))
                .collect::<Result<_>>()?;
            return Ok(Some(squares));
        }
        if let Some((scale, root)) = square_root(weight, self.limit, work)? {
            return Ok(Some(vec![(
                scale,
                polynomial_from_terms(self.variables, root)?,
            )]));
        }

        // Use only visible diagonals. A missing diagonal or a collision may
        // require another Gram, so an unsuccessful exact LDL is inconclusive.
        if basis.is_empty() || basis.len() > self.limit {
            return Ok(None);
        }
        let count = super::gram_columns(basis.len())?;
        if count > self.limit {
            return Ok(None);
        }
        super::check_workspace::<BigRational>(basis.len(), basis.len())?;
        work.charge(count.saturating_mul(self.variables.len()))?;
        let mut remaining = weight.clone();
        let coordinates: Vec<_> = rounding::upper_triangle(basis.len())
            .map(|(i, j)| {
                let powers = add_powers(&basis[i], &basis[j]);
                remaining.remove(&powers).unwrap_or_default() / rational(rounding::weight(i, j))
            })
            .collect();
        if !remaining.is_empty() {
            return Ok(None);
        }
        Ok(
            rounding::factor(self.variables, &basis, &coordinates, work)?
                .map(SosCertificate::into_weighted_squares),
        )
    }

    fn certificates(&self, rows: Vec<Row>) -> Result<Vec<SosCertificate>> {
        let mut blocks = vec![Vec::new(); self.factors.len()];
        for (index, square) in rows {
            blocks[index].push(square);
        }
        blocks
            .into_iter()
            .map(|squares| {
                let support = squares
                    .iter()
                    .flat_map(|(_, base)| terms_in(base, self.variables).into_keys())
                    .collect::<BTreeSet<_>>();
                if support.len() > self.limit {
                    return Err(SosError::ColumnLimit(self.limit));
                }
                Ok(SosCertificate::from_weighted_squares(
                    support.len(),
                    squares,
                )?)
            })
            .collect()
    }
}

// The leading and trailing terms of a product are products of the
// corresponding extremes. Check their signs and parity before division:
// a sparse dividend can have a dense quotient, e.g. (x^N - 1)/(x - 1).
fn sos_quotient(weight: &Terms, factor: &Terms, work: &mut Work) -> Result<Option<Terms>> {
    work.charge(factor.len())?;
    let extremes = [
        (weight.first_key_value(), factor.first_key_value()),
        (weight.last_key_value(), factor.last_key_value()),
    ];
    let compatible = extremes.into_iter().all(|(term, divisor)| {
        let (Some((p, c)), Some((q, d))) = (term, divisor) else {
            return false;
        };
        c.is_positive() == d.is_positive()
            && p.iter()
                .zip(q)
                .all(|(&a, &b)| a >= b && (a - b).is_multiple_of(2))
    });
    if !compatible {
        return Ok(None);
    }
    exact_quotient(weight, factor, work)
}

fn half_powers(powers: &[u32]) -> Option<Vec<u32>> {
    powers
        .iter()
        .map(|e| e.is_multiple_of(2).then_some(e / 2))
        .collect()
}

/// Normalize the leading coefficient instead of asking for a rational sqrt.
/// Each nonzero remainder forces the next monomial of the monic root.
fn square_root(
    weight: &Terms,
    limit: usize,
    work: &mut Work,
) -> Result<Option<(BigRational, Terms)>> {
    let (leading, scale) = weight.last_key_value().expect("nonempty weight");
    let (trailing, constant) = weight.first_key_value().expect("nonempty weight");
    if !scale.is_positive() || !constant.is_positive() {
        return Ok(None);
    }
    let (Some(first), Some(last)) = (half_powers(leading), half_powers(trailing)) else {
        return Ok(None);
    };
    let max_degree = degree(weight) / 2;
    let mut root = Terms::from([(first.clone(), BigRational::one())]);
    let mut remainder = weight.clone();
    remainder.pop_last();
    let double = scale + scale;
    while let Some((powers, coefficient)) = remainder.last_key_value() {
        work.charge(root.len().saturating_mul(first.len()))?;
        let Some(next) = subtract_powers(powers, &first) else {
            return Ok(None);
        };
        if next < last || next.iter().sum::<u32>() > max_degree || root.len() == limit {
            return Ok(None);
        }
        let value = coefficient / &double;
        work.check_coefficient(&value)?;
        for (powers, c) in &root {
            subtract_term(
                &mut remainder,
                add_powers(powers, &next),
                &double * c * &value,
                work,
            )?;
        }
        subtract_term(
            &mut remainder,
            add_powers(&next, &next),
            scale * &value * &value,
            work,
        )?;
        root.insert(next, value);
        work.check_term_count(root.len().max(remainder.len()))?;
    }
    Ok(Some((scale.clone(), root)))
}

fn subtract_term(terms: &mut Terms, key: Vec<u32>, c: BigRational, work: &Work) -> Result<()> {
    let value = terms.remove(&key).unwrap_or_default() - c;
    work.check_coefficient(&value)?;
    if !value.is_zero() {
        terms.insert(key, value);
    }
    Ok(())
}

// Sparse division on the shared exponent ring, charging every cancellation.
pub(super) fn exact_quotient(
    dividend: &Terms,
    divisor: &Terms,
    work: &mut Work,
) -> Result<Option<Terms>> {
    let Some((leading, scale)) = divisor.last_key_value() else {
        return Ok(None);
    };
    if dividend.is_empty() {
        return Ok(Some(Terms::new()));
    }
    let Some(max_degree) = degree(dividend).checked_sub(degree(divisor)) else {
        return Ok(None);
    };
    let mut remainder = dividend.clone();
    let mut quotient = Terms::new();
    while let Some((powers, coefficient)) = remainder.last_key_value() {
        work.charge(divisor.len().saturating_mul(leading.len()))?;
        let Some(shift) = subtract_powers(powers, leading) else {
            return Ok(None);
        };
        if shift.iter().sum::<u32>() > max_degree {
            return Ok(None);
        }
        let weight = coefficient / scale;
        work.check_coefficient(&weight)?;
        for (powers, c) in divisor {
            subtract_term(
                &mut remainder,
                add_powers(powers, &shift),
                c * &weight,
                work,
            )?;
        }
        quotient.insert(shift, weight);
        work.check_term_count(quotient.len().max(remainder.len()))?;
    }
    Ok(Some(quotient))
}
