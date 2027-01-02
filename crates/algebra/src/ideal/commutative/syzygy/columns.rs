//! Polynomial representatives of module maps, with compatible bases in adjacent degrees.

use super::{CommutativeAlgebraError as Error, Work, field::Field, module::Vector, ring};
use crate::{
    Monomial, Polynomial, RationalField, RationalFunction, RationalFunctionField, Symbol,
    groebner::canonical_support, polynomial::union_variables,
};

pub(super) trait Columns: Field {
    type Scale;

    fn column(
        value: &Vector<Self>,
        rows: usize,
        variables: &[Symbol],
        parameters: &[Symbol],
        inverse_scales: &[Self::Scale],
        work: &mut Work,
    ) -> Result<(Vec<Polynomial>, Self::Scale), Error>;
}

impl Columns for RationalField {
    type Scale = ();

    fn column(
        value: &Vector<Self>,
        rows: usize,
        variables: &[Symbol],
        _: &[Symbol],
        _: &[()],
        work: &mut Work,
    ) -> Result<(Vec<Polynomial>, ()), Error> {
        work.charge(rows)?;
        let mut entries = vec![Polynomial::zero(); rows];
        for (row, powers, coefficient) in value.terms() {
            work.charge(variables.len().max(1))?;
            work.coefficient(coefficient)?;
            entries[row]
                .terms
                .insert(Monomial(powers.into()), coefficient.clone());
        }
        Ok((polynomials(variables, entries), ()))
    }
}

impl Columns for RationalFunctionField {
    type Scale = RationalFunction;

    fn column(
        value: &Vector<Self>,
        rows: usize,
        variables: &[Symbol],
        parameters: &[Symbol],
        inverse_scales: &[RationalFunction],
        work: &mut Work,
    ) -> Result<(Vec<Polynomial>, RationalFunction), Error> {
        // D'_i = S_{i-1}^{-1} D_i S_i. Apply the previous basis change to the rows
        // before clearing each new column, so D'_i D'_{i+1} remains exactly zero.
        work.charge(rows)?;
        let mut terms = Vec::new();
        for (row, powers, coefficient) in value.terms() {
            let c = if inverse_scales.is_empty() {
                coefficient.clone()
            } else {
                Self::product(coefficient, &inverse_scales[row], work)?
            };
            Self::check(&c, work)?;
            terms.push((row, powers, c));
        }
        let scale = clearing_scale(terms.iter().map(|(_, _, c)| c), work)?;
        let mut entries = vec![Polynomial::zero(); rows];
        let symbols = union_variables(variables, parameters);
        for (row, powers, c) in terms {
            let cleared = Self::product(&c, &scale, work)?;
            Self::check(&cleared, work)?;
            if !cleared.denominator().variables().is_empty() {
                return Err(Error::Invariant("Schreyer denominator did not clear"));
            }
            let polynomial = cleared.numerator();
            work.charge(polynomial.term_count().saturating_mul(symbols.len().max(1)))?;
            let mut exponents = ring::exponents(variables, powers, &symbols);
            let inner: Vec<_> = polynomial
                .variables()
                .iter()
                .map(|v| symbols.binary_search(v).expect("declared parameter"))
                .collect();
            for (p, coefficient) in polynomial.terms() {
                for (&slot, &power) in inner.iter().zip(p) {
                    exponents[slot] = power;
                }
                entries[row].terms.insert(
                    Monomial(exponents.clone().into_boxed_slice()),
                    coefficient.clone(),
                );
            }
        }
        let inverse = scale.reciprocal()?;
        Self::check(&inverse, work)?;
        Ok((polynomials(&symbols, entries), inverse))
    }
}

fn clearing_scale<'a>(
    coefficients: impl Iterator<Item = &'a RationalFunction> + Clone,
    work: &mut Work,
) -> Result<RationalFunction, Error> {
    // A unit numerator guarantees primitive output after clearing by the LCM.
    // Monic Schreyer columns already have one, input lifts need not.
    let mut scale = if coefficients
        .clone()
        .any(|c| c.numerator().variables().is_empty())
    {
        RationalFunction::one()
    } else {
        coefficients
            .clone()
            .next()
            .ok_or(Error::Invariant("empty Schreyer column"))?
            .reciprocal()?
    };
    RationalFunctionField::check(&scale, work)?;
    for coefficient in coefficients {
        if scale.is_one() && coefficient.denominator().variables().is_empty() {
            continue;
        }
        // Cancellation in scale*c leaves exactly the denominator missing from the LCM.
        let partial = RationalFunctionField::product(&scale, coefficient, work)?;
        RationalFunctionField::check(&partial, work)?;
        if !partial.denominator().variables().is_empty() {
            let missing = RationalFunction::from_polynomial(partial.denominator().clone());
            scale = RationalFunctionField::product(&scale, &missing, work)?;
            RationalFunctionField::check(&scale, work)?;
        }
    }
    Ok(scale)
}

fn polynomials(symbols: &[Symbol], entries: Vec<Polynomial>) -> Vec<Polynomial> {
    entries
        .into_iter()
        .map(|mut p| {
            if !p.is_zero() {
                p.variables = symbols.to_vec();
            }
            canonical_support(p)
        })
        .collect()
}
