//! Prepare total rational matrix entries and realize them from exact sample coordinates.

use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::{ToPrimitive, Zero};
use symrs::math::{FactorizationOutcome, factor_univariate_polynomial};
use symrs::{
    Expr, ExprView, Polynomial, PolynomialError, RationalFunction, RealAlgebraic, Symbol,
    SymbolicExprMatrix,
};
use symrs_verify::smt::Model;

use super::MatrixWitnessError;

pub(super) struct Parameterization {
    shape: (usize, usize),
    entries: Vec<(usize, usize, RationalFunction)>,
}

impl Parameterization {
    pub(super) fn new(matrix: &SymbolicExprMatrix) -> Result<Self, MatrixWitnessError> {
        let shape = matrix.shape();
        if !(1..=4).contains(&shape.0) || !(1..=4).contains(&shape.1) {
            return Err(MatrixWitnessError::Shape(shape.0, shape.1));
        }
        if !matrix.domain_conditions().is_empty() {
            return Err(PolynomialError::DomainRestricted.into());
        }
        let entries = matrix
            .iter_stored()
            .map(|(row, col, entry)| {
                check_entry(entry, 0)?;
                Ok((
                    row,
                    col,
                    RationalFunction::from(Polynomial::from_expr(entry)?),
                ))
            })
            .collect::<Result<_, MatrixWitnessError>>()?;
        Ok(Self { shape, entries })
    }

    pub(super) fn realize(
        &self,
        sample: &mut RationalCoordinates<'_>,
    ) -> Result<SymbolicExprMatrix, MatrixWitnessError> {
        let mut entries = Vec::with_capacity(self.entries.len());
        for (row, col, entry) in &self.entries {
            let value = sample.evaluate(entry)?;
            entries.push((*row, *col, Expr::from_normalized_rational(value)));
        }
        Ok(SymbolicExprMatrix::from_triplets(
            self.shape.0,
            self.shape.1,
            entries,
        )?)
    }
}

pub(super) struct RationalCoordinates<'a> {
    model: &'a Model,
    values: HashMap<Symbol, BigRational>,
}

impl<'a> RationalCoordinates<'a> {
    pub(super) fn new(model: &'a Model) -> Self {
        Self {
            model,
            values: HashMap::new(),
        }
    }

    fn evaluate(&mut self, entry: &RationalFunction) -> Result<BigRational, MatrixWitnessError> {
        for variable in entry.numerator().variables() {
            self.assign(variable)?;
        }
        Ok(entry.evaluate(&self.values)?)
    }

    fn assign(&mut self, symbol: &Symbol) -> Result<(), MatrixWitnessError> {
        if let std::collections::hash_map::Entry::Vacant(slot) = self.values.entry(symbol.clone()) {
            let value = match self.model.real(symbol) {
                Some(sample) => sample_rational(sample)?
                    .ok_or_else(|| MatrixWitnessError::NonRationalSample(symbol.clone()))?,
                None => BigRational::zero(),
            };
            slot.insert(value);
        }
        Ok(())
    }
}

fn sample_rational(sample: &RealAlgebraic) -> Result<Option<BigRational>, MatrixWitnessError> {
    let defining = sample.defining_polynomial();
    if let Some(value) = linear_root(defining) {
        return Ok(Some(value));
    }
    // CAD normalizes linear and some low-degree sections; the general section may
    // still be defined by a reducible polynomial with an isolated rational root.
    let FactorizationOutcome::Complete(factors) = factor_univariate_polynomial(defining)? else {
        return Ok(None);
    };
    Ok(factors
        .factors()
        .iter()
        .filter_map(|factor| linear_root(factor.polynomial()))
        .find(|value| sample.isolating_interval().contains(value)))
}

fn linear_root(poly: &Polynomial) -> Option<BigRational> {
    let mut constant = BigRational::zero();
    let mut slope = None;
    for (powers, value) in poly.terms() {
        match powers {
            [0] => constant = value.clone(),
            [1] => slope = Some(value),
            _ => return None,
        }
    }
    slope.map(|slope| -constant / slope)
}

// Preflight sparse expansion: the unbounded polynomial constructor expands products
// before CAD can apply its own limits. Bound total degree, expansion and nesting here.
fn check_entry(entry: &Expr, depth: usize) -> Result<(u32, u32), MatrixWitnessError> {
    const MAX_DEGREE: u32 = 64;
    const MAX_TERMS: u32 = 4_096;
    if depth == 128 {
        return Err(MatrixWitnessError::EntryBudget);
    }
    let check = |degree, terms| {
        if degree > MAX_DEGREE || terms > MAX_TERMS {
            Err(MatrixWitnessError::EntryBudget)
        } else {
            Ok((degree, terms))
        }
    };
    match entry.view() {
        ExprView::Rational(_) => Ok((0, 1)),
        ExprView::Symbol(_) => Ok((1, 1)),
        ExprView::Add(entries) => {
            entries
                .iter()
                .try_fold((0_u32, 0_u32), |(degree, terms), term| {
                    let (d, t) = check_entry(term, depth + 1)?;
                    check(degree.max(d), terms.saturating_add(t))
                })
        }
        ExprView::Mul(entries) => {
            entries
                .iter()
                .try_fold((0_u32, 1_u32), |(degree, terms), factor| {
                    let (d, t) = check_entry(factor, depth + 1)?;
                    check(degree.saturating_add(d), terms.saturating_mul(t))
                })
        }
        ExprView::Pow { base, exponent } => {
            let (degree, terms) = check_entry(base, depth + 1)?;
            let exponent = exponent
                .to_u32()
                .filter(|value| *value <= MAX_DEGREE)
                .ok_or(MatrixWitnessError::EntryBudget)?;
            check(
                degree.saturating_mul(exponent),
                terms.saturating_pow(exponent),
            )
        }
        _ => Err(PolynomialError::UnsupportedExpression(entry.to_string()).into()),
    }
}
