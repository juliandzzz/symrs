use std::collections::BTreeMap;

use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::{Polynomial, polynomial::Monomial, rational::univariate::UniPolynomial};
use symrs_core::Symbol;

use super::value::{Decoder, Depth, Encoder, Kind, ValueResult, WireCodec};
use crate::wire::WireError;

impl super::value::Sealed for Polynomial {}

impl WireCodec for Polynomial {
    const KIND: Kind = Kind::Polynomial;
    const MIN_BYTES: usize = 8;

    fn write(&self, out: &mut Encoder, depth: Depth) -> ValueResult<()> {
        let variables = self.variables();
        check_variables(variables)?;
        out.list(variables, |out, var| var.write(out, depth))?;
        out.count(self.term_count())?;
        for (exponents, coefficient) in self.terms() {
            if exponents.len() != variables.len() || coefficient.is_zero() {
                return Err(WireError::InvalidValue("invalid polynomial term"));
            }
            for &exponent in exponents {
                out.wire.put_u32(exponent)?;
            }
            coefficient.write(out, depth)?;
        }
        Ok(())
    }

    fn read(input: &mut Decoder<'_>, depth: Depth) -> ValueResult<Self> {
        let variables = input.list(Symbol::MIN_BYTES, |input| Symbol::read(input, depth))?;
        check_variables(&variables)?;
        let width = variables.len();
        let term_bytes = width * size_of::<u32>() + BigRational::MIN_BYTES;
        let term_count = input.count(term_bytes)?;
        let mut terms = BTreeMap::new();
        for _ in 0..term_count {
            let exponents: Box<[u32]> = (0..width)
                .map(|_| input.wire.get_u32())
                .collect::<ValueResult<_>>()?;
            let monomial = Monomial(exponents);
            if terms
                .last_key_value()
                .is_some_and(|(previous, _)| previous >= &monomial)
            {
                return Err(WireError::InvalidValue(
                    "polynomial terms are not strictly ordered",
                ));
            }
            let coefficient = BigRational::read(input, depth)?;
            if coefficient.is_zero() {
                return Err(WireError::InvalidValue("zero polynomial term"));
            }
            terms.insert(monomial, coefficient);
        }
        Ok(Self { variables, terms })
    }
}

impl super::value::Sealed for UniPolynomial {}

impl WireCodec for UniPolynomial {
    const KIND: Kind = Kind::UniPolynomial;
    const MIN_BYTES: usize = 4;

    fn write(&self, out: &mut Encoder, depth: Depth) -> ValueResult<()> {
        out.list(self.coefficients(), |out, coefficient| {
            coefficient.write(out, depth)
        })
    }

    fn read(input: &mut Decoder<'_>, depth: Depth) -> ValueResult<Self> {
        let coefficients = input.list(BigRational::MIN_BYTES, |input| {
            BigRational::read(input, depth)
        })?;
        if coefficients.last().is_some_and(Zero::is_zero) {
            return Err(WireError::InvalidValue(
                "univariate polynomial has trailing zero",
            ));
        }
        Ok(Self::from_coefficients(coefficients))
    }
}

fn check_variables(variables: &[Symbol]) -> ValueResult<()> {
    if variables.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(WireError::InvalidValue(
            "polynomial variables are not strictly ordered",
        ));
    }
    Ok(())
}
