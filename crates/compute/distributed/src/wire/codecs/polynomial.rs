use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::{
    CompactGcdImage, CompactPoly, GcdLimits, PackedMonomial, Polynomial, RationalFunction,
    SmallInt, modular::Zp64, polynomial::Monomial, rational::univariate::UniPolynomial,
};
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

impl super::value::Sealed for RationalFunction {}

impl WireCodec for RationalFunction {
    const KIND: Kind = Kind::RationalFunction;
    const MIN_BYTES: usize = 2 * Polynomial::MIN_BYTES;

    fn write(&self, out: &mut Encoder, depth: Depth) -> ValueResult<()> {
        self.numerator().write(out, depth)?;
        self.denominator().write(out, depth)
    }

    fn read(input: &mut Decoder<'_>, depth: Depth) -> ValueResult<Self> {
        let numerator = Polynomial::read(input, depth)?;
        let denominator = Polynomial::read(input, depth)?;
        let value = Self::new(numerator.clone(), denominator.clone())
            .map_err(|_| WireError::InvalidValue("invalid rational function"))?;
        if value.numerator() != &numerator || value.denominator() != &denominator {
            return Err(WireError::InvalidValue("noncanonical rational function"));
        }
        Ok(value)
    }
}

impl super::value::Sealed for CompactPoly {}

impl WireCodec for CompactPoly {
    const KIND: Kind = Kind::CompactPoly;
    const MIN_BYTES: usize = 8;

    fn write(&self, out: &mut Encoder, depth: Depth) -> ValueResult<()> {
        let variables = self.variables();
        check_variables(variables)?;
        out.list(variables, |out, var| var.write(out, depth))?;
        out.count(self.term_count())?;
        for (monomial, coefficient) in self.terms() {
            let exponents = monomial.exponents();
            if exponents.len() != variables.len() || coefficient.is_zero() {
                return Err(WireError::InvalidValue("invalid compact polynomial term"));
            }
            for exponent in exponents {
                out.wire.put_u32(exponent)?;
            }
            coefficient.to_bigint().write(out, depth)?;
        }
        Ok(())
    }

    fn read(input: &mut Decoder<'_>, depth: Depth) -> ValueResult<Self> {
        let variables = input.list(Symbol::MIN_BYTES, |input| Symbol::read(input, depth))?;
        let terms = read_packed_terms(input, variables.len(), BigInt::MIN_BYTES, |input| {
            BigInt::read(input, depth).map(SmallInt::from)
        })?;
        Self::from_sorted_terms(variables, terms)
            .ok_or(WireError::InvalidValue("noncanonical compact polynomial"))
    }
}

impl super::value::Sealed for GcdLimits {}

impl WireCodec for GcdLimits {
    const KIND: Kind = Kind::GcdLimits;
    const MIN_BYTES: usize = 3 * u64::MIN_BYTES;

    fn write(&self, out: &mut Encoder, _depth: Depth) -> ValueResult<()> {
        out.wire.put_u64(self.max_interpolation_bytes as u64)?;
        out.wire.put_u64(self.max_sparse_merge_work as u64)?;
        out.wire.put_u64(self.max_primes as u64)
    }

    fn read(input: &mut Decoder<'_>, _depth: Depth) -> ValueResult<Self> {
        let mut limit = || usize::try_from(input.wire.get_u64()?).map_err(|_| WireError::Limit);
        Ok(Self {
            max_interpolation_bytes: limit()?,
            max_sparse_merge_work: limit()?,
            max_primes: limit()?,
        })
    }
}

impl super::value::Sealed for CompactGcdImage {}

impl WireCodec for CompactGcdImage {
    const KIND: Kind = Kind::CompactGcdImage;
    const MIN_BYTES: usize = 32;

    fn write(&self, out: &mut Encoder, _depth: Depth) -> ValueResult<()> {
        let arity = self.terms.first().map_or(0, |(m, _)| m.exponents().len());
        check_image(self, arity)?;
        out.wire.put_u64(self.prime)?;
        out.wire.put_u64(self.attempt)?;
        out.wire.put_u64(self.degree)?;
        out.count(arity)?;
        out.list(&self.terms, |out, (monomial, residue)| {
            for exponent in monomial.exponents() {
                out.wire.put_u32(exponent)?;
            }
            out.wire.put_u64(*residue)
        })
    }

    fn read(input: &mut Decoder<'_>, _depth: Depth) -> ValueResult<Self> {
        let prime = input.wire.get_u64()?;
        let attempt = input.wire.get_u64()?;
        let degree = input.wire.get_u64()?;
        let arity = input.count(size_of::<u32>())?;
        let terms = read_packed_terms(input, arity, u64::MIN_BYTES, |input| input.wire.get_u64())?;
        let image = Self {
            prime,
            attempt,
            degree,
            terms,
        };
        check_image(&image, arity)?;
        Ok(image)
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

fn read_packed_terms<T>(
    input: &mut Decoder<'_>,
    arity: usize,
    coefficient_bytes: usize,
    coefficient: impl Fn(&mut Decoder<'_>) -> ValueResult<T>,
) -> ValueResult<Vec<(PackedMonomial, T)>> {
    let term_bytes = arity * size_of::<u32>() + coefficient_bytes;
    let count = input.count(term_bytes)?;
    let mut exponents = vec![0; arity];
    let mut terms = Vec::with_capacity(count);
    for _ in 0..count {
        for exponent in &mut exponents {
            *exponent = input.wire.get_u32()?;
        }
        terms.push((PackedMonomial::new(&exponents), coefficient(input)?));
    }
    Ok(terms)
}

fn check_image(image: &CompactGcdImage, arity: usize) -> ValueResult<()> {
    if Zp64::new(image.prime).is_none()
        || (image.degree == 0) != image.terms.is_empty()
        || (arity == 0) != image.terms.is_empty()
        || image
            .terms
            .iter()
            .any(|(m, r)| m.exponents().len() != arity || *r == 0 || *r >= image.prime)
        || image.terms.windows(2).any(|pair| pair[0].0 <= pair[1].0)
    {
        return Err(WireError::InvalidValue("noncanonical compact GCD image"));
    }
    Ok(())
}

fn check_variables(variables: &[Symbol]) -> ValueResult<()> {
    if variables.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(WireError::InvalidValue(
            "polynomial variables are not strictly ordered",
        ));
    }
    Ok(())
}
