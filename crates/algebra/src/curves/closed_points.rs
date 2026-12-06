//! Primitive-element representations of finite affine schemes over the rationals.

use num_rational::BigRational;
use num_traits::{One, ToPrimitive};
use symrs_core::Symbol;

use super::CurveError;
use crate::factorization::{FactorizationOutcome, factor_univariate_polynomial};
use crate::ideal::commutative::{
    CommutativeAlgebraError, RadicalLimits, zero_dimensional_radical_with_limits,
};
use crate::ideal::groebner::GroebnerBasisError;
use crate::ideal::ideals::{ModuleIdealError, ModuleIdealLimits, PolynomialIdeal};
use crate::polynomial::Polynomial;
use crate::rational::univariate::UniPolynomial;

/// Work bounds for computing the support of a finite bivariate ideal.
#[derive(Clone, Copy, Debug)]
pub struct ClosedPointLimits {
    max_input_degree: u64,
    max_degree: usize,
    max_separator_attempts: usize,
}

impl Default for ClosedPointLimits {
    fn default() -> Self {
        Self {
            max_input_degree: 128,
            max_degree: 256,
            max_separator_attempts: 128,
        }
    }
}

impl ClosedPointLimits {
    /// Bounds the total degree of the input generators.
    #[must_use]
    pub const fn with_max_input_degree(mut self, degree: u64) -> Self {
        self.max_input_degree = degree;
        self
    }

    /// Bounds both the radical quotient dimension and radicalization eliminants.
    #[must_use]
    pub const fn with_max_degree(mut self, degree: usize) -> Self {
        self.max_degree = degree;
        self
    }

    /// Bounds the number of linear forms tested for shape position.
    #[must_use]
    pub const fn with_max_separator_attempts(mut self, attempts: usize) -> Self {
        self.max_separator_attempts = attempts;
        self
    }
}

/// A closed point represented by a residue field and the two coordinate residues.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ClosedPoint {
    modulus: UniPolynomial,
    coordinates: [UniPolynomial; 2],
}

impl ClosedPoint {
    /// The monic irreducible polynomial of the separating primitive element.
    pub fn modulus(&self) -> &UniPolynomial {
        &self.modulus
    }

    /// The two residues in input coordinate order, reduced modulo the modulus.
    pub fn coordinates(&self) -> &[UniPolynomial; 2] {
        &self.coordinates
    }

    /// The number of geometric points represented by this rational closed point.
    pub fn degree(&self) -> usize {
        self.modulus.coefficients().len() - 1
    }
}

/// Returns all closed points of a finite affine scheme, ignoring multiplicity.
///
/// A unit ideal gives an empty support; a positive-dimensional scheme is rejected.
pub fn closed_points(
    generators: &[Polynomial],
    variables: &[Symbol; 2],
    limits: ClosedPointLimits,
) -> Result<Vec<ClosedPoint>, CurveError> {
    for g in generators {
        if g.terms().any(|(powers, _)| {
            powers.iter().map(|&power| u64::from(power)).sum::<u64>() > limits.max_input_degree
        }) {
            return Err(CurveError::LimitExceeded("closed point input degree"));
        }
    }
    let ideal = PolynomialIdeal::new(generators.iter().cloned(), variables.iter().cloned())
        .map_err(ideal_error)?;
    if ideal.is_unit_ideal() {
        return Ok(Vec::new());
    }
    let radical = zero_dimensional_radical_with_limits(
        &ideal,
        RadicalLimits::new(ModuleIdealLimits::default(), limits.max_degree),
    )
    .map_err(commutative_error)?;
    let degree = radical
        .hilbert_series()
        .map_err(commutative_error)?
        .degree()
        .to_usize()
        .filter(|&degree| degree <= limits.max_degree)
        .ok_or(CurveError::LimitExceeded("closed point quotient dimension"))?;
    let last = variables[0].name().max(variables[1].name());
    let primitive = Symbol::new(format!("{last}_primitive"));
    let coordinate = UniPolynomial::monomial(1, BigRational::one());
    let t = coordinate.to_polynomial(&primitive);
    let x = coordinate.to_polynomial(&variables[0]);
    let generators = radical.generators();

    for k in 0..limits.max_separator_attempts {
        let ky = UniPolynomial::monomial(1, BigRational::from_integer(k.into()))
            .to_polynomial(&variables[1]);
        let relation = &t - &x - ky;
        let shape = PolynomialIdeal::new(
            generators.iter().cloned().chain([relation]),
            variables.iter().cloned().chain([primitive.clone()]),
        )
        .map_err(ideal_error)?;
        let eliminant = shape
            .basis()
            .univariate_eliminant(&primitive)
            .ok_or(CurveError::Arithmetic("missing closed point eliminant"))?;
        // Equality of degrees certifies that Q[t] is the entire radical quotient.
        if UniPolynomial::sparse_degree(eliminant, &primitive)
            .map_err(|_| CurveError::Arithmetic("non-univariate closed point eliminant"))?
            == Some(degree)
        {
            return shape_points(&shape, eliminant, &primitive, variables, degree);
        }
    }
    Err(CurveError::LimitExceeded("closed point separator attempts"))
}

fn shape_points(
    shape: &PolynomialIdeal,
    eliminant: &Polynomial,
    primitive: &Symbol,
    variables: &[Symbol; 2],
    degree: usize,
) -> Result<Vec<ClosedPoint>, CurveError> {
    let coordinate = UniPolynomial::monomial(1, BigRational::one());
    let residue = |variable: &Symbol| {
        let remainder = shape
            .normal_form(&coordinate.to_polynomial(variable))
            .map_err(ideal_error)?;
        UniPolynomial::from_polynomial(&remainder, primitive, degree)
            .map_err(|_| CurveError::Arithmetic("invalid closed point coordinate remainder"))
    };
    let coordinates = [residue(&variables[0])?, residue(&variables[1])?];
    let factors = match factor_univariate_polynomial(eliminant)
        .map_err(|_| CurveError::Arithmetic("closed point eliminant factorization"))?
    {
        FactorizationOutcome::Complete(factors) => factors,
        FactorizationOutcome::ResourceExhausted(_) => {
            return Err(CurveError::LimitExceeded(
                "closed point eliminant factorization",
            ));
        }
        _ => {
            return Err(CurveError::Arithmetic(
                "invalid closed point eliminant factorization",
            ));
        }
    };
    factors
        .factors()
        .iter()
        .map(|factor| {
            let modulus = UniPolynomial::from_polynomial(factor.polynomial(), primitive, degree)
                .map_err(|_| CurveError::Arithmetic("invalid closed point residue field"))?;
            let coordinates = coordinates
                .each_ref()
                .map(|coordinate| coordinate.div_rem(&modulus).expect("irreducible modulus").1);
            Ok(ClosedPoint {
                modulus,
                coordinates,
            })
        })
        .collect()
}

fn ideal_error(error: ModuleIdealError) -> CurveError {
    match error {
        ModuleIdealError::DuplicateRingVariable(_) | ModuleIdealError::UndeclaredVariable(_) => {
            CurveError::InvalidInput("expected two distinct declared closed point variables")
        }
        ModuleIdealError::ResourceLimit { .. }
        | ModuleIdealError::Groebner(GroebnerBasisError::ResourceLimit { .. }) => {
            CurveError::LimitExceeded("closed point ideal computation")
        }
        _ => CurveError::Arithmetic("closed point ideal computation"),
    }
}

fn commutative_error(error: CommutativeAlgebraError) -> CurveError {
    match error {
        CommutativeAlgebraError::NotZeroDimensional => {
            CurveError::InvalidInput("closed point scheme has positive dimension")
        }
        CommutativeAlgebraError::Limit { resource, .. } => CurveError::LimitExceeded(resource),
        CommutativeAlgebraError::Ideal(error) => ideal_error(error),
        CommutativeAlgebraError::Groebner(GroebnerBasisError::ResourceLimit { .. }) => {
            CurveError::LimitExceeded("closed point Gröbner computation")
        }
        _ => CurveError::Arithmetic("closed point commutative algebra computation"),
    }
}

#[cfg(test)]
mod tests {
    use num_rational::BigRational;
    use num_traits::{One, Zero};

    use super::*;

    #[test]
    fn separates_nonprimitive_coordinates_in_input_order() {
        let variables = [Symbol::new("z"), Symbol::new("a")];
        let two = BigRational::from_integer(2.into());
        let three = BigRational::from_integer(3.into());
        let generators = [
            (&UniPolynomial::monomial(2, BigRational::one())
                - UniPolynomial::constant(two.clone()))
            .to_polynomial(&variables[0]),
            (&UniPolynomial::monomial(2, BigRational::one())
                - UniPolynomial::constant(three.clone()))
            .to_polynomial(&variables[1]),
        ];
        let limits = ClosedPointLimits::default();
        assert_eq!(
            closed_points(
                &generators,
                &variables,
                limits.with_max_separator_attempts(1)
            ),
            Err(CurveError::LimitExceeded("closed point separator attempts"))
        );
        let points = closed_points(&generators, &variables, limits).unwrap();
        assert_eq!(points.len(), 1);
        let point = &points[0];
        assert_eq!(point.degree(), 4);
        let [x, y] = point.coordinates();
        let residue = |p: UniPolynomial| p.div_rem(point.modulus()).unwrap().1;
        assert_eq!(residue(x * x), UniPolynomial::constant(two));
        assert_eq!(residue(y * y), UniPolynomial::constant(three));
        assert_eq!(x + y, UniPolynomial::monomial(1, BigRational::one()));
    }

    #[test]
    fn radicalizes_and_factors_a_scheme_with_multiple_residue_degrees() {
        let variables = [Symbol::new("x"), Symbol::new("y")];
        let t = UniPolynomial::monomial(1, BigRational::one());
        let x = t.to_polynomial(&variables[0]);
        let y = t.to_polynomial(&variables[1]);
        let generators = [
            x.mul(&x).unwrap().mul(&(&x - Polynomial::one())).unwrap(),
            y.mul(&y).unwrap() - &x - &x,
        ];
        let points = closed_points(&generators, &variables, ClosedPointLimits::default()).unwrap();
        assert_eq!(
            points.iter().map(ClosedPoint::degree).collect::<Vec<_>>(),
            [1, 2]
        );
        assert!(points[0].coordinates().iter().all(UniPolynomial::is_zero));
        let [x, y] = points[1].coordinates();
        assert_eq!(x, &UniPolynomial::one());
        assert_eq!(
            (y * y)
                .div_rem(points[1].modulus())
                .unwrap()
                .1
                .coefficient(0),
            BigRational::from_integer(2.into())
        );
    }

    #[test]
    fn distinguishes_empty_positive_dimensional_and_bounded_schemes() {
        let variables = [Symbol::new("x"), Symbol::new("y")];
        let limits = ClosedPointLimits::default();
        let x = UniPolynomial::monomial(1, BigRational::one()).to_polynomial(&variables[0]);
        assert!(
            closed_points(&[Polynomial::one()], &variables, limits)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            closed_points(&[x], &variables, limits),
            Err(CurveError::InvalidInput(
                "closed point scheme has positive dimension"
            ))
        );
        let polynomial =
            UniPolynomial::from_coefficients([BigRational::zero(), BigRational::one()]);
        let generators = variables
            .each_ref()
            .map(|variable| polynomial.to_polynomial(variable));
        assert_eq!(
            closed_points(&generators, &variables, limits.with_max_input_degree(0)),
            Err(CurveError::LimitExceeded("closed point input degree"))
        );
    }
}
