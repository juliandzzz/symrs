//! Exact computations in a presented number field and its maximal order.

pub mod class_group;
pub(crate) mod embeddings;
mod ideal;
mod lattice;
mod limits;
mod order;
mod power_basis;
mod presentation;
mod residue;
pub mod units;

use std::sync::Arc;

use num_bigint::BigInt;
use num_integer::Integer;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_algebra::UniPolynomial;
use symrs_algebra::modular::Zp64;

use ideal::IdealLattice;
pub(crate) use lattice::{ReducedLattice, nearest_integer};
use lattice::{combination, coordinates, integer_coordinates};
pub(crate) use power_basis::certify_irreducible;
pub(crate) use presentation::{reduced_model, translate};

use crate::{AntError, Result};
use order::Order;

pub use limits::NumberFieldLimits;

/// The field Q[t]/(f), equipped with a computed integral basis of its maximal order.
/// Equality denotes the same presentation, not abstract field isomorphism.
#[derive(Clone, Debug)]
pub struct NumberField(Arc<FieldData>);

/// An exact number field element, in canonical power-basis coordinates.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NumberFieldElement {
    field: NumberField,
    coefficients: Vec<BigRational>,
}

/// An integral ideal of a maximal order, represented by a canonical row Hermite basis.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct IntegralIdeal {
    field: NumberField,
    lattice: IdealLattice,
}

/// A fractional ideal stored as an integral numerator over a positive denominator.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FractionalIdeal {
    numerator: IntegralIdeal,
    denominator: BigInt,
}

/// One prime ideal above a rational prime, with its exact splitting invariants.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PrimeIdealFactor {
    prime_field: Zp64,
    ideal: IntegralIdeal,
    ramification_index: usize,
    residue_degree: usize,
}

#[derive(Debug)]
struct TranslatedBasis {
    center: BigRational,
    triangular: Vec<Vec<BigRational>>,
}

#[derive(Debug)]
struct FieldData {
    polynomial: Vec<BigInt>,
    modulus: UniPolynomial,
    order: Order,
    integral_basis: Vec<Vec<BigRational>>,
    translation: Option<TranslatedBasis>,
    discriminant: BigInt,
    index: BigInt,
    signature: (usize, usize),
    limits: NumberFieldLimits,
}

impl NumberField {
    /// Evaluates a polynomial in the field generator, with ascending rational coefficients.
    pub fn element(&self, coefficients: Vec<BigRational>) -> Result<NumberFieldElement> {
        self.0.limits.check_element(&coefficients)?;
        let normalized = coefficients.into_iter().map(|value| {
            let (numerator, denominator) = value.into_raw();
            BigRational::new(numerator, denominator)
        });
        Ok(self.power_element(power_basis::reduce(&self.0.modulus, normalized.collect())))
    }

    /// Creates an element from exactly `degree()` maximal-order basis coordinates.
    pub fn integral_element(&self, coefficients: &[BigInt]) -> Result<NumberFieldElement> {
        if coefficients.len() != self.degree() {
            return Err(AntError::InvalidInput(
                "incorrect number of integral basis coordinates",
            ));
        }
        self.0
            .limits
            .check_integer_bits(coefficients, "number field element coefficient bits")?;
        Ok(self.power_element(combination(self.integral_basis(), coefficients)))
    }

    /// Returns maximal-order basis coordinates, rejecting elements outside the maximal order.
    pub fn integral_coordinates(&self, element: &NumberFieldElement) -> Result<Vec<BigInt>> {
        self.require_same(element.field())?;
        integer_coordinates(self.order_coordinates(element)).ok_or(AntError::InvalidInput(
            "element is not an algebraic integer",
        ))
    }

    /// The additive identity.
    pub fn zero(&self) -> NumberFieldElement {
        self.power_element(vec![BigRational::zero(); self.degree()])
    }

    /// The multiplicative identity.
    pub fn one(&self) -> NumberFieldElement {
        let mut result = self.zero();
        result.coefficients[0] = BigRational::one();
        result
    }

    /// The residue class of `t` in the defining presentation.
    pub fn generator(&self) -> NumberFieldElement {
        self.power_element(power_basis::reduce(
            &self.0.modulus,
            UniPolynomial::monomial(1, BigRational::one()),
        ))
    }

    fn order_coordinates(&self, element: &NumberFieldElement) -> Vec<BigRational> {
        let mut value = element.coefficients.clone();
        let basis = if let Some(translation) = &self.0.translation {
            translate(&mut value, &translation.center);
            &translation.triangular
        } else {
            self.integral_basis()
        };
        coordinates(basis, value)
    }

    fn power_element(&self, coefficients: Vec<BigRational>) -> NumberFieldElement {
        NumberFieldElement {
            field: self.clone(),
            coefficients,
        }
    }

    /// Factors `(p)` in the maximal order, including for primes dividing the power-basis index.
    ///
    /// Rejects composite arguments and reports exhaustion of the residue-splitting budget.
    pub fn prime_decomposition(&self, prime: u64) -> Result<Vec<PrimeIdealFactor>> {
        let field = Zp64::new(prime).ok_or(AntError::NotPrime(prime))?;
        let algebra = self.0.order.residue_algebra(field);
        let mut factors: Vec<_> = algebra
            .local_components(self.0.limits.prime_split_budget())?
            .into_iter()
            .map(|component| PrimeIdealFactor {
                prime_field: field,
                ideal: self.ideal(IdealLattice::from_hermite(component.preimage)),
                // The component O_K/P^e has F_p-dimension e f by its ideal filtration.
                ramification_index: component.dimension / component.residue_degree,
                residue_degree: component.residue_degree,
            })
            .collect();
        factors.sort_unstable_by(|a, b| a.ideal.hnf_basis().cmp(b.ideal.hnf_basis()));
        Ok(factors)
    }

    /// The zero ideal.
    pub fn zero_ideal(&self) -> IntegralIdeal {
        self.ideal(IdealLattice::zero())
    }

    /// The unit ideal, equal to the full maximal order.
    pub fn unit_ideal(&self) -> IntegralIdeal {
        self.ideal(IdealLattice::unit(self.degree()))
    }

    /// Forms the principal ideal of an element of this maximal order.
    pub fn principal_ideal(&self, generator: &NumberFieldElement) -> Result<IntegralIdeal> {
        self.ideal_generated_by(std::slice::from_ref(generator))
    }

    /// Forms the ideal generated by algebraic integers in this maximal order.
    /// An empty set generates the zero ideal.
    pub fn ideal_generated_by(&self, generators: &[NumberFieldElement]) -> Result<IntegralIdeal> {
        let coordinates = generators
            .iter()
            .map(|generator| self.integral_coordinates(generator));
        IdealLattice::generated_by(&self.0.order, coordinates).map(|lattice| self.ideal(lattice))
    }

    fn ideal(&self, lattice: IdealLattice) -> IntegralIdeal {
        IntegralIdeal {
            field: self.clone(),
            lattice,
        }
    }

    fn require_same(&self, other: &Self) -> Result<()> {
        if self != other {
            return Err(AntError::InvalidInput("number field presentations differ"));
        }
        Ok(())
    }
}

impl NumberFieldElement {
    /// The element’s field presentation.
    pub fn field(&self) -> &NumberField {
        &self.field
    }

    /// Exactly `degree()` ascending power-basis coefficients.
    pub fn coefficients(&self) -> &[BigRational] {
        &self.coefficients
    }

    /// Exact field norm to Q, including its sign.
    pub fn norm(&self) -> Result<BigRational> {
        power_basis::norm_in_power_basis(&self.field.0.modulus, &self.coefficients)
    }

    /// Adds elements in the same presentation.
    pub fn add(&self, other: &Self) -> Result<Self> {
        self.field.require_same(&other.field)?;
        Ok(self.field.power_element(
            self.coefficients
                .iter()
                .zip(&other.coefficients)
                .map(|(left, right)| left + right)
                .collect(),
        ))
    }

    /// Subtracts elements in the same presentation.
    pub fn sub(&self, other: &Self) -> Result<Self> {
        self.field.require_same(&other.field)?;
        Ok(self.field.power_element(
            self.coefficients
                .iter()
                .zip(&other.coefficients)
                .map(|(left, right)| left - right)
                .collect(),
        ))
    }

    /// Multiplies elements in the same presentation.
    pub fn mul(&self, other: &Self) -> Result<Self> {
        self.field.require_same(&other.field)?;
        Ok(self.field.power_element(power_basis::mul_reduced(
            &self.field.0.modulus,
            &self.coefficients,
            &other.coefficients,
        )))
    }

    /// Inverts a nonzero element in the exact field.
    pub fn inverse(&self) -> Result<Self> {
        Ok(self.field.power_element(power_basis::inverse(
            &self.field.0.modulus,
            &self.coefficients,
        )?))
    }

    /// Divides by a nonzero element of the same presentation.
    pub fn div(&self, other: &Self) -> Result<Self> {
        self.field.require_same(&other.field)?;
        let inverse = other.inverse()?;
        Ok(self.field.power_element(power_basis::mul_reduced(
            &self.field.0.modulus,
            &self.coefficients,
            &inverse.coefficients,
        )))
    }
}

impl IntegralIdeal {
    /// The ideal’s ambient field presentation.
    pub fn field(&self) -> &NumberField {
        &self.field
    }

    /// The row Hermite basis, in maximal-order basis coordinates.
    pub fn hnf_basis(&self) -> &[Vec<BigInt>] {
        self.lattice.basis()
    }

    /// The absolute ideal norm, with norm zero for the zero ideal.
    pub fn norm(&self) -> &BigInt {
        self.lattice.norm()
    }

    /// Tests whether a field element belongs to this ideal.
    pub fn contains(&self, element: &NumberFieldElement) -> Result<bool> {
        self.field.require_same(element.field())?;
        let coordinates = self.field.order_coordinates(element);
        Ok(integer_coordinates(coordinates).is_some_and(|row| self.lattice.contains(row)))
    }

    /// Tests whether this ideal contains the other ideal.
    pub fn contains_ideal(&self, other: &Self) -> Result<bool> {
        self.field.require_same(&other.field)?;
        Ok(self.lattice.contains_lattice(&other.lattice))
    }

    /// Adds two ideals in the same maximal order.
    pub fn add(&self, other: &Self) -> Result<Self> {
        self.field.require_same(&other.field)?;
        let lattice = self.lattice.add(&other.lattice, self.field.degree())?;
        Ok(self.field.ideal(lattice))
    }

    /// Multiplies two ideals in the same maximal order.
    pub fn mul(&self, other: &Self) -> Result<Self> {
        self.field.require_same(&other.field)?;
        let lattice = self.lattice.mul(&other.lattice, &self.field.0.order)?;
        Ok(self.field.ideal(lattice))
    }

    /// Intersects two ideals in the same maximal order.
    pub fn intersection(&self, other: &Self) -> Result<Self> {
        self.field.require_same(&other.field)?;
        let lattice = self
            .lattice
            .intersection(&other.lattice, self.field.degree())?;
        Ok(self.field.ideal(lattice))
    }

    /// Computes the fractional inverse of a nonzero integral ideal.
    pub fn inverse(&self) -> Result<FractionalIdeal> {
        self.scaled_inverse(&BigInt::one())
    }

    /// For a nonzero ideal `I`, computes the integral ideal `N(I) I^-1`.
    /// Its product with `I` is the principal ideal `(N(I))`.
    pub fn complement(&self) -> Result<Self> {
        let lattice = self.lattice.complement(&self.field.0.order)?;
        Ok(self.field.ideal(lattice))
    }
}

impl IntegralIdeal {
    fn scaled_inverse(&self, scale: &BigInt) -> Result<FractionalIdeal> {
        let mut numerator = self.complement()?;
        numerator.lattice.scale(scale);
        Ok(FractionalIdeal::normalized(numerator, self.norm().clone()))
    }
}

impl FractionalIdeal {
    /// Constructs the quotient of an integral ideal by a positive integer.
    pub fn new(numerator: IntegralIdeal, denominator: BigInt) -> Result<Self> {
        if !denominator.is_positive() {
            return Err(AntError::InvalidInput(
                "fractional ideal denominator must be positive",
            ));
        }
        numerator.field.0.limits.check_integer_bits(
            std::slice::from_ref(&denominator),
            "fractional ideal denominator bits",
        )?;
        Ok(Self::normalized(numerator, denominator))
    }

    /// The integral numerator in the normalized representation.
    pub fn numerator(&self) -> &IntegralIdeal {
        &self.numerator
    }

    /// The least positive integer that clears the ideal’s denominators.
    pub fn denominator(&self) -> &BigInt {
        &self.denominator
    }

    /// The exact absolute norm, with norm zero for the zero ideal.
    pub fn norm(&self) -> BigRational {
        BigRational::new(
            self.numerator.norm().clone(),
            self.denominator.pow(self.numerator.field.degree() as u32),
        )
    }

    /// Adds two fractional ideals in the same maximal order.
    pub fn add(&self, other: &Self) -> Result<Self> {
        let field = &self.numerator.field;
        field.require_same(&other.numerator.field)?;
        let denominator = self.denominator.lcm(&other.denominator);
        let lattice = self.numerator.lattice.add_scaled(
            &(&denominator / &self.denominator),
            &other.numerator.lattice,
            &(&denominator / &other.denominator),
            field.degree(),
        )?;
        Ok(Self::normalized(field.ideal(lattice), denominator))
    }

    /// Multiplies two fractional ideals in the same maximal order.
    pub fn mul(&self, other: &Self) -> Result<Self> {
        let numerator = self.numerator.mul(&other.numerator)?;
        Ok(Self::normalized(
            numerator,
            &self.denominator * &other.denominator,
        ))
    }

    /// Inverts a nonzero fractional ideal.
    pub fn inverse(&self) -> Result<Self> {
        self.numerator.scaled_inverse(&self.denominator)
    }

    fn normalized(mut numerator: IntegralIdeal, mut denominator: BigInt) -> Self {
        numerator.lattice.cancel_denominator(&mut denominator);
        Self {
            numerator,
            denominator,
        }
    }
}

impl PrimeIdealFactor {
    /// The rational prime below this ideal.
    pub fn prime(&self) -> u64 {
        self.prime_field.characteristic()
    }

    /// The prime ideal in the maximal order.
    pub fn ideal(&self) -> &IntegralIdeal {
        &self.ideal
    }

    /// The exponent of this ideal in the factorization of `(p)`.
    pub fn ramification_index(&self) -> usize {
        self.ramification_index
    }

    /// Returns the canonical maximal-order representative of `element^p mod P`.
    ///
    /// The input must be an algebraic integer in this presentation. This is the
    /// residue-field Frobenius, not a global automorphism of the number field.
    pub fn frobenius(&self, element: &NumberFieldElement) -> Result<NumberFieldElement> {
        let field = self.ideal.field();
        let coordinates = field.integral_coordinates(element)?;
        let algebra = field.0.order.residue_algebra(self.prime_field);
        let reduced = self
            .ideal
            .lattice
            .remainder(algebra.frobenius(&coordinates));
        Ok(field.power_element(combination(field.integral_basis(), &reduced)))
    }

    /// The degree of this ideal’s residue field over F_p.
    pub fn residue_degree(&self) -> usize {
        self.residue_degree
    }
}

#[cfg(test)]
mod tests;
