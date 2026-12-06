//! Generalized Reed–Solomon evaluation codes with bounded-distance decoding.

use std::cmp::Ordering;
use std::fmt::Debug;

use rayon::prelude::*;
use symrs_algebra::modular::finite_field::PrimeField;
use thiserror::Error;

use crate::ext_field::{ExtFieldElem, FiniteExtField};

use sealed::Field;

/// Maximum supported number of evaluation points.
pub const MAX_REED_SOLOMON_LENGTH: usize = 4096;
const PARALLEL_WORK_THRESHOLD: usize = 32_768;

/// A supported Reed–Solomon alphabet. This trait is sealed.
pub trait ReedSolomonField: sealed::Sealed<Self::Symbol> {
    /// Canonical field element accepted by the code.
    type Symbol: Clone + Debug + Eq + Send + Sync;
}

impl ReedSolomonField for PrimeField {
    type Symbol = u64;
}

impl ReedSolomonField for FiniteExtField {
    type Symbol = ExtFieldElem;
}

#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum ReedSolomonError {
    #[error("code length must be in 1..={MAX_REED_SOLOMON_LENGTH}, got {length}")]
    UnsupportedLength { length: usize },
    #[error("code dimension {dimension} must be in 1..={length}")]
    InvalidDimension { dimension: usize, length: usize },
    #[error("evaluation points {first} and {second} are equal")]
    DuplicatePoint { first: usize, second: usize },
    #[error("vector has length {actual}, expected {expected}")]
    VectorLength { expected: usize, actual: usize },
    #[error("symbol {index} is not a canonical residue modulo {characteristic}")]
    NonCanonicalSymbol { index: usize, characteristic: u64 },
    #[error("symbol {index} belongs to a different extension field")]
    ForeignField { index: usize },
    #[error("no codeword certified within correction radius {radius}")]
    Uncorrectable { radius: usize },
}

/// The nonzero additive error at one coordinate (`received - corrected`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SymbolCorrection<S> {
    position: usize,
    magnitude: S,
}

impl<S> SymbolCorrection<S> {
    #[must_use]
    pub const fn position(&self) -> usize {
        self.position
    }

    #[must_use]
    pub const fn magnitude(&self) -> &S {
        &self.magnitude
    }
}

/// A corrected codeword and the exact list of differences from the received word.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReedSolomonDecoding<S> {
    codeword: Vec<S>,
    corrections: Vec<SymbolCorrection<S>>,
}

impl<S> ReedSolomonDecoding<S> {
    #[must_use]
    pub fn codeword(&self) -> &[S] {
        &self.codeword
    }

    /// Lists corrections in ascending order of position.
    #[must_use]
    pub fn corrections(&self) -> &[SymbolCorrection<S>] {
        &self.corrections
    }
}

/// The evaluations of all polynomials of degree less than `k` at `n` distinct points.
///
/// Points may be in any order and may include zero; no primitive element or
/// consecutive powers are required. Prime-field symbols are canonical residues,
/// and extension-field symbols must belong to the supplied field.
#[derive(Clone, Debug)]
pub struct ReedSolomonCode<F: ReedSolomonField> {
    field: F,
    dimension: usize,
    points: Vec<F::Symbol>,
    parity_weights: Vec<F::Symbol>,
    interpolation_weights: Vec<F::Symbol>,
}

impl<F: ReedSolomonField> ReedSolomonCode<F> {
    /// Constructs an evaluation code of the specified dimension.
    ///
    /// # Errors
    ///
    /// Returns an error for an unsupported length, a dimension outside `1..=n`,
    /// repeated evaluation points, or invalid symbols.
    pub fn new(field: F, dimension: usize, points: &[F::Symbol]) -> Result<Self, ReedSolomonError> {
        let length = points.len();
        if !(1..=MAX_REED_SOLOMON_LENGTH).contains(&length) {
            return Err(ReedSolomonError::UnsupportedLength { length });
        }
        if !(1..=length).contains(&dimension) {
            return Err(ReedSolomonError::InvalidDimension { dimension, length });
        }
        let (parity_weights, interpolation_weights) = {
            let operations = &sealed::operations(&field);
            validate_symbols(operations, points, length)?;
            require_distinct_points(operations, points)?;
            if dimension == length {
                (Vec::new(), Vec::new())
            } else {
                (
                    lagrange_weights(operations, points),
                    lagrange_weights(operations, &points[..dimension]),
                )
            }
        };
        Ok(Self {
            field,
            dimension,
            points: points.to_vec(),
            parity_weights,
            interpolation_weights,
        })
    }

    #[must_use]
    pub const fn field(&self) -> &F {
        &self.field
    }

    #[must_use]
    pub fn length(&self) -> usize {
        self.points.len()
    }

    #[must_use]
    pub const fn dimension(&self) -> usize {
        self.dimension
    }

    #[must_use]
    pub fn minimum_distance(&self) -> usize {
        self.redundancy() + 1
    }

    #[must_use]
    pub fn correction_radius(&self) -> usize {
        self.redundancy() / 2
    }

    #[must_use]
    pub fn evaluation_points(&self) -> &[F::Symbol] {
        &self.points
    }

    pub(super) fn validated_samples<'a>(
        &'a self,
        received: &'a [F::Symbol],
    ) -> Result<impl ExactSizeIterator<Item = (&'a F::Symbol, &'a F::Symbol)>, ReedSolomonError>
    {
        validate_symbols(&sealed::operations(&self.field), received, self.length())?;
        Ok(self.points.iter().zip(received))
    }

    /// Encodes exactly `k` polynomial coefficients, in ascending degree order.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid symbols or the wrong number of coefficients.
    pub fn encode(&self, coefficients: &[F::Symbol]) -> Result<Vec<F::Symbol>, ReedSolomonError> {
        let field = &sealed::operations(&self.field);
        validate_symbols(field, coefficients, self.dimension)?;
        let evaluate = |point| evaluate_polynomial(field, coefficients, point);
        Ok(
            if self.length() * self.dimension >= PARALLEL_WORK_THRESHOLD {
                self.points.par_iter().map(evaluate).collect()
            } else {
                self.points.iter().map(evaluate).collect()
            },
        )
    }

    /// Encodes the unique word whose first `k` evaluations equal the supplied message.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid symbols or a message of the wrong length.
    pub fn encode_systematic(
        &self,
        message: &[F::Symbol],
    ) -> Result<Vec<F::Symbol>, ReedSolomonError> {
        let field = &sealed::operations(&self.field);
        validate_symbols(field, message, self.dimension)?;
        let (head, tail) = self.points.split_at(self.dimension);
        if tail.is_empty() {
            return Ok(message.to_vec());
        }
        let weighted: Vec<_> = message
            .iter()
            .zip(&self.interpolation_weights)
            .map(|(value, weight)| field.mul(value, weight))
            .collect();
        let evaluate = |point: &F::Symbol| {
            // Accumulate the Lagrange numerator without a division per basis term.
            let mut product = field.one();
            let mut value = field.zero();
            for (base, coefficient) in head.iter().zip(&weighted) {
                let difference = field.sub(point, base);
                value = field.add(
                    &field.mul(&value, &difference),
                    &field.mul(coefficient, &product),
                );
                product = field.mul(&product, &difference);
            }
            value
        };
        let mut word = message.to_vec();
        if head.len() * tail.len() >= PARALLEL_WORK_THRESHOLD {
            word.par_extend(tail.par_iter().map(evaluate));
        } else {
            word.extend(tail.iter().map(evaluate));
        }
        Ok(word)
    }

    /// Returns syndrome moments `S_j = sum_i w_i y_i x_i^j` for `0 <= j < n-k`,
    /// where `w_i = 1 / product_{h != i}(x_i - x_h)`. The syndrome is zero
    /// exactly for codewords.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid symbols or a word of the wrong length.
    pub fn syndrome(&self, word: &[F::Symbol]) -> Result<Vec<F::Symbol>, ReedSolomonError> {
        validate_symbols(&sealed::operations(&self.field), word, self.length())?;
        Ok(self.syndrome_moments(word))
    }

    /// Tests code membership without attempting correction.
    /// Wrong lengths or symbols outside the field are errors, not nonmembers.
    pub fn contains(&self, word: &[F::Symbol]) -> Result<bool, ReedSolomonError> {
        validate_symbols(&sealed::operations(&self.field), word, self.length())?;
        Ok(self.is_codeword(word))
    }

    /// Certifies the unique codeword within `floor((n-k)/2)` errors of `received`.
    ///
    /// A word corrupted beyond that radius can still lie inside the decoding ball
    /// of a different codeword; success certifies proximity, not its transmission history.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid input or if no correction passes the radius and
    /// syndrome checks.
    pub fn decode(
        &self,
        received: &[F::Symbol],
    ) -> Result<ReedSolomonDecoding<F::Symbol>, ReedSolomonError> {
        let syndrome = self.syndrome(received)?;
        let field = &sealed::operations(&self.field);
        let mut codeword = received.to_vec();
        if syndrome.iter().all(|value| field.is_zero(value)) {
            return Ok(ReedSolomonDecoding {
                codeword,
                corrections: Vec::new(),
            });
        }
        let radius = self.correction_radius();
        let uncorrectable = ReedSolomonError::Uncorrectable { radius };
        let locator = berlekamp_massey(field, &syndrome);
        let order = locator.len() - 1;
        assert_ne!(
            order, 0,
            "a nonzero syndrome requires a nonconstant locator"
        );
        if order > radius {
            return Err(uncorrectable);
        }
        let positions = chien_search(field, &locator, &self.points);
        assert!(
            positions.len() <= order,
            "a monic locator cannot have more roots than its degree"
        );
        if positions.len() != order {
            return Err(uncorrectable);
        }
        let corrections = self.forney_corrections(&locator, &syndrome, &positions);
        for correction in &corrections {
            if field.is_zero(&correction.magnitude) {
                return Err(uncorrectable);
            }
            let received_value = &mut codeword[correction.position];
            *received_value = field.sub(received_value, &correction.magnitude);
        }
        if !self.is_codeword(&codeword) {
            return Err(uncorrectable);
        }
        Ok(ReedSolomonDecoding {
            codeword,
            corrections,
        })
    }

    /// Independently checks codeword membership, the radius, and every certified difference.
    ///
    /// # Errors
    ///
    /// Returns an error if `received` has invalid symbols or the wrong length.
    pub fn verify_correction(
        &self,
        received: &[F::Symbol],
        certificate: &ReedSolomonDecoding<F::Symbol>,
    ) -> Result<bool, ReedSolomonError> {
        let field = &sealed::operations(&self.field);
        validate_symbols(field, received, self.length())?;
        if certificate.corrections.len() > self.correction_radius()
            || validate_symbols(field, certificate.codeword(), self.length()).is_err()
        {
            return Ok(false);
        }
        let mut corrections = certificate.corrections.iter();
        for (index, (input, output)) in received.iter().zip(certificate.codeword()).enumerate() {
            if input != output {
                let Some(correction) = corrections.next() else {
                    return Ok(false);
                };
                if correction.position != index || correction.magnitude != field.sub(input, output)
                {
                    return Ok(false);
                }
            }
        }
        Ok(corrections.next().is_none() && self.is_codeword(certificate.codeword()))
    }

    fn redundancy(&self) -> usize {
        self.length() - self.dimension
    }

    fn is_codeword(&self, word: &[F::Symbol]) -> bool {
        let field = &sealed::operations(&self.field);
        self.syndrome_moments(word)
            .iter()
            .all(|value| field.is_zero(value))
    }

    fn syndrome_moments(&self, word: &[F::Symbol]) -> Vec<F::Symbol> {
        let field = &sealed::operations(&self.field);
        let count = self.redundancy();
        if count == 0 {
            return Vec::new();
        }
        let accumulate = |word: &[F::Symbol], points: &[F::Symbol], weights: &[F::Symbol]| {
            let mut moments = vec![field.zero(); count];
            let (last, earlier) = moments
                .split_last_mut()
                .expect("there is at least one moment");
            for ((value, point), weight) in word.iter().zip(points).zip(weights) {
                if field.is_zero(value) {
                    continue;
                }
                let mut moment = field.mul(weight, value);
                for target in &mut *earlier {
                    *target = field.add(target, &moment);
                    moment = field.mul(&moment, point);
                }
                *last = field.add(last, &moment);
            }
            moments
        };
        if count * self.length() >= PARALLEL_WORK_THRESHOLD {
            word.par_chunks(64)
                .zip_eq(self.points.par_chunks(64))
                .zip_eq(self.parity_weights.par_chunks(64))
                .map(|((word, points), weights)| accumulate(word, points, weights))
                .reduce_with(|mut total, other| {
                    for (left, right) in total.iter_mut().zip(other) {
                        *left = field.add(left, &right);
                    }
                    total
                })
                .expect("a code has at least one evaluation point")
        } else {
            accumulate(word, &self.points, &self.parity_weights)
        }
    }

    fn forney_corrections(
        &self,
        locator: &[F::Symbol],
        syndrome: &[F::Symbol],
        positions: &[usize],
    ) -> Vec<SymbolCorrection<F::Symbol>> {
        let field = &sealed::operations(&self.field);
        let order = locator.len() - 1;
        // The polynomial part of P(X) * sum_j S_j X^(-j-1) is the Forney
        // numerator in direct coordinates, so roots at zero need no special case.
        let numerator: Vec<_> = (0..order)
            .map(|degree| {
                locator[degree + 1..]
                    .iter()
                    .zip(syndrome)
                    .fold(field.zero(), |sum, (coefficient, moment)| {
                        field.add(&sum, &field.mul(coefficient, moment))
                    })
            })
            .collect();
        let derivative: Vec<_> = locator
            .iter()
            .enumerate()
            .skip(1)
            .map(|(degree, coefficient)| {
                let scalar =
                    field.constant(u64::try_from(degree).expect("locator degree fits in u64"));
                field.mul(&scalar, coefficient)
            })
            .collect();
        let evaluate = |&position: &usize| {
            let point = &self.points[position];
            let value = evaluate_polynomial(field, &numerator, point);
            let slope = evaluate_polynomial(field, &derivative, point);
            (value, field.mul(&slope, &self.parity_weights[position]))
        };
        let (numerators, denominators): (Vec<_>, Vec<_>) =
            if order * positions.len() >= PARALLEL_WORK_THRESHOLD {
                positions.par_iter().map(evaluate).unzip()
            } else {
                positions.iter().map(evaluate).unzip()
            };
        let inverses = invert_nonzero(field, &denominators);
        positions
            .iter()
            .zip(numerators)
            .zip(inverses)
            .map(|((&position, value), inverse)| SymbolCorrection {
                position,
                magnitude: field.mul(&value, &inverse),
            })
            .collect()
    }
}

fn validate_symbols<A: Field>(
    field: &A,
    symbols: &[A::Symbol],
    expected: usize,
) -> Result<(), ReedSolomonError> {
    if symbols.len() != expected {
        return Err(ReedSolomonError::VectorLength {
            expected,
            actual: symbols.len(),
        });
    }
    for (index, symbol) in symbols.iter().enumerate() {
        field.validate(symbol, index)?;
    }
    Ok(())
}

fn require_distinct_points<A: Field>(
    field: &A,
    points: &[A::Symbol],
) -> Result<(), ReedSolomonError> {
    let mut indices: Vec<_> = (0..points.len()).collect();
    indices.sort_unstable_by(|&i, &j| field.compare(&points[i], &points[j]).then(i.cmp(&j)));
    for pair in indices.windows(2) {
        let (first, second) = (pair[0], pair[1]);
        if points[first] == points[second] {
            return Err(ReedSolomonError::DuplicatePoint { first, second });
        }
    }
    Ok(())
}

fn lagrange_weights<A: Field>(field: &A, points: &[A::Symbol]) -> Vec<A::Symbol> {
    let denominator = |(index, point): (usize, &A::Symbol)| {
        points
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != index)
            .fold(field.one(), |product, (_, other)| {
                field.mul(&product, &field.sub(point, other))
            })
    };
    let denominators: Vec<_> = if points.len() * points.len() >= PARALLEL_WORK_THRESHOLD {
        points.par_iter().enumerate().map(denominator).collect()
    } else {
        points.iter().enumerate().map(denominator).collect()
    };
    invert_nonzero(field, &denominators)
}

fn invert_nonzero<A: Field>(field: &A, values: &[A::Symbol]) -> Vec<A::Symbol> {
    let mut prefixes = Vec::with_capacity(values.len());
    let mut product = field.one();
    for value in values {
        prefixes.push(product.clone());
        product = field.mul(&product, value);
    }
    let mut inverse = field.inverse(&product);
    for (prefix, value) in prefixes.iter_mut().zip(values).rev() {
        *prefix = field.mul(prefix, &inverse);
        inverse = field.mul(&inverse, value);
    }
    prefixes
}

fn evaluate_polynomial<A: Field>(
    field: &A,
    coefficients: &[A::Symbol],
    point: &A::Symbol,
) -> A::Symbol {
    coefficients
        .iter()
        .rev()
        .fold(field.zero(), |value, coefficient| {
            field.add(&field.mul(&value, point), coefficient)
        })
}

fn berlekamp_massey<A: Field>(field: &A, syndrome: &[A::Symbol]) -> Vec<A::Symbol> {
    let mut connection = vec![field.one()];
    let mut previous = connection.clone();
    let mut previous_inverse = field.one();
    let mut shift = 1;
    let mut order = 0;
    for (step, moment) in syndrome.iter().enumerate() {
        let discrepancy = connection
            .iter()
            .enumerate()
            .skip(1)
            .fold(moment.clone(), |sum, (j, coefficient)| {
                field.add(&sum, &field.mul(coefficient, &syndrome[step - j]))
            });
        if field.is_zero(&discrepancy) {
            shift += 1;
            continue;
        }
        let old = (2 * order <= step).then(|| connection.clone());
        let scale = field.mul(&discrepancy, &previous_inverse);
        if connection.len() < shift + previous.len() {
            connection.resize(shift + previous.len(), field.zero());
        }
        for (target, coefficient) in connection[shift..].iter_mut().zip(&previous) {
            *target = field.sub(target, &field.mul(&scale, coefficient));
        }
        if let Some(old) = old {
            order = step + 1 - order;
            previous = old;
            previous_inverse = field.inverse(&discrepancy);
            shift = 1;
        } else {
            shift += 1;
        }
    }
    assert_eq!(
        connection.len(),
        order + 1,
        "connection polynomial preserves its formal order"
    );
    // Reverse the connection coefficients to get the monic locator whose roots
    // are the evaluation points themselves. A trailing zero encodes a root at zero.
    connection.reverse();
    connection
}

fn chien_search<A: Field>(field: &A, locator: &[A::Symbol], points: &[A::Symbol]) -> Vec<usize> {
    let root = |(index, point)| {
        field
            .is_zero(&evaluate_polynomial(field, locator, point))
            .then_some(index)
    };
    if points.len() * locator.len() >= PARALLEL_WORK_THRESHOLD {
        points.par_iter().enumerate().filter_map(root).collect()
    } else {
        points.iter().enumerate().filter_map(root).collect()
    }
}

mod sealed {
    use super::{ExtFieldElem, FiniteExtField, Ordering, PrimeField, ReedSolomonError};
    use std::fmt::Debug;

    // A public supertrait participates in generic method lookup even if its module is
    // private. The unconstructible token keeps unchecked arithmetic internal.
    pub struct Access(());

    pub trait Sealed<S: Clone + Debug + Eq + Send + Sync>:
        Clone + Debug + Eq + Send + Sync
    {
        fn operations(&self, _: Access) -> impl Field<Symbol = S> + '_;
    }

    pub(super) fn operations<S: Clone + Debug + Eq + Send + Sync>(
        field: &impl Sealed<S>,
    ) -> impl Field<Symbol = S> + '_ {
        field.operations(Access(()))
    }

    impl Sealed<u64> for PrimeField {
        fn operations(&self, _: Access) -> impl Field<Symbol = u64> + '_ {
            *self
        }
    }

    impl Sealed<ExtFieldElem> for FiniteExtField {
        fn operations(&self, _: Access) -> impl Field<Symbol = ExtFieldElem> + '_ {
            self
        }
    }

    pub trait Field: Sync {
        type Symbol: Clone + Debug + Eq + Send + Sync;
        fn validate(&self, symbol: &Self::Symbol, index: usize) -> Result<(), ReedSolomonError>;
        fn compare(&self, left: &Self::Symbol, right: &Self::Symbol) -> Ordering;
        fn constant(&self, value: u64) -> Self::Symbol;
        fn is_zero(&self, value: &Self::Symbol) -> bool;
        fn add(&self, left: &Self::Symbol, right: &Self::Symbol) -> Self::Symbol;
        fn sub(&self, left: &Self::Symbol, right: &Self::Symbol) -> Self::Symbol;
        fn mul(&self, left: &Self::Symbol, right: &Self::Symbol) -> Self::Symbol;
        fn inverse(&self, value: &Self::Symbol) -> Self::Symbol;

        fn zero(&self) -> Self::Symbol {
            self.constant(0)
        }

        fn one(&self) -> Self::Symbol {
            self.constant(1)
        }
    }

    impl Field for PrimeField {
        type Symbol = u64;

        fn validate(&self, symbol: &u64, index: usize) -> Result<(), ReedSolomonError> {
            let characteristic = self.characteristic();
            if *symbol >= characteristic {
                return Err(ReedSolomonError::NonCanonicalSymbol {
                    index,
                    characteristic,
                });
            }
            Ok(())
        }

        fn compare(&self, left: &u64, right: &u64) -> Ordering {
            left.cmp(right)
        }

        fn constant(&self, value: u64) -> u64 {
            self.normalize(value)
        }

        fn is_zero(&self, value: &u64) -> bool {
            *value == 0
        }

        fn add(&self, left: &u64, right: &u64) -> u64 {
            PrimeField::add(*self, *left, *right)
        }

        fn sub(&self, left: &u64, right: &u64) -> u64 {
            self.subtract(*left, *right)
        }

        fn mul(&self, left: &u64, right: &u64) -> u64 {
            self.multiply(*left, *right)
        }

        fn inverse(&self, value: &u64) -> u64 {
            PrimeField::inverse(*self, *value).expect("only nonzero residues are inverted")
        }
    }

    impl Field for &FiniteExtField {
        type Symbol = ExtFieldElem;

        fn validate(&self, symbol: &ExtFieldElem, index: usize) -> Result<(), ReedSolomonError> {
            if !self.contains(symbol) {
                return Err(ReedSolomonError::ForeignField { index });
            }
            Ok(())
        }

        fn compare(&self, left: &ExtFieldElem, right: &ExtFieldElem) -> Ordering {
            left.coefficients().cmp(right.coefficients())
        }

        fn constant(&self, value: u64) -> ExtFieldElem {
            FiniteExtField::constant(self, value)
        }

        fn is_zero(&self, value: &ExtFieldElem) -> bool {
            value.is_zero()
        }

        fn add(&self, left: &ExtFieldElem, right: &ExtFieldElem) -> ExtFieldElem {
            left.add(right)
                .expect("validated symbols share the same field")
        }

        fn sub(&self, left: &ExtFieldElem, right: &ExtFieldElem) -> ExtFieldElem {
            left.sub(right)
                .expect("validated symbols share the same field")
        }

        fn mul(&self, left: &ExtFieldElem, right: &ExtFieldElem) -> ExtFieldElem {
            left.mul(right)
                .expect("validated symbols share a field within the extension-degree limit")
        }

        fn inverse(&self, value: &ExtFieldElem) -> ExtFieldElem {
            value
                .inverse()
                .expect("only nonzero elements of a field are inverted")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prime_field_encoders_and_moment_syndrome_agree_with_exact_values() {
        let field = PrimeField::new(7).unwrap();
        let code = ReedSolomonCode::new(field, 3, &[3, 0, 6, 2, 4, 1, 5]).unwrap();
        let word = code.encode(&[4, 2, 3]).unwrap();
        assert_eq!(word, [2, 4, 5, 6, 4, 2, 5]);
        assert_eq!(code.encode_systematic(&word[..3]).unwrap(), word);
        assert_eq!(code.syndrome(&word).unwrap(), [0; 4]);
        assert!(code.contains(&word).unwrap());
        assert!(code.contains(&word[..6]).is_err());
        assert_eq!(code.minimum_distance(), 5);
        assert_eq!(code.correction_radius(), 2);
        let mut received = word.clone();
        received[0] = field.add(received[0], 5);
        received[1] = field.add(received[1], 2);
        // For all F_7 evaluation points, the denominator is the derivative of X^7 - X, i.e. -1.
        assert_eq!(code.syndrome(&received).unwrap(), [0, 6, 4, 5]);
        assert!(!code.contains(&received).unwrap());
        let certificate = code.decode(&received).unwrap();
        assert_eq!(certificate.codeword(), word);
        assert_eq!(
            certificate.corrections(),
            [
                SymbolCorrection {
                    position: 0,
                    magnitude: 5
                },
                SymbolCorrection {
                    position: 1,
                    magnitude: 2
                },
            ]
        );
        assert!(code.verify_correction(&received, &certificate).unwrap());
        assert!(!code.verify_correction(&word, &certificate).unwrap());
        let mut altered = certificate.clone();
        altered.corrections[1].magnitude = 3;
        assert!(!code.verify_correction(&received, &altered).unwrap());
    }

    #[test]
    fn prime_field_corrects_every_error_pattern_up_to_radius_two() {
        let field = PrimeField::new(7).unwrap();
        let code = ReedSolomonCode::new(field, 2, &[1, 6, 0, 4, 3, 2]).unwrap();
        let word = code.encode(&[2, 5]).unwrap();
        let check = |errors: &[(usize, u64)]| {
            let mut received = word.clone();
            for &(position, magnitude) in errors {
                received[position] = field.add(received[position], magnitude);
            }
            let certificate = code.decode(&received).unwrap();
            assert_eq!(certificate.codeword(), word);
            let actual: Vec<_> = certificate
                .corrections()
                .iter()
                .map(|correction| (correction.position(), *correction.magnitude()))
                .collect();
            assert_eq!(actual, errors);
            assert!(code.verify_correction(&received, &certificate).unwrap());
        };
        check(&[]);
        for i in 0..word.len() {
            for a in 1..7 {
                check(&[(i, a)]);
                for j in i + 1..word.len() {
                    for b in 1..7 {
                        check(&[(i, a), (j, b)]);
                    }
                }
            }
        }
    }

    #[test]
    fn decoder_matches_a_nearest_codeword_oracle_on_every_small_received_word() {
        let code = ReedSolomonCode::new(PrimeField::new(5).unwrap(), 1, &[4, 0, 1, 2, 3]).unwrap();
        for i in 0..5_u64.pow(5) {
            let mut value = i;
            let received: [u64; 5] = std::array::from_fn(|_| {
                let digit = value % 5;
                value /= 5;
                digit
            });
            if let Some(nearest) =
                (0..5).find(|symbol| received.iter().filter(|x| *x == symbol).count() >= 3)
            {
                let certificate = code.decode(&received).unwrap();
                assert_eq!(certificate.codeword(), [nearest; 5]);
                assert!(code.verify_correction(&received, &certificate).unwrap());
            } else {
                assert_eq!(
                    code.decode(&received),
                    Err(ReedSolomonError::Uncorrectable { radius: 2 })
                );
            }
        }
    }

    #[test]
    fn extension_field_corrects_multiple_errors_including_a_root_at_zero() {
        let field = FiniteExtField::new(2, &[1, 1, 0, 1]).unwrap();
        let points: Vec<_> = (0..8)
            .map(|i| field.element(&[i & 1, (i >> 1) & 1, i >> 2]).unwrap())
            .collect();
        let code = ReedSolomonCode::new(field.clone(), 3, &points).unwrap();
        let word = code
            .encode(&[points[3].clone(), points[4].clone(), points[7].clone()])
            .unwrap();
        assert_eq!(code.encode_systematic(&word[..3]).unwrap(), word);
        assert!(
            code.syndrome(&word)
                .unwrap()
                .iter()
                .all(ExtFieldElem::is_zero)
        );
        // Each unordered pair and several non-prime-field magnitudes, with odd redundancy.
        for i in 0..points.len() {
            for j in i + 1..points.len() {
                for (a, b) in [(2, 2), (2, 4), (7, 3)] {
                    let mut received = word.clone();
                    received[i] = received[i].add(&points[a]).unwrap();
                    received[j] = received[j].add(&points[b]).unwrap();
                    let certificate = code.decode(&received).unwrap();
                    assert_eq!(certificate.codeword(), word);
                    assert_eq!(
                        certificate.corrections(),
                        [
                            SymbolCorrection {
                                position: i,
                                magnitude: points[a].clone()
                            },
                            SymbolCorrection {
                                position: j,
                                magnitude: points[b].clone()
                            },
                        ]
                    );
                    assert!(code.verify_correction(&received, &certificate).unwrap());
                }
            }
        }
        let other = FiniteExtField::new(2, &[1, 0, 1, 1]).unwrap();
        let mut wrong_word = word;
        wrong_word[0] = other.one();
        assert_eq!(
            code.decode(&wrong_word),
            Err(ReedSolomonError::ForeignField { index: 0 })
        );
    }

    #[test]
    fn gf4_corrects_a_single_extension_symbol() {
        let field = FiniteExtField::new(2, &[1, 1, 1]).unwrap();
        let a = field.element(&[0, 1]).unwrap();
        let a_plus_one = a.add(&field.one()).unwrap();
        let points = [field.zero(), field.one(), a.clone(), a_plus_one.clone()];
        let code = ReedSolomonCode::new(field.clone(), 2, &points).unwrap();
        let received = [field.one(), a_plus_one.clone(), field.zero(), field.zero()];
        let decoding = code.decode(&received).unwrap();
        assert_eq!(
            decoding.codeword(),
            &[field.one(), a_plus_one, a.clone(), field.zero()]
        );
        assert_eq!(
            decoding.corrections(),
            &[SymbolCorrection {
                position: 2,
                magnitude: a
            }]
        );
        assert!(code.verify_correction(&received, &decoding).unwrap());
    }

    #[test]
    fn full_rate_and_single_check_codes_have_zero_correction_radius() {
        let field = PrimeField::new(3).unwrap();
        let full = ReedSolomonCode::new(field, 3, &[2, 0, 1]).unwrap();
        let word = full.encode_systematic(&[1, 0, 2]).unwrap();
        assert_eq!(word, [1, 0, 2]);
        let certificate = full.decode(&word).unwrap();
        assert_eq!(certificate.codeword(), word);
        assert!(certificate.corrections().is_empty());
        assert!(full.verify_correction(&word, &certificate).unwrap());
        assert!(full.syndrome(&word).unwrap().is_empty());
        let single_check = ReedSolomonCode::new(field, 2, &[2, 0, 1]).unwrap();
        assert_eq!(single_check.minimum_distance(), 2);
        assert_eq!(
            single_check.decode(&[1, 0, 0]),
            Err(ReedSolomonError::Uncorrectable { radius: 0 })
        );
    }

    #[test]
    fn input_boundaries_reject_invalid_lengths_points_and_symbols() {
        let field = PrimeField::new(3).unwrap();
        assert!(matches!(
            ReedSolomonCode::new(field, 1, &[]),
            Err(ReedSolomonError::UnsupportedLength { length: 0 })
        ));
        let over_limit = MAX_REED_SOLOMON_LENGTH + 1;
        assert!(
            matches!(ReedSolomonCode::new(field, 1, &vec![0; over_limit]), Err(ReedSolomonError::UnsupportedLength { length }) if length == over_limit)
        );
        assert!(matches!(
            ReedSolomonCode::new(field, 2, &[0]),
            Err(ReedSolomonError::InvalidDimension {
                dimension: 2,
                length: 1
            })
        ));
        assert!(matches!(
            ReedSolomonCode::new(field, 3, &[1, 0, 1]),
            Err(ReedSolomonError::DuplicatePoint {
                first: 0,
                second: 2
            })
        ));
        assert!(matches!(
            ReedSolomonCode::new(field, 1, &[2, 3]),
            Err(ReedSolomonError::NonCanonicalSymbol {
                index: 1,
                characteristic: 3
            })
        ));
        let code = ReedSolomonCode::new(field, 1, &[0, 1, 2]).unwrap();
        assert_eq!(
            code.encode(&[]),
            Err(ReedSolomonError::VectorLength {
                expected: 1,
                actual: 0
            })
        );
        assert_eq!(
            code.encode_systematic(&[3]),
            Err(ReedSolomonError::NonCanonicalSymbol {
                index: 0,
                characteristic: 3
            })
        );
        assert_eq!(
            code.syndrome(&[0, 3, 0]),
            Err(ReedSolomonError::NonCanonicalSymbol {
                index: 1,
                characteristic: 3
            })
        );
    }

    #[test]
    fn parallel_evaluation_and_decoding_preserve_exact_results_and_error_order() {
        let field = PrimeField::new(1009).unwrap();
        let points: Vec<_> = (0..800).rev().collect();
        let message: Vec<_> = (0..400).map(|i| (i * i + 12) % 1009).collect();
        let run = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    let code = ReedSolomonCode::new(field, message.len(), &points).unwrap();
                    let word = code.encode(&message).unwrap();
                    assert_eq!(
                        code.encode_systematic(&word[..message.len()]).unwrap(),
                        word
                    );
                    let mut received = word.clone();
                    let errors = (19..800).step_by(4);
                    let expected_count = errors.clone().count();
                    for i in errors {
                        received[i] = field.add(received[i], u64::try_from(i + 1).unwrap());
                    }
                    let certificate = code.decode(&received).unwrap();
                    assert_eq!(certificate.codeword(), word);
                    assert_eq!(certificate.corrections().len(), expected_count);
                    assert!(code.verify_correction(&received, &certificate).unwrap());
                    certificate
                })
        };
        assert_eq!(run(1), run(4));
    }
}
