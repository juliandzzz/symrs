use std::array;
use std::collections::{BTreeMap, BTreeSet};

use symrs_algebra::modular::finite_field::{
    FiniteFieldPolynomial, MAX_FINITE_FIELD_DEGREE, PrimeField,
};

use super::{R1csSystem, ZkError, validate_wire, validate_witness};

/// An R1CS arithmetized over the distinct field points `0, …, row_count - 1`.
/// Per-wire polynomials interpolate the left, right, and output coefficients.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Qap {
    wire_count: usize,
    vanishing: FiniteFieldPolynomial,
    active_wires: BTreeMap<usize, QapPolynomials>,
}

/// The three polynomials of one wire or a witness linear combination.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct QapPolynomials {
    polynomials: [FiniteFieldPolynomial; 3],
}

impl Qap {
    /// Interpolates the R1CS rows. The number of rows must not exceed the
    /// characteristic or the dense finite-field polynomial degree limit.
    pub fn from_r1cs(system: &R1csSystem) -> Result<Self, ZkError> {
        let rows = system.constraint_count();
        validate_domain_size(rows)?;
        let field = system.field();
        let characteristic = field.characteristic();
        if rows as u64 > characteristic {
            return Err(ZkError::FieldDomainTooSmall {
                rows,
                characteristic,
            });
        }
        let domain: Vec<_> = (0..rows as u64).collect();
        let vanishing = vanishing_polynomial(field, &domain)?;
        let lagrange = lagrange_basis(&vanishing, &domain);
        let mut per_wire: BTreeMap<usize, [Vec<u64>; 3]> = BTreeMap::new();
        for (constraint, weight) in system.constraints.iter().zip(lagrange) {
            for (index, form) in constraint.forms.iter().enumerate() {
                for &(wire, coefficient) in form {
                    let coefficients = per_wire
                        .entry(wire)
                        .or_insert_with(|| array::from_fn(|_| vec![0; rows]));
                    accumulate(
                        field,
                        &mut coefficients[index],
                        weight.coefficients(),
                        coefficient,
                    );
                }
            }
        }
        let active_wires = per_wire
            .into_iter()
            .map(|(wire, coefficients)| {
                (wire, QapPolynomials::from_coefficients(field, coefficients))
            })
            .collect();
        Ok(Self {
            wire_count: system.wire_count(),
            vanishing,
            active_wires,
        })
    }

    /// Returns the monic product of the linear factors for the row points.
    #[must_use]
    pub const fn vanishing(&self) -> &FiniteFieldPolynomial {
        &self.vanishing
    }

    /// Returns the coefficient interpolants for the specified wire.
    pub fn wire_polynomials(&self, wire: usize) -> Result<QapPolynomials, ZkError> {
        validate_wire(self.wire_count, wire)?;
        Ok(self
            .active_wires
            .get(&wire)
            .cloned()
            .unwrap_or_else(|| QapPolynomials {
                polynomials: array::from_fn(|_| {
                    FiniteFieldPolynomial::zero(self.vanishing.field())
                }),
            }))
    }

    /// Forms the left, right, and output polynomials of the supplied witness.
    pub fn witness_polynomials(&self, witness: &[u64]) -> Result<QapPolynomials, ZkError> {
        let field = self.vanishing.field();
        validate_witness(field, self.wire_count, witness)?;
        let rows = self.vanishing.coefficients().len() - 1;
        let mut coefficients = array::from_fn(|_| vec![0; rows]);
        for (&wire, wire_polynomials) in &self.active_wires {
            let scalar = field.normalize(witness[wire]);
            for (target, polynomial) in coefficients.iter_mut().zip(&wire_polynomials.polynomials) {
                accumulate(field, target, polynomial.coefficients(), scalar);
            }
        }
        Ok(QapPolynomials::from_coefficients(field, coefficients))
    }

    /// Returns `(A·B - C) / Z` exactly if the witness satisfies the R1CS.
    /// A valid but unsatisfying witness returns `None`.
    pub fn witness_quotient(
        &self,
        witness: &[u64],
    ) -> Result<Option<FiniteFieldPolynomial>, ZkError> {
        Ok(self
            .witness_polynomials(witness)?
            .exact_quotient(&self.vanishing))
    }
}

impl QapPolynomials {
    #[must_use]
    pub const fn left(&self) -> &FiniteFieldPolynomial {
        &self.polynomials[0]
    }

    #[must_use]
    pub const fn right(&self) -> &FiniteFieldPolynomial {
        &self.polynomials[1]
    }

    #[must_use]
    pub const fn output(&self) -> &FiniteFieldPolynomial {
        &self.polynomials[2]
    }

    fn from_coefficients(field: PrimeField, coefficients: [Vec<u64>; 3]) -> Self {
        Self {
            polynomials: coefficients.map(|coefficients| {
                FiniteFieldPolynomial::from_coefficients(field, &coefficients)
                    .expect("interpolation degree is bounded by the validated domain")
            }),
        }
    }

    fn exact_quotient(&self, vanishing: &FiniteFieldPolynomial) -> Option<FiniteFieldPolynomial> {
        let field = vanishing.field();
        let left = self.left().coefficients();
        let right = self.right().coefficients();
        let output = self.output().coefficients();
        let product_len = if left.is_empty() || right.is_empty() {
            0
        } else {
            left.len() + right.len() - 1
        };
        // The intermediate numerator can exceed the public dense polynomial cap.
        let mut residual = vec![0; product_len.max(output.len())];
        for (index, &coefficient) in left.iter().enumerate() {
            if !right.is_empty() {
                accumulate(field, &mut residual[index..], right, coefficient);
            }
        }
        accumulate(field, &mut residual, output, field.negate(1));
        let divisor = vanishing.coefficients();
        let degree = divisor.len() - 1;
        let mut quotient = vec![0; residual.len().saturating_sub(degree)];
        for (index, value) in quotient.iter_mut().enumerate().rev() {
            *value = residual[index + degree];
            accumulate(field, &mut residual[index..], divisor, field.negate(*value));
        }
        if residual.iter().any(|&coefficient| coefficient != 0) {
            return None;
        }
        Some(
            FiniteFieldPolynomial::from_coefficients(field, &quotient)
                .expect("QAP quotient degree is less than the domain size"),
        )
    }
}

/// Returns `∏(X − x)` for distinct domain points over the prime field.
/// Points are compared after reduction; the empty product is one.
pub fn vanishing_polynomial(
    field: PrimeField,
    domain: &[u64],
) -> Result<FiniteFieldPolynomial, ZkError> {
    validate_domain_size(domain.len())?;
    let mut distinct = BTreeSet::new();
    for &point in domain {
        let point = field.normalize(point);
        if !distinct.insert(point) {
            return Err(ZkError::DuplicateDomainPoint { point });
        }
    }
    let mut polynomial = FiniteFieldPolynomial::one(field);
    for point in distinct {
        polynomial = polynomial.multiply(&linear_factor(field, point))?;
    }
    Ok(polynomial)
}

fn validate_domain_size(actual: usize) -> Result<(), ZkError> {
    if actual > MAX_FINITE_FIELD_DEGREE {
        return Err(ZkError::DomainSize {
            actual,
            max: MAX_FINITE_FIELD_DEGREE,
        });
    }
    Ok(())
}

fn lagrange_basis(vanishing: &FiniteFieldPolynomial, domain: &[u64]) -> Vec<FiniteFieldPolynomial> {
    let field = vanishing.field();
    domain
        .iter()
        .map(|&point| {
            let (factor_quotient, remainder) = vanishing
                .div_rem(&linear_factor(field, point))
                .expect("linear factor belongs to this field");
            assert!(
                remainder.is_zero(),
                "vanishing polynomial must contain the domain factor"
            );
            let denominator = factor_quotient
                .coefficients()
                .iter()
                .rev()
                .fold(0, |sum, &c| field.add(c, field.multiply(sum, point)));
            let inverse = field
                .inverse(denominator)
                .expect("distinct points have nonzero Lagrange denominator");
            let coefficients: Vec<_> = factor_quotient
                .coefficients()
                .iter()
                .map(|&c| field.multiply(c, inverse))
                .collect();
            FiniteFieldPolynomial::from_coefficients(field, &coefficients)
                .expect("Lagrange basis has bounded degree")
        })
        .collect()
}

fn linear_factor(field: PrimeField, point: u64) -> FiniteFieldPolynomial {
    FiniteFieldPolynomial::from_coefficients(field, &[field.negate(point), 1])
        .expect("degree one is supported")
}

fn accumulate(field: PrimeField, target: &mut [u64], source: &[u64], factor: u64) {
    assert!(
        target.len() >= source.len(),
        "coefficient target must fit the source"
    );
    if factor != 0 {
        for (target, &source) in target.iter_mut().zip(source) {
            *target = field.add(*target, field.multiply(source, factor));
        }
    }
}
