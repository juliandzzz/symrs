use std::collections::BTreeMap;

use num_rational::BigRational;
use symrs::math::real_geometry::{
    CadLimits,
    formula::{RealFormula, RelationOp},
};
use symrs::{Polynomial, RealAlgebraic, Symbol};

use crate::polynomial::Work;

use super::{CertificateError, Result, validate_polynomial, validate_rational};

/// An exact coordinate of a sample point.
#[derive(Clone, Debug)]
pub enum WitnessValue {
    Rational(BigRational),
    Algebraic(RealAlgebraic),
}

/// An exact point satisfying a conjunction of polynomial constraints over the reals.
///
/// The proof is of existence at the supplied point, not of sign-invariance in
/// a neighborhood or of completeness of a solution set.
#[derive(Clone, Debug)]
pub struct RealAlgebraicWitnessCertificate {
    pub assignments: BTreeMap<Symbol, WitnessValue>,
    /// Polynomial comparisons with zero, in input order.
    pub constraints: Vec<(Polynomial, RelationOp)>,
}

impl RealAlgebraicWitnessCertificate {
    pub(super) fn check(&self, work: &mut Work) -> Result<()> {
        let sample = self.checked_sample(work)?;
        let mut constraints = Vec::new();
        for (polynomial, relation) in &self.constraints {
            validate_polynomial(polynomial, work)?;
            for (powers, _) in polynomial.terms() {
                symrs_core::check_cancelled()?;
                for (symbol, &power) in polynomial.variables().iter().zip(powers) {
                    if power != 0 && !self.assignments.contains_key(symbol) {
                        return Err(CertificateError::MissingWitnessVariable(symbol.clone()));
                    }
                }
            }
            constraints.push(RealFormula::atom(polynomial.clone(), *relation));
        }
        if !RealFormula::And(constraints).evaluate(&sample, CadLimits::default())? {
            return Err(CertificateError::UnsatisfiedWitness);
        }
        Ok(())
    }

    fn checked_sample(&self, work: &mut Work) -> Result<Vec<(Symbol, RealAlgebraic)>> {
        self.assignments
            .iter()
            .map(|(symbol, value)| {
                work.charge(1)?;
                let exact = match value {
                    WitnessValue::Rational(value) => {
                        validate_rational(value)?;
                        RealAlgebraic::from_rational(value.clone())?
                    }
                    WitnessValue::Algebraic(value) => {
                        value.verify_certificate()?;
                        value.clone()
                    }
                };
                Ok((symbol.clone(), exact))
            })
            .collect()
    }
}
