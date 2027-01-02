//! Integer relations for certified periods, elliptic L-values and their ratios.
//!
//! A finite enclosure cannot prove the identity of an unknown period. Search
//! returns candidates. Exact statements concern only the specified algebraic
//! witnesses, never the enclosed transcendental values.

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Zero;
use symrs_algebra::ball::ComplexBall;
use symrs_algebra::extension::{
    ExtensionError, Qqbar, integer_relation_candidates, integer_relation_residual,
};
use symrs_algebra::{AlgebraError, UniPolynomial};
use symrs_core::check_cancelled;

use crate::{AntError, Result};

/// A primitive short vector from LLL, and the certified range of the
/// corresponding linear form on the input rectangles.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PeriodRelation {
    coefficients: Vec<BigInt>,
    residual: ComplexBall,
}

/// Searches both coordinates of the input periods simultaneously.
pub fn period_relations(values: &[ComplexBall]) -> Result<Vec<PeriodRelation>> {
    let rows = integer_relation_candidates(values).map_err(relation_error)?;
    rows.into_iter()
        .map(|coefficients| {
            let residual =
                integer_relation_residual(values, &coefficients).map_err(relation_error)?;
            Ok(PeriodRelation {
                coefficients,
                residual,
            })
        })
        .collect()
}

impl PeriodRelation {
    #[must_use]
    pub fn coefficients(&self) -> &[BigInt] {
        &self.coefficients
    }

    #[must_use]
    pub fn residual(&self) -> &ComplexBall {
        &self.residual
    }

    /// Decides the relation on exact, independently identified witnesses.
    /// An overlapping enclosure alone is not such an identification.
    pub fn verify_on(&self, witnesses: &[Qqbar]) -> Result<bool> {
        if self.coefficients.len() != witnesses.len() {
            return Err(AntError::InvalidInput(
                "one witness required per coefficient",
            ));
        }
        let mut sum = Qqbar::from_rational(BigRational::zero());
        for (c, x) in self.coefficients.iter().zip(witnesses) {
            check_cancelled()?;
            if c.is_zero() {
                continue;
            }
            let scale = Qqbar::from_rational(BigRational::from_integer(c.clone()));
            let term = x.mul(&scale).map_err(exact_error)?;
            sum = sum.add(&term).map_err(exact_error)?;
        }
        Ok(sum.is_zero())
    }
}

/// Searches the power basis up to `max_degree` for short annihilators.
/// Each returned algebraic number is an isolated root of a candidate and
/// its *minimal polynomial* divides the candidate exactly in Q[x].
/// The actual period may still be transcendental or another root.
pub fn algebraic_candidates(z: &ComplexBall, max_degree: usize) -> Result<Vec<Qqbar>> {
    check_cancelled()?;
    if max_degree == 0 {
        return Err(AntError::InvalidInput("positive relation degree required"));
    }
    let mut powers = vec![ComplexBall::one(z.precision())];
    powers
        .try_reserve_exact(max_degree)
        .map_err(|_| AntError::ResourceLimit("power basis storage"))?;
    let mut power = z.clone();
    for _ in 1..max_degree {
        check_cancelled()?;
        let next = power.mul(z);
        powers.push(power);
        power = next;
    }
    powers.push(power);
    let mut out = Vec::new();
    for row in integer_relation_candidates(&powers).map_err(relation_error)? {
        check_cancelled()?;
        let polynomial = integer_polynomial(&row);
        let root = match Qqbar::from_isolating_ball(&polynomial, z) {
            Ok(value) => value,
            Err(
                ExtensionError::AmbiguousEmbedding
                | ExtensionError::CertificationFailed
                | ExtensionError::InvalidMinimalPolynomial,
            ) => continue,
            Err(error) => return Err(exact_error(error)),
        };
        let modulus = integer_polynomial(root.minimal_polynomial());
        if !polynomial
            .try_residue(&modulus)?
            .is_some_and(|r| r.is_zero())
        {
            return Err(AntError::Arithmetic("failed annihilator verification"));
        }
        if !out.contains(&root) {
            out.push(root);
        }
    }
    Ok(out)
}

fn integer_polynomial(row: &[BigInt]) -> UniPolynomial {
    UniPolynomial::from_coefficients(row.iter().cloned().map(BigRational::from_integer))
}

fn exact_error(error: ExtensionError) -> AntError {
    match error {
        ExtensionError::Cancelled(reason) => reason.into(),
        ExtensionError::ResourceLimit => AntError::ResourceLimit("algebraic relation"),
        _ => AntError::Arithmetic("algebraic relation verification"),
    }
}

fn relation_error(error: AlgebraError) -> AntError {
    match error {
        AlgebraError::Cancelled(reason) => reason.into(),
        AlgebraError::Domain(reason) => AntError::InvalidInput(reason),
        AlgebraError::Unable(reason) => AntError::ResourceLimit(reason),
        _ => AntError::Arithmetic("relation search"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elliptic::WeierstrassCurve;
    use crate::elliptic::l_function::{EllipticLFunctionExt, LFunctionLimits};
    use num_traits::One;
    use symrs_algebra::BinaryPrecision;
    use symrs_algebra::ball::RealBall;

    #[test]
    fn recognizes_real_and_nonreal_radicals_from_independent_balls() {
        for (degree, bits) in [(3u32, 96), (5, 144), (7, 192)] {
            let p = BinaryPrecision::new(bits).unwrap();
            let x = RealBall::from_integer(2, p)
                .ln()
                .unwrap()
                .div_int(degree)
                .unwrap()
                .exp()
                .unwrap();
            let found = algebraic_candidates(&ComplexBall::from_real(x), degree as usize).unwrap();
            assert!(found.iter().any(|r| r.degree() == degree as usize
                && r.pow(i64::from(degree)).unwrap().as_rational()
                    == Some(BigRational::from_integer(2.into()))));
        }
        let i = Qqbar::i();
        let p = BinaryPrecision::new(192).unwrap();
        let value = i.enclosure(p).unwrap();
        assert_eq!(algebraic_candidates(&value, 2).unwrap(), [i]);
    }

    #[test]
    fn exact_replay_rejects_an_indistinguishable_near_relation() {
        let p = BinaryPrecision::new(128).unwrap();
        let r = BigRational::new(1.into(), BigInt::one() << 160);
        let x = ComplexBall::from_real(
            RealBall::from_midpoint_radius(BigRational::one(), r.clone(), p).unwrap(),
        );
        let relation = period_relations(&[x.clone(), x]).unwrap().remove(0);
        assert!(relation.residual().contains_zero());
        let one = Qqbar::from_rational(BigRational::one());
        assert!(relation.verify_on(&[one.clone(), one.clone()]).unwrap());
        let perturbed = Qqbar::from_rational(BigRational::one() + r);
        assert!(!relation.verify_on(&[one, perturbed]).unwrap());
    }

    #[test]
    fn finds_11a1_central_value_to_period_ratio() {
        let curve = WeierstrassCurve::from_integers([0, -1, 1, -10, -20]).unwrap();
        let report = curve
            .bsd_invariants(None, LFunctionLimits::default())
            .unwrap();
        let omega = report.real_period.enclosure().unwrap();
        let central = report.leading_coefficient.unwrap().enclosure().unwrap();
        let rows = period_relations(&[omega, central]).unwrap();
        assert!(
            rows.iter()
                .any(|row| row.coefficients()[1] == -&row.coefficients()[0] * 5)
        );
    }
}
