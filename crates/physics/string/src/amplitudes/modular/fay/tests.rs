use super::*;

#[test]
fn checks_generic_poles_with_exact_candidate_weights() {
    assert!(FayRelation::default().verify_trisecant());

    let scale = BigRational::new(2.into(), 7.into());
    let scaled = FayRelation::new([scale.clone(), -&scale, -scale]);
    assert!(scaled.verify_trisecant());

    let wrong_sign =
        FayRelation::new([BigRational::one(), -BigRational::one(), BigRational::one()]);
    assert!(!wrong_sign.verify_trisecant());
}

#[test]
fn extracts_trigonometric_and_positive_q_kronecker_coefficients() -> Result<(), FayError> {
    let symbol = Symbol::new("Z");
    let z = RationalFunction::variable(symbol.clone());
    let one = RationalFunction::one();
    let half = RationalFunction::from_rational(BigRational::new(1.into(), 2.into()));
    let trig = z.add(&one)?.mul(&half)?.div(&z.sub(&one)?)?;
    assert_eq!(kronecker_q_coefficient(0, 0, &symbol)?, one);
    assert_eq!(
        kronecker_q_coefficient(0, 1, &symbol)?,
        RationalFunction::zero()
    );
    assert_eq!(kronecker_q_coefficient(1, 0, &symbol)?, trig);
    assert_eq!(
        kronecker_q_coefficient(2, 0, &symbol)?.as_rational(),
        Some(BigRational::new(1.into(), 12.into())),
    );
    assert_eq!(
        kronecker_q_coefficient(4, 0, &symbol)?.as_rational(),
        Some(BigRational::new((-1).into(), 720.into())),
    );
    assert_eq!(
        kronecker_q_coefficient(3, 0, &symbol)?,
        RationalFunction::zero()
    );

    let inv_z = z.reciprocal()?;
    let q1_weight1 = inv_z.sub(&z)?;
    assert_eq!(kronecker_q_coefficient(1, 1, &symbol)?, q1_weight1);
    assert_eq!(
        kronecker_q_coefficient(3, 1, &symbol)?,
        q1_weight1.mul(&half)?
    );
    let q2_weight2 = z
        .add(&inv_z)?
        .add(&z)?
        .add(&inv_z)?
        .add(&z.pow(2)?)?
        .add(&inv_z.pow(2)?)?
        .neg();
    assert_eq!(kronecker_q_coefficient(2, 2, &symbol)?, q2_weight2);
    Ok(())
}

#[test]
fn cancels_fixed_auxiliary_coefficients_at_several_q_orders() -> Result<(), FayError> {
    let relation = FayRelation::default();
    for q in 0..=6 {
        for degree in 1..=7 {
            for a in 0..=degree {
                assert!(
                    relation.verify_coefficient(q, a, degree - a)?,
                    "q={q}, a={a}, total={degree}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn rejects_nonzero_residuals_at_trigonometric_and_positive_q_orders() -> Result<(), FayError> {
    let missing_term =
        FayRelation::new([BigRational::one(), -BigRational::one(), BigRational::zero()]);
    assert!(!missing_term.verify_trisecant());
    assert!(!missing_term.verify_coefficient(0, 2, 1)?);
    assert!(!missing_term.verify_coefficient(1, 2, 1)?);
    Ok(())
}

#[test]
fn reports_unsupported_orders_without_truncating_the_request() {
    let relation = FayRelation::default();
    assert_eq!(
        relation.verify_coefficient(0, 0, 0),
        Err(FayError::ZeroAuxiliaryDegree)
    );
    assert_eq!(
        relation.verify_coefficient(65, 1, 1),
        Err(FayError::QDegreeTooLarge { degree: 65 })
    );
    assert_eq!(
        relation.verify_coefficient(0, u16::MAX, u16::MAX),
        Err(FayError::WeightTooLarge {
            weight: 2 * u32::from(u16::MAX) - 1
        })
    );
}
