use super::*;

#[test]
fn constructs_and_certifies_five_kdv_currents() -> Result<(), MagriError> {
    let field = EvolutionJet::new("u");
    let currents = kdv_hierarchy(&field)?;
    assert_eq!(currents.len(), 5);
    assert_eq!(currents[0].density(), &field.at(0));
    assert_eq!(
        currents[0].flux(),
        &(field.at(2) + 3 * field.at(0) * field.at(0))
    );
    assert_eq!(currents[1].density(), &field.at(0).pow_i64(2)?);
    for (index, current) in currents.iter().enumerate() {
        assert!(current.conservation_residual()?.is_zero(), "H{index}");
        assert!(current.variational_residual()?.is_zero(), "H{index}");
    }
    for (index, pair) in currents.windows(2).enumerate() {
        let residual = field.dx(pair[1].variational_gradient())?
            - second_poisson(&field, pair[0].variational_gradient())?;
        assert!(expand(&residual)?.is_zero(), "Lenard step {index}");
    }
    let wrong = KdvCurrent {
        flux: integer(0),
        ..currents[0].clone()
    };
    assert!(!wrong.conservation_residual()?.is_zero());
    Ok(())
}

#[test]
fn primitive_rejects_non_divergences() {
    let u = EvolutionJet::new("u");
    assert!(matches!(
        spatial_primitive(&u, &u.at(0)),
        Err(MagriError::NoLocalPrimitive)
    ));
    assert!(matches!(
        spatial_primitive(&u, &(&u.at(1) * &u.at(1))),
        Err(MagriError::NoLocalPrimitive)
    ));
}
