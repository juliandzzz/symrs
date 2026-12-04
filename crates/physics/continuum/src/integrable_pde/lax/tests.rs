use super::*;

#[test]
fn ordered_composition_obeys_leibniz() -> Result<(), IntegrableError> {
    let u = EvolutionJet::new("u");
    let derivative = DifferentialOperator::new(vec![integer(0), integer(0), integer(1)]);
    let product = DifferentialOperator::new(vec![u.at(0)]);
    let actual = derivative.commutator(&product, |e| u.dx(e))?;
    assert_eq!(actual.coefficients(), &[u.at(2), 2 * u.at(1)]);
    Ok(())
}

#[test]
fn kdv_lax_residual_recovers_exact_pde() -> Result<(), IntegrableError> {
    let u = EvolutionJet::new("u");
    let u_t = Expr::symbol("u_t");
    let pair = kdv_lax_pair(&u);
    assert_eq!(
        pair.residual(&u_t)?.coefficients(),
        &[kdv_residual(&u, &u_t)]
    );
    assert!(pair.residual(&-kdv_residual(&u, &integer(0)))?.is_zero());
    assert!(!pair.residual(&integer(0))?.is_zero());
    Ok(())
}

#[test]
fn boussinesq_lax_residual_recovers_both_evolution_equations() -> Result<(), IntegrableError> {
    let u = EvolutionJet::new("u");
    let w = EvolutionJet::new("w");
    let u_t = 2 * w.at(1) - u.at(2);
    let w_t = w.at(2) - ratio(2, 3) * (u.at(3) + u.at(0) * u.at(1));
    let pair = boussinesq_lax_pair(&u, &w)?;
    assert!(pair.residual(&u_t, &w_t)?.is_zero());
    let perturbed = pair.residual(&u_t, &(w_t + 1))?;
    assert_eq!(perturbed.coefficients(), &[integer(1)]);
    Ok(())
}

#[test]
fn miura_is_an_off_shell_identity() -> Result<(), IntegrableError> {
    let v = EvolutionJet::new("v");
    let v_t = Expr::symbol("a") * v.at(4) + v.at(0) * v.at(1);
    assert!(!mkdv_residual(&v, &v_t).is_zero());
    assert!(miura_defect(&v, &v_t)?.is_zero());
    Ok(())
}

#[test]
fn joint_prolongation_differentiates_other_fields_in_rhs() -> Result<(), IntegrableError> {
    let u = EvolutionJet::new("u");
    let v = EvolutionJet::new("v");
    let dx = |e: &Expr| Ok(u.dx(e)? + v.dx(e)?);
    let rhs = u.at(0) * v.at(1);
    let actual = u.dt_with(&u.at(1), &rhs, dx)?;
    assert_eq!(actual, u.at(1) * v.at(1) + u.at(0) * v.at(2));
    assert!(matches!(
        boussinesq_lax_pair(&u, &u),
        Err(IntegrableError::CoincidentJetFamilies)
    ));
    Ok(())
}
