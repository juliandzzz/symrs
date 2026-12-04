use symrs_core::{int, rat, sym};

use super::*;

#[test]
fn elementary_weyl_algebra_is_exact() -> Result<(), MoyalError> {
    let plane = PhasePlane::new("x", "p")?;
    let [x, p] = plane.coordinates();
    let hbar = sym("hbar");
    let ihbar = Expr::mul([imaginary_unit(), hbar.clone()]);
    assert_eq!(plane.commutator(&x, &p, &hbar)?, ihbar);
    assert_eq!(
        plane.commutator(&p, &x, &hbar)?,
        Expr::mul([int(-1), ihbar.clone()])
    );
    assert_eq!(plane.bracket(&x, &p, &int(0))?, int(1));

    let x2 = Expr::pow(x.clone(), 2)?;
    let p2 = Expr::pow(p.clone(), 2)?;
    let second_order = Expr::mul([rat(-1, 2)?, Expr::pow(hbar.clone(), 2)?]);
    let first_order = Expr::mul([int(2), ihbar, x, p]);
    assert_eq!(
        plane.star(&x2, &p2, &hbar)?,
        Expr::add([
            Expr::mul([x2.clone(), p2.clone()]),
            first_order,
            second_order
        ])
    );
    Ok(())
}

#[test]
fn star_product_is_associative_with_symbolic_coefficients() -> Result<(), MoyalError> {
    let plane = PhasePlane::new("x", "p")?;
    let [x, p] = plane.coordinates();
    let a = Expr::apply("GivenCoefficient", [sym("t")]);
    let b = Expr::pow(Expr::add([x.clone(), p.clone()]), 2)?;
    let c = Expr::mul([a, x.clone(), p]);
    let hbar = sym("hbar");
    let left = plane.star(&plane.star(&x, &b, &hbar)?, &c, &hbar)?;
    let right = plane.star(&x, &plane.star(&b, &c, &hbar)?, &hbar)?;
    assert_eq!(left, right);
    Ok(())
}

#[test]
fn liouville_has_no_harmonic_but_nonzero_quartic_correction() -> Result<(), MoyalError> {
    let plane = PhasePlane::new("x", "p")?;
    let [x, p] = plane.coordinates();
    let hbar = sym("hbar");
    let h2 = Expr::mul([
        rat(1, 2)?,
        Expr::add([Expr::pow(x.clone(), 2)?, Expr::pow(p.clone(), 2)?]),
    ]);
    let harmonic = plane.hamiltonian_flow(&h2, &hbar)?;
    assert_eq!(
        harmonic
            .terms()
            .map(|(order, expr)| (order, expr.clone()))
            .collect::<BTreeMap<_, _>>(),
        BTreeMap::from([
            ([0, 1], x.clone()),
            ([1, 0], Expr::mul([int(-1), p.clone()])),
        ])
    );
    let quartic = plane.hamiltonian_flow(&Expr::pow(x.clone(), 4)?, &hbar)?;
    let w = Expr::mul([x.clone(), Expr::pow(p.clone(), 3)?]);
    let expected = Expr::add([
        Expr::mul([int(12), Expr::pow(x.clone(), 4)?, Expr::pow(p, 2)?]),
        Expr::mul([int(-6), Expr::pow(hbar, 2)?, Expr::pow(x, 2)?]),
    ]);
    assert_eq!(expand(&quartic.apply(&w)?)?, expected);
    Ok(())
}

#[test]
fn rejects_nonpolynomial_phase_dependence() -> Result<(), MoyalError> {
    assert!(matches!(
        PhasePlane::new("q", "q"),
        Err(MoyalError::RepeatedCoordinate)
    ));
    let plane = PhasePlane::new("q", "p")?;
    let [q, p] = plane.coordinates();
    assert!(matches!(
        plane.star(&Expr::apply("Sin", [q.clone()]), &p, &int(1)),
        Err(MoyalError::NotPolynomial(_))
    ));
    assert!(matches!(
        plane.star(&q, &p, &q),
        Err(MoyalError::VariableHbar)
    ));
    Ok(())
}

#[test]
fn vanishing_flow_preserves_the_hamiltonian_domain() -> Result<(), MoyalError> {
    let plane = PhasePlane::new("x", "p")?;
    let parameter = sym("parameter");
    let inverse = Expr::pow(parameter.clone(), -1)?;
    let generator = plane.hamiltonian_flow(&inverse, &int(1))?;
    assert_eq!(generator.terms().len(), 0);
    assert_eq!(
        generator.domain_conditions(),
        &[DomainCondition::NonZero(parameter)]
    );
    let applied = generator.apply(&plane.coordinates()[0])?;
    assert_eq!(applied.without_conditions(), int(0));
    assert_eq!(applied.domain_conditions(), generator.domain_conditions());
    Ok(())
}
