//! Off-shell certificates and contact geometry in more than two variables.

use super::analysis::{normal_form, zero};
use super::*;
use crate::{Expr, Symbol};

fn chart<const N: usize, const M: usize>(
    axes: [&str; N],
    fields: [&str; M],
    order: usize,
) -> FieldJetSpace {
    JetSpace::general(
        axes.map(Symbol::new).into(),
        fields.map(Symbol::new).into(),
        order,
    )
    .unwrap()
}

#[test]
fn high_order_jets_commute_and_do_not_mix_fields() {
    let jet = chart(["x", "y", "z", "t"], ["u", "v"], 40);
    let mixed = jet.coordinate(1, &[10, 4, 3, 5]).unwrap();
    let target = jet.coordinate(1, &[11, 6, 3, 20]).unwrap();
    assert_eq!(
        jet.total_derivative(&mixed, &[1, 2, 0, 15]).unwrap(),
        target
    );
    assert_eq!(
        jet.total_derivative(
            &jet.total_derivative(&mixed, &[0, 2, 0, 15]).unwrap(),
            &[1, 0, 0, 0]
        )
        .unwrap(),
        target
    );
    assert!(jet.total_derivative(&target, &[0, 0, 1, 0]).is_err());
    assert!(jet.coordinate(2, &[0; 4]).is_err());
    assert!(jet.coordinate(0, &[usize::MAX, 1, 0, 0]).is_err());
    assert!(jet.coordinate(1, &[1]).is_err());
    let generator = JetGenerator::point(
        &jet,
        vec![0.into(); 4],
        vec![Expr::symbol("v"), Expr::symbol("u")],
    )
    .unwrap();
    assert_eq!(
        generator.prolong(&mixed).unwrap(),
        jet.coordinate(0, &[10, 4, 3, 5]).unwrap()
    );
}

#[test]
fn hamiltonian_contact_prolongation_preserves_hessian_equation() {
    let jet = chart(["x", "y", "z"], ["u"], 3);
    let px = jet.coordinate(0, &[1, 0, 0]).unwrap();
    let uxy = jet.coordinate(0, &[1, 1, 0]).unwrap();
    let uxz = jet.coordinate(0, &[1, 0, 1]).unwrap();
    let uyz = jet.coordinate(0, &[0, 1, 1]).unwrap();
    let h = &px * &px;
    let contact = JetGenerator::contact(&jet, &h).unwrap();
    assert_eq!(contact.base()[0], Expr::integer(-2) * px);
    assert!(zero(
        &normal_form(contact.prolong(&uyz).unwrap() - Expr::integer(2) * &uxy * &uxz).unwrap()
    ));
    let system = JetSystem::new(&jet, &[(uxy, 0.into()), (uyz, 0.into())]).unwrap();
    assert!(
        system
            .invariance_residuals(&contact)
            .unwrap()
            .iter()
            .all(zero)
    );
    let broken = JetGenerator::point(
        &jet,
        vec![0.into(); 3],
        vec![Expr::symbol("x") * Expr::symbol("y")],
    )
    .unwrap();
    assert!(!zero(&system.invariance_residuals(&broken).unwrap()[0]));
}

#[test]
fn scalar_and_maxwell_translations_have_zero_off_shell_residual() {
    let axes = ["t", "x", "y", "z"];
    let jet = chart(axes, ["phi"], 2);
    let phi = Expr::symbol("phi");
    let sign = |i| Expr::integer(if i == 0 { 1 } else { -1 });
    let mut density = -(&phi * &phi);
    let mut expected = -phi;
    for i in 0..4 {
        let slope = jet.coordinate(0, &jet.unit(i)).unwrap();
        density += sign(i) * &slope * slope;
        let mut second = [0; 4];
        second[i] = 2;
        expected -= sign(i) * jet.coordinate(0, &second).unwrap();
    }
    let density = Expr::rational(1, 2).unwrap() * density;
    let energy = time_translation(&jet).noether(&density, 1, None).unwrap();
    assert!(zero(energy.residual()));
    assert!(zero(
        &normal_form(&energy.euler_lagrange()[0] - expected).unwrap()
    ));
    assert!(!zero(&jet.divergence(energy.components()).unwrap()));

    let jet = chart(axes, ["A0", "A1", "A2", "A3"], 2);
    let slope = |i, j| jet.coordinate(j, &jet.unit(i)).unwrap();
    let mut lagrangian = Expr::integer(0);
    for i in 0..4 {
        for j in i + 1..4 {
            let field = slope(i, j) - slope(j, i);
            lagrangian -= sign(i) * sign(j) * &field * field;
        }
    }
    let lagrangian = Expr::rational(1, 2).unwrap() * lagrangian;
    let energy = time_translation(&jet)
        .noether(&lagrangian, 1, None)
        .unwrap();
    assert!(zero(energy.residual()));
    assert_eq!(energy.components().len(), 4);
    let mut pairing = Expr::integer(0);
    for j in 0..4 {
        let mut maxwell = Expr::integer(0);
        for i in 0..4 {
            let field = slope(i, j) - slope(j, i);
            maxwell += sign(i) * sign(j) * jet.total_derivative(&field, &jet.unit(i)).unwrap();
        }
        assert!(!zero(&maxwell));
        assert!(zero(
            &normal_form(&energy.euler_lagrange()[j] - &maxwell).unwrap()
        ));
        pairing -= slope(0, j) * maxwell;
    }
    let divergence = jet.divergence(energy.components()).unwrap();
    assert!(!zero(&divergence));
    assert!(zero(&normal_form(divergence - pairing).unwrap()));
}

fn time_translation(jet: &FieldJetSpace) -> JetGenerator<'_> {
    JetGenerator::point(
        jet,
        vec![1.into(), 0.into(), 0.into(), 0.into()],
        vec![0.into(); jet.fields().len()],
    )
    .unwrap()
}

#[test]
fn point_determining_systems_split_free_jets_and_solve_coupled_translations() {
    let jet = chart(["x", "y", "z"], ["u", "v"], 2);
    let ux = jet.coordinate(0, &[1, 0, 0]).unwrap();
    let vx = jet.coordinate(1, &[1, 0, 0]).unwrap();
    let system = JetSystem::new(&jet, &[(ux, 0.into()), (vx, 0.into())]).unwrap();
    let determining = system
        .point_determining(["X", "Y", "Z", "U", "V"].map(Symbol::new).into())
        .unwrap();
    // The four independent restrictions are Y_x=Z_x=U_x=V_x=0.
    let functions = determining.functions();
    for field in 1..5 {
        let derivative = functions.coordinate(field, &[1, 0, 0, 0, 0]).unwrap();
        assert!(
            determining
                .equations()
                .iter()
                .any(|e| e == &derivative || e == &(-derivative.clone()))
        );
    }
    let branches = determining
        .decompose(crate::math::diffeq::diff_algebra::DiffAlgebraLimits::unbounded())
        .unwrap();
    assert_eq!(branches.len(), 1);
    assert_eq!(branches[0].chain().equations().count(), 4);
    let thomas = determining
        .rifsimp(crate::math::diffeq::diff_algebra::DiffAlgebraLimits::unbounded())
        .unwrap();
    assert_eq!(thomas.components().len(), 1);
    assert_eq!(thomas.components()[0].janet_basis().len(), 4);
    for (degree, expected) in [(0, 5), (1, 26), (2, 81)] {
        let basis = determining.polynomial_basis(degree).unwrap();
        assert_eq!(basis.len(), expected);
        for generator in basis {
            assert!(
                system
                    .invariance_residuals(&generator)
                    .unwrap()
                    .iter()
                    .all(zero)
            );
        }
    }
}

#[test]
fn contact_determining_equations_recover_quadratic_hamiltonians() {
    let jet = chart(["x", "y", "z"], ["u"], 2);
    let system =
        JetSystem::new(&jet, &[(jet.coordinate(0, &[2, 0, 0]).unwrap(), 0.into())]).unwrap();
    let determining = system
        .contact_determining(Symbol::new("H"), ["p", "q", "r"].map(Symbol::new).into())
        .unwrap();
    assert!(!determining.equations().is_empty());
    let basis = determining.polynomial_basis(2).unwrap();
    let momentum = jet.coordinate(0, &[1, 0, 0]).unwrap();
    assert!(
        basis
            .iter()
            .any(|generator| generator.base()[0].contains_symbol(momentum.as_symbol().unwrap()))
    );
    for generator in basis {
        assert!(
            system
                .invariance_residuals(&generator)
                .unwrap()
                .iter()
                .all(zero)
        );
    }
}

#[test]
fn contact_noether_requires_the_exact_boundary_term() {
    let jet = chart(["x", "y", "z"], ["u"], 2);
    let slope = jet.coordinate(0, &[1, 0, 0]).unwrap();
    let h = &slope * &slope;
    let density = Expr::rational(1, 2).unwrap() * &h;
    let contact = JetGenerator::contact(&jet, &h).unwrap();
    assert!(contact.noether(&density, 1, None).is_err());
    let boundary = Expr::rational(-1, 3).unwrap() * &h * &slope;
    let current = contact
        .noether(&density, 1, Some(&[boundary.clone(), 0.into(), 0.into()]))
        .unwrap();
    assert!(zero(current.residual()));
    assert_eq!(current.characteristic(), &[h]);
    assert!(zero(
        &normal_form(&current.components()[0] - boundary).unwrap()
    ));
}

#[test]
fn formal_contact_labels_are_ring_variables_and_cancellation_interrupts_the_basis() {
    use symrs_core::{CancellationToken, with_cancellation};
    let jet = chart(["x", "y"], ["u"], 2);
    let equation =
        JetSystem::new(&jet, &[(jet.coordinate(0, &[2, 0]).unwrap(), 0.into())]).unwrap();
    let system = equation
        .contact_determining(Symbol::new("H"), ["_pde_row", "q"].map(Symbol::new).into())
        .unwrap();
    assert!(
        system
            .equations()
            .iter()
            .any(|e| e.contains_symbol(&Symbol::new("_pde_row")))
    );
    assert!(
        system
            .equations()
            .iter()
            .all(|e| !e.contains_symbol(&Symbol::new("u__jet_1_0")))
    );
    assert!(!system.polynomial_basis(1).unwrap().is_empty());
    let token = CancellationToken::new();
    token.cancel();
    let result = with_cancellation(&token, || system.polynomial_basis(usize::MAX));
    assert!(matches!(result, Err(PdeAnalysisError::Cancelled(_))));
}

#[test]
fn invalid_system_and_generator_domains_are_rejected_or_retained() {
    let jet = FieldJetSpace::with_parameters(
        vec![Symbol::new("x")],
        vec![Symbol::new("u")],
        1,
        vec![Symbol::new("a")],
    )
    .unwrap();
    let slope = jet.coordinate(0, &[1]).unwrap();
    assert!(JetSystem::new(&jet, &[(slope.clone(), slope.clone())]).is_err());
    let system = JetSystem::new(&jet, &[(slope, 0.into())]).unwrap();
    assert!(
        system
            .contact_determining(Symbol::new("H"), vec![Symbol::new("p")])
            .is_err()
    );
    assert!(
        system
            .point_determining(vec![Symbol::new("a"), Symbol::new("eta")])
            .is_err()
    );
    let translation = Expr::pow(Expr::symbol("a"), -1).unwrap();
    let generator = JetGenerator::point(&jet, vec![translation], vec![0.into()]).unwrap();
    let residual = generator.prolong(&Expr::symbol("u")).unwrap();
    assert!(zero(&residual));
    assert!(!residual.domain_conditions().is_empty());
}

#[test]
fn laplace_affine_basis_and_prolongation_count_repeated_symbols_once() {
    let jet = chart(["x", "y", "z"], ["u"], 2);
    let translation = JetGenerator::point(&jet, vec![0.into(); 3], vec![1.into()]).unwrap();
    let repeated = Expr::symbol("u") * Expr::symbol("x") + Expr::symbol("u") * Expr::symbol("y");
    assert_eq!(
        translation.prolong(&repeated).unwrap(),
        Expr::symbol("x") + Expr::symbol("y")
    );
    let uxx = jet.coordinate(0, &[2, 0, 0]).unwrap();
    let uyy = jet.coordinate(0, &[0, 2, 0]).unwrap();
    let uzz = jet.coordinate(0, &[0, 0, 2]).unwrap();
    let equation = JetSystem::new(&jet, &[(uxx, -uyy - uzz)]).unwrap();
    let system = equation
        .point_determining(["X", "Y", "Z", "U"].map(Symbol::new).into())
        .unwrap();
    // Three translations, three rotations, two dilations, and four affine harmonic shifts.
    assert_eq!(system.polynomial_basis(1).unwrap().len(), 12);
}
