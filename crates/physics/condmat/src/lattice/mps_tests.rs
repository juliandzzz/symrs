use super::*;

#[test]
fn aklt_transfer_has_one_fixed_point_and_three_equal_decay_modes() {
    let state = aklt_mps().unwrap();
    let lambda = Symbol::new("lambda");
    let spectrum = state.transfer_matrix().eigenvalues(&lambda).unwrap();
    assert_eq!(spectrum.len(), 2);
    assert!(spectrum.contains(&(Expr::integer(1), 1)));
    assert!(spectrum.contains(&(Expr::rational(-1, 3).unwrap(), 3)));
    let infinite = state.thermodynamic(&lambda).unwrap();
    assert_eq!(
        infinite.correlation_length().unwrap(),
        Expr::pow(symrs::ln(Expr::integer(3)), -1).unwrap(),
    );
    assert_eq!(
        infinite.entanglement_spectrum(&lambda).unwrap(),
        vec![(Expr::rational(1, 2).unwrap(), 2)],
    );
}

#[test]
fn aklt_spin_correlations_follow_the_alternating_transfer_mode() {
    let state = aklt_mps().unwrap();
    let infinite = state.thermodynamic(&Symbol::new("lambda")).unwrap();
    let sz = aklt_spin_z().unwrap();
    let sz_mpo = MpoSite::new(vec![vec![sz.clone()]]).unwrap();
    assert_eq!(infinite.expectation(&[sz_mpo]).unwrap(), Expr::integer(0));
    for r in 1..=7 {
        let prefactor = Expr::rational(4, 3).unwrap();
        let decay = Expr::pow(Expr::rational(-1, 3).unwrap(), r).unwrap();
        assert_eq!(
            infinite.two_point(&sz, &sz, r).unwrap(),
            Expr::mul([prefactor, decay]),
            "separation {r}",
        );
    }
}

#[test]
fn aklt_shifted_energy_is_not_the_bare_dot_product() {
    let state = aklt_mps().unwrap();
    let infinite = state.thermodynamic(&Symbol::new("lambda")).unwrap();
    let h = aklt_bond_hamiltonian().unwrap();
    assert_eq!(
        infinite.expectation(&h).unwrap(),
        Expr::rational(-2, 3).unwrap()
    );
    let dot = Expr::add((0..3).map(|axis| {
        let spin = spin_one(axis).unwrap();
        infinite.two_point(&spin, &spin, 1).unwrap()
    }));
    assert_eq!(dot, Expr::rational(-4, 3).unwrap());
    assert_eq!(
        state.periodic_expectation(5, &h).unwrap(),
        Expr::rational(-2, 3).unwrap()
    );
}

#[test]
fn nonhermitian_insertion_preserves_the_physical_index_order() {
    let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    let state = UniformMps::new(vec![scalar(Expr::integer(1)), scalar(i.clone())]).unwrap();
    let operator = SymbolicExprMatrix::from_triplets(2, 2, [(0, 1, Expr::integer(1))]).unwrap();
    let mpo = [MpoSite::new(vec![vec![operator]]).unwrap()];
    let expected = Expr::mul([Expr::rational(1, 2).unwrap(), i]);
    assert_eq!(state.periodic_expectation(3, &mpo).unwrap(), expected);
    let infinite = state.thermodynamic(&Symbol::new("lambda")).unwrap();
    assert_eq!(infinite.expectation(&mpo).unwrap(), expected);
    assert_eq!(infinite.correlation_length().unwrap(), Expr::integer(0));
}

#[test]
fn periodic_expectation_keeps_unknown_conjugates_and_denominator_guards() {
    let z = Expr::symbol("z");
    let state = UniformMps::new(vec![scalar(z.clone())]).unwrap();
    let norm = Expr::mul([z.clone(), Expr::apply("Conjugate", [z])]);
    assert_eq!(state.transfer_matrix().entry(0, 0).unwrap(), norm);
    assert_eq!(
        state.periodic_expectation(1, &[]).unwrap(),
        Expr::integer(1).with_domain_condition(DomainCondition::NonZero(norm)),
    );
    assert!(matches!(
        state.thermodynamic(&Symbol::new("lambda")),
        Err(MpsError::UnorderedEigenvalue(_)),
    ));
}

#[test]
fn zero_matrix_entries_do_not_discard_source_domain_conditions() {
    let condition = DomainCondition::NonZero(Expr::symbol("a"));
    let state = UniformMps::new(vec![scalar(Expr::integer(1))]).unwrap();
    let operator = scalar(Expr::integer(0).with_domain_condition(condition.clone()));
    let mpo = [MpoSite::new(vec![vec![operator]]).unwrap()];
    assert_eq!(
        state.periodic_expectation(4, &mpo).unwrap(),
        Expr::integer(0).with_domain_condition(condition),
    );
}

#[test]
fn rejects_nonprimitive_transfer_and_invalid_network_shapes() {
    let zero = Expr::integer(0);
    let one = Expr::integer(1);
    let p0 = SymbolicExprMatrix::from_triplets(2, 2, [(0, 0, one.clone())]).unwrap();
    let p1 = SymbolicExprMatrix::from_triplets(2, 2, [(1, 1, one.clone())]).unwrap();
    let state = UniformMps::new(vec![p0.clone(), p1.clone()]).unwrap();
    assert!(matches!(
        state.thermodynamic(&Symbol::new("lambda")),
        Err(MpsError::NoSimpleDominantEigenvalue),
    ));
    assert!(matches!(
        UniformMps::new(vec![]),
        Err(MpsError::InvalidMpsShape)
    ));
    assert!(matches!(
        UniformMps::new(vec![p0.clone(), scalar(one.clone())]),
        Err(MpsError::InvalidMpsShape),
    ));
    assert!(matches!(
        MpoSite::new(vec![vec![]]),
        Err(MpsError::InvalidMpoShape)
    ));
    let open = MpoSite::new(vec![vec![p0, p1]]).unwrap();
    assert!(matches!(
        state.periodic_expectation(2, &[open]),
        Err(MpsError::MpoBondMismatch)
    ));
    let local = MpoSite::new(vec![vec![scalar(one)]]).unwrap();
    assert!(matches!(
        state.periodic_expectation(1, &[local]),
        Err(MpsError::PhysicalDimension { .. })
    ));
    assert!(matches!(
        state.periodic_expectation(0, &[]),
        Err(MpsError::PeriodicSupport { .. })
    ));
    let zero = UniformMps::new(vec![scalar(zero)]).unwrap();
    assert!(matches!(
        zero.periodic_expectation(1, &[]),
        Err(MpsError::ZeroNorm)
    ));
}

#[test]
fn noncanonical_fixed_points_set_the_norm_and_schmidt_weights() {
    let ket = [(0, 0, 1), (0, 1, 2), (1, 0, 1), (1, 1, 2)]
        .into_iter()
        .map(|(i, j, value)| {
            SymbolicExprMatrix::from_triplets(2, 2, [(i, j, Expr::integer(value))]).unwrap()
        })
        .collect();
    let state = UniformMps::new(ket).unwrap();
    let variable = Symbol::new("lambda");
    let infinite = state.thermodynamic(&variable).unwrap();
    let spectrum = infinite.entanglement_spectrum(&variable).unwrap();
    assert_eq!(spectrum.len(), 2);
    assert!(spectrum.contains(&(Expr::rational(1, 5).unwrap(), 1)));
    assert!(spectrum.contains(&(Expr::rational(4, 5).unwrap(), 1)));
    assert_eq!(infinite.correlation_length().unwrap(), Expr::integer(0));
    let projector = SymbolicExprMatrix::from_triplets(4, 4, [(0, 0, Expr::integer(1))]).unwrap();
    let symbol = [MpoSite::new(vec![vec![projector]]).unwrap()];
    assert_eq!(
        infinite.expectation(&symbol).unwrap(),
        Expr::rational(1, 25).unwrap()
    );
    assert_eq!(
        state.periodic_expectation(5, &symbol).unwrap(),
        Expr::rational(1, 25).unwrap()
    );
}

#[test]
fn oscillatory_subleading_modes_are_ordered_by_exact_modulus() {
    let mut ket: Vec<_> = (0..2)
        .flat_map(|i| (0..2).map(move |j| (i, j)))
        .map(|(i, j)| SymbolicExprMatrix::from_triplets(2, 2, [(i, j, Expr::integer(1))]).unwrap())
        .collect();
    let rotation = SymbolicExprMatrix::from_rows(vec![
        vec![Expr::integer(1), Expr::integer(-1)],
        vec![Expr::integer(1), Expr::integer(1)],
    ])
    .unwrap();
    ket.push(rotation);
    let state = UniformMps::new(ket).unwrap();
    let variable = Symbol::new("lambda");
    let spectrum = state.transfer_matrix().eigenvalues(&variable).unwrap();
    let imaginary = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    assert!(spectrum.contains(&(Expr::mul([Expr::integer(2), imaginary.clone()]), 1)));
    assert!(spectrum.contains(&(Expr::mul([Expr::integer(-2), imaginary]), 1)));
    assert_eq!(
        state
            .thermodynamic(&variable)
            .unwrap()
            .correlation_length()
            .unwrap(),
        Expr::pow(symrs::ln(Expr::integer(2)), -1).unwrap(),
    );
}

fn scalar(value: Expr) -> SymbolicExprMatrix {
    SymbolicExprMatrix::from_triplets(1, 1, [(0, 0, value)]).unwrap()
}
