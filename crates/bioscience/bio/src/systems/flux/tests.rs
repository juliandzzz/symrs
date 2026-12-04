use symrs::Expr;
use symrs_crnt::network::Reaction;

use super::*;

#[test]
fn kernels_and_feasible_supports_for_a_rank_two_matrix() {
    let matrix = integer_matrix(&[[1, 0, -2, 2], [0, 1, -3, 3], [-1, -1, 5, -5]]);
    let model =
        Stoichiometry::from_matrix(matrix.clone(), SymbolicMatrixLimits::default()).unwrap();
    let fluxes = model.flux_kernel().unwrap();
    assert_eq!(fluxes.len(), 2);
    for flux in fluxes {
        assert_eq!(matrix.mul(&flux).unwrap().stored_entries(), 0);
    }
    let conserved = model.conservation_kernel().unwrap();
    assert_eq!(conserved, [integer_matrix(&[[1], [1], [1]])]);
    let modes = model
        .elementary_flux_modes(&[ReactionDirection::ForwardOnly; 4], 20)
        .unwrap();
    assert_eq!(
        modes,
        [
            FluxMode(vec![(2, q(1, 1)), (3, q(1, 1))]),
            FluxMode(vec![(0, q(1, 1)), (1, q(3, 2)), (2, q(1, 2))])
        ],
    );
}

#[test]
fn reversible_signs_are_preserved_and_infeasible_orientations_are_removed() {
    let matrix = integer_matrix(&[[2, 3, 0]]);
    let model = Stoichiometry::from_matrix(matrix, SymbolicMatrixLimits::default()).unwrap();
    use ReactionDirection::{ForwardOnly, Reversible};
    assert_eq!(
        model
            .elementary_flux_modes(&[ForwardOnly, ForwardOnly, Reversible], 6)
            .unwrap(),
        [FluxMode(vec![(2, q(1, 1))]), FluxMode(vec![(2, q(-1, 1))]),]
    );
    let mixed = model
        .elementary_flux_modes(&[ForwardOnly, Reversible, Reversible], 6)
        .unwrap();
    assert_eq!(mixed.len(), 3);
    assert_eq!(
        mixed[2].terms().collect::<Vec<_>>(),
        [(0, &q(1, 1)), (1, &q(-2, 3))]
    );
    let reversible = model.elementary_flux_modes(&[Reversible; 3], 6).unwrap();
    assert_eq!(reversible.len(), 4);
    assert!(reversible.contains(&FluxMode(vec![(0, q(-1, 1)), (1, q(2, 3))])));
}

#[test]
fn crnt_cycle_preserves_input_order_and_conserves_one_total() {
    let network = ReactionNetwork::new([
        Reaction::parse("A -> B", Expr::integer(1)).unwrap(),
        Reaction::parse("B -> A", Expr::integer(1)).unwrap(),
        Reaction::parse("B -> C", Expr::integer(1)).unwrap(),
        Reaction::parse("C -> A", Expr::integer(1)).unwrap(),
    ])
    .unwrap();
    let model = Stoichiometry::from_network(&network, SymbolicMatrixLimits::default()).unwrap();
    assert_eq!(
        model.conservation_kernel().unwrap(),
        [integer_matrix(&[[1], [1], [1]])]
    );
    let modes = model
        .elementary_flux_modes(&[ReactionDirection::ForwardOnly; 4], 14)
        .unwrap();
    assert_eq!(
        modes,
        [
            FluxMode(vec![(0, q(1, 1)), (1, q(1, 1))]),
            FluxMode(vec![(0, q(1, 1)), (2, q(1, 1)), (3, q(1, 1))]),
        ]
    );
}

#[test]
fn rank_zero_still_has_unit_modes_but_no_reactions_means_no_modes() {
    let limits = SymbolicMatrixLimits::default();
    let unconstrained =
        Stoichiometry::from_matrix(SymbolicExprMatrix::zeros(0, 2).unwrap(), limits).unwrap();
    assert_eq!(
        unconstrained
            .elementary_flux_modes(&[ReactionDirection::ForwardOnly; 2], 2)
            .unwrap(),
        [FluxMode(vec![(0, q(1, 1))]), FluxMode(vec![(1, q(1, 1))]),]
    );
    let no_fluxes =
        Stoichiometry::from_matrix(SymbolicExprMatrix::zeros(3, 0).unwrap(), limits).unwrap();
    assert!(no_fluxes.elementary_flux_modes(&[], 0).unwrap().is_empty());
    assert_eq!(no_fluxes.conservation_kernel().unwrap().len(), 3);
}

#[test]
fn unsupported_domains_and_incomplete_searches_are_errors() {
    let limits = SymbolicMatrixLimits::default();
    let x = Expr::symbol("x");
    let conditionally_one = x.clone() * Expr::pow(x.clone(), -1).unwrap();
    for value in [x, conditionally_one] {
        let matrix = SymbolicExprMatrix::from_rows(vec![vec![value]]).unwrap();
        assert!(matches!(
            Stoichiometry::from_matrix(matrix, limits),
            Err(StoichiometryError::NonRationalMatrix)
        ));
    }
    let model = Stoichiometry::from_matrix(integer_matrix(&[[0, 1, -1]]), limits).unwrap();
    assert!(matches!(
        model.elementary_flux_modes(&[ReactionDirection::ForwardOnly; 3], 2),
        Err(StoichiometryError::SupportLimit { limit: 2 })
    ));
    assert!(matches!(
        model.elementary_flux_modes(&[], 10),
        Err(StoichiometryError::DirectionCount {
            expected: 3,
            actual: 0
        })
    ));
}

fn integer_matrix<const R: usize, const C: usize>(entries: &[[i32; C]; R]) -> SymbolicExprMatrix {
    SymbolicExprMatrix::from_rows(
        entries
            .iter()
            .map(|row| row.iter().copied().map(Expr::integer).collect())
            .collect(),
    )
    .unwrap()
}

fn q(numerator: i32, denominator: i32) -> BigRational {
    BigRational::new(numerator.into(), denominator.into())
}
