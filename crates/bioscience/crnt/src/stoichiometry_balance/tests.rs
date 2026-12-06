use symrs::Expr;
use symrs_algebra::linear::normal_forms::NormalFormLimits;

use super::*;
use crate::network::{Reaction, ReactionNetwork};

#[test]
fn pyrite_roasting_is_balanced_by_its_primitive_generator() {
    let balance = balanced(&["FeS2", "O2"], &["Fe2O3", "SO2"]);
    assert_eq!(balance.reactants(), ints([4, 11]));
    assert_eq!(balance.products(), ints([2, 8]));
}

#[test]
fn matrix_keeps_charge_and_electron_columns_independent_of_atom_counts() {
    let matrix = composition(&["Fe^3+", "e-"], &["Fe^2+"]);
    assert_eq!(matrix.elements(), ["Fe"]);
    assert_eq!(matrix.matrix().as_slice(), ints([-1, 0, 1, -3, 1, 2]));
    let balance = balanced(&["Fe^3+", "e^-"], &["Fe^2+"]);
    assert_eq!(balance.reactants(), ints([1, 1]));
    assert_eq!(balance.products(), ints([1]));
    assert_eq!(
        balance_equation(&["Fe^3+"], &["Fe^2+"]).unwrap(),
        BalanceOutcome::Infeasible
    );
}

#[test]
fn nested_groups_expand_and_symbols_need_not_be_periodic_table_elements() {
    let formula: MolecularFormula = "Qwerty2{[Ab(OH)2]3}4^-".parse().unwrap();
    let named_counts: Vec<_> = formula
        .elements()
        .iter()
        .map(|(name, count)| (name.as_str(), count.clone()))
        .collect();
    assert_eq!(
        named_counts,
        [
            ("Ab", 12.into()),
            ("H", 24.into()),
            ("O", 24.into()),
            ("Qwerty", 2.into())
        ]
    );
    assert_eq!(formula.charge(), &(-1).into());
    let ammonium: MolecularFormula = "NH4+".parse().unwrap();
    assert_eq!(ammonium.elements()["H"], 4.into());
    assert_eq!(ammonium.charge(), &1.into());
}

#[test]
fn parser_and_lattice_preserve_counts_beyond_machine_integer_range() {
    let large: StoichiometricInteger = "10000000000000000000001".parse().unwrap();
    let balance = balanced(&["A10000000000000000000001"], &["A"]);
    assert_eq!(balance.reactants(), ints([1]));
    assert_eq!(balance.products(), [large]);
}

#[test]
fn smith_basis_spans_the_integer_lattice_not_an_index_two_sublattice() {
    let matrix = composition(&["H2"], &["H", "H"]);
    let basis = matrix.integer_nullspace_basis().unwrap();
    assert_eq!(basis.len(), 2);
    for vector in &basis {
        assert_eq!(&vector[0] * 2, &vector[1] + &vector[2]);
    }
    // The full kernel has free integer coordinates (x0, x1), since x2=2*x0-x1.
    // Clearing denominators independently in a rational basis can miss x=(1,1,1).
    let determinant = &basis[0][0] * &basis[1][1] - &basis[0][1] * &basis[1][0];
    assert_eq!(determinant.abs(), 1.into());
}

#[test]
fn multidimensional_balance_improves_the_scaled_lp_point_to_the_integer_minimum() {
    let balance = balanced(&["A2", "A3"], &["A4"]);
    assert_eq!(balance.reactants(), ints([1, 2]));
    assert_eq!(balance.products(), ints([2]));
    assert_eq!(
        balance_equation(&["H", "H"], &["O", "O"]).unwrap(),
        BalanceOutcome::Infeasible
    );
    let limits = StoichiometryBalanceLimits::default()
        .with_integer_search_limits(IntegerSearchLimits::default().with_max_nodes(1));
    assert!(matches!(
        balance_equation_with_limits(&["A2", "A3"], &["A4"], limits),
        Err(CrntError::StoichiometryBalanceLimit {
            resource: "integer search nodes",
            limit: 1
        })
    ));
}

#[test]
fn malformed_formulae_and_invalid_equation_sides_are_rejected() {
    for input in [
        "", "oh", "(H", "Ca[]", "H0", "Na^0+", "SO4^2", "O2++", "  H", "H2é", "e+",
    ] {
        assert!(
            matches!(
                input.parse::<MolecularFormula>(),
                Err(CrntError::InvalidMolecularFormula { .. })
            ),
            "{input:?}"
        );
    }
    assert!(matches!(
        "H(OH]".parse::<MolecularFormula>(),
        Err(CrntError::InvalidMolecularFormula { offset: 4, .. })
    ));
    assert!(matches!(
        balance_equation(&[], &["O2"]),
        Err(CrntError::InvalidStoichiometryBalance { .. })
    ));
}

#[test]
fn parser_and_smith_resource_limits_are_not_infeasibility() {
    let limits = FormulaLimits::default().with_max_bytes(1);
    assert!(matches!(
        MolecularFormula::parse_with_limits("H2", limits),
        Err(CrntError::StoichiometryBalanceLimit {
            resource: "formula bytes",
            limit: 1
        })
    ));
    let limits = FormulaLimits::default().with_max_nesting(1);
    assert!(matches!(
        MolecularFormula::parse_with_limits("[(H)]", limits),
        Err(CrntError::StoichiometryBalanceLimit {
            resource: "formula group depth",
            limit: 1
        })
    ));
    let matrix = composition(&["H2"], &["H", "H"]);
    assert!(matches!(
        matrix.integer_nullspace_basis_with_limits(
            NormalFormLimits::default().with_max_matrix_entries(6)
        ),
        Err(CrntError::StoichiometryBalanceLimit {
            resource: "Smith matrix entries",
            limit: 6
        })
    ));
}

#[test]
fn pathway_optimizes_integer_uses_and_respects_the_cap() {
    let network = network(&["3 A -> 3 B", "A -> B"]);
    let target = ints([-2, 2]);
    let PathwayOutcome::Minimum(path) = minimum_net_pathway(&network, &target).unwrap() else {
        panic!("expected a minimum net pathway");
    };
    assert_eq!(path.reaction_uses(), ints([0, 2]));
    assert_eq!(path.total_uses(), &2.into());
    let limits = PathwayLimits::default().with_max_reaction_uses(Some(1));
    assert_eq!(
        minimum_net_pathway_with_limits(&network, &target, limits).unwrap(),
        PathwayOutcome::InfeasibleWithinLimit {
            max_reaction_uses: 1
        }
    );
    let limits = limits.with_max_reaction_uses(Some(2));
    assert_eq!(
        minimum_net_pathway_with_limits(&network, &target, limits).unwrap(),
        PathwayOutcome::Minimum(path)
    );
}

#[test]
fn pathway_distinguishes_global_integer_and_rational_infeasibility_from_resource_exhaustion() {
    let network = network(&["3 A -> 3 B"]);
    let integer_impossible = ints([-2, 2]);
    assert_eq!(
        minimum_net_pathway(&network, &integer_impossible).unwrap(),
        PathwayOutcome::Infeasible
    );
    let tiny_search = PathwayLimits::default()
        .with_integer_search_limits(IntegerSearchLimits::default().with_max_nodes(1));
    assert!(matches!(
        minimum_net_pathway_with_limits(&network, &integer_impossible, tiny_search),
        Err(CrntError::StoichiometryBalanceLimit {
            resource: "integer search nodes",
            limit: 1
        })
    ));
    let zero_cap = PathwayLimits::default().with_max_reaction_uses(Some(0));
    assert_eq!(
        minimum_net_pathway_with_limits(&network, &ints([1, -1]), zero_cap).unwrap(),
        PathwayOutcome::Infeasible
    );
    assert!(matches!(
        minimum_net_pathway(&network, &ints([0])),
        Err(CrntError::InvalidStoichiometryBalance { .. })
    ));
}

#[test]
fn pathway_is_a_net_relation_and_does_not_require_catalyst_inventory() {
    let network = network(&["A + C -> B + C"]);
    let PathwayOutcome::Minimum(path) = minimum_net_pathway(&network, &ints([-1, 1, 0])).unwrap()
    else {
        panic!("expected a minimum net pathway");
    };
    assert_eq!(path.reaction_uses(), ints([1]));
    let zero_cap = PathwayLimits::default().with_max_reaction_uses(Some(0));
    let PathwayOutcome::Minimum(empty) =
        minimum_net_pathway_with_limits(&network, &ints([0, 0, 0]), zero_cap).unwrap()
    else {
        panic!("the empty pathway attains zero net change");
    };
    assert_eq!(empty.reaction_uses(), ints([0]));
    assert!(empty.total_uses().is_zero());
}

fn ints<const N: usize>(values: [i64; N]) -> [StoichiometricInteger; N] {
    values.map(StoichiometricInteger::from)
}

fn balanced(reactants: &[&str], products: &[&str]) -> BalancedEquation {
    let BalanceOutcome::Balanced(equation) = balance_equation(reactants, products).unwrap() else {
        panic!("expected an exactly balanced equation");
    };
    equation
}

fn composition(reactants: &[&str], products: &[&str]) -> CompositionMatrix {
    let parse_side = |side: &[&str]| {
        side.iter()
            .map(|formula| formula.parse().unwrap())
            .collect::<Vec<_>>()
    };
    CompositionMatrix::new(&parse_side(reactants), &parse_side(products)).unwrap()
}

fn network(reactions: &[&str]) -> ReactionNetwork {
    ReactionNetwork::new(
        reactions
            .iter()
            .map(|source| Reaction::parse(source, Expr::integer(1)).unwrap()),
    )
    .unwrap()
}
