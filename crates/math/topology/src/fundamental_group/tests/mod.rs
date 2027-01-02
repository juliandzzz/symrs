use crate::complex::{CellularChains, CwComplex, OrientedEdge, SimplicialComplex};

use super::*;

fn letter(generator: usize) -> GroupLetter {
    GroupLetter {
        generator,
        inverse: false,
    }
}

fn edge(edge: usize, reversed: bool) -> OrientedEdge {
    OrientedEdge { edge, reversed }
}

#[test]
fn cw_torus_preserves_noncommutative_attaching_word_and_ignores_higher_cells() {
    let chains = CellularChains::new(
        vec![1, 2, 1, 1],
        vec![
            matrix(1, 2, |_, _| BigInt::zero()).unwrap(),
            matrix(2, 1, |_, _| BigInt::zero()).unwrap(),
            matrix(1, 1, |_, _| BigInt::zero()).unwrap(),
        ],
    )
    .unwrap();
    assert_eq!(
        cw_fundamental_group(&CwComplex::new(chains.clone())).unwrap_err(),
        TopologyError::MissingAttachingData,
    );
    let torus = CwComplex::with_attaching_words(
        chains,
        vec![[0, 0]; 2],
        vec![vec![
            edge(0, false),
            edge(1, false),
            edge(0, true),
            edge(1, true),
        ]],
    )
    .unwrap();
    let group = cw_fundamental_group(&torus).unwrap();
    let a = letter(0);
    let b = letter(1);
    assert_eq!(group.generator_count(), 2);
    assert_eq!(group.relators(), &[vec![a, b, a.inverted(), b.inverted()]]);
    let abelian = group.abelianization().unwrap();
    assert_eq!(abelian.betti(), 2);
    assert!(abelian.torsion().is_empty());
}

#[test]
fn cw_projective_plane_has_relation_a_squared_and_abelian_torsion() {
    let chains = CellularChains::new(
        vec![1, 1, 1],
        vec![
            matrix(1, 1, |_, _| BigInt::zero()).unwrap(),
            matrix(1, 1, |_, _| BigInt::from(2)).unwrap(),
        ],
    )
    .unwrap();
    let projective_plane = CwComplex::with_attaching_words(
        chains,
        vec![[0, 0]],
        vec![vec![edge(0, false), edge(0, false)]],
    )
    .unwrap();
    let group = cw_fundamental_group(&projective_plane).unwrap();
    assert_eq!(group.generator_count(), 1);
    assert_eq!(group.relators(), &[vec![letter(0); 2]]);
    let abelian = group.abelianization().unwrap();
    assert_eq!(abelian.betti(), 0);
    assert_eq!(abelian.torsion(), &[BigInt::from(2)]);
}

#[test]
fn simplicial_surface_abelianizations_agree_with_first_homology() {
    use crate::homology::integer_homology;

    for complex in [
        SimplicialComplex::torus().unwrap(),
        SimplicialComplex::real_projective_plane().unwrap(),
        SimplicialComplex::klein_bottle().unwrap(),
    ] {
        let chains = complex.cellular_chains().unwrap();
        let presentation = simplicial_fundamental_group(&complex).unwrap();
        let homology = integer_homology(&chains, 1).unwrap();
        assert_eq!(presentation.abelianization().unwrap(), homology);
        assert_eq!(
            presentation.tietze_simplify().abelianization().unwrap(),
            homology
        );
    }
}

#[test]
fn simplicial_circle_and_filled_triangle_differ_by_one_relator() {
    let circle = SimplicialComplex::new([vec![11, 23], vec![11, 57], vec![23, 57]]).unwrap();
    let disk = SimplicialComplex::new([vec![11, 23, 57]]).unwrap();
    let disconnected = SimplicialComplex::new([vec![11], vec![23]]).unwrap();
    let group = simplicial_fundamental_group(&circle).unwrap();
    assert_eq!(group.generator_count(), 1);
    assert!(group.relators().is_empty());
    let group = simplicial_fundamental_group(&disk).unwrap();
    assert_eq!(group.relators(), &[vec![letter(0)]]);
    assert_eq!(group.tietze_simplify().generator_count(), 0);
    assert_eq!(
        simplicial_fundamental_group(&disconnected).unwrap_err(),
        TopologyError::Disconnected
    );
}

#[test]
fn simplicial_triangle_relator_tracks_three_oriented_non_tree_edges_in_order() {
    let complex =
        SimplicialComplex::new([vec![0, 1], vec![0, 2], vec![0, 3], vec![1, 2, 3]]).unwrap();
    let group = simplicial_fundamental_group(&complex).unwrap();
    assert_eq!(group.generator_count(), 3);
    assert_eq!(
        group.relators(),
        &[vec![letter(2), letter(1).inverted(), letter(0)]]
    );
}

#[test]
fn explicit_van_kampen_images_keep_word_order_and_validate_targets() {
    let left = GroupPresentation::new(1, vec![]).unwrap();
    let right = GroupPresentation::new(1, vec![]).unwrap();
    let a = letter(0);
    let b = letter(1);
    let group = van_kampen(&left, &right, &[vec![a; 2]], &[vec![a; 3]]).unwrap();
    assert_eq!(
        group.relators(),
        &[vec![a, a, b.inverted(), b.inverted(), b.inverted()]]
    );
    let abelian = group.abelianization().unwrap();
    assert_eq!(abelian.betti(), 1);
    assert!(abelian.torsion().is_empty());
    assert_eq!(
        van_kampen(&left, &right, &[], &[vec![]]).unwrap_err(),
        TopologyError::InvalidGroupHomomorphism
    );
    assert_eq!(
        van_kampen(&left, &right, &[vec![b]], &[vec![a]]).unwrap_err(),
        TopologyError::InvalidGroupHomomorphism
    );
}

#[test]
fn simplicial_van_kampen_glues_a_disk_to_the_correct_cycle() {
    let common = SimplicialComplex::new([vec![10, 13], vec![10, 15], vec![13, 15]]).unwrap();
    let disk = SimplicialComplex::new([vec![10, 13, 15]]).unwrap();
    let graph = SimplicialComplex::new([
        vec![1, 10],
        vec![1, 13],
        vec![10, 13],
        vec![10, 15],
        vec![13, 15],
    ])
    .unwrap();
    let group = simplicial_van_kampen(&disk, &graph, &common).unwrap();
    // The chosen common tree includes edge (10, 13), unlike the graph's own ordered tree.
    assert_eq!(
        group.relators(),
        &[vec![letter(0)], vec![letter(0), letter(2).inverted()]]
    );
    let simplified = group.tietze_simplify();
    assert_eq!(simplified.generator_count(), 1);
    assert!(simplified.relators().is_empty());
    assert_eq!(
        simplicial_van_kampen(&disk, &graph, &disk).unwrap_err(),
        TopologyError::InvalidGroupHomomorphism
    );
}

#[test]
fn simplicial_van_kampen_adds_a_bridge_for_each_extra_overlap_component() {
    let left = SimplicialComplex::new([vec![0, 1], vec![1, 2]]).unwrap();
    let right = SimplicialComplex::new([vec![2, 3], vec![3, 0]]).unwrap();
    let common = SimplicialComplex::new([vec![0], vec![2]]).unwrap();
    let group = simplicial_van_kampen(&left, &right, &common).unwrap();
    assert_eq!(group.generator_count(), 1);
    assert!(group.relators().is_empty());

    // Equal labels do not identify the edge if only its vertices belong to the overlap.
    let edge = SimplicialComplex::new([vec![0, 2]]).unwrap();
    let group = simplicial_van_kampen(&edge, &edge, &common).unwrap();
    assert_eq!(group.generator_count(), 1);
    assert!(group.relators().is_empty());
}

#[test]
fn simplicial_van_kampen_conjugates_nonbase_component_loop_images() {
    let common = SimplicialComplex::new([vec![0], vec![1, 2], vec![2, 3], vec![1, 3]]).unwrap();
    let side = SimplicialComplex::new([vec![0, 1], vec![1, 2], vec![2, 3], vec![1, 3]]).unwrap();
    let group = simplicial_van_kampen(&side, &side, &common).unwrap();
    assert_eq!(group.generator_count(), 3);
    assert_eq!(
        group.relators(),
        &[vec![
            letter(0),
            letter(2),
            letter(1).inverted(),
            letter(2).inverted()
        ]]
    );
    assert_eq!(group.tietze_simplify().generator_count(), 2);
}

#[test]
fn tietze_substitution_handles_both_signs_without_commuting_letters() {
    let x = letter(0);
    let a = letter(1);
    let b = letter(2);
    let reduced = |letter| {
        GroupPresentation::new(3, vec![vec![a, letter, b], vec![x, x]])
            .unwrap()
            .tietze_simplify()
    };
    let positive = reduced(x);
    let negative = reduced(x.inverted());
    assert_eq!(positive.generator_count(), 2);
    assert_eq!(negative.generator_count(), 2);
    let (a, b) = (letter(0), letter(1));
    assert_eq!(
        positive.relators(),
        &[vec![a.inverted(), b.inverted(), a.inverted(), b.inverted()]]
    );
    assert_eq!(negative.relators(), &[vec![b, a, b, a]]);
}

#[test]
fn abelianization_returns_smith_invariant_factors_not_raw_exponent_sums() {
    let group =
        GroupPresentation::new(3, vec![vec![letter(0); 4], vec![letter(1).inverted(); 6]]).unwrap();
    let abelian = group.abelianization().unwrap();
    assert_eq!(abelian.betti(), 1);
    assert_eq!(abelian.torsion(), &[BigInt::from(2), BigInt::from(12)]);
}

#[test]
fn cw_point_needs_no_attaching_data() {
    let point = CwComplex::new(CellularChains::new(vec![1], vec![]).unwrap());
    assert_eq!(cw_fundamental_group(&point).unwrap().generator_count(), 0);
}

#[test]
fn rejects_invalid_letters_before_reduction_and_drops_trivial_relators() {
    let a = letter(0);
    let b = letter(1);
    assert_eq!(
        GroupPresentation::new(1, vec![vec![b, b.inverted()]]).unwrap_err(),
        TopologyError::InvalidGroupWord
    );
    let group =
        GroupPresentation::new(2, vec![vec![a, a.inverted()], vec![a, b, a.inverted()]]).unwrap();
    assert_eq!(group.relators(), &[vec![b]]);
}

#[test]
fn bounded_coset_enumeration_distinguishes_group_order_from_abelianization() {
    let (a, b) = (letter(0), letter(1));
    let s3 = GroupPresentation::new(2, vec![vec![a, a], vec![b, b, b], vec![a, b, a, b]]).unwrap();
    assert_eq!(s3.abelianization().unwrap().torsion(), &[2.into()]);
    assert_eq!(s3.order(GroupOrderLimits::default()).unwrap(), Some(6));

    let q8 = GroupPresentation::new(
        2,
        vec![
            vec![a, a, a, a],
            vec![a, a, b.inverted(), b.inverted()],
            vec![b, a, b.inverted(), a],
        ],
    )
    .unwrap();
    assert_eq!(q8.order(GroupOrderLimits::default()).unwrap(), Some(8));
}

#[test]
fn an_unclosed_coset_table_does_not_claim_a_finite_order() {
    let limits = GroupOrderLimits::default().with_max_cosets(12);
    let free = GroupPresentation::new(1, vec![]).unwrap();
    assert_eq!(free.order(limits).unwrap(), None);
    let cyclic = GroupPresentation::new(1, vec![vec![letter(0); 13]]).unwrap();
    assert_eq!(cyclic.order(limits).unwrap(), None);
    assert_eq!(cyclic.order(GroupOrderLimits::default()).unwrap(), Some(13));
    assert_eq!(
        cyclic
            .order(GroupOrderLimits::default().with_max_steps(1))
            .unwrap(),
        None
    );
    let trivial = GroupPresentation::new(0, vec![]).unwrap();
    assert_eq!(trivial.order(limits).unwrap(), Some(1));
}

#[test]
fn cancelled_enumeration_is_not_budget_exhaustion() {
    let cyclic = GroupPresentation::new(1, vec![vec![letter(0); 13]]).unwrap();
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    let result =
        symrs_core::with_cancellation(&token, || cyclic.order(GroupOrderLimits::unbounded()));
    assert!(matches!(result, Err(TopologyError::Cancelled(_))));
}
