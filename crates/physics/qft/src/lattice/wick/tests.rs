use super::*;
use symrs_core::ExprView;

fn contains_head(expr: &Expr, head: &str) -> bool {
    expr.subexprs().any(|part| {
        matches!(part.view(), ExprView::Function { function, .. } if function.name() == head)
    })
}

fn fixed(flavor: &str, barred: bool, label: &str, spin: u32) -> WickField {
    WickField::new(
        flavor,
        label,
        WickIndex::Fixed(spin),
        WickIndex::Fixed(0),
        barred,
        label,
    )
    .unwrap()
}

fn monomial(fields: Vec<WickField>, tensors: Vec<WickTensor>) -> WickMonomial {
    WickMonomial::new(Expr::integer(1), fields, tensors).unwrap()
}

fn operator(terms: Vec<WickMonomial>) -> WickOperator {
    WickOperator::new(terms).unwrap()
}

fn contract(sink: &WickOperator, source: Option<&WickOperator>) -> WickResult {
    wick_contract(sink, source, false, WickLimits::default()).unwrap()
}

// Independent first-field recursion: bringing the partner next to it costs j-1 swaps.
// This does not put all quarks first or use propagator graph information.
fn exterior_expectation(word: &[(bool, usize)], matrix: &[[i64; 4]; 4]) -> i64 {
    let Some((&(first_bar, i), _)) = word.split_first() else {
        return 1;
    };
    word.iter()
        .enumerate()
        .skip(1)
        .filter(|(_, (bar, _))| *bar != first_bar)
        .map(|(j, &(_, k))| {
            let remaining = word
                .iter()
                .enumerate()
                .filter(|(p, _)| *p != 0 && *p != j)
                .map(|(_, f)| *f)
                .collect::<Vec<_>>();
            let (orientation, value) = if first_bar {
                (-1, matrix[k][i])
            } else {
                (1, matrix[i][k])
            };
            orientation
                * if j % 2 == 0 { -1 } else { 1 }
                * value
                * exterior_expectation(&remaining, matrix)
        })
        .sum()
}

#[test]
fn signed_permutations_agree_with_exterior_expectation_for_every_interleaving() {
    let matrix = [[2, -1, 0, 3], [3, 5, 1, 2], [4, -3, 2, 9], [1, 3, 6, 8]];
    let mut cases = 0;
    for mask in 0u32..256 {
        if mask.count_ones() != 4 {
            continue;
        }
        let mut next = [0; 2];
        let word = (0..8)
            .map(|p| {
                let bar = mask & (1 << p) != 0;
                let i = &mut next[usize::from(bar)];
                let field = (bar, *i);
                *i += 1;
                field
            })
            .collect::<Vec<_>>();
        let fields = word
            .iter()
            .map(|&(bar, i)| fixed("u", bar, &i.to_string(), i as u32))
            .collect();
        let result = contract(&operator(vec![monomial(fields, vec![])]), None);
        assert_eq!(result.pairings(), 24);
        let evaluated = Expr::add(result.terms().iter().map(|term| {
            let product = term
                .edges()
                .map(|(q, bar, _)| {
                    matrix[q.label().parse::<usize>().unwrap()]
                        [bar.label().parse::<usize>().unwrap()]
                })
                .product::<i64>();
            Expr::mul([term.coefficient().clone(), Expr::integer(product)])
        }));
        assert_eq!(
            evaluated,
            Expr::integer(exterior_expectation(&word, &matrix)),
            "mask {mask:08b}"
        );
        cases += 1;
    }
    assert_eq!(cases, 70);
}

#[test]
fn isospin_is_post_pairing_and_can_consolidate_coefficients() {
    let u = fixed("u", false, "x", 0);
    let dbar = fixed("d", true, "y", 0);
    let unmatched = operator(vec![monomial(vec![u.clone(), dbar.clone()], vec![])]);
    assert_eq!(
        wick_contract(&unmatched, None, true, WickLimits::default())
            .unwrap()
            .pairings(),
        0
    );
    let paired = operator(vec![
        monomial(vec![u, fixed("u", true, "y", 0)], vec![]),
        monomial(vec![fixed("d", false, "x", 0), dbar], vec![]),
    ]);
    assert_eq!(contract(&paired, None).terms().len(), 2);
    let merged = wick_contract(&paired, None, true, WickLimits::default()).unwrap();
    assert_eq!(merged.pairings(), 2);
    assert_eq!(merged.terms().len(), 1);
    assert_eq!(merged.terms()[0].coefficient(), &Expr::integer(2));
    assert_eq!(
        merged.terms()[0].edges().next().unwrap().2,
        &PropagatorFlavor::Light
    );
}

#[test]
fn four_bilinear_graphs_have_expected_counts_without_assigning_graph_signs() {
    let meson_pair = operator(vec![monomial(
        ["a", "b"]
            .into_iter()
            .flat_map(|id| [fixed("u", false, id, 0), fixed("u", true, id, 0)])
            .collect(),
        vec![],
    )]);
    let result = contract(&meson_pair, Some(&meson_pair));
    assert_eq!(result.pairings(), 24);
    for (topology, count, sign) in [
        (Topology::Direct, 1, 1),
        (Topology::Crossed, 1, 1),
        (Topology::Box, 2, -1),
        (Topology::Rectangle, 4, -1),
        (Topology::Vacuum, 1, 1),
    ] {
        let terms = result
            .terms()
            .iter()
            .filter(|term| term.topology() == topology)
            .collect::<Vec<_>>();
        assert_eq!(terms.len(), count, "{topology:?}");
        assert!(
            terms
                .iter()
                .all(|term| term.coefficient() == &Expr::integer(sign))
        );
    }
}

fn baryon(
    flavors: [&str; 3],
    site: &str,
    barred: bool,
    names: [&str; 3],
    reverse_epsilon: bool,
) -> WickMonomial {
    let [a, b, c] = names.map(WickIndex::dummy);
    let fields = flavors
        .into_iter()
        .zip([a.clone(), b.clone(), c.clone()])
        .enumerate()
        .map(|(spin, (flavor, color))| {
            WickField::new(
                flavor,
                site,
                WickIndex::Fixed(spin as u32),
                color,
                barred,
                "baryon",
            )
            .unwrap()
        })
        .collect();
    let epsilon = WickTensor::Epsilon(if reverse_epsilon {
        [b, a, c]
    } else {
        [a, b, c]
    });
    let spin_factor =
        WickTensor::SpinMatrix("Cgamma5".into(), [WickIndex::Fixed(0), WickIndex::Fixed(1)]);
    monomial(fields, vec![epsilon, spin_factor])
}

#[test]
fn baryon_words_preserve_spin_and_color_and_canonicalize_epsilon_parity() {
    for (flavors, count) in [(["u", "d", "u"], 2), (["u", "u", "u"], 6)] {
        let a = baryon(flavors, "x", false, ["a", "b", "c"], false);
        let b = baryon(flavors, "x", false, ["z", "m", "e"], true);
        let source = operator(vec![baryon(flavors, "y", true, ["a", "b", "c"], false)]);
        let expected = contract(&operator(vec![a.clone()]), Some(&source));
        assert_eq!(expected.pairings(), count);
        assert_eq!(expected.terms().len(), count);
        assert!(expected.terms().iter().all(WickTerm::connected));
        let one = expected.terms()[0].as_expr();
        for head in ["WickSum", "WickEpsilon", "WickColorDummy", "WickSpinMatrix"] {
            assert!(contains_head(&one, head), "missing {head} in {one}");
        }
        assert!(one.contains_symbol(&symrs_core::Symbol::new("Cgamma5")));
        let cancelled = contract(&operator(vec![a, b]), Some(&source));
        assert_eq!(cancelled.pairings(), 2 * count);
        assert!(cancelled.terms().is_empty());
    }
}

#[test]
fn equal_spin_delta_permutations_accumulate_instead_of_cancelling() {
    let triple = |site, barred| {
        let colors = ["a", "b", "c"].map(WickIndex::dummy);
        let fields = colors
            .clone()
            .into_iter()
            .map(|color| {
                WickField::new("u", site, WickIndex::Fixed(0), color, barred, "delta").unwrap()
            })
            .collect();
        operator(vec![monomial(fields, vec![WickTensor::Epsilon(colors)])])
    };
    let result = contract(&triple("x", false), Some(&triple("y", true)));
    // The source is not reversed: (-1)^3 from bringing qqq q̄q̄q̄ into
    // adjacent pairs. Each permutation sign is compensated by color epsilon.
    assert_eq!(result.pairings(), 6);
    assert_eq!(result.terms().len(), 1);
    assert_eq!(result.terms()[0].coefficient(), &Expr::integer(-6));
}

#[test]
fn charged_pion_and_vector_current_emerge_with_exact_symbolic_weights() {
    let current = |q, bar, site, gamma: &str| {
        WickMonomial::new(
            Expr::symbol(gamma),
            vec![
                WickField::new(
                    q,
                    site,
                    WickIndex::dummy("s"),
                    WickIndex::dummy("a"),
                    false,
                    "meson",
                )
                .unwrap(),
                WickField::new(
                    bar,
                    site,
                    WickIndex::dummy("t"),
                    WickIndex::dummy("b"),
                    true,
                    "meson",
                )
                .unwrap(),
            ],
            vec![
                WickTensor::Delta(
                    IndexSpace::Color,
                    [WickIndex::dummy("a"), WickIndex::dummy("b")],
                ),
                WickTensor::SpinMatrix(
                    gamma.into(),
                    [WickIndex::dummy("t"), WickIndex::dummy("s")],
                ),
            ],
        )
        .unwrap()
    };
    let sink = operator(vec![
        current("u", "d", "x", "gamma5"),
        current("u", "d", "x", "gamma1"),
    ]);
    let source = operator(vec![current("d", "u", "y", "gamma5")]);
    let result = contract(&sink, Some(&source));
    assert_eq!(result.pairings(), 2);
    assert_eq!(result.terms().len(), 2);
    assert!(result.terms().iter().all(WickTerm::connected));
    assert!(contains_head(&result.as_expr(), "WickColorDelta"));
}

#[test]
fn fixed_tensors_and_odd_dummy_automorphism_are_exact() {
    let f = WickIndex::Fixed;
    let scalar = |tensor| contract(&operator(vec![monomial(vec![], vec![tensor])]), None);
    assert_eq!(
        scalar(WickTensor::Delta(IndexSpace::Spin, [f(6), f(6)])).as_expr(),
        Expr::integer(1)
    );
    assert!(
        scalar(WickTensor::Delta(IndexSpace::Spin, [f(6), f(7)]))
            .as_expr()
            .is_zero()
    );
    assert_eq!(
        scalar(WickTensor::Epsilon([f(1), f(0), f(2)])).as_expr(),
        Expr::integer(-1)
    );
    assert!(
        scalar(WickTensor::Epsilon([
            WickIndex::dummy("a"),
            WickIndex::dummy("b"),
            WickIndex::dummy("c")
        ]))
        .as_expr()
        .is_zero()
    );
    assert_eq!(
        WickMonomial::new(
            Expr::integer(1),
            vec![],
            vec![WickTensor::Epsilon([f(0), f(1), f(3)])]
        )
        .unwrap_err(),
        WickError::EpsilonComponent(3)
    );
}

#[test]
fn bounds_stop_combinatorial_products_before_enumeration() {
    let fields = (0..10)
        .flat_map(|i| [fixed("u", false, "x", i), fixed("u", true, "y", i)])
        .collect();
    let op = operator(vec![monomial(fields, vec![])]);
    assert_eq!(
        wick_contract(&op, None, false, WickLimits::default()).unwrap_err(),
        WickError::PairingLimit(MAX_PAIRINGS)
    );
    let alpha = (0..10)
        .map(|i| {
            let d = WickIndex::dummy(format!("d{i}"));
            WickTensor::Delta(IndexSpace::Spin, [d.clone(), d])
        })
        .collect();
    let op = operator(vec![monomial(vec![], alpha)]);
    assert_eq!(
        wick_contract(&op, None, false, WickLimits::default()).unwrap_err(),
        WickError::CanonicalLimit
    );
}
