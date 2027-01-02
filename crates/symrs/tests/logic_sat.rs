use std::collections::{BTreeMap, BTreeSet};

use symrs::math::logic::*;

#[test]
fn evaluation_handles_constants_and_partial_assignments() {
    let a = var("a");
    let b = var("b");
    let empty = BTreeMap::new();
    assert_eq!(a.eval(&empty), None);
    assert_eq!(BoolExpr::And(vec![]).eval(&empty), Some(true));
    assert_eq!(BoolExpr::Or(vec![]).eval(&empty), Some(false));
    assert_eq!(BoolExpr::Xor(vec![]).eval(&empty), Some(false));
    let partial = BTreeMap::from([("a".to_owned(), false)]);
    assert_eq!(
        BoolExpr::and([a.clone(), b.clone()]).eval(&partial),
        Some(false)
    );
    assert_eq!(BoolExpr::or([a.clone(), b.clone()]).eval(&partial), None);
    assert_eq!(
        BoolExpr::implies(a.clone(), b.clone()).eval(&partial),
        Some(true)
    );
    assert_eq!(
        BoolExpr::equivalent(a, b).free_vars(),
        BTreeSet::from(["a".to_owned(), "b".to_owned()])
    );
}

#[test]
fn nnf_cnf_and_dnf_preserve_connectives_and_have_the_expected_shape() {
    let (a, b, c) = (var("a"), var("b"), var("c"));
    let left = !BoolExpr::and([a.clone(), b.clone()]);
    let right = BoolExpr::or([!a.clone(), !b.clone()]);
    assert!(is_equivalent(&left, &right));
    assert_eq!(left.to_nnf(), right);

    let formula = !BoolExpr::equivalent(
        BoolExpr::implies(a.clone(), b.clone()),
        BoolExpr::xor([a, b, c, BoolExpr::True]),
    );
    let nnf = formula.to_nnf();
    let cnf = formula.to_cnf();
    let dnf = formula.to_dnf();
    assert!(is_nnf(&nnf));
    two_level_cost(&cnf, false);
    two_level_cost(&dnf, true);
    for row in 0..8 {
        let model = assignment(&["a", "b", "c"], row);
        for converted in [&nnf, &cnf, &dnf] {
            assert_eq!(converted.eval(&model), formula.eval(&model));
        }
    }
    assert!(is_tautology(&BoolExpr::implies(left, right)));
}

#[test]
fn tseitin_cnf_extends_exactly_the_models_of_the_source_formula() {
    let (a, b, c) = (var("a"), var("b"), var("c"));
    let formula = BoolExpr::equivalent(
        BoolExpr::xor([a.clone(), b.clone(), c]),
        BoolExpr::implies(a, b),
    );
    let cnf = formula.to_tseitin_cnf();
    let original_ids: Vec<_> = cnf.original_variables().collect();
    assert_eq!(
        original_ids
            .iter()
            .map(|(name, _)| *name)
            .collect::<Vec<_>>(),
        ["a", "b", "c"]
    );
    assert_eq!(cnf.variable_id("not in formula"), None);
    for row in 0..8 {
        let model = assignment(&["a", "b", "c"], row);
        let mut extensions = 0;
        for candidate in 0usize..1 << cnf.variable_count() {
            let truth = |id| candidate & (1usize << (id - 1)) != 0;
            if original_ids
                .iter()
                .all(|(name, id)| truth(*id) == model[*name])
                && cnf.clauses().iter().all(|clause| {
                    clause
                        .iter()
                        .any(|&lit| truth(lit.unsigned_abs()) == (lit > 0))
                })
            {
                extensions += 1;
            }
        }
        assert_eq!(extensions, usize::from(formula.eval(&model).unwrap()));
    }

    let parity = BoolExpr::xor((0..100).map(|i| BoolExpr::var(format!("x{i}"))));
    let cnf = parity.to_tseitin_cnf();
    assert_eq!(cnf.original_variables().len(), 100);
    assert!(cnf.variable_count() <= 200);
    assert!(cnf.clauses().len() <= 500);
}

#[test]
fn dpll_solves_3_sat_and_query_relations() {
    let (a, b, c) = (var("a"), var("b"), var("c"));
    let formula = BoolExpr::and([
        BoolExpr::or([a.clone(), b.clone(), c.clone()]),
        BoolExpr::or([!a.clone(), b.clone(), c.clone()]),
        BoolExpr::or([a.clone(), !b.clone(), c.clone()]),
        BoolExpr::or([a.clone(), b.clone(), !c.clone()]),
    ]);
    let model = satisfiable(&formula).unwrap();
    assert_eq!(formula.eval(&model), Some(true));
    assert!(entails(&formula, &BoolExpr::or([a.clone(), b.clone()])));
    assert!(!entails(&formula, &a));

    let impossible = BoolExpr::and((0..8).map(|row| {
        BoolExpr::or(
            [a.clone(), b.clone(), c.clone()]
                .into_iter()
                .enumerate()
                .map(|(i, v)| if row & (1 << i) == 0 { v } else { !v }),
        )
    }));
    assert!(is_contradiction(&impossible));
    assert!(is_tautology(&!impossible));
    assert!(!is_equivalent(&formula, &a));
}

#[test]
fn pigeonhole_instances_exercise_multi_decision_conflicts() {
    assert!(is_contradiction(&pigeonhole(5, 4)));
    let exact = pigeonhole(4, 4);
    let model = satisfiable(&exact).unwrap();
    assert_eq!(model.len(), 16);
    assert_eq!(model.values().filter(|&&value| value).count(), 4);
    assert_eq!(exact.eval(&model), Some(true));
}

#[test]
fn model_enumeration_is_complete_unique_projected_and_limit_aware() {
    let formula = BoolExpr::or([var("a"), var("b")]);
    let models = all_models(&formula, 99);
    let expected: BTreeSet<_> = (1..=3).map(|row| assignment(&["a", "b"], row)).collect();
    assert_eq!(models.len(), 3);
    assert_eq!(models.iter().cloned().collect::<BTreeSet<_>>(), expected);
    assert_eq!(models, all_models(&formula, 99));
    assert_eq!(all_models(&formula, 2).len(), 2);
    assert!(all_models(&formula, 0).is_empty());
    assert!(all_models(&BoolExpr::False, 99).is_empty());
    assert_eq!(all_models(&BoolExpr::True, 99), [BTreeMap::new()]);

    let spare = var("spare");
    let syntactic_tautology = BoolExpr::Or(vec![spare.clone(), !spare]);
    let models = all_models(&syntactic_tautology, 99);
    assert_eq!(
        models.into_iter().collect::<BTreeSet<_>>(),
        BTreeSet::from([assignment(&["spare"], 0), assignment(&["spare"], 1),])
    );
}

#[test]
fn sat_matches_brute_force_for_mixed_small_clause_sets() {
    let names = ["a", "b", "c", "d", "e"];
    let mut state = 0x92e4_43f3_u64;
    for _ in 0..60 {
        let mut rand = |n: u64| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 32) % n
        };
        let formula = BoolExpr::And(
            (0..11)
                .map(|_| {
                    BoolExpr::Or(
                        (0..1 + rand(4))
                            .map(|_| {
                                let v = var(names[rand(5) as usize]);
                                if rand(2) == 0 { v } else { !v }
                            })
                            .collect(),
                    )
                })
                .collect(),
        );
        let active = formula.free_vars();
        let active: Vec<_> = active.iter().map(String::as_str).collect();
        let reference: BTreeSet<_> = (0..1 << active.len())
            .map(|row| assignment(&active, row))
            .filter(|model| formula.eval(model) == Some(true))
            .collect();
        assert_eq!(satisfiable(&formula).is_some(), !reference.is_empty());
        let models = all_models(&formula, 100);
        assert_eq!(models.len(), reference.len());
        assert_eq!(models.into_iter().collect::<BTreeSet<_>>(), reference);
    }
}

#[test]
fn quine_mccluskey_and_petrick_cover_dont_cares_and_nonessential_primes() {
    let vars = ["a", "b", "c"];
    let on = [0, 1, 2, 5, 6, 7];
    let cyclic = sop_form(&vars, &on, &[]).unwrap();
    assert_eq!(two_level_cost(&cyclic, true), (3, 6));
    for row in 0..8 {
        assert_eq!(
            cyclic.eval(&assignment(&vars, row)),
            Some(on.contains(&row))
        );
    }
    assert_eq!(sop_form(&vars, &[3, 7], &[1, 5]), Some(var("c")));
    assert_eq!(pos_form(&vars, &[3, 7], &[1, 5]), Some(var("c")));
    let a = var("a");
    let b = var("b");
    let absorb = BoolExpr::or([
        BoolExpr::and([a.clone(), b.clone()]),
        BoolExpr::and([a.clone(), !b]),
    ]);
    assert_eq!(simplify_logic(&absorb), a);
}

#[test]
fn both_minimized_forms_match_the_small_complete_cover_oracle() {
    let vars = ["a", "b", "c"];
    for table in 0usize..=255 {
        let on: Vec<_> = (0..8).filter(|row| (table >> row) & 1 == 1).collect();
        let sop = sop_form(&vars, &on, &[]).unwrap();
        let pos = pos_form(&vars, &on, &[]).unwrap();
        for row in 0..8 {
            let model = assignment(&vars, row);
            let truth = Some((table >> row) & 1 == 1);
            assert_eq!(sop.eval(&model), truth, "SOP table {table}, row {row}");
            assert_eq!(pos.eval(&model), truth, "POS table {table}, row {row}");
        }
        assert_eq!(
            two_level_cost(&sop, true),
            cube_cover_cost(table),
            "SOP table {table}"
        );
        assert_eq!(
            two_level_cost(&pos, false),
            cube_cover_cost(255 ^ table),
            "POS table {table}"
        );
    }
}

#[test]
fn minimization_caps_fall_back_without_expanding_sparse_tables() {
    let names: Vec<_> = (0..usize::BITS).map(|i| format!("x{i}")).collect();
    let vars: Vec<_> = names.iter().map(String::as_str).collect();
    let on = [0, usize::MAX - 1, usize::MAX];
    let sop = sop_form(&vars, &on, &[]).unwrap();
    let pos = pos_form(&vars, &on, &[]).unwrap();
    assert_eq!(simplify_logic(&sop), sop);
    assert!(two_level_cost(&pos, false).0 < vars.len() * on.len());
    for row in [0, 1, 2, 10, usize::MAX, usize::MAX - 1, usize::MAX - 2] {
        let model = assignment(&vars, row);
        assert_eq!(sop.eval(&model), Some(on.contains(&row)));
        assert_eq!(pos.eval(&model), Some(on.contains(&row)));
    }
    assert_eq!(sop_form(&["a"], &[2], &[]), None);
    assert_eq!(sop_form(&["a"], &[1], &[1]), None);
    assert_eq!(pos_form(&["a", "a"], &[1], &[]), None);
}

fn var(name: &str) -> BoolExpr {
    BoolExpr::var(name)
}

fn assignment(vars: &[&str], row: usize) -> BTreeMap<String, bool> {
    vars.iter()
        .rev()
        .enumerate()
        .map(|(i, &v)| (v.to_owned(), (row >> i) & 1 == 1))
        .collect()
}

fn is_nnf(expr: &BoolExpr) -> bool {
    match expr {
        BoolExpr::And(terms) | BoolExpr::Or(terms) => terms.iter().all(is_nnf),
        BoolExpr::True | BoolExpr::False | BoolExpr::Var(_) => true,
        BoolExpr::Not(inner) => matches!(inner.as_ref(), BoolExpr::Var(_)),
        _ => false,
    }
}

fn pigeonhole(pigeons: usize, holes: usize) -> BoolExpr {
    let in_hole = |p, h| BoolExpr::var(format!("p{p}h{h}"));
    let placement = (0..pigeons).map(|p| BoolExpr::or((0..holes).map(|h| in_hole(p, h))));
    let exclusion = (0..holes).flat_map(|h| {
        (0..pigeons).flat_map(move |p| {
            ((p + 1)..pigeons).map(move |q| BoolExpr::or([!in_hole(p, h), !in_hole(q, h)]))
        })
    });
    BoolExpr::and(placement.chain(exclusion))
}

fn two_level_cost(expr: &BoolExpr, sop: bool) -> (usize, usize) {
    fn literals(term: &BoolExpr, sop: bool) -> usize {
        let atoms = match (term, sop) {
            (BoolExpr::And(atoms), true) | (BoolExpr::Or(atoms), false) => atoms.as_slice(),
            _ => std::slice::from_ref(term),
        };
        for atom in atoms {
            assert!(
                matches!(atom, BoolExpr::Var(_))
                    || matches!(atom, BoolExpr::Not(inner) if matches!(inner.as_ref(), BoolExpr::Var(_))),
                "{atom:?} is not a literal in {term:?}",
            );
        }
        atoms.len()
    }

    match (expr, sop) {
        (BoolExpr::True | BoolExpr::False, _) => (0, 0),
        (BoolExpr::Or(terms), true) | (BoolExpr::And(terms), false) => (
            terms.len(),
            terms.iter().map(|term| literals(term, sop)).sum(),
        ),
        _ => (1, literals(expr, sop)),
    }
}

fn cube_cover_cost(table: usize) -> (usize, usize) {
    if table == 0 || table == 255 {
        return (0, 0);
    }
    let mut cubes = Vec::new();
    for care in 0usize..8 {
        for target in 0..8 {
            if target & !care != 0 {
                continue;
            }
            let coverage = (0..8)
                .filter(|row| row & care == target)
                .map(|row| 1 << row)
                .sum::<usize>();
            if coverage & !table == 0 {
                cubes.push((coverage, care.count_ones() as usize));
            }
        }
    }
    let mut best = [(usize::MAX, usize::MAX); 256];
    best[0] = (0, 0);
    for covered in 0..table {
        let (terms, literals) = best[covered];
        if terms != usize::MAX {
            for &(mask, count) in &cubes {
                let next = covered | mask;
                best[next] = best[next].min((terms + 1, literals + count));
            }
        }
    }
    best[table]
}
