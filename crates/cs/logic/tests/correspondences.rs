//! Black-box checks across independently implemented decision procedures.

use num_rational::BigRational;
use num_traits::{One, Zero};
use std::collections::BTreeMap;
use symrs_algebra::Polynomial;
use symrs_core::{int, sym};
use symrs_logic::{
    LogicLimits,
    automata::{Dfa, Regex, WeightedAutomaton},
    lambda_calc::{StlcContext, StlcTerm, StlcType, check_stlc},
    qe::{AcfFormula, LinearTerm, PresburgerFormula, decide_acf, decide_presburger},
    sequent::{ModalFormula, Sequent, SequentLogic, prove, verify_proof},
};

#[test]
fn the_base_domain_changes_the_linear_projection() {
    let l = LogicLimits::default();
    let z = PresburgerFormula::exists(
        "x",
        PresburgerFormula::eq(&LinearTerm::new(0, [("x", 2)]), &LinearTerm::constant(1)),
    );
    assert!(!decide_presburger(&z, &l).unwrap());
    let p = Polynomial::from_expr(&(int(2) * sym("x") - int(1))).unwrap();
    let c = AcfFormula::exists("x", AcfFormula::Eq(p));
    assert!(decide_acf(&c, &l).unwrap());
}

fn characteristic_series(dfa: &Dfa, alphabet: &[char], limits: &LogicLimits) -> WeightedAutomaton {
    let n = dfa.state_count();
    let mut alpha = vec![BigRational::zero(); n];
    alpha[dfa.start_state()] = BigRational::one();
    let beta = (0..n)
        .map(|s| {
            if dfa.is_accepting(s).unwrap() {
                BigRational::one()
            } else {
                BigRational::zero()
            }
        })
        .collect();
    let mut transitions = BTreeMap::new();
    for &ch in alphabet {
        let mut matrix = vec![vec![BigRational::zero(); n]; n];
        for (s, row) in matrix.iter_mut().enumerate() {
            row[dfa.transition(s, ch).unwrap()] = BigRational::one();
        }
        transitions.insert(ch, matrix);
    }
    WeightedAutomaton::new(alpha, transitions, beta, limits).unwrap()
}

#[test]
fn derivative_bisimulation_and_hankel_reduction_find_the_same_shortest_word() {
    let l = LogicLimits::default();
    let alphabet = ['a', 'b'];
    let ab = Regex::concat(&[Regex::literal('a'), Regex::literal('b')], &l).unwrap();
    let finite = Regex::union(&[Regex::epsilon(), ab.clone()], &l).unwrap();
    let periodic = ab.star(&l).unwrap();
    let witness = periodic
        .counterexample_on(&finite, &alphabet, &l)
        .unwrap()
        .unwrap();
    assert_eq!(witness, "abab");
    let machine =
        |r: &Regex| characteristic_series(&r.to_dfa_on(&alphabet, &l).unwrap(), &alphabet, &l);
    let series = machine(&periodic);
    let reduced = series.minimize(&l).unwrap();
    // The dead derivative is a zero row; the two live derivatives give
    // the identity Hankel minor on prefixes (ε,a) and suffixes (ε,b).
    assert_eq!(reduced.dimension(), 2);
    assert!(reduced.equivalent(&series, &l).unwrap());
    let other = machine(&finite);
    let word = reduced.distinguishing_word(&other, &l).unwrap().unwrap();
    assert_eq!(word.iter().collect::<String>(), witness);
    assert_eq!(reduced.word_weight(&word, &l).unwrap(), BigRational::one());
    assert_eq!(other.word_weight(&word, &l).unwrap(), BigRational::zero());
}

fn proposition(ty: &StlcType) -> ModalFormula {
    use ModalFormula as F;
    match ty {
        StlcType::Atom(a) => F::atom(a),
        StlcType::Arrow(l, r) => F::Imp(Box::new(proposition(l)), Box::new(proposition(r))),
        StlcType::Product(l, r) => F::And(Box::new(proposition(l)), Box::new(proposition(r))),
        StlcType::Sum(l, r) => F::Or(Box::new(proposition(l)), Box::new(proposition(r))),
    }
}

#[test]
fn distribution_has_both_a_natural_deduction_term_and_a_gentzen_proof() {
    use StlcTerm as E;
    use StlcType as T;
    let l = LogicLimits::default();
    let a = T::Atom("A".into());
    let b = T::Atom("B".into());
    let c = T::Atom("C".into());
    let product = |p, q| T::Product(Box::new(p), Box::new(q));
    let sum = |p, q| T::Sum(Box::new(p), Box::new(q));
    let source = product(a.clone(), sum(b.clone(), c.clone()));
    let ab = product(a.clone(), b);
    let ac = product(a, c);
    let goal = T::Arrow(
        Box::new(source.clone()),
        Box::new(sum(ab.clone(), ac.clone())),
    );
    let arg = || Box::new(E::Var("h".into()));
    let pair = |name: &str| {
        Box::new(E::Pair(
            Box::new(E::First(arg())),
            Box::new(E::Var(name.into())),
        ))
    };
    let term = E::Lambda {
        parameter: "h".into(),
        parameter_type: source,
        body: Box::new(E::Case {
            scrutinee: Box::new(E::Second(arg())),
            left_name: "b".into(),
            left_branch: Box::new(E::InLeft {
                value: pair("b"),
                right_type: ac,
            }),
            right_name: "c".into(),
            right_branch: Box::new(E::InRight {
                left_type: ab,
                value: pair("c"),
            }),
        }),
    };
    check_stlc(&term, &StlcContext::default(), &goal, &l).unwrap();
    let sequent = Sequent::goal(proposition(&goal));
    let proof = prove(&sequent, SequentLogic::Intuitionistic, &l)
        .unwrap()
        .unwrap();
    assert!(verify_proof(&sequent, &proof, SequentLogic::Intuitionistic, &l).unwrap());
}

#[test]
fn group_completion_derives_right_inverse_from_left_axioms() {
    use symrs_logic::rewriting::{
        CompletionOutcome, Confluence, ReductionOrder, Term, check_confluence, complete, normalize,
    };
    let l = LogicLimits {
        max_steps: 20_000_000,
        ..LogicLimits::default()
    };
    let unit = || Term::App("e".into(), vec![]);
    let inv = |a: Term| Term::App("inv".into(), vec![a]);
    let mul = |a: Term, b: Term| Term::App("mul".into(), vec![a, b]);
    let (x, y, z) = (
        Term::Var("x".into()),
        Term::Var("y".into()),
        Term::Var("z".into()),
    );
    let axioms = [
        (mul(unit(), x.clone()), x.clone()),
        (mul(inv(x.clone()), x.clone()), unit()),
        (
            mul(mul(x.clone(), y.clone()), z.clone()),
            mul(x.clone(), mul(y, z)),
        ),
    ];
    let order = ReductionOrder::lpo(&["inv", "mul", "e"], &l).unwrap();
    let CompletionOutcome::Convergent(rules) = complete(&axioms, &order, &l).unwrap() else {
        panic!("expected completion of group axioms");
    };
    assert!(matches!(
        check_confluence(&rules, &order, &l).unwrap(),
        Confluence::Confluent
    ));
    assert_eq!(
        normalize(&mul(x.clone(), inv(x)), &rules, &l).unwrap(),
        unit()
    );
}

#[test]
fn unary_minimal_dimension_matches_exact_hankel_minors() {
    let l = LogicLimits::default();
    let rat = |x: i64| BigRational::from_integer(x.into());
    let row = |a, b, c| vec![rat(a), rat(b), rat(c)];
    let mut ranks = [false; 4];
    // For a dimension-three unary series, Cayley–Hamilton spans all rows
    // and columns by powers 0,1,2. Thus the leading 3×3 Hankel block has
    // the full rank even for singular transitions or a noncyclic initial row.
    for mask in 0u8..64 {
        let bit = |k: u8| i64::from((mask >> k) & 1);
        let machine = WeightedAutomaton::new(
            row(bit(0), bit(1), 0),
            BTreeMap::from([(
                'a',
                vec![row(0, bit(2), 0), row(0, -1, bit(3)), row(bit(4), 0, 1)],
            )]),
            row(0, bit(5), 1),
            &l,
        )
        .unwrap();
        let s: Vec<_> = (0..5)
            .map(|n| machine.word_weight(&vec!['a'; n], &l).unwrap().to_integer())
            .collect();
        let minor =
            |i: usize, j: usize, k: usize, m: usize| &s[i + k] * &s[j + m] - &s[i + m] * &s[j + k];
        let determinant =
            &s[0] * minor(1, 2, 1, 2) - &s[1] * minor(1, 2, 0, 2) + &s[2] * minor(1, 2, 0, 1);
        let pairs = [(0, 1), (0, 2), (1, 2)];
        let rank = if !determinant.is_zero() {
            3
        } else if pairs
            .iter()
            .any(|&(i, j)| pairs.iter().any(|&(k, m)| !minor(i, j, k, m).is_zero()))
        {
            2
        } else {
            usize::from(s.iter().any(|v| !v.is_zero()))
        };
        ranks[rank] = true;
        let reduced = machine.minimize(&l).unwrap();
        assert_eq!(reduced.dimension(), rank, "mask {mask}");
        assert!(reduced.equivalent(&machine, &l).unwrap());
    }
    assert_eq!(ranks, [true; 4]);
}
