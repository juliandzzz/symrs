use super::{LogicError, LogicLimits, Regex, RegexKind};

#[test]
fn boolean_normal_forms_flatten_deduplicate_and_reduce_identities() {
    let limits = LogicLimits::default();
    let a = Regex::literal('a');
    let b = Regex::literal('β');
    let empty = Regex::union(&[], &limits).unwrap();
    let all = Regex::intersection(&[], &limits).unwrap();
    let epsilon = Regex::concat(&[], &limits).unwrap();
    assert!(matches!(empty.kind(), RegexKind::Empty));
    assert!(matches!(all.kind(), RegexKind::Universal));
    assert!(matches!(epsilon.kind(), RegexKind::Epsilon));

    let ab = Regex::union(&[a.clone(), b.clone()], &limits).unwrap();
    let ba = Regex::union(&[b.clone(), a.clone()], &limits).unwrap();
    let union = Regex::union(&[ab.clone(), ba, a.clone(), empty.clone()], &limits).unwrap();
    let RegexKind::Union(mut operands) = union.kind() else {
        panic!("expected a union")
    };
    assert_eq!(operands.len(), 2);
    assert!(operands.all(|operand| matches!(operand.kind(), RegexKind::Char(_))));
    assert_eq!(ab.counterexample(&union, &limits).unwrap(), None);

    let ab = Regex::intersection(&[a.clone(), b.clone()], &limits).unwrap();
    let ba = Regex::intersection(&[b, a.clone()], &limits).unwrap();
    let inter = Regex::intersection(&[ab, ba, a.clone(), all], &limits).unwrap();
    let RegexKind::Inter(mut operands) = inter.kind() else {
        panic!("expected an intersection")
    };
    assert_eq!(operands.len(), 2);
    assert!(operands.all(|operand| matches!(operand.kind(), RegexKind::Char(_))));
    assert_eq!(inter.counterexample(&empty, &limits).unwrap(), None);
    let cat = Regex::concat(&[epsilon, a], &limits).unwrap();
    assert!(matches!(cat.kind(), RegexKind::Char('a')));
}

#[test]
fn derivative_preserves_a_structurally_inspectable_suffix() {
    let limits = LogicLimits::default();
    let a = Regex::literal('a');
    let b = Regex::literal('β');
    let ab = Regex::concat(&[a, b], &limits).unwrap();
    assert!(!ab.nullable());
    let residual = ab.derivative('a', &limits).unwrap();
    assert!(matches!(residual.kind(), RegexKind::Char('β')));
    assert!(residual.derivative('β', &limits).unwrap().nullable());
    assert!(!residual.derivative('a', &limits).unwrap().nullable());
}

#[test]
fn symbolic_full_alphabet_includes_all_unmentioned_scalars() {
    let limits = LogicLimits::default();
    let nul = Regex::literal('\0');
    let one = Regex::literal('\u{1}');
    let excluded = Regex::union(&[nul, one, Regex::literal('é')], &limits).unwrap();
    let not_excluded = excluded.complement(&limits).unwrap();
    let dfa = not_excluded.to_dfa(&limits).unwrap();
    assert_eq!(
        dfa.alphabet_representatives(),
        &['\0', '\u{1}', '\u{2}', 'é']
    );
    assert_eq!(dfa.other_char_representative(), Some('\u{2}'));
    assert_eq!(dfa.is_accepting(dfa.start_state()), Some(true));
    assert_eq!(dfa.is_accepting(dfa.state_count()), None);
    assert_eq!(dfa.transition(dfa.state_count(), 'é'), None);
    let representative = dfa.transition(dfa.start_state(), '\u{2}');
    assert_eq!(dfa.transition(dfa.start_state(), char::MAX), representative);
    assert_eq!(dfa.transition(dfa.start_state(), '😀'), representative);
    assert!(dfa.is_match("😀", &limits).unwrap());
    assert!(!dfa.is_match("é", &limits).unwrap());
    assert!(dfa.is_match("\0é", &limits).unwrap());
    assert_eq!(
        not_excluded
            .counterexample(&Regex::universal(), &limits)
            .unwrap(),
        Some("\0".into())
    );
    let not_epsilon = Regex::epsilon().complement(&limits).unwrap();
    assert_eq!(
        not_epsilon
            .counterexample(&Regex::empty(), &limits)
            .unwrap(),
        Some("\0".into())
    );
}

#[test]
fn explicit_alphabet_restricts_complements_and_may_omit_literals() {
    let limits = LogicLimits::default();
    let literal = Regex::literal('z');
    let rejected = literal.to_dfa_on(&['a'], &limits).unwrap();
    let not_literal = literal.complement(&limits).unwrap();
    let dfa = not_literal.to_dfa_on(&['β', 'a', 'β'], &limits).unwrap();
    assert_eq!(dfa.alphabet_representatives(), &['a', 'β']);
    assert_eq!(dfa.other_char_representative(), None);
    assert_eq!(dfa.transition(dfa.start_state(), 'z'), None);
    assert!(dfa.is_match("", &limits).unwrap());
    assert!(dfa.is_match("βaβ", &limits).unwrap());
    assert!(!dfa.is_match("😀", &limits).unwrap());
    assert!(!rejected.is_match("a", &limits).unwrap());
    assert_eq!(
        literal
            .counterexample_on(&Regex::empty(), &['a'], &limits)
            .unwrap(),
        None
    );
    assert_eq!(
        literal.counterexample(&Regex::empty(), &limits).unwrap(),
        Some("z".into())
    );
    assert_eq!(
        not_literal
            .counterexample_on(&Regex::universal(), &[], &limits)
            .unwrap(),
        None
    );
    assert_eq!(
        not_literal
            .counterexample_on(&Regex::empty(), &[], &limits)
            .unwrap(),
        Some(String::new())
    );
    let epsilon = Regex::epsilon().to_dfa_on(&[], &limits).unwrap();
    assert_eq!(epsilon.state_count(), 1);
    assert!(epsilon.is_match("", &limits).unwrap());
    assert!(!epsilon.is_match("a", &limits).unwrap());
}

#[test]
fn witnesses_minimize_scalar_length_then_lexicographic_order() {
    let limits = LogicLimits::default();
    let a = Regex::literal('a');
    let emoji = Regex::literal('😀');
    let aa = Regex::concat(&[a.clone(), a.clone()], &limits).unwrap();
    assert_eq!(
        aa.counterexample(&emoji, &limits).unwrap(),
        Some("😀".into())
    );

    let a_emoji = Regex::concat(&[a.clone(), emoji], &limits).unwrap();
    let a_e = Regex::concat(&[a, Regex::literal('é')], &limits).unwrap();
    let difference = a_emoji
        .counterexample_on(&a_e, &['😀', 'é', 'a', 'a'], &limits)
        .unwrap();
    assert_eq!(difference.as_deref(), Some("aé"));
}

#[test]
fn product_search_closes_under_nested_stars_and_boolean_operators() {
    let limits = LogicLimits::default();
    let a = Regex::literal('a');
    let b = Regex::literal('b');
    let a_or_eps = Regex::union(&[a.clone(), Regex::epsilon()], &limits).unwrap();
    let b_or_eps = Regex::union(&[b.clone(), Regex::epsilon()], &limits).unwrap();
    let product = Regex::concat(&[a_or_eps, b_or_eps], &limits).unwrap();
    let expanded = product.star(&limits).unwrap().star(&limits).unwrap();
    let simple = Regex::union(&[a.clone(), b.clone()], &limits)
        .unwrap()
        .star(&limits)
        .unwrap();
    assert_eq!(expanded.counterexample(&simple, &limits).unwrap(), None);
    let not_a = a.complement(&limits).unwrap();
    let not_b = b.complement(&limits).unwrap();
    let conjunction_of_complements = Regex::intersection(&[not_a, not_b], &limits).unwrap();
    let complement_of_union = Regex::union(&[a, b], &limits)
        .unwrap()
        .complement(&limits)
        .unwrap();
    assert_eq!(
        conjunction_of_complements
            .counterexample(&complement_of_union, &limits)
            .unwrap(),
        None
    );
}

#[test]
fn limits_fail_closed_in_construction_and_search() {
    let limits = LogicLimits::default();
    let narrow = LogicLimits {
        max_depth: 1,
        ..limits
    };
    let tiny = LogicLimits {
        max_nodes: 1,
        ..limits
    };
    let exhausted = LogicLimits {
        max_steps: 0,
        ..limits
    };
    let a = Regex::literal('a');
    assert!(matches!(a.star(&narrow), Err(LogicError::LimitExceeded(_))));
    assert!(matches!(
        a.to_dfa_on(&['a', 'b'], &tiny),
        Err(LogicError::LimitExceeded(_))
    ));
    assert!(matches!(
        a.is_match("a", &exhausted),
        Err(LogicError::LimitExceeded(_))
    ));
    let letters = std::array::from_fn::<_, 12, _>(|_| a.clone());
    let long = Regex::concat(&letters, &limits).unwrap();
    let limited_search = LogicLimits {
        max_steps: 100,
        ..limits
    };
    assert!(matches!(
        long.counterexample_on(&Regex::empty(), &['a'], &limited_search),
        Err(LogicError::LimitExceeded(_))
    ));
    assert_eq!(
        long.counterexample(&Regex::empty(), &limits).unwrap(),
        Some("a".repeat(12))
    );
}

#[test]
fn iterative_derivatives_honor_configurable_syntax_depth() {
    let default = LogicLimits::default();
    let deeper = LogicLimits {
        max_depth: 200,
        ..default
    };
    let mut regex = Regex::literal('a');
    for _ in 0..150 {
        regex = regex.star(&deeper).unwrap();
    }
    assert!(matches!(
        regex.derivative('b', &default),
        Err(LogicError::LimitExceeded(_))
    ));
    assert!(matches!(
        regex.derivative('b', &deeper).unwrap().kind(),
        RegexKind::Empty
    ));
}

#[test]
fn finite_denotational_oracle_agrees_with_derivatives_and_dfas() {
    use Ast::*;
    let limits = LogicLimits::default();
    let left = Cat(
        Box::new(Or(Box::new(Eps), Box::new(Ch('é')))),
        Box::new(Not(Box::new(Ch('a')))),
    );
    let right = Star(Box::new(Or(
        Box::new(Ch('a')),
        Box::new(Cat(Box::new(Ch('é')), Box::new(Ch('a')))),
    )));
    let cases = [
        And(Box::new(left.clone()), Box::new(right.clone())),
        Or(Box::new(left), Box::new(Not(Box::new(right)))),
        Cat(
            Box::new(Star(Box::new(Not(Box::new(Ch('é')))))),
            Box::new(Or(Box::new(Ch('a')), Box::new(Empty))),
        ),
    ];
    let alphabet = ['a', 'é', '😀'];
    let mut level = vec![String::new()];
    let mut words = Vec::new();
    for _ in 0..=4 {
        words.extend(level.iter().cloned());
        level = level
            .iter()
            .flat_map(|prefix| alphabet.map(|ch| format!("{prefix}{ch}")))
            .collect();
    }
    for ast in cases {
        let regex = ast.build(&limits);
        let full = regex.to_dfa(&limits).unwrap();
        let restricted = regex.to_dfa_on(&alphabet, &limits).unwrap();
        for word in &words {
            let chars = word.chars().collect::<Vec<_>>();
            let expected = ast.accepts(&chars);
            assert_eq!(regex.is_match(word, &limits).unwrap(), expected, "{word:?}");
            assert_eq!(full.is_match(word, &limits).unwrap(), expected, "{word:?}");
            assert_eq!(
                restricted.is_match(word, &limits).unwrap(),
                expected,
                "{word:?}"
            );
        }
    }
}

#[derive(Clone)]
enum Ast {
    Empty,
    Eps,
    Ch(char),
    Or(Box<Self>, Box<Self>),
    And(Box<Self>, Box<Self>),
    Cat(Box<Self>, Box<Self>),
    Star(Box<Self>),
    Not(Box<Self>),
}

impl Ast {
    fn build(&self, limits: &LogicLimits) -> Regex {
        match self {
            Self::Empty => Regex::empty(),
            Self::Eps => Regex::epsilon(),
            Self::Ch(ch) => Regex::literal(*ch),
            Self::Or(lhs, rhs) => {
                Regex::union(&[lhs.build(limits), rhs.build(limits)], limits).unwrap()
            }
            Self::And(lhs, rhs) => {
                Regex::intersection(&[lhs.build(limits), rhs.build(limits)], limits).unwrap()
            }
            Self::Cat(lhs, rhs) => {
                Regex::concat(&[lhs.build(limits), rhs.build(limits)], limits).unwrap()
            }
            Self::Star(body) => body.build(limits).star(limits).unwrap(),
            Self::Not(body) => body.build(limits).complement(limits).unwrap(),
        }
    }

    fn accepts(&self, word: &[char]) -> bool {
        match self {
            Self::Empty => false,
            Self::Eps => word.is_empty(),
            Self::Ch(ch) => word == [*ch],
            Self::Or(lhs, rhs) => lhs.accepts(word) || rhs.accepts(word),
            Self::And(lhs, rhs) => lhs.accepts(word) && rhs.accepts(word),
            Self::Cat(lhs, rhs) => {
                (0..=word.len()).any(|i| lhs.accepts(&word[..i]) && rhs.accepts(&word[i..]))
            }
            Self::Star(body) => {
                word.is_empty()
                    || (1..=word.len())
                        .any(|i| body.accepts(&word[..i]) && self.accepts(&word[i..]))
            }
            Self::Not(body) => !body.accepts(word),
        }
    }
}
