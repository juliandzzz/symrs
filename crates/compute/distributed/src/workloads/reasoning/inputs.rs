//! Typed wire representations for the native reasoning inputs.

use num_traits::Zero;
use symrs_core::WorkGuard;
use symrs_logic::qe::{LinearTerm, PresburgerAtom, PresburgerFormula};
use symrs_logic::sequent::{ModalFormula, Sequent, SequentLogic};
use symrs_tcs::spectral_graph::WeightedGraph;
use symrs_verify::smt::{RelationOp, SmtFormula};

use super::{get_usize, invalid_wire, put_usize, read_frame, write_frame};
use crate::Result;
use crate::wire::codecs::{
    MAX_VALUE_ITEMS, bigint_codec, bigrational_codec, item_budget, polynomial_codec, symbol_codec,
};
use crate::wire::{Codec, WireError, WireReader, WireWriter};

pub(super) const SMT_FORMULA: Codec<SmtFormula> = Codec::new(encode_smt, decode_smt);
pub(super) const PRESBURGER_FORMULA: Codec<PresburgerFormula> =
    Codec::new(encode_presburger, decode_presburger);
pub(super) const SEQUENT: Codec<(Sequent, SequentLogic)> =
    Codec::new(encode_sequent, decode_sequent);
pub(super) const GRAPH: Codec<WeightedGraph> = Codec::new(encode_graph, decode_graph);

const SMT_FORMULA_KIND: u16 = 0x720;
const PRESBURGER_FORMULA_KIND: u16 = 0x721;
const SEQUENT_KIND: u16 = 0x722;
const GRAPH_KIND: u16 = 0x723;

// Bound recursive wire traversal independently of the caller’s solver limits.
const MAX_SYNTAX_DEPTH: usize = 256;

fn encode_smt(value: &SmtFormula) -> Result<Vec<u8>> {
    write_frame(SMT_FORMULA_KIND, |wire| {
        put_smt(wire, value, 0, &mut item_budget())
    })
}

fn decode_smt(bytes: &[u8]) -> Result<SmtFormula> {
    read_frame(SMT_FORMULA_KIND, bytes, |wire| {
        get_smt(wire, 0, &mut item_budget())
    })
}

fn put_smt(
    wire: &mut WireWriter,
    formula: &SmtFormula,
    depth: usize,
    budget: &mut WorkGuard,
) -> Result<()> {
    use SmtFormula::*;
    enter_node(budget, depth)?;
    let tag = match formula {
        True => 0,
        False => 1,
        Prop(_) => 2,
        Atom(..) => 3,
        And(_) => 4,
        Or(_) => 5,
        Not(_) => 6,
        Implies(..) => 7,
        Iff(..) => 8,
    };
    wire.put_u8(tag)?;
    match formula {
        True | False => {}
        Prop(name) => wire.put_bytes(name.as_bytes())?,
        Atom(polynomial, relation) => {
            wire.put_u8(relation_tag(*relation))?;
            wire.put_bytes(&polynomial_codec().encode(polynomial)?)?;
        }
        And(children) | Or(children) => {
            put_list(wire, children, |wire, child| {
                put_smt(wire, child, depth + 1, budget)
            })?;
        }
        Not(child) => put_smt(wire, child, depth + 1, budget)?,
        Implies(left, right) | Iff(left, right) => {
            put_smt(wire, left, depth + 1, budget)?;
            put_smt(wire, right, depth + 1, budget)?;
        }
    }
    Ok(())
}

fn get_smt(wire: &mut WireReader<'_>, depth: usize, budget: &mut WorkGuard) -> Result<SmtFormula> {
    use SmtFormula::*;
    enter_node(budget, depth)?;
    let tag = wire.get_u8()?;
    Ok(match tag {
        0 => True,
        1 => False,
        2 => Prop(get_name(wire)?),
        3 => {
            let relation = get_relation(wire)?;
            Atom(polynomial_codec().decode(wire.get_bytes()?)?, relation)
        }
        4 | 5 => {
            let children = get_list(wire, |wire| get_smt(wire, depth + 1, budget))?;
            if tag == 4 {
                And(children)
            } else {
                Or(children)
            }
        }
        6 => Not(Box::new(get_smt(wire, depth + 1, budget)?)),
        7 | 8 => {
            let left = Box::new(get_smt(wire, depth + 1, budget)?);
            let right = Box::new(get_smt(wire, depth + 1, budget)?);
            if tag == 7 {
                Implies(left, right)
            } else {
                Iff(left, right)
            }
        }
        _ => return Err(invalid_wire("SMT formula variant")),
    })
}

fn relation_tag(relation: RelationOp) -> u8 {
    match relation {
        RelationOp::Eq => 0,
        RelationOp::Ne => 1,
        RelationOp::Lt => 2,
        RelationOp::Le => 3,
        RelationOp::Gt => 4,
        RelationOp::Ge => 5,
    }
}

fn get_relation(wire: &mut WireReader<'_>) -> Result<RelationOp> {
    Ok(match wire.get_u8()? {
        0 => RelationOp::Eq,
        1 => RelationOp::Ne,
        2 => RelationOp::Lt,
        3 => RelationOp::Le,
        4 => RelationOp::Gt,
        5 => RelationOp::Ge,
        _ => return Err(invalid_wire("SMT relation")),
    })
}

fn encode_presburger(value: &PresburgerFormula) -> Result<Vec<u8>> {
    write_frame(PRESBURGER_FORMULA_KIND, |wire| {
        put_presburger(wire, value, 0, &mut item_budget())
    })
}

fn decode_presburger(bytes: &[u8]) -> Result<PresburgerFormula> {
    read_frame(PRESBURGER_FORMULA_KIND, bytes, |wire| {
        get_presburger(wire, 0, &mut item_budget())
    })
}

fn put_presburger(
    wire: &mut WireWriter,
    formula: &PresburgerFormula,
    depth: usize,
    budget: &mut WorkGuard,
) -> Result<()> {
    use PresburgerFormula::*;
    enter_node(budget, depth)?;
    let tag = match formula {
        True => 0,
        False => 1,
        Atom(_) => 2,
        Not(_) => 3,
        And(_) => 4,
        Or(_) => 5,
        Implies(..) => 6,
        Exists(..) => 7,
        ForAll(..) => 8,
    };
    wire.put_u8(tag)?;
    match formula {
        True | False => {}
        Atom(atom) => put_presburger_atom(wire, atom)?,
        Not(child) => put_presburger(wire, child, depth + 1, budget)?,
        And(children) | Or(children) => {
            put_list(wire, children, |wire, child| {
                put_presburger(wire, child, depth + 1, budget)
            })?;
        }
        Implies(left, right) => {
            put_presburger(wire, left, depth + 1, budget)?;
            put_presburger(wire, right, depth + 1, budget)?;
        }
        Exists(variable, child) | ForAll(variable, child) => {
            wire.put_bytes(&symbol_codec().encode(variable)?)?;
            put_presburger(wire, child, depth + 1, budget)?;
        }
    }
    Ok(())
}

fn get_presburger(
    wire: &mut WireReader<'_>,
    depth: usize,
    budget: &mut WorkGuard,
) -> Result<PresburgerFormula> {
    use PresburgerFormula::*;
    enter_node(budget, depth)?;
    let tag = wire.get_u8()?;
    Ok(match tag {
        0 => True,
        1 => False,
        2 => Atom(get_presburger_atom(wire)?),
        3 => Not(Box::new(get_presburger(wire, depth + 1, budget)?)),
        4 | 5 => {
            let children = get_list(wire, |wire| get_presburger(wire, depth + 1, budget))?;
            if tag == 4 {
                And(children)
            } else {
                Or(children)
            }
        }
        6 => Implies(
            Box::new(get_presburger(wire, depth + 1, budget)?),
            Box::new(get_presburger(wire, depth + 1, budget)?),
        ),
        7 | 8 => {
            let variable = symbol_codec().decode(wire.get_bytes()?)?;
            let body = Box::new(get_presburger(wire, depth + 1, budget)?);
            if tag == 7 {
                Exists(variable, body)
            } else {
                ForAll(variable, body)
            }
        }
        _ => return Err(invalid_wire("Presburger formula variant")),
    })
}

fn put_presburger_atom(wire: &mut WireWriter, atom: &PresburgerAtom) -> Result<()> {
    let (tag, term) = match atom {
        PresburgerAtom::Le(term) => (0, term),
        PresburgerAtom::Eq(term) => (1, term),
        PresburgerAtom::Lt(term) => (2, term),
        PresburgerAtom::Divides(_, term) => (3, term),
    };
    wire.put_u8(tag)?;
    if let PresburgerAtom::Divides(divisor, _) = atom {
        wire.put_bytes(&bigint_codec().encode(divisor)?)?;
    }
    let bigint = bigint_codec();
    let symbol = symbol_codec();
    wire.put_bytes(&bigint.encode(term.constant_part())?)?;
    put_count(wire, term.coefficients().count())?;
    for (variable, coefficient) in term.coefficients() {
        wire.put_bytes(&symbol.encode(variable)?)?;
        wire.put_bytes(&bigint.encode(coefficient)?)?;
    }
    Ok(())
}

fn get_presburger_atom(wire: &mut WireReader<'_>) -> Result<PresburgerAtom> {
    use PresburgerAtom::*;
    Ok(match wire.get_u8()? {
        0 => Le(get_term(wire)?),
        1 => Eq(get_term(wire)?),
        2 => Lt(get_term(wire)?),
        3 => Divides(bigint_codec().decode(wire.get_bytes()?)?, get_term(wire)?),
        _ => return Err(invalid_wire("Presburger atom variant")),
    })
}

fn get_term(wire: &mut WireReader<'_>) -> Result<LinearTerm> {
    let bigint = bigint_codec();
    let symbol = symbol_codec();
    let constant = bigint.decode(wire.get_bytes()?)?;
    let coefficients = get_list(wire, |wire| {
        Ok((
            symbol.decode(wire.get_bytes()?)?,
            bigint.decode(wire.get_bytes()?)?,
        ))
    })?;
    if coefficients
        .iter()
        .any(|(_, coefficient)| coefficient.is_zero())
        || coefficients.windows(2).any(|pair| pair[0].0 >= pair[1].0)
    {
        return Err(invalid_wire("noncanonical linear term"));
    }
    Ok(LinearTerm::new(constant, coefficients))
}

fn encode_sequent((sequent, logic): &(Sequent, SequentLogic)) -> Result<Vec<u8>> {
    write_frame(SEQUENT_KIND, |wire| {
        let tag = match logic {
            SequentLogic::Classical => 0,
            SequentLogic::Intuitionistic => 1,
            SequentLogic::K => 2,
            SequentLogic::T => 3,
            SequentLogic::S4 => 4,
            SequentLogic::S5 => 5,
        };
        wire.put_u8(tag)?;
        let mut budget = item_budget();
        put_list(wire, &sequent.antecedent, |wire, formula| {
            put_modal(wire, formula, 0, &mut budget)
        })?;
        put_list(wire, &sequent.succedent, |wire, formula| {
            put_modal(wire, formula, 0, &mut budget)
        })
    })
}

fn decode_sequent(bytes: &[u8]) -> Result<(Sequent, SequentLogic)> {
    read_frame(SEQUENT_KIND, bytes, |wire| {
        let logic = match wire.get_u8()? {
            0 => SequentLogic::Classical,
            1 => SequentLogic::Intuitionistic,
            2 => SequentLogic::K,
            3 => SequentLogic::T,
            4 => SequentLogic::S4,
            5 => SequentLogic::S5,
            _ => return Err(invalid_wire("sequent logic")),
        };
        let mut budget = item_budget();
        let antecedent = get_list(wire, |wire| get_modal(wire, 0, &mut budget))?;
        let succedent = get_list(wire, |wire| get_modal(wire, 0, &mut budget))?;
        Ok((
            Sequent {
                antecedent,
                succedent,
            },
            logic,
        ))
    })
}

fn put_modal(
    wire: &mut WireWriter,
    formula: &ModalFormula,
    depth: usize,
    budget: &mut WorkGuard,
) -> Result<()> {
    use ModalFormula as M;
    enter_node(budget, depth)?;
    let tag = match formula {
        M::Atom(_) => 0,
        M::Bot => 1,
        M::Top => 2,
        M::Not(_) => 3,
        M::And(..) => 4,
        M::Or(..) => 5,
        M::Imp(..) => 6,
        M::Iff(..) => 7,
        M::Box(_) => 8,
        M::Diamond(_) => 9,
    };
    wire.put_u8(tag)?;
    match formula {
        M::Atom(name) => wire.put_bytes(name.as_bytes())?,
        M::Bot | M::Top => {}
        M::Not(child) | M::Box(child) | M::Diamond(child) => {
            put_modal(wire, child, depth + 1, budget)?
        }
        M::And(left, right) | M::Or(left, right) | M::Imp(left, right) | M::Iff(left, right) => {
            put_modal(wire, left, depth + 1, budget)?;
            put_modal(wire, right, depth + 1, budget)?;
        }
    }
    Ok(())
}

fn get_modal(
    wire: &mut WireReader<'_>,
    depth: usize,
    budget: &mut WorkGuard,
) -> Result<ModalFormula> {
    use ModalFormula as M;
    enter_node(budget, depth)?;
    let tag = wire.get_u8()?;
    Ok(match tag {
        0 => M::Atom(get_name(wire)?),
        1 => M::Bot,
        2 => M::Top,
        3 | 8 | 9 => {
            let child = Box::new(get_modal(wire, depth + 1, budget)?);
            match tag {
                3 => M::Not(child),
                8 => M::Box(child),
                _ => M::Diamond(child),
            }
        }
        4..=7 => {
            let left = Box::new(get_modal(wire, depth + 1, budget)?);
            let right = Box::new(get_modal(wire, depth + 1, budget)?);
            match tag {
                4 => M::And(left, right),
                5 => M::Or(left, right),
                6 => M::Imp(left, right),
                _ => M::Iff(left, right),
            }
        }
        _ => return Err(invalid_wire("modal formula variant")),
    })
}

fn encode_graph(graph: &WeightedGraph) -> Result<Vec<u8>> {
    write_frame(GRAPH_KIND, |wire| {
        put_usize(wire, graph.order())?;
        let rational = bigrational_codec();
        put_list(wire, graph.edges(), |wire, (u, v, weight)| {
            put_usize(wire, *u)?;
            put_usize(wire, *v)?;
            wire.put_bytes(&rational.encode(weight)?)?;
            Ok(())
        })
    })
}

fn decode_graph(bytes: &[u8]) -> Result<WeightedGraph> {
    read_frame(GRAPH_KIND, bytes, |wire| {
        let order = get_usize(wire)?;
        let rational = bigrational_codec();
        let edges = get_list(wire, |wire| {
            Ok((
                get_usize(wire)?,
                get_usize(wire)?,
                rational.decode(wire.get_bytes()?)?,
            ))
        })?;
        WeightedGraph::new(order, edges).map_err(|_| invalid_wire("weighted graph"))
    })
}

fn enter_node(budget: &mut WorkGuard, depth: usize) -> Result<()> {
    if depth > MAX_SYNTAX_DEPTH {
        return Err(WireError::ValueDepth.into());
    }
    budget.tick().map_err(WireError::from)?;
    Ok(())
}

fn get_name(wire: &mut WireReader<'_>) -> Result<String> {
    let name = std::str::from_utf8(wire.get_bytes()?).map_err(|_| invalid_wire("UTF-8 name"))?;
    Ok(name.to_owned())
}

fn put_count(wire: &mut WireWriter, count: usize) -> Result<()> {
    if count > MAX_VALUE_ITEMS {
        return Err(WireError::ValueItems.into());
    }
    wire.put_u32(u32::try_from(count).map_err(|_| WireError::Limit)?)?;
    Ok(())
}

fn put_list<T>(
    wire: &mut WireWriter,
    values: &[T],
    mut put: impl FnMut(&mut WireWriter, &T) -> Result<()>,
) -> Result<()> {
    put_count(wire, values.len())?;
    for value in values {
        put(wire, value)?;
    }
    Ok(())
}

fn get_list<T>(
    wire: &mut WireReader<'_>,
    mut get: impl FnMut(&mut WireReader<'_>) -> Result<T>,
) -> Result<Vec<T>> {
    // Each element consumes bytes; don't allocate up-front from an untrusted count.
    let count = wire.get_u32()?;
    if usize::try_from(count).map_err(|_| WireError::ValueItems)? > MAX_VALUE_ITEMS {
        return Err(WireError::ValueItems.into());
    }
    (0..count).map(|_| get(wire)).collect()
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use symrs_algebra::{Monomial, Polynomial};
    use symrs_core::Symbol;

    use super::*;
    use crate::DistError;
    use crate::wire::encode_frame;

    #[test]
    fn formula_round_trips_preserve_variants_and_exact_values() {
        use SmtFormula as S;
        let coefficient = BigRational::new(-(BigInt::from(1) << 150usize), 9.into());
        let polynomial = Polynomial {
            variables: vec![Symbol::new("unused"), Symbol::new("x_λ")],
            terms: [(Monomial(Box::new([0, 3])), coefficient)]
                .into_iter()
                .collect(),
        };
        let atoms = [
            RelationOp::Eq,
            RelationOp::Ne,
            RelationOp::Lt,
            RelationOp::Le,
            RelationOp::Gt,
            RelationOp::Ge,
        ]
        .map(|relation| S::Atom(polynomial.clone(), relation));
        let smt = S::Implies(
            Box::new(S::And(Vec::from(atoms))),
            Box::new(S::Iff(
                Box::new(S::Prop("guard λ".into())),
                Box::new(S::Not(Box::new(S::Or(vec![S::False, S::True])))),
            )),
        );
        assert_eq!(decode_smt(&encode_smt(&smt).unwrap()).unwrap(), smt);

        use PresburgerFormula as P;
        let huge: BigInt = BigInt::from(1) << 170usize;
        let affine = LinearTerm::new(huge.clone(), [("β", -&huge), ("ξ", BigInt::from(3))]);
        let other = LinearTerm::new(-huge, [("β", 7)]);
        let sentence = P::forall(
            "β",
            P::exists(
                "ξ",
                P::Implies(
                    Box::new(P::And(vec![
                        P::lt(&affine, &other),
                        P::le(&other, &affine),
                        P::False,
                    ])),
                    Box::new(P::Or(vec![
                        P::eq(&other, &affine),
                        P::True,
                        P::Not(Box::new(P::divides(-17, affine))),
                    ])),
                ),
            ),
        );
        assert_eq!(
            decode_presburger(&encode_presburger(&sentence).unwrap()).unwrap(),
            sentence
        );
    }

    #[test]
    fn sequents_and_graphs_round_trip_without_canonicalizing_away_information() {
        use ModalFormula as M;
        let sequent = Sequent {
            antecedent: vec![M::Diamond(Box::new(M::And(
                Box::new(M::atom("π")),
                Box::new(M::Top),
            )))],
            succedent: vec![M::Imp(
                Box::new(M::Box(Box::new(M::Bot))),
                Box::new(M::Iff(
                    Box::new(M::Not(Box::new(M::atom("q")))),
                    Box::new(M::Or(Box::new(M::Bot), Box::new(M::Top))),
                )),
            )],
        };
        for logic in [
            SequentLogic::Classical,
            SequentLogic::Intuitionistic,
            SequentLogic::K,
            SequentLogic::T,
            SequentLogic::S4,
            SequentLogic::S5,
        ] {
            let value = (sequent.clone(), logic);
            assert_eq!(
                decode_sequent(&encode_sequent(&value).unwrap()).unwrap(),
                value
            );
        }

        let graph = WeightedGraph::new(
            4,
            vec![
                (1, 0, BigRational::new((-5).into(), 13.into())),
                (0, 1, BigRational::from_integer(0.into())),
                (
                    2,
                    2,
                    BigRational::new(1.into(), (BigInt::from(1) << 100usize) + 1),
                ),
            ],
        )
        .unwrap();
        assert_eq!(decode_graph(&encode_graph(&graph).unwrap()).unwrap(), graph);
    }

    #[test]
    fn cancelled_syntax_traversals_preserve_the_timeout() {
        let frame = encode_smt(&SmtFormula::True).unwrap();
        symrs_core::with_timeout(std::time::Duration::ZERO, || {
            for error in [
                encode_smt(&SmtFormula::True).unwrap_err(),
                decode_smt(&frame).unwrap_err(),
            ] {
                assert!(
                    matches!(error, DistError::Wire(WireError::Cancelled(e)) if e.is_timeout())
                );
            }
        });
    }

    #[test]
    fn valid_frames_with_invalid_syntax_are_rejected() {
        for (body, error) in [
            (vec![250], WireError::InvalidValue("SMT formula variant")),
            (vec![0, 1], WireError::Trailing),
            (vec![4, 0, 0, 0, 255], WireError::ValueItems),
            (vec![4, 2, 0, 0, 0, 1], WireError::Truncated),
        ] {
            let frame = encode_frame(SMT_FORMULA_KIND, &body).unwrap();
            assert!(matches!(decode_smt(&frame), Err(DistError::Wire(actual)) if actual == error));
        }

        let too_deep = (0..=MAX_SYNTAX_DEPTH).fold(SmtFormula::True, |inner, _| {
            SmtFormula::Not(Box::new(inner))
        });
        assert!(matches!(
            encode_smt(&too_deep),
            Err(DistError::Wire(WireError::ValueDepth))
        ));
        let mut body = vec![6; MAX_SYNTAX_DEPTH + 1];
        body.push(0);
        let frame = encode_frame(SMT_FORMULA_KIND, &body).unwrap();
        assert!(matches!(
            decode_smt(&frame),
            Err(DistError::Wire(WireError::ValueDepth))
        ));
    }
}
