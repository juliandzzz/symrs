//! Wick expansions and vacuum moments with true-vacuum or Fermi-vacuum contractions.

use num_rational::BigRational;

use super::second_quant::canonical::canonical;
use super::second_quant::{
    Delta, Ladder, OperatorBlock, SqContext, SqError, SqExpr, SqLimits, SqTerm, Statistics, Vacuum,
};

/// Normal orders raw words and products of reference-normal-ordered blocks.
/// General-space ladders left uncontracted remain inside a formal reference
/// colon; its meaning is linear in their occupied and virtual projections.
pub fn wick_expand(expr: &SqExpr, vacuum: Vacuum, limits: SqLimits) -> Result<SqExpr, SqError> {
    expand(expr, vacuum, Projection::Full, &mut limits.budget())
}

/// Returns only complete pairings, without enumerating partially contracted words.
pub fn wick_vev(expr: &SqExpr, vacuum: Vacuum, limits: SqLimits) -> Result<SqExpr, SqError> {
    expand(expr, vacuum, Projection::Vacuum, &mut limits.budget())
}

/// Eliminates summed equality constraints and combines alpha-equivalent terms.
/// External equality and subspace constraints, and disconnected dimension traces,
/// remain explicit. This does not perform Wick contractions on raw words.
pub fn canonicalize_contractions(expr: &SqExpr, limits: SqLimits) -> Result<SqExpr, SqError> {
    let mut budget = limits.budget();
    let mut result = SqExpr::zero(expr.statistics());
    for (term, coefficient) in expr.terms() {
        collect(&mut result, term, coefficient, false, &mut budget)?;
    }
    Ok(result)
}

impl SqExpr {
    pub fn normal_order(&self, vacuum: Vacuum, limits: SqLimits) -> Result<Self, SqError> {
        wick_expand(self, vacuum, limits)
    }
}

pub(super) fn expand(
    expr: &SqExpr,
    vacuum: Vacuum,
    projection: Projection,
    budget: &mut SqContext,
) -> Result<SqExpr, SqError> {
    let statistics = expr.statistics();
    if (vacuum, statistics) == (Vacuum::Fermi, Statistics::Bosonic) {
        return Err(SqError::BosonicFermiVacuum);
    }
    let mut result = SqExpr::zero(statistics);
    for (source, coefficient) in expr.terms() {
        let source = budget.resolve_term(source)?;
        let mut word = Vec::new();
        for (block_id, block) in source.blocks().iter().enumerate() {
            if block
                .reference()
                .is_some_and(|reference| reference != vacuum)
            {
                return Err(SqError::VacuumMismatch);
            }
            let colon = block.reference().map(|_| block_id);
            word.extend(block.word().iter().map(|op| Letter { op, colon }));
        }
        if projection == Projection::Vacuum && word.len() % 2 != 0 {
            continue;
        }
        WickSearch {
            source: &source,
            coefficient,
            vacuum,
            projection,
            result: &mut result,
            budget,
        }
        .visit(word)?;
    }
    Ok(result)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Projection {
    Full,
    Vacuum,
}

#[derive(Clone, Copy)]
struct Letter<'a> {
    op: &'a Ladder,
    colon: Option<usize>,
}

struct WickSearch<'a> {
    source: &'a SqTerm,
    coefficient: &'a BigRational,
    vacuum: Vacuum,
    projection: Projection,
    result: &'a mut SqExpr,
    budget: &'a mut SqContext,
}

impl<'a> WickSearch<'a> {
    fn visit(&mut self, mut word: Vec<Letter<'a>>) -> Result<(), SqError> {
        // Each branch restores the word and its output before trying the next partner.
        enum Action<'a> {
            Visit(usize, bool),
            TryPairs {
                first: usize,
                next: usize,
                negative: bool,
            },
            Restore(usize, Letter<'a>),
            PopRetained,
        }
        let fermionic = self.result.statistics() == Statistics::Fermionic;
        let mut retained: Vec<&Ladder> = Vec::new();
        let mut pairs = Vec::new();
        let mut stack = vec![Action::Visit(0, false)];
        while let Some(action) = stack.pop() {
            match action {
                Action::Visit(first, negative) => {
                    self.budget.step()?;
                    if first == word.len() {
                        let key = SqTerm::new(
                            self.source.tensors().iter().cloned(),
                            self.source.deltas().iter().chain(&pairs).cloned(),
                            [OperatorBlock::normal(
                                self.vacuum,
                                retained.iter().map(|&op| op.clone()),
                            )],
                        );
                        collect(self.result, &key, self.coefficient, negative, self.budget)?;
                        continue;
                    }
                    stack.push(Action::TryPairs {
                        first,
                        next: first + 1,
                        negative,
                    });
                    if self.projection == Projection::Full {
                        retained.push(word[first].op);
                        stack.push(Action::PopRetained);
                        stack.push(Action::Visit(first + 1, negative));
                    }
                }
                Action::TryPairs {
                    first,
                    next,
                    negative,
                } => {
                    let left = word[first];
                    for index in next..word.len() {
                        self.budget.step()?;
                        let partner = word[index];
                        if left.colon.is_some() && left.colon == partner.colon {
                            continue;
                        }
                        if let Some(delta) = Delta::contraction(left.op, partner.op, self.vacuum) {
                            let crossings = index - first - 1;
                            pairs.push(delta);
                            stack.push(Action::TryPairs {
                                first,
                                next: index + 1,
                                negative,
                            });
                            stack.push(Action::Restore(index, word.remove(index)));
                            stack.push(Action::Visit(
                                first + 1,
                                negative ^ (fermionic && crossings % 2 == 1),
                            ));
                            break;
                        }
                    }
                }
                Action::Restore(index, partner) => {
                    word.insert(index, partner);
                    pairs.pop();
                }
                Action::PopRetained => {
                    retained.pop();
                }
            }
        }
        Ok(())
    }
}

fn collect(
    result: &mut SqExpr,
    term: &SqTerm,
    coefficient: &BigRational,
    negative: bool,
    budget: &mut SqContext,
) -> Result<(), SqError> {
    if let Some((key, reordered)) = canonical(term, result.statistics(), budget)? {
        result.accumulate(
            key,
            if negative ^ reordered {
                -coefficient
            } else {
                coefficient.clone()
            },
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::manybody::second_quant::{
        Index, LadderKind, OperatorBlock,
        OrbitalSpace::{General, Occupied, Virtual},
        Tensor,
    };

    const LIMITS: SqLimits = SqLimits::new(72, 1_000_000);

    fn ratio(n: i64, d: i64) -> BigRational {
        BigRational::new(n.into(), d.into())
    }

    fn fermion(
        tensors: impl IntoIterator<Item = Tensor>,
        deltas: impl IntoIterator<Item = Delta>,
        blocks: impl IntoIterator<Item = OperatorBlock>,
        coefficient: BigRational,
    ) -> SqExpr {
        SqExpr::from_terms(
            Statistics::Fermionic,
            [(SqTerm::new(tensors, deltas, blocks), coefficient)],
        )
    }

    fn c(i: &Index) -> Ladder {
        Ladder::create(i.clone())
    }
    fn a(i: &Index) -> Ladder {
        Ladder::annihilate(i.clone())
    }

    #[test]
    fn canonical_anticommutator_and_commutator() {
        let p = Index::concrete(General, 3);
        for (statistics, sign) in [(Statistics::Fermionic, 1), (Statistics::Bosonic, -1)] {
            let to_term = |word| SqTerm::new([], [], [OperatorBlock::raw(word)]);
            let relation = SqExpr::from_terms(
                statistics,
                [
                    (to_term([a(&p), c(&p)]), ratio(1, 1)),
                    (to_term([c(&p), a(&p)]), ratio(sign, 1)),
                ],
            );
            assert_eq!(
                relation.normal_order(Vacuum::True, LIMITS).unwrap(),
                SqExpr::scalar(statistics, ratio(1, 1))
            );
        }
        let bosons = SqExpr::from_terms(
            Statistics::Bosonic,
            [(
                SqTerm::new([], [], [OperatorBlock::raw([a(&p), a(&p), c(&p), c(&p)])]),
                ratio(1, 1),
            )],
        );
        assert_eq!(
            wick_vev(&bosons, Vacuum::True, LIMITS).unwrap(),
            SqExpr::scalar(Statistics::Bosonic, ratio(2, 1))
        );
    }

    #[test]
    fn reference_colons_preserve_particle_hole_order_and_prevent_internal_pairs() {
        let i = Index::concrete(Occupied, 1);
        let v = Index::concrete(Virtual, 2);
        let word = [c(&i), c(&v), a(&i), a(&v)];
        let colon = fermion(
            [],
            [],
            [OperatorBlock::normal(Vacuum::Fermi, word.clone())],
            ratio(1, 1),
        );
        assert!(wick_vev(&colon, Vacuum::Fermi, LIMITS).unwrap().is_zero());
        assert_eq!(
            wick_vev(&colon, Vacuum::True, LIMITS),
            Err(SqError::VacuumMismatch)
        );
        let normal = wick_expand(&colon, Vacuum::Fermi, LIMITS).unwrap();
        let (key, coefficient) = normal.terms().next().unwrap();
        assert_eq!(key.blocks()[0].word(), [c(&v), a(&i), c(&i), a(&v)]);
        assert_eq!(*coefficient, ratio(1, 1));
        let open = fermion(
            [],
            [],
            [
                OperatorBlock::normal(Vacuum::Fermi, [c(&i)]),
                OperatorBlock::raw([a(&i)]),
            ],
            ratio(1, 1),
        );
        assert_eq!(
            wick_vev(&open, Vacuum::Fermi, LIMITS).unwrap(),
            SqExpr::scalar(Statistics::Fermionic, ratio(1, 1))
        );
        let p = Index::free(General, "p");
        let q = Index::free(General, "q");
        for (word, sector) in [([c(&p), a(&q)], Occupied), ([a(&p), c(&q)], Virtual)] {
            let expression = fermion([], [], [OperatorBlock::raw(word)], ratio(1, 1));
            let value = wick_vev(&expression, Vacuum::Fermi, LIMITS).unwrap();
            let expected = fermion(
                [],
                [Delta::restricted(p.clone(), q.clone(), sector)],
                [],
                ratio(1, 1),
            );
            assert_eq!(value, canonicalize_contractions(&expected, LIMITS).unwrap());
            assert!(
                value
                    .terms()
                    .next()
                    .unwrap()
                    .0
                    .deltas()
                    .iter()
                    .any(|d| d.space() == sector)
            );
        }
    }

    #[test]
    fn hartree_fock_one_and_two_body_reference_energies() {
        let [p, q, r, s] = ["p", "q", "r", "s"].map(|n| Index::dummy(General, n));
        let [i, j] = ["i", "j"].map(|n| Index::dummy(Occupied, n));
        let one_body = fermion(
            [Tensor::new("h", [p.clone(), q.clone()])],
            [],
            [OperatorBlock::raw([c(&p), a(&q)])],
            ratio(1, 1),
        );
        let two_body = fermion(
            [antisym("v", [&p, &q, &r, &s])],
            [],
            [OperatorBlock::raw([c(&p), c(&q), a(&s), a(&r)])],
            ratio(1, 4),
        );
        let h = one_body.add(&two_body).unwrap();
        let expected = fermion(
            [Tensor::new("h", [i.clone(), i.clone()])],
            [],
            [],
            ratio(1, 1),
        )
        .add(&fermion(
            [antisym("v", [&i, &j, &i, &j])],
            [],
            [],
            ratio(1, 2),
        ))
        .unwrap();
        assert_eq!(
            wick_vev(&h, Vacuum::Fermi, LIMITS).unwrap(),
            canonicalize_contractions(&expected, LIMITS).unwrap()
        );
    }

    #[test]
    fn fully_contracted_ccsd_and_single_excitation_commutator() {
        let (h, t) = doubles();
        let [i, j] = ["i", "j"].map(|n| Index::dummy(Occupied, n));
        let [u, v] = ["u", "v"].map(|n| Index::dummy(Virtual, n));
        let expected = fermion(
            [
                antisym("v", [&i, &j, &u, &v]),
                antisym("t", [&u, &v, &i, &j]),
            ],
            [],
            [],
            ratio(1, 4),
        );
        let value = wick_vev(&h.multiply(&t, LIMITS).unwrap(), Vacuum::Fermi, LIMITS).unwrap();
        assert_eq!(value, canonicalize_contractions(&expected, LIMITS).unwrap());

        let hiu = Tensor::new("h", [i.clone(), u.clone()]);
        let tui = Tensor::new("t1", [u.clone(), i.clone()]);
        let h1 = fermion(
            [hiu.clone()],
            [],
            [OperatorBlock::raw([c(&i), a(&u)])],
            ratio(1, 1),
        );
        let t1 = fermion(
            [tui.clone()],
            [],
            [OperatorBlock::raw([c(&u), a(&i)])],
            ratio(1, 1),
        );
        let ht = h1.multiply(&t1, LIMITS).unwrap();
        let th = t1.multiply(&h1, LIMITS).unwrap();
        let retval = wick_vev(&ht.sub(&th).unwrap(), Vacuum::Fermi, LIMITS).unwrap();
        let expected = fermion([hiu, tui.clone()], [], [], ratio(1, 1));
        assert_eq!(
            retval,
            canonicalize_contractions(&expected, LIMITS).unwrap()
        );

        let expected = fermion(
            [
                antisym("v", [&i, &j, &u, &v]),
                tui,
                Tensor::new("t1", [v, j]),
            ],
            [],
            [],
            ratio(1, 2),
        );
        let retval =
            crate::manybody::bch::hausdorff_vev(&h, &t1, 2, Vacuum::Fermi, LIMITS).unwrap();
        assert_eq!(
            retval,
            canonicalize_contractions(&expected, LIMITS).unwrap()
        );
    }

    #[test]
    fn contraction_canonicalization_keeps_external_constraints_and_dimension_traces() {
        let p = Index::free(General, "p");
        let q = Index::free(General, "q");
        let r = Index::dummy(Occupied, "r");
        let s = Index::dummy(Occupied, "s");
        let input = fermion(
            [Tensor::new("f", [r.clone()])],
            [
                Delta::equality(p.clone(), r.clone()),
                Delta::equality(q.clone(), r.clone()),
            ],
            [],
            ratio(1, 1),
        );
        let expected = fermion(
            [Tensor::new("f", [p.clone()])],
            [Delta::restricted(p.clone(), q, Occupied)],
            [],
            ratio(1, 1),
        );
        let value = canonicalize_contractions(&input, LIMITS).unwrap();
        assert_eq!(value, canonicalize_contractions(&expected, LIMITS).unwrap());
        assert_eq!(canonicalize_contractions(&value, LIMITS).unwrap(), value);
        let trace = fermion([], [Delta::equality(r.clone(), s)], [], ratio(1, 1));
        let expected = fermion([], [Delta::equality(r.clone(), r)], [], ratio(1, 1));
        assert_eq!(
            canonicalize_contractions(&trace, LIMITS).unwrap(),
            canonicalize_contractions(&expected, LIMITS).unwrap()
        );
        let bad = fermion(
            [],
            [
                Delta::restricted(p.clone(), p, Occupied),
                Delta::equality(Index::concrete(Occupied, 0), Index::concrete(Occupied, 1)),
            ],
            [],
            ratio(1, 1),
        );
        assert!(canonicalize_contractions(&bad, LIMITS).unwrap().is_zero());
    }

    #[test]
    fn wick_expansion_respects_explicit_wide_terms() {
        const WIDE: SqLimits = SqLimits::unbounded()
            .with_term_width(257)
            .with_steps(40_000);
        let word = (0..257).map(|p| c(&Index::concrete(General, p)));
        let input = fermion([], [], [OperatorBlock::raw(word)], ratio(1, 1));
        let expanded = wick_expand(&input, Vacuum::True, WIDE).unwrap();
        assert_eq!(expanded.terms().next().unwrap().0.operator_degree(), 257);
        assert_eq!(
            wick_expand(&input, Vacuum::True, SqLimits::default()).unwrap(),
            expanded
        );
        assert_eq!(
            wick_expand(&input, Vacuum::True, WIDE.with_term_width(256)),
            Err(SqError::TermWidthLimit)
        );
    }

    #[test]
    fn independent_summations_and_resource_limits() {
        let p = Index::dummy(General, "p");
        let x = fermion(
            [Tensor::new("x", [p.clone()])],
            [],
            [OperatorBlock::raw([c(&p)])],
            ratio(1, 1),
        );
        assert!(
            wick_expand(&x.multiply(&x, LIMITS).unwrap(), Vacuum::True, LIMITS)
                .unwrap()
                .is_zero()
        );
        let y = fermion(
            [Tensor::new("y", [p.clone()])],
            [],
            [OperatorBlock::raw([a(&p)])],
            ratio(1, 1),
        );
        let normal = wick_expand(&x.multiply(&y, LIMITS).unwrap(), Vacuum::True, LIMITS).unwrap();
        let (term, _) = normal.terms().next().unwrap();
        assert_ne!(term.tensors()[0].indices(), term.tensors()[1].indices());
        assert_eq!(term.blocks()[0].word()[0].kind(), LadderKind::Create);
        assert_eq!(
            wick_expand(&x, Vacuum::True, SqLimits::new(1, 100)),
            Err(SqError::TermWidthLimit)
        );
        assert_eq!(
            wick_expand(&x, Vacuum::True, SqLimits::new(50, 0)),
            Err(SqError::StepLimit)
        );
        let boson = SqExpr::scalar(Statistics::Bosonic, ratio(1, 1));
        assert_eq!(
            wick_vev(&boson, Vacuum::Fermi, LIMITS),
            Err(SqError::BosonicFermiVacuum)
        );
        assert_eq!(x.multiply(&boson, LIMITS), Err(SqError::StatisticsMismatch));
    }

    #[test]
    fn hausdorff_terminates_after_fourth_commutator_for_two_body_and_doubles() {
        use crate::manybody::bch::hausdorff;
        let (_, t) = doubles();
        let [p, q, r, s] = ["p", "q", "r", "s"].map(|n| Index::dummy(General, n));
        let h = fermion(
            [antisym("v", [&p, &q, &r, &s])],
            [],
            [OperatorBlock::raw([c(&p), c(&q), a(&s), a(&r)])],
            ratio(1, 4),
        );
        let third = hausdorff(&h, &t, 3, Vacuum::Fermi, LIMITS).unwrap();
        let fourth = hausdorff(&h, &t, 4, Vacuum::Fermi, LIMITS).unwrap();
        let fifth = hausdorff(&h, &t, 5, Vacuum::Fermi, LIMITS).unwrap();
        assert_ne!(third, fourth);
        assert_eq!(fourth, fifth);
    }

    #[test]
    fn wick_pairing_agrees_with_two_mode_fermionic_fock_space() {
        let orbitals = [Index::concrete(Occupied, 0), Index::concrete(Virtual, 1)];
        for n in 0..=4 {
            for bits in 0..(1usize << (2 * n)) {
                let codes: Vec<_> = (0..n).map(|pos| (bits >> (2 * pos)) & 3).collect();
                let word = codes.iter().map(|&code| {
                    if code % 2 == 0 {
                        c(&orbitals[code / 2])
                    } else {
                        a(&orbitals[code / 2])
                    }
                });
                let source = fermion([], [], [OperatorBlock::raw(word)], ratio(1, 1));
                for (reference, occupation) in [(Vacuum::True, 0_u32), (Vacuum::Fermi, 1)] {
                    let mut state = occupation;
                    let mut amplitude = 1;
                    for &code in codes.iter().rev() {
                        let bit = 1 << (code / 2);
                        if (state & bit == 0) != (code % 2 == 0) {
                            amplitude = 0;
                            break;
                        }
                        if (state & (bit - 1)).count_ones() % 2 == 1 {
                            amplitude = -amplitude;
                        }
                        state ^= bit;
                    }
                    let expected = SqExpr::scalar(
                        Statistics::Fermionic,
                        ratio(if state == occupation { amplitude } else { 0 }, 1),
                    );
                    assert_eq!(
                        wick_vev(&source, reference, LIMITS).unwrap(),
                        expected,
                        "word {codes:?} at {reference:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn concrete_declarations_refine_general_occurrences_before_pairing() {
        let p = Index::concrete(General, 7);
        let i = Index::concrete(Occupied, 7);
        let a7 = Index::concrete(Virtual, 7);
        let create_pair = fermion([], [], [OperatorBlock::raw([c(&p), c(&i)])], ratio(1, 1));
        assert!(
            wick_expand(&create_pair, Vacuum::True, LIMITS)
                .unwrap()
                .is_zero()
        );
        let occupied_pair = fermion([], [], [OperatorBlock::raw([c(&p), a(&i)])], ratio(1, 1));
        assert_eq!(
            wick_vev(&occupied_pair, Vacuum::Fermi, LIMITS).unwrap(),
            SqExpr::scalar(Statistics::Fermionic, ratio(1, 1))
        );
        let contradictory = fermion([], [], [OperatorBlock::raw([c(&i), a(&a7)])], ratio(1, 1));
        assert_eq!(
            wick_vev(&contradictory, Vacuum::Fermi, LIMITS),
            Err(SqError::InconsistentOrbitalSpace { orbital: 7 })
        );
    }

    fn doubles() -> (SqExpr, SqExpr) {
        let [i, j] = ["i", "j"].map(|n| Index::dummy(Occupied, n));
        let [u, v] = ["u", "v"].map(|n| Index::dummy(Virtual, n));
        let h = fermion(
            [antisym("v", [&i, &j, &u, &v])],
            [],
            [OperatorBlock::raw([c(&i), c(&j), a(&v), a(&u)])],
            ratio(1, 4),
        );
        let t = fermion(
            [antisym("t", [&u, &v, &i, &j])],
            [],
            [OperatorBlock::raw([c(&u), c(&v), a(&j), a(&i)])],
            ratio(1, 4),
        );
        (h, t)
    }

    fn antisym(name: &str, indices: [&Index; 4]) -> Tensor {
        Tensor::new(name, indices.into_iter().cloned())
            .alternating([vec![0, 1], vec![2, 3]])
            .unwrap()
    }
}
