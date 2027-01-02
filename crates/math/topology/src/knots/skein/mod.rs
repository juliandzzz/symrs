//! Exact link polynomials via the descending-diagram skein relation.

use std::collections::HashMap;

use num_bigint::BigInt;
use symrs_core::{BudgetExceeded, WorkGuard};

use super::{CrossingSign, KnotsLimits, LaurentPolynomial, LinkDiagram, check_limit};
use crate::{Result, TopologyError};

impl LinkDiagram {
    /// Computes the oriented HOMFLY-PT polynomial in `[v, z]`, with
    /// `P(unknot) = 1` and `v^-1 P(+) - v P(-) = z P(0)`.
    ///
    /// # Errors
    ///
    /// Returns [`TopologyError::KnotLimit`] when a crossing, skein-state, or
    /// intermediate polynomial term budget is exceeded, or
    /// [`TopologyError::SizeOverflow`] if an exponent cannot be represented.
    pub fn homfly_pt(&self, limits: KnotsLimits) -> Result<LaurentPolynomial<2>> {
        let crossings = self.crossing_count();
        check_limit("crossings", crossings, limits.max_crossings)?;
        let term_limit = limits.max_polynomial_terms;

        let root = SkeinState::new(crossings);
        let mut work = vec![Evaluation::Visit(root.clone())];
        let mut memo = HashMap::new();
        let mut nodes = WorkGuard::with_limit(Some(limits.max_skein_nodes));
        let mut visited = vec![false; 2 * crossings];
        while let Some(task) = work.pop() {
            match task {
                Evaluation::Visit(state) => {
                    if memo.contains_key(&state) {
                        continue;
                    }
                    nodes.tick().map_err(|error| match error {
                        BudgetExceeded::Cancelled(error) => TopologyError::Cancelled(error),
                        BudgetExceeded::Exhausted { limit } => TopologyError::KnotLimit {
                            resource: "skein nodes",
                            limit,
                        },
                        BudgetExceeded::Overflow => TopologyError::SizeOverflow,
                    })?;
                    match self.skein_step(&state, &mut visited) {
                        SkeinStep::Descending(cycles) => {
                            let components = cycles
                                .checked_add(self.free_circles())
                                .ok_or(TopologyError::SizeOverflow)?;
                            memo.insert(state, unlink_polynomial(components, term_limit)?);
                        }
                        SkeinStep::Resolve { crossing, sign } => {
                            let switched = state.with_switch(crossing);
                            let smoothed = state.with_smoothing(crossing);
                            work.push(Evaluation::Combine {
                                state,
                                switched: switched.clone(),
                                smoothed: smoothed.clone(),
                                sign,
                            });
                            work.push(Evaluation::Visit(smoothed));
                            work.push(Evaluation::Visit(switched));
                        }
                    }
                }
                Evaluation::Combine {
                    state,
                    switched,
                    smoothed,
                    sign,
                } => {
                    let mut polynomial = LaurentPolynomial::default();
                    add_shifted(
                        &mut polynomial,
                        &memo[&switched],
                        [2 * sign, 0],
                        1,
                        term_limit,
                    )?;
                    add_shifted(
                        &mut polynomial,
                        &memo[&smoothed],
                        [sign, 1],
                        sign,
                        term_limit,
                    )?;
                    memo.insert(state, polynomial);
                }
            }
        }
        Ok(memo
            .remove(&root)
            .expect("the root skein state was evaluated"))
    }

    /// Computes the Conway polynomial in `[z]` by setting `v = 1`.
    ///
    /// # Errors
    ///
    /// Propagates the errors from [`Self::homfly_pt`].
    pub fn conway(&self, limits: KnotsLimits) -> Result<LaurentPolynomial<1>> {
        let mut polynomial = LaurentPolynomial::default();
        for (&[_, z], coefficient) in self.homfly_pt(limits)?.terms() {
            polynomial.add_term([z], coefficient.clone());
        }
        Ok(polynomial)
    }

    /// Computes the symmetrically normalized Alexander polynomial in `[t^(1/2)]`
    /// by substituting `z = t^(1/2) - t^(-1/2)` in the Conway polynomial.
    ///
    /// # Errors
    ///
    /// Propagates the errors from [`Self::homfly_pt`] and returns
    /// [`TopologyError::KnotLimit`] if the substitution exceeds the term budget.
    pub fn alexander(&self, limits: KnotsLimits) -> Result<LaurentPolynomial<1>> {
        let mut polynomial = LaurentPolynomial::default();
        for (&[z], coefficient) in self.conway(limits)?.terms() {
            debug_assert!(z >= 0, "Conway specialization must have no poles");
            add_binomial(
                &mut polynomial,
                z,
                coefficient.clone(),
                limits.max_polynomial_terms,
                |exponent| [-exponent],
            )?;
        }
        Ok(polynomial)
    }

    fn skein_step(&self, state: &SkeinState, visited: &mut [bool]) -> SkeinStep {
        visited.fill(false);
        let mut cycles = 0;
        for start in 0..visited.len() {
            if visited[start] {
                continue;
            }
            cycles += 1;
            let mut strand = start;
            while !visited[strand] {
                visited[strand] = true;
                let crossing = strand / 2;
                let status = state.get(crossing);
                if status == CrossingStatus::Smoothed {
                    strand = self.downstream(strand ^ 1);
                    continue;
                }
                let switched = status == CrossingStatus::Switched;
                let under = (strand & 1 == 0) != switched;
                if !visited[strand ^ 1] && under {
                    // Neither operation changes the traversal prefix. This crossing
                    // is now over on first visit or removed, so the prefix grows.
                    let positive = (self.sign(crossing) == CrossingSign::Positive) != switched;
                    return SkeinStep::Resolve {
                        crossing,
                        sign: if positive { 1 } else { -1 },
                    };
                }
                strand = self.downstream(strand);
            }
        }
        SkeinStep::Descending(cycles)
    }
}

enum Evaluation {
    Visit(SkeinState),
    Combine {
        state: SkeinState,
        switched: SkeinState,
        smoothed: SkeinState,
        sign: i32,
    },
}

enum SkeinStep {
    Descending(usize),
    Resolve { crossing: usize, sign: i32 },
}

#[derive(Clone, Eq, Hash, PartialEq)]
struct SkeinState(Box<[u64]>);

#[derive(Clone, Copy, Eq, PartialEq)]
enum CrossingStatus {
    Original = 0,
    Switched = 1,
    Smoothed = 2,
}

impl SkeinState {
    const CROSSINGS_PER_WORD: usize = u64::BITS as usize / 2;

    fn new(crossings: usize) -> Self {
        Self(vec![0; crossings.div_ceil(Self::CROSSINGS_PER_WORD)].into_boxed_slice())
    }

    fn get(&self, crossing: usize) -> CrossingStatus {
        let (word, shift) = Self::position(crossing);
        match (self.0[word] >> shift) & 0b11 {
            0 => CrossingStatus::Original,
            1 => CrossingStatus::Switched,
            2 => CrossingStatus::Smoothed,
            _ => unreachable!("invalid packed skein crossing status"),
        }
    }

    fn with_switch(&self, crossing: usize) -> Self {
        let mut switched = self.clone();
        let (word, shift) = Self::position(crossing);
        switched.0[word] ^= (CrossingStatus::Switched as u64) << shift;
        switched
    }

    fn with_smoothing(&self, crossing: usize) -> Self {
        let mut smoothed = self.clone();
        let (word, shift) = Self::position(crossing);
        smoothed.0[word] &= !(0b11 << shift);
        smoothed.0[word] |= (CrossingStatus::Smoothed as u64) << shift;
        smoothed
    }

    fn position(crossing: usize) -> (usize, usize) {
        (
            crossing / Self::CROSSINGS_PER_WORD,
            2 * (crossing % Self::CROSSINGS_PER_WORD),
        )
    }
}

fn unlink_polynomial(components: usize, term_limit: usize) -> Result<LaurentPolynomial<2>> {
    let power = i32::try_from(components - 1).map_err(|_| TopologyError::SizeOverflow)?;
    let mut polynomial = LaurentPolynomial::default();
    add_binomial(
        &mut polynomial,
        power,
        BigInt::from(1),
        term_limit,
        |exponent| [exponent, -power],
    )?;
    Ok(polynomial)
}

fn add_shifted(
    target: &mut LaurentPolynomial<2>,
    source: &LaurentPolynomial<2>,
    [v_shift, z_shift]: [i32; 2],
    sign: i32,
    term_limit: usize,
) -> Result<()> {
    for (&[v, z], coefficient) in source.terms() {
        symrs_core::check_cancelled()?;
        let v = v.checked_add(v_shift).ok_or(TopologyError::SizeOverflow)?;
        let z = z.checked_add(z_shift).ok_or(TopologyError::SizeOverflow)?;
        let coefficient = if sign < 0 {
            -coefficient
        } else {
            coefficient.clone()
        };
        target.add_term([v, z], coefficient);
        check_limit("polynomial terms", target.terms().len(), term_limit)?;
    }
    Ok(())
}

// Enumerate (x^-1 - x)^power, mapping x exponents into the result variables.
fn add_binomial<const N: usize>(
    polynomial: &mut LaurentPolynomial<N>,
    power: i32,
    mut coefficient: BigInt,
    term_limit: usize,
    variables: impl Fn(i32) -> [i32; N],
) -> Result<()> {
    check_limit("polynomial terms", power as usize + 1, term_limit)?;
    let mut insert = |exponent, coefficient| {
        polynomial.add_term(variables(exponent), coefficient);
        check_limit("polynomial terms", polynomial.terms().len(), term_limit)
    };
    for k in 0..power {
        symrs_core::check_cancelled()?;
        insert(-power + k + k, coefficient.clone())?;
        coefficient *= k - power;
        coefficient /= k + 1;
    }
    insert(power, coefficient)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::knots::BraidWord;

    #[test]
    fn homfly_distinguishes_trefoil_mirrors() -> Result<()> {
        let limits = KnotsLimits::default();
        let positive = BraidWord::new(2, [1, 1, 1])?.closure()?.homfly_pt(limits)?;
        let negative = BraidWord::new(2, [-1, -1, -1])?
            .closure()?
            .homfly_pt(limits)?;

        assert_terms(&positive, [([2, 0], 2), ([4, 0], -1), ([2, 2], 1)]);
        assert_terms(&negative, [([-2, 0], 2), ([-4, 0], -1), ([-2, 2], 1)]);
        Ok(())
    }

    #[test]
    fn specializes_hopf_and_trefoil_with_symmetric_alexander_normalization() -> Result<()> {
        let limits = KnotsLimits::default();
        let hopf = BraidWord::new(2, [1, 1])?.closure()?;
        assert_terms(
            &hopf.homfly_pt(limits)?,
            [([1, 1], 1), ([1, -1], 1), ([3, -1], -1)],
        );
        assert_terms(&hopf.conway(limits)?, [([1], 1)]);
        assert_terms(&hopf.alexander(limits)?, [([1], 1), ([-1], -1)]);

        let trefoil = BraidWord::new(2, [1, 1, 1])?.closure()?;
        assert_terms(&trefoil.conway(limits)?, [([0], 1), ([2], 1)]);
        assert_terms(
            &trefoil.alexander(limits)?,
            [([-2], 1), ([0], -1), ([2], 1)],
        );
        Ok(())
    }

    #[test]
    fn descending_unlink_expands_and_specializes_exactly() -> Result<()> {
        let limits = KnotsLimits::default();
        let unlink = BraidWord::new(3, [])?.closure()?;
        assert_terms(
            &unlink.homfly_pt(limits)?,
            [([-2, -2], 1), ([0, -2], -2), ([2, -2], 1)],
        );
        assert_terms(&unlink.conway(limits)?, []);
        assert_terms(&unlink.alexander(limits)?, []);
        Ok(())
    }

    #[test]
    fn homfly_is_invariant_under_positive_and_negative_braid_stabilization() -> Result<()> {
        let limits = KnotsLimits::default();
        let trefoil = BraidWord::new(2, [1, 1, 1])?.closure()?.homfly_pt(limits)?;
        for extra in [2, -2] {
            let stabilized = BraidWord::new(3, [1, 1, 1, extra])?
                .closure()?
                .homfly_pt(limits)?;
            assert_eq!(stabilized.terms(), trefoil.terms());
        }
        Ok(())
    }

    #[test]
    fn skein_states_span_more_than_one_mask_word() -> Result<()> {
        let unknot = BraidWord::new(34, (1..33).chain([-33]))?.closure()?;
        let limits = KnotsLimits::default()
            .with_max_crossings(33)
            .with_max_skein_nodes(16);
        assert_terms(&unknot.homfly_pt(limits)?, [([0, 0], 1)]);
        Ok(())
    }

    #[test]
    fn unlink_term_budget_applies_before_expansion() -> Result<()> {
        let unlink = LinkDiagram::from_pd(&[], 3)?;
        let limits = KnotsLimits::default().with_max_polynomial_terms(2);
        assert!(matches!(
            unlink.homfly_pt(limits),
            Err(TopologyError::KnotLimit {
                resource: "polynomial terms",
                limit: 2
            })
        ));
        assert_terms(
            &unlink.homfly_pt(limits.with_max_polynomial_terms(3))?,
            [([-2, -2], 1), ([0, -2], -2), ([2, -2], 1)],
        );
        Ok(())
    }

    #[test]
    fn unlink_exponent_overflow_is_reported() -> Result<()> {
        let unlink = LinkDiagram::from_pd(&[], i32::MAX as usize + 2)?;
        assert!(matches!(
            unlink.homfly_pt(KnotsLimits::default()),
            Err(TopologyError::SizeOverflow)
        ));
        Ok(())
    }

    #[test]
    fn rejects_exhausted_crossing_and_skein_node_budgets() -> Result<()> {
        let hopf = BraidWord::new(2, [1, 1])?.closure()?;
        let crossing_budget = KnotsLimits::default().with_max_crossings(1);
        assert!(matches!(
            hopf.homfly_pt(crossing_budget),
            Err(TopologyError::KnotLimit {
                resource: "crossings",
                limit: 1
            })
        ));
        let node_budget = KnotsLimits::default().with_max_skein_nodes(1);
        assert!(matches!(
            hopf.homfly_pt(node_budget),
            Err(TopologyError::KnotLimit {
                resource: "skein nodes",
                limit: 1
            })
        ));
        let unknot = BraidWord::new(1, [])?.closure()?;
        assert_terms(&unknot.homfly_pt(node_budget)?, [([0, 0], 1)]);
        Ok(())
    }

    fn assert_terms<const N: usize>(
        polynomial: &LaurentPolynomial<N>,
        expected: impl IntoIterator<Item = ([i32; N], i32)>,
    ) {
        let expected = expected
            .into_iter()
            .map(|(exponents, coefficient)| (exponents, BigInt::from(coefficient)))
            .collect();
        assert_eq!(polynomial.terms(), &expected);
    }
}
