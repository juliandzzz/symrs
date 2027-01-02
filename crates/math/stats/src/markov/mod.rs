//! Symbolic finite-state discrete-time and continuous-time Markov chains.

mod algebra;
mod error;
mod models;
mod passage;
mod spectral;
mod topology;

pub use error::MarkovError;
pub use models::{MmQueue, PoissonProcess, QueueMetrics, birth_death_stationary, erlang_b};
pub use passage::{Absorption, ClassAbsorption, MeanTime};
pub use spectral::{ConductanceBounds, ConductanceLimits, MixingTimeBounds, SpectralGapBounds};
pub use topology::{ChainStructure, CommunicatingClass};

use symrs::SymbolicExprMatrix;
use symrs::transform::TransformLimits;
use symrs_core::{DomainCondition, Expr, Symbol};

/// A row-stochastic transition matrix.
pub type DiscreteMarkovChain = MarkovChain<false>;
/// A row-sum-zero continuous-time generator.
pub type ContinuousMarkovChain = MarkovChain<true>;

/// A finite Markov chain with a fixed positive support. Use one of the time-specific aliases.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MarkovChain<const CONTINUOUS: bool> {
    matrix: SymbolicExprMatrix,
    structure: ChainStructure,
}

/// Result of checking detailed balance for a unique stationary law.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Reversibility {
    Reversible,
    NotReversible,
    /// Each tuple contains the two states and a residual that must be zero.
    Conditional(Vec<(usize, usize, Expr)>),
}

impl<const CONTINUOUS: bool> MarkovChain<CONTINUOUS> {
    /// Validates shape, sign, and row normalization. Unresolved row equations
    /// are assumptions. Symbolic entries not proven zero are assumed strictly
    /// positive for graph edges; substitute before construction to use a zero-edge stratum.
    pub fn new(matrix: SymbolicExprMatrix) -> Result<Self, MarkovError> {
        Self::new_with_normalization_limits(matrix, TransformLimits::unbounded())
    }

    /// Like [`Self::new`], with explicit limits on each rational cancellation during validation.
    pub fn new_with_normalization_limits(
        matrix: SymbolicExprMatrix,
        limits: TransformLimits,
    ) -> Result<Self, MarkovError> {
        let (matrix, structure) = algebra::validate(&matrix, CONTINUOUS, limits)?;
        Ok(Self { matrix, structure })
    }

    /// The transition (`P`) or generator (`Q`), with each diagonal calculated
    /// from the row equation on the recorded parameter domain.
    pub fn matrix(&self) -> &SymbolicExprMatrix {
        &self.matrix
    }

    /// Source restrictions, sign assumptions, and row equalities not proved symbolically.
    pub fn domain_conditions(&self) -> &[DomainCondition] {
        self.matrix.domain_conditions()
    }

    /// Graph structure on the domain recorded by this chain.
    pub fn structure(&self) -> &ChainStructure {
        &self.structure
    }

    /// The unique stationary law, if there is exactly one closed class.
    pub fn stationary_distribution(&self) -> Result<Vec<Expr>, MarkovError> {
        let states = self
            .structure
            .unique_closed_states()
            .ok_or(MarkovError::NonUniqueStationaryLaw)?;
        algebra::stationary(&self.matrix, CONTINUOUS, states)
    }

    /// A basis of extremal stationary laws, one per closed class.
    pub fn stationary_distributions(&self) -> Result<Vec<Vec<Expr>>, MarkovError> {
        self.structure
            .closed_states()
            .map(|states| algebra::stationary(&self.matrix, CONTINUOUS, states))
            .collect()
    }

    /// Checks each pairwise stationary flux balance, without assuming uncertain equalities.
    pub fn reversibility(&self) -> Result<Reversibility, MarkovError> {
        self.balance_for(&self.stationary_distribution()?)
    }

    /// Expected visits before entering a closed class (`I-P_T`)⁻¹, or expected occupation
    /// times before entry (`-Q_T`)⁻¹.
    /// Rows and columns follow [`ChainStructure::transient_states`].
    pub fn fundamental_matrix(&self) -> Result<SymbolicExprMatrix, MarkovError> {
        passage::fundamental(&self.matrix, &self.structure, CONTINUOUS)
    }

    /// Probabilities of reaching each absorbing state from each transient state.
    /// For nonsingleton closed classes use [`Self::closed_class_absorption_probabilities`].
    pub fn absorption_probabilities(&self) -> Result<Absorption, MarkovError> {
        passage::absorption(&self.matrix, &self.structure, CONTINUOUS)
    }

    /// Probabilities of reaching each closed communicating class from each transient state.
    pub fn closed_class_absorption_probabilities(&self) -> Result<ClassAbsorption, MarkovError> {
        passage::class_absorption(&self.matrix, &self.structure, CONTINUOUS)
    }

    /// Unconditional expected times to hit `target`; its own entry is zero.
    pub fn expected_hitting_times(&self, target: usize) -> Result<Vec<MeanTime>, MarkovError> {
        if target >= self.matrix.rows() {
            return Err(MarkovError::State {
                state: target,
                states: self.matrix.rows(),
            });
        }
        passage::hitting_times(&self.matrix, &self.structure, CONTINUOUS, target)
    }

    /// Mean first-passage times, indexed by source and then target.
    /// Diagonal entries are first returns (after departure for a CTMC, including initial holding).
    pub fn mean_first_passage_times(&self) -> Result<Vec<Vec<MeanTime>>, MarkovError> {
        passage::first_passage(&self.matrix, &self.structure, CONTINUOUS)
    }

    /// Kemeny’s constant with zero self-hitting times; time units for a CTMC.
    pub fn kemeny_constant(&self) -> Result<Expr, MarkovError> {
        self.require_irreducible()?;
        passage::kemeny(&self.matrix, CONTINUOUS)
    }

    /// Exact gap for an irreducible reversible chain: absolute gap for a DTMC,
    /// the smallest positive eigenvalue of `-Q` for a CTMC. `variable` must be fresh.
    pub fn spectral_gap(&self, variable: &Symbol) -> Result<Expr, MarkovError> {
        self.reversible_stationary()?;
        spectral::exact_gap(&self.matrix, &self.structure, CONTINUOUS, variable)
    }

    /// Rational enclosure of the gap for a chain with exact rational entries.
    pub fn numeric_spectral_gap(&self) -> Result<SpectralGapBounds, MarkovError> {
        self.reversible_stationary()?;
        spectral::numeric_gap(&self.matrix, &self.structure, CONTINUOUS)
    }

    /// Exact conductance and Cheeger bounds for the non-absolute spectral gap
    /// of an irreducible reversible rational chain. Worst-case search is exponential.
    pub fn cheeger_bounds(&self) -> Result<ConductanceBounds, MarkovError> {
        self.cheeger_bounds_with_limits(ConductanceLimits::unbounded())
    }

    /// As [`Self::cheeger_bounds`], but returns [`MarkovError::ConductanceLimit`]
    /// rather than an uncertified incumbent if the search budget is exhausted.
    pub fn cheeger_bounds_with_limits(
        &self,
        limits: ConductanceLimits,
    ) -> Result<ConductanceBounds, MarkovError> {
        let stationary = self.reversible_stationary()?;
        spectral::cheeger(&self.matrix, CONTINUOUS, &stationary, limits)
    }

    /// Numerical bounds on worst-start total-variation mixing time at tolerance `epsilon`.
    /// Uses the reversible spectral gap of a rational chain without rounding eigenvalues inward.
    pub fn mixing_time_bounds(&self, epsilon: f64) -> Result<MixingTimeBounds, MarkovError> {
        let stationary = self.reversible_stationary()?;
        spectral::mixing(
            &self.matrix,
            &self.structure,
            CONTINUOUS,
            &stationary,
            epsilon,
        )
    }

    /// Symbolic bounds from the reversible gap and the least stationary mass.
    /// In discrete time these use the exponential relaxation bound and an extra
    /// unit for the integer ceiling. The bounds apply for `0 < epsilon < 1/2`.
    pub fn symbolic_mixing_time_bounds(
        &self,
        variable: &Symbol,
        epsilon: Expr,
    ) -> Result<MixingTimeBounds, MarkovError> {
        let stationary = self.reversible_stationary()?;
        if !CONTINUOUS && self.structure.has_single_periodic_class() {
            return Err(MarkovError::Periodic);
        }
        let gap = if self.matrix.rows() == 1 {
            crate::expressions::one()
        } else {
            spectral::exact_gap(&self.matrix, &self.structure, CONTINUOUS, variable)?
        };
        spectral::symbolic_mixing(gap, &stationary, CONTINUOUS, epsilon)
    }

    fn reversible_stationary(&self) -> Result<Vec<Expr>, MarkovError> {
        self.require_irreducible()?;
        let law = self.stationary_distribution()?;
        match self.balance_for(&law)? {
            Reversibility::Reversible => Ok(law),
            Reversibility::NotReversible => Err(MarkovError::NotReversible),
            Reversibility::Conditional(_) => Err(MarkovError::UndecidedReversibility),
        }
    }

    fn balance_for(&self, law: &[Expr]) -> Result<Reversibility, MarkovError> {
        let residuals = algebra::detail_residuals(&self.matrix, law)?;
        if residuals.is_empty() {
            Ok(Reversibility::Reversible)
        } else if residuals
            .iter()
            .any(|(_, _, residual)| residual.as_rational().is_some())
        {
            Ok(Reversibility::NotReversible)
        } else {
            Ok(Reversibility::Conditional(residuals))
        }
    }

    fn require_irreducible(&self) -> Result<(), MarkovError> {
        if self.structure.is_irreducible() {
            Ok(())
        } else {
            Err(MarkovError::Reducible)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expressions::{add, complement, div, int, is_zero, neg, one, rat, sub, zero};

    #[test]
    fn symbolic_discrete_stationarity_passage_and_kemeny() {
        let p = Expr::symbol("p");
        let q = Expr::symbol("q");
        let matrix = rows([
            [complement(p.clone()), p.clone()],
            [q.clone(), complement(q.clone())],
        ]);
        let chain = DiscreteMarkovChain::new(matrix).unwrap();
        assert!(chain.structure().is_irreducible());
        assert_eq!(chain.structure().classes()[0].period(), Some(1));
        let pi = chain.stationary_distribution().unwrap();
        assert_same(add(pi.clone()), one());
        let sum = add([p.clone(), q.clone()]);
        assert_same(pi[0].clone(), div(q.clone(), sum.clone()));
        assert_same(pi[1].clone(), div(p.clone(), sum.clone()));
        assert_eq!(chain.reversibility().unwrap(), Reversibility::Reversible);
        let h = chain.expected_hitting_times(1).unwrap();
        assert_same(finite(&h[0]), div(one(), p.clone()));
        assert_same(finite(&h[1]), zero());
        let m = chain.mean_first_passage_times().unwrap();
        assert_same(finite(&m[0][0]), div(one(), pi[0].clone()));
        assert_same(finite(&m[1][0]), div(one(), q));
        assert_same(chain.kemeny_constant().unwrap(), div(one(), sum.clone()));
        assert_eq!(
            chain
                .spectral_gap(&Symbol::new("r"))
                .unwrap()
                .without_conditions(),
            complement(crate::expressions::abs(complement(sum)))
        );
    }

    #[test]
    fn symbolic_continuous_stationarity_and_hitting_over_three_states() {
        let [a, b, c, d] = ["a", "b", "c", "d"].map(Expr::symbol);
        let q = rows([
            [neg(a.clone()), a.clone(), zero()],
            [b.clone(), neg(add([b.clone(), c.clone()])), c.clone()],
            [zero(), d.clone(), neg(d.clone())],
        ]);
        let chain = ContinuousMarkovChain::new(q).unwrap();
        let pi = chain.stationary_distribution().unwrap();
        assert_same(add(pi.clone()), one());
        for j in 0..3 {
            let flux = add(pi
                .iter()
                .enumerate()
                .map(|(i, weight)| weight * &chain.matrix().entry(i, j).unwrap()));
            assert_same(flux, zero());
        }
        assert_same(div(pi[1].clone(), pi[0].clone()), div(a.clone(), b.clone()));
        assert_same(div(pi[2].clone(), pi[1].clone()), div(c.clone(), d));
        assert_eq!(chain.reversibility().unwrap(), Reversibility::Reversible);
        let h = chain.expected_hitting_times(2).unwrap();
        assert_same(
            finite(&h[0]),
            div(add([a.clone(), b.clone(), c.clone()]), &a * &c),
        );
        assert_same(finite(&h[1]), div(add([a.clone(), b]), &a * &c));
        let m = chain.mean_first_passage_times().unwrap();
        assert_same(finite(&m[0][0]), div(one(), a * pi[0].clone()));
    }

    #[test]
    fn absorption_matrices_condition_on_fixed_support_in_both_time_models() {
        let [p, q] = ["p", "q"].map(Expr::symbol);
        let total = add([p.clone(), q.clone()]);
        let p_matrix = rows([
            [complement(total.clone()), p.clone(), q.clone()],
            [zero(), one(), zero()],
            [zero(), zero(), one()],
        ]);
        let q_matrix = rows([
            [neg(total.clone()), p.clone(), q.clone()],
            [zero(), zero(), zero()],
            [zero(), zero(), zero()],
        ]);
        let dt = DiscreteMarkovChain::new(p_matrix).unwrap();
        let ct = ContinuousMarkovChain::new(q_matrix).unwrap();
        assert_eq!(
            dt.structure().transient_states().collect::<Vec<_>>(),
            vec![0]
        );
        assert_eq!(
            dt.structure().absorbing_states().collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert!(matches!(
            dt.stationary_distribution(),
            Err(MarkovError::NonUniqueStationaryLaw)
        ));
        let classes = ct.stationary_distributions().unwrap();
        assert_same(classes[0][1].clone(), one());
        assert_same(classes[1][2].clone(), one());
        for fundamental in [
            dt.fundamental_matrix().unwrap(),
            ct.fundamental_matrix().unwrap(),
        ] {
            assert_same(fundamental.entry(0, 0).unwrap(), div(one(), total.clone()));
        }
        for absorption in [
            dt.absorption_probabilities().unwrap(),
            ct.absorption_probabilities().unwrap(),
        ] {
            assert_eq!(absorption.transient_states, [0]);
            assert_eq!(absorption.absorbing_states, [1, 2]);
            assert_same(
                absorption.probabilities.entry(0, 0).unwrap(),
                div(p.clone(), total.clone()),
            );
            assert_same(
                absorption.probabilities.entry(0, 1).unwrap(),
                div(q.clone(), total.clone()),
            );
        }
        assert_eq!(dt.expected_hitting_times(1).unwrap()[0], MeanTime::Infinite);
        assert_eq!(
            ct.mean_first_passage_times().unwrap()[2][2],
            MeanTime::Infinite
        );
        let all_absorbing =
            DiscreteMarkovChain::new(SymbolicExprMatrix::identity(2).unwrap()).unwrap();
        assert_eq!(
            all_absorbing
                .absorption_probabilities()
                .unwrap()
                .probabilities
                .shape(),
            (0, 2)
        );
    }

    #[test]
    fn absorption_sums_members_of_periodic_closed_classes() {
        let dt = DiscreteMarkovChain::new(rows([
            [zero(), rat(1, 3), zero(), rat(2, 3)],
            [zero(), zero(), one(), zero()],
            [zero(), one(), zero(), zero()],
            [zero(), zero(), zero(), one()],
        ]))
        .unwrap();
        let ct = ContinuousMarkovChain::new(rows(
            [[-6, 1, 1, 4], [0, -1, 1, 0], [0, 1, -1, 0], [0, 0, 0, 0]].map(|row| row.map(int)),
        ))
        .unwrap();
        assert!(matches!(
            dt.absorption_probabilities(),
            Err(MarkovError::NotAbsorbing)
        ));
        for result in [
            dt.closed_class_absorption_probabilities().unwrap(),
            ct.closed_class_absorption_probabilities().unwrap(),
        ] {
            assert_eq!(result.transient_states, [0]);
            assert_eq!(result.closed_classes, [vec![1, 2], vec![3]]);
            assert_eq!(result.probabilities.shape(), (1, 2));
            assert_same(result.probabilities.entry(0, 0).unwrap(), rat(1, 3));
            assert_same(result.probabilities.entry(0, 1).unwrap(), rat(2, 3));
        }
        assert_same(
            ct.fundamental_matrix().unwrap().entry(0, 0).unwrap(),
            rat(1, 6),
        );
        let recurrent = DiscreteMarkovChain::new(rows([[zero(), one()], [one(), zero()]])).unwrap();
        let result = recurrent.closed_class_absorption_probabilities().unwrap();
        assert_eq!(result.closed_classes, [vec![0, 1]]);
        assert_eq!(result.probabilities.shape(), (0, 1));
    }

    #[test]
    fn killing_at_the_target_removes_paths_to_other_closed_classes() {
        let p =
            DiscreteMarkovChain::new(rows([[0, 1, 0], [0, 0, 1], [0, 0, 1]].map(|r| r.map(int))))
                .unwrap();
        let times = p.expected_hitting_times(1).unwrap();
        assert_same(finite(&times[0]), one());
        assert_eq!(times[2], MeanTime::Infinite);
        assert_eq!(
            p.mean_first_passage_times().unwrap()[1][1],
            MeanTime::Infinite
        );
        let pi = p.stationary_distribution().unwrap();
        assert_same(pi[2].clone(), one());
    }

    #[test]
    fn graph_period_is_the_gcd_of_all_return_lengths() {
        let flip = DiscreteMarkovChain::new(rows([[0, 1], [1, 0]].map(|r| r.map(int)))).unwrap();
        assert_eq!(flip.structure().classes()[0].period(), Some(2));
        assert_same(flip.spectral_gap(&Symbol::new("r")).unwrap(), zero());
        assert!(matches!(
            flip.mixing_time_bounds(0.1),
            Err(MarkovError::Periodic)
        ));
        let mixed = DiscreteMarkovChain::new(rows([
            [zero(), one(), zero()],
            [rat(1, 2), zero(), rat(1, 2)],
            [one(), zero(), zero()],
        ]))
        .unwrap();
        assert_eq!(mixed.structure().classes()[0].period(), Some(1));
        assert_eq!(mixed.reversibility().unwrap(), Reversibility::NotReversible);
    }

    #[test]
    fn validates_shapes_signs_normalization_and_unresolved_row_guards() {
        let empty = SymbolicExprMatrix::zeros(0, 0).unwrap();
        assert!(matches!(
            DiscreteMarkovChain::new(empty),
            Err(MarkovError::Shape { .. })
        ));
        assert!(matches!(
            DiscreteMarkovChain::new(rows([[zero()]])),
            Err(MarkovError::RowSum { .. })
        ));
        assert!(matches!(
            ContinuousMarkovChain::new(rows([[one()]])),
            Err(MarkovError::Entry { .. })
        ));
        let p = Expr::symbol("p");
        let chain = DiscreteMarkovChain::new(rows([[p.clone()]])).unwrap();
        assert!(chain.domain_conditions().iter().any(|guard| matches!(guard, DomainCondition::Predicate {name, args} if name.as_ref().ends_with("row_sum") && args.as_ref() == [p.clone(),one()])));
        assert!(
            !chain.stationary_distribution().unwrap()[0]
                .domain_conditions()
                .is_empty()
        );
        let nontrivial = ContinuousMarkovChain::new(rows([[zero(), p], [zero(), zero()]]));
        assert!(matches!(
            nontrivial,
            Err(MarkovError::RowSum {
                row: 0,
                expected: 0
            })
        ));
    }

    #[test]
    fn reversible_spectra_and_numeric_mixing_bounds() {
        let dt = DiscreteMarkovChain::new(rows([
            [rat(3, 4), rat(1, 4), zero()],
            [rat(1, 4), rat(1, 2), rat(1, 4)],
            [zero(), rat(1, 4), rat(3, 4)],
        ]))
        .unwrap();
        let lambda = Symbol::new("r");
        assert_same(dt.spectral_gap(&lambda).unwrap(), rat(1, 4));
        let gap = dt.numeric_spectral_gap().unwrap();
        let quarter = rat(1, 4);
        assert!(gap.lower <= *quarter.as_rational().unwrap());
        assert!(gap.upper >= *quarter.as_rational().unwrap());
        let cheeger = dt.cheeger_bounds().unwrap();
        assert_eq!(&cheeger.conductance, quarter.as_rational().unwrap());
        assert_eq!(cheeger.gap.lower, rat(1, 32).as_rational().unwrap().clone());
        let (low, high) = dt.mixing_time_bounds(0.1).unwrap().approximate().unwrap();
        assert!((4.8..4.9).contains(&low), "{low}");
        assert!((9.6..9.7).contains(&high), "{high}");
        let (symbolic_lower, symbolic_upper) = dt
            .symbolic_mixing_time_bounds(&lambda, rat(1, 10))
            .unwrap()
            .approximate()
            .unwrap();
        assert!((4.8..4.9).contains(&symbolic_lower));
        assert!((9.6..9.7).contains(&symbolic_upper));
        let ct = ContinuousMarkovChain::new(rows(
            [[-1, 1, 0], [1, -2, 1], [0, 1, -1]].map(|r| r.map(int)),
        ))
        .unwrap();
        assert_same(ct.spectral_gap(&lambda).unwrap(), one());
        let (low, high) = ct.mixing_time_bounds(0.1).unwrap().approximate().unwrap();
        assert!((1.60..1.62).contains(&low));
        assert!((2.15..2.17).contains(&high));
    }

    #[test]
    fn canonical_birth_death_poisson_and_queue_models() {
        let law = birth_death_stationary(&[int(2), int(3)], &[int(4), int(6)]).unwrap();
        assert_same(law[0].clone(), rat(4, 7));
        assert_same(law[1].clone(), rat(2, 7));
        assert_same(law[2].clone(), rat(1, 7));
        let arrivals = PoissonProcess::new(int(2)).unwrap();
        assert_same(arrivals.generator_entry(7, 8), int(2));
        let stopped = ContinuousMarkovChain::new(arrivals.stopped_generator(2).unwrap()).unwrap();
        assert_same(
            finite(&stopped.expected_hitting_times(2).unwrap()[0]),
            one(),
        );
        let mm1 = MmQueue::new(1, one(), int(2)).unwrap();
        assert_same(mm1.stationary_probability(4).unwrap(), rat(1, 32));
        assert_same(mm1.erlang_c(), rat(1, 2));
        assert_same(mm1.metrics().mean_system_size, one());
        let mm2 = MmQueue::new(2, int(2), int(2)).unwrap();
        assert_same(mm2.stationary_probability(0).unwrap(), rat(1, 3));
        assert_same(mm2.stationary_probability(3).unwrap(), rat(1, 12));
        assert_same(mm2.erlang_c(), rat(1, 3));
        let metrics = mm2.metrics();
        assert_same(metrics.mean_system_size, rat(4, 3));
        assert_same(metrics.mean_queue_size, rat(1, 3));
        assert_same(metrics.mean_system_time, rat(2, 3));
        assert_same(metrics.mean_waiting_time, rat(1, 6));
        assert_same(erlang_b(2, one()).unwrap(), rat(1, 5));
        assert!(MmQueue::new(2, int(4), int(2)).is_err());
        let idle = MmQueue::new(2, zero(), int(2)).unwrap();
        assert_same(idle.metrics().mean_waiting_time, zero());
        assert_same(idle.metrics().mean_system_time, rat(1, 2));
    }

    #[test]
    fn unresolved_row_equalities_produce_exact_stationary_fluxes() {
        let [a, b, d0, d1] = ["a", "b", "d0", "d1"].map(Expr::symbol);
        let chain = DiscreteMarkovChain::new(rows([[d0, a.clone()], [b.clone(), d1]])).unwrap();
        let pi = chain.stationary_distribution().unwrap();
        assert_same(pi[0].clone(), div(b.clone(), add([a.clone(), b.clone()])));
        assert_eq!(chain.reversibility().unwrap(), Reversibility::Reversible);
        assert_same(
            finite(&chain.expected_hitting_times(1).unwrap()[0]),
            div(one(), a),
        );
        let no_loop =
            DiscreteMarkovChain::new(rows([[Expr::symbol("u"), one()], [one(), zero()]])).unwrap();
        assert_eq!(no_loop.structure().classes()[0].period(), Some(2));
    }

    #[test]
    fn normalization_rejects_an_over_budget_symbolic_power() {
        let d = Expr::pow(add([Expr::symbol("u"), Expr::symbol("v")]), 5).unwrap();
        let matrix = rows([[d]]);
        let limits = TransformLimits::unbounded().with_max_power_exponent(4);
        let chain = DiscreteMarkovChain::new_with_normalization_limits(matrix.clone(), limits);
        assert!(
            matches!(chain, Err(MarkovError::Normalization(error)) if matches!(*error,
                symrs::transform::TransformError::ResourceLimited(symrs::transform::ResourceLimit::PowerExponent { limit: 4, actual: 5 })
            ))
        );
        assert!(DiscreteMarkovChain::new(matrix).is_ok());
    }

    #[test]
    fn absolute_gap_accounts_for_negative_nonstationary_modes() {
        let chain =
            DiscreteMarkovChain::new(rows([[rat(1, 10), rat(9, 10)], [rat(9, 10), rat(1, 10)]]))
                .unwrap();
        assert_same(chain.spectral_gap(&Symbol::new("r")).unwrap(), rat(1, 5));
        let gap = chain.numeric_spectral_gap().unwrap();
        assert_eq!(&gap.lower, rat(1, 5).as_rational().unwrap());
        assert_eq!(gap.lower, gap.upper);
        let cheeger = chain.cheeger_bounds().unwrap();
        assert_eq!(&cheeger.gap.upper, rat(9, 5).as_rational().unwrap());
    }

    #[test]
    fn fundamental_and_passage_scale_along_absorbing_paths() {
        for n in [18usize, 36, 72] {
            let steps = (0..n).flat_map(|i| [(i, i, rat(1, 2)), (i, i + 1, rat(1, 2))]);
            let matrix =
                SymbolicExprMatrix::from_triplets(n + 1, n + 1, steps.chain([(n, n, one())]))
                    .unwrap();
            let chain = DiscreteMarkovChain::new(matrix).unwrap();
            let visits = chain.fundamental_matrix().unwrap();
            let times = chain.mean_first_passage_times().unwrap();
            assert_eq!(visits.shape(), (n, n));
            for (i, row) in times.iter().enumerate() {
                for (j, time) in row.iter().enumerate() {
                    if i < n && j < n {
                        assert_eq!(
                            visits.entry(i, j).unwrap(),
                            if i <= j { int(2) } else { zero() }
                        );
                    }
                    let expected = if j > i {
                        MeanTime::Finite(Expr::integer(2 * (j - i)))
                    } else if i == n && j == n {
                        MeanTime::Finite(one())
                    } else {
                        MeanTime::Infinite
                    };
                    assert_eq!(*time, expected);
                }
            }
        }
    }

    #[test]
    fn all_pairs_and_kemeny_scale_on_directed_continuous_cycles() {
        for n in [17usize, 33, 65] {
            let rates = (0..n).flat_map(|i| [(i, i, int(-2)), (i, (i + 1) % n, int(2))]);
            let chain =
                ContinuousMarkovChain::new(SymbolicExprMatrix::from_triplets(n, n, rates).unwrap())
                    .unwrap();
            let times = chain.mean_first_passage_times().unwrap();
            for (i, row) in times.iter().enumerate() {
                for (j, time) in row.iter().enumerate() {
                    let jumps = if j > i { j - i } else { n + j - i };
                    assert_eq!(*time, MeanTime::Finite(Expr::rational(jumps, 2).unwrap()));
                }
            }
            assert_eq!(
                chain.kemeny_constant().unwrap(),
                Expr::rational(n - 1, 4).unwrap()
            );
        }
    }

    #[test]
    fn multiple_closed_classes_and_mixed_entry_points_match_killed_solves() {
        let chain = ContinuousMarkovChain::new(rows(
            [
                [-3, 1, 0, 0, 0, 2],
                [0, -4, 1, 3, 0, 0],
                [0, 0, -2, 2, 0, 0],
                [0, 0, 1, -1, 0, 0],
                [0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 1, -1],
            ]
            .map(|row| row.map(int)),
        ))
        .unwrap();
        let times = chain.mean_first_passage_times().unwrap();
        for (j, _) in times.iter().enumerate() {
            let column = chain.expected_hitting_times(j).unwrap();
            for (i, (row, killed)) in times.iter().zip(column).enumerate() {
                if i != j {
                    assert_eq!(row[j], killed);
                }
            }
        }
        assert_eq!(times[2][2], MeanTime::Finite(rat(3, 2)));
        assert_eq!(times[4][4], MeanTime::Infinite);
    }

    #[test]
    fn conductance_prunes_paths_beyond_machine_word_size() {
        for n in [17usize, 35, 69] {
            let edges = (0..n - 1).flat_map(|i| [(i, i + 1, rat(1, 4)), (i + 1, i, rat(1, 4))]);
            let loops = (0..n).map(|i| {
                (
                    i,
                    i,
                    if i == 0 || i + 1 == n {
                        rat(3, 4)
                    } else {
                        rat(1, 2)
                    },
                )
            });
            let matrix = SymbolicExprMatrix::from_triplets(n, n, edges.chain(loops)).unwrap();
            let chain = DiscreteMarkovChain::new(matrix).unwrap();
            let limits = ConductanceLimits::default().with_max_search_nodes(8 * n);
            let bounds = chain.cheeger_bounds_with_limits(limits).unwrap();
            assert_eq!(
                &bounds.conductance,
                Expr::rational(1, 4 * (n / 2))
                    .unwrap()
                    .as_rational()
                    .unwrap()
            );
            assert!(matches!(
                chain.cheeger_bounds_with_limits(limits.with_max_search_nodes(1)),
                Err(MarkovError::ConductanceLimit { limit: 1 })
            ));
        }
    }

    #[test]
    fn uniform_dense_conductance_has_a_root_certificate() {
        for n in [17usize, 32, 65] {
            let p = Expr::rational(1, n).unwrap();
            let matrix = SymbolicExprMatrix::from_rows(vec![vec![p; n]; n]).unwrap();
            let chain = DiscreteMarkovChain::new(matrix).unwrap();
            let limits = ConductanceLimits::default().with_max_search_nodes(1);
            let bounds = chain.cheeger_bounds_with_limits(limits).unwrap();
            assert_eq!(
                &bounds.conductance,
                Expr::rational(n.div_ceil(2), n)
                    .unwrap()
                    .as_rational()
                    .unwrap()
            );
        }
    }

    #[test]
    fn weighted_cut_bounds_agree_with_exhaustive_small_graphs() {
        for n in 3..=8usize {
            let masses: Vec<_> = (0..n).map(|i| 1 + (7 * i + n) % 5).collect();
            let total: usize = masses.iter().sum();
            let weight = |i: usize, j: usize| {
                if i == j {
                    0
                } else {
                    usize::from(i.abs_diff(j) == 1) + (i * j + i + j + n) % 4
                }
            };
            let rows = masses
                .iter()
                .enumerate()
                .map(|(i, &mass)| {
                    let degree: usize = (0..n).map(|j| weight(i, j)).sum();
                    (0..n)
                        .map(|j| {
                            if i == j {
                                neg(Expr::rational(degree, mass).unwrap())
                            } else {
                                Expr::rational(weight(i, j), mass).unwrap()
                            }
                        })
                        .collect()
                })
                .collect();
            let chain =
                ContinuousMarkovChain::new(SymbolicExprMatrix::from_rows(rows).unwrap()).unwrap();
            let reference = (1..(1usize << n) - 1)
                .map(|mask| {
                    let inside = |i: &usize| mask & (1 << *i) != 0;
                    let mass: usize = (0..n).filter(inside).map(|i| masses[i]).sum();
                    let flow: usize = (0..n)
                        .filter(inside)
                        .map(|i| {
                            (0..n)
                                .filter(|j| !inside(j))
                                .map(|j| weight(i, j))
                                .sum::<usize>()
                        })
                        .sum();
                    num_rational::BigRational::new(flow.into(), mass.min(total - mass).into())
                })
                .min()
                .unwrap();
            assert_eq!(chain.cheeger_bounds().unwrap().conductance, reference);
        }
    }

    fn rows<const R: usize, const C: usize>(entries: [[Expr; C]; R]) -> SymbolicExprMatrix {
        SymbolicExprMatrix::from_rows(entries.into_iter().map(Vec::from).collect()).unwrap()
    }

    fn finite(value: &MeanTime) -> Expr {
        let MeanTime::Finite(value) = value else {
            panic!("expected a finite hitting time");
        };
        value.clone()
    }

    fn assert_same(actual: Expr, expected: Expr) {
        let residual = algebra::normalize(
            &sub(actual.clone(), expected.clone()),
            TransformLimits::unbounded(),
        )
        .unwrap();
        assert!(
            is_zero(&residual),
            "{actual} differs from {expected}: {residual}"
        );
    }
}
