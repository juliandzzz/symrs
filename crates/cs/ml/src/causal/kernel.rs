//! Symbolic observational kernels and their exact finite-support evaluation.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::sync::Arc;

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs::Expr;
use symrs_stats::graphical::{Factor, FactorError, FactorGraph};
use thiserror::Error;

/// An observational estimand for a joint or conditional interventional query.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Estimand {
    observations: Vec<String>,
    outcomes: Vec<String>,
    interventions: Vec<String>,
    given: Vec<String>,
    kernel: Arc<Kernel>,
}

/// An observational probability expression. Each sum binds its variables only
/// within its integrand, even when a variable also occurs free elsewhere.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Kernel {
    /// The joint observational marginal on the named variables; `P()` is one.
    Marginal(Vec<String>),
    Sum {
        variables: Vec<String>,
        integrand: Arc<Kernel>,
    },
    Product(Vec<Arc<Kernel>>),
    Ratio {
        numerator: Arc<Kernel>,
        denominator: Arc<Kernel>,
    },
}

/// A normalized, strictly positive, finite joint law with exact rational masses.
#[derive(Clone, Debug)]
pub struct ObservationalLaw {
    by_name: BTreeMap<String, usize>,
    cardinalities: Vec<usize>,
    factors: FactorGraph,
}

/// An invalid observational table or an assignment outside the estimand's domain.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum EvaluationError {
    #[error("duplicate observational axis {0:?}")]
    DuplicateAxis(String),
    #[error("observational mass at index {0} must be a positive, normalized rational")]
    InvalidMass(usize),
    #[error("observational masses must sum to one")]
    TotalMass,
    #[error("observational table axes must match the graph vertices")]
    AxesMismatch,
    #[error("expected exactly one state for each outcome, intervention, and conditioning variable")]
    AssignmentScope,
    #[error("state {state} for {variable:?} is outside 0..{cardinality}")]
    StateOutOfRange {
        variable: String,
        state: usize,
        cardinality: usize,
    },
    #[error(transparent)]
    Factor(#[from] FactorError),
}

impl Estimand {
    /// The outcome variables of the query.
    pub fn outcomes(&self) -> &[String] {
        &self.outcomes
    }

    /// Intervention variables, including those that the resulting kernel ignores.
    pub fn interventions(&self) -> &[String] {
        &self.interventions
    }

    /// The original conditioning variables, including observations exchanged for interventions.
    pub fn given(&self) -> &[String] {
        &self.given
    }

    /// The symbolic expression in observational marginals, sums, products and ratios.
    pub fn kernel(&self) -> &Kernel {
        &self.kernel
    }

    /// Evaluates a point of the estimand exactly. Supply one state for every
    /// outcome, intervention, and conditioning variable, in any order. States are zero-indexed.
    /// The law must have exactly the graph's axes; compatibility with the causal
    /// graph is the caller's assumption, not checked by this arithmetic routine.
    pub fn evaluate(
        &self,
        law: &ObservationalLaw,
        states: &[(&str, usize)],
    ) -> Result<BigRational, EvaluationError> {
        law.check_axes(&self.observations)?;
        let mut assignment: BTreeMap<_, _> = states.iter().copied().collect();
        let expected = self
            .outcomes
            .iter()
            .chain(&self.interventions)
            .chain(&self.given);
        if states.len() != assignment.len()
            || assignment.len() != expected.clone().count()
            || !expected
                .clone()
                .all(|name| assignment.contains_key(name.as_str()))
        {
            return Err(EvaluationError::AssignmentScope);
        }
        for (&name, &state) in &assignment {
            let cardinality = law.cardinality(name);
            if state >= cardinality {
                return Err(EvaluationError::StateOutOfRange {
                    variable: name.to_owned(),
                    state,
                    cardinality,
                });
            }
        }
        self.kernel.evaluate(law, &mut assignment)
    }

    pub(super) fn new(
        observations: Vec<String>,
        outcomes: Vec<String>,
        interventions: Vec<String>,
        given: Vec<String>,
        kernel: Arc<Kernel>,
    ) -> Self {
        Self {
            observations,
            outcomes,
            interventions,
            given,
            kernel,
        }
    }
}

impl fmt::Display for Estimand {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "P({}", self.outcomes.join(", "))?;
        if !self.interventions.is_empty() {
            write!(f, " | do({})", self.interventions.join(", "))?;
        }
        if !self.given.is_empty() {
            let separator = if self.interventions.is_empty() {
                " | "
            } else {
                ", "
            };
            write!(f, "{separator}{}", self.given.join(", "))?;
        }
        write!(f, ") = {}", self.kernel)
    }
}

impl Kernel {
    pub(super) fn marginalize(
        kernel: Arc<Self>,
        names: impl IntoIterator<Item = String>,
    ) -> Arc<Self> {
        let variables: Vec<_> = names.into_iter().collect();
        if variables.is_empty() {
            return kernel;
        }
        if let Self::Marginal(axes) = kernel.as_ref() {
            let filtered = axes
                .iter()
                .filter(|name| !variables.contains(name))
                .cloned()
                .collect();
            return Arc::new(Self::Marginal(filtered));
        }
        Arc::new(Self::Sum {
            variables,
            integrand: kernel,
        })
    }

    pub(super) fn product(mut factors: Vec<Arc<Self>>) -> Arc<Self> {
        if factors.len() == 1 {
            return factors.pop().expect("one factor");
        }
        Arc::new(Self::Product(factors))
    }

    pub(super) fn ratio(numerator: Arc<Self>, denominator: Arc<Self>) -> Arc<Self> {
        if matches!(denominator.as_ref(), Self::Marginal(axes) if axes.is_empty()) {
            return numerator;
        }
        Arc::new(Self::Ratio {
            numerator,
            denominator,
        })
    }

    /// ID's rule for augmenting interventions can leave arbitrary values of
    /// extra interventions in the formula (e.g. the napkin graph). On a
    /// compatible law the effect is invariant to those values, so average
    /// over their observational marginal to bind them without a reference state.
    pub(super) fn close_trapdoors(kernel: Arc<Self>, query: &[String]) -> Arc<Self> {
        let mut scopes = BTreeMap::new();
        let free = kernel.free_variables(&mut scopes);
        let extra: Vec<_> = free
            .into_iter()
            .filter(|name| !query.iter().any(|variable| variable == name))
            .map(str::to_owned)
            .collect();
        if extra.is_empty() {
            return kernel;
        }
        let weight = Arc::new(Self::Marginal(extra.clone()));
        Self::marginalize(Self::product(vec![weight, kernel]), extra)
    }

    fn free_variables<'a>(
        &'a self,
        scopes: &mut BTreeMap<*const Self, BTreeSet<&'a str>>,
    ) -> BTreeSet<&'a str> {
        let key = std::ptr::from_ref(self);
        if let Some(known) = scopes.get(&key) {
            return known.clone();
        }
        let variables = match self {
            Self::Marginal(names) => names.iter().map(String::as_str).collect(),
            Self::Sum {
                variables,
                integrand,
            } => {
                let mut free = integrand.free_variables(scopes);
                for bound in variables {
                    free.remove(bound.as_str());
                }
                free
            }
            Self::Product(children) => children
                .iter()
                .flat_map(|term| term.free_variables(scopes))
                .collect(),
            Self::Ratio {
                numerator,
                denominator,
            } => {
                let mut free = numerator.free_variables(scopes);
                free.extend(denominator.free_variables(scopes));
                free
            }
        };
        scopes.insert(key, variables.clone());
        variables
    }

    fn evaluate<'a>(
        &'a self,
        law: &ObservationalLaw,
        assignment: &mut BTreeMap<&'a str, usize>,
    ) -> Result<BigRational, EvaluationError> {
        match self {
            Self::Marginal(axes) => law.marginal(axes, assignment),
            Self::Sum {
                variables,
                integrand,
            } => integrand.sum(variables, law, assignment),
            Self::Product(children) => children.iter().try_fold(BigRational::one(), |acc, term| {
                Ok(acc * term.evaluate(law, assignment)?)
            }),
            Self::Ratio {
                numerator,
                denominator,
            } => Ok(numerator.evaluate(law, assignment)? / denominator.evaluate(law, assignment)?),
        }
    }

    fn sum<'a>(
        &'a self,
        variables: &'a [String],
        law: &ObservationalLaw,
        assignment: &mut BTreeMap<&'a str, usize>,
    ) -> Result<BigRational, EvaluationError> {
        let Some((variable, remaining)) = variables.split_first() else {
            return self.evaluate(law, assignment);
        };
        let previous = assignment.get(variable.as_str()).copied();
        let result = (0..law.cardinality(variable)).try_fold(BigRational::zero(), |acc, state| {
            assignment.insert(variable, state);
            Ok(acc + self.sum(remaining, law, assignment)?)
        });
        if let Some(state) = previous {
            assignment.insert(variable, state);
        } else {
            assignment.remove(variable.as_str());
        }
        result
    }
}

impl fmt::Display for Kernel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Marginal(names) => write!(f, "P({})", names.join(", ")),
            Self::Sum {
                variables,
                integrand,
            } => {
                write!(f, "sum_[{}]({integrand})", variables.join(", "))
            }
            Self::Product(factors) => {
                f.write_str("(")?;
                for (index, factor) in factors.iter().enumerate() {
                    if index != 0 {
                        f.write_str(" * ")?;
                    }
                    write!(f, "{factor}")?;
                }
                f.write_str(")")
            }
            Self::Ratio {
                numerator,
                denominator,
            } => write!(f, "({numerator} / {denominator})"),
        }
    }
}

impl ObservationalLaw {
    /// Creates a joint law with distinct axes and strictly positive masses summing
    /// to one. The table is row-major, with the last listed axis varying fastest.
    pub fn new(axes: &[(&str, usize)], masses: Vec<BigRational>) -> Result<Self, EvaluationError> {
        let mut by_name = BTreeMap::new();
        for (index, &(name, _)) in axes.iter().enumerate() {
            if by_name.insert(name.to_owned(), index).is_some() {
                return Err(EvaluationError::DuplicateAxis(name.to_owned()));
            }
        }
        let cardinalities: Vec<_> = axes.iter().map(|&(_, count)| count).collect();
        let mut weights = Vec::with_capacity(masses.len());
        let mut total = BigRational::zero();
        for (index, mass) in masses.into_iter().enumerate() {
            let weight =
                Expr::from_rational(mass).map_err(|_| EvaluationError::InvalidMass(index))?;
            let rational = weight.as_rational().expect("constructed from a rational");
            if !rational.is_positive() {
                return Err(EvaluationError::InvalidMass(index));
            }
            total += rational;
            weights.push(weight);
        }
        let factor = Factor::new(cardinalities.iter().copied().enumerate().collect(), weights)?;
        if !total.is_one() {
            return Err(EvaluationError::TotalMass);
        }
        let factors = FactorGraph::new(vec![factor])?;
        Ok(Self {
            by_name,
            cardinalities,
            factors,
        })
    }

    fn check_axes(&self, observations: &[String]) -> Result<(), EvaluationError> {
        if self.by_name.len() != observations.len()
            || !observations
                .iter()
                .all(|name| self.by_name.contains_key(name))
        {
            return Err(EvaluationError::AxesMismatch);
        }
        Ok(())
    }

    fn cardinality(&self, name: &str) -> usize {
        self.cardinalities[self.by_name[name]]
    }

    fn marginal(
        &self,
        variables: &[String],
        assignment: &BTreeMap<&str, usize>,
    ) -> Result<BigRational, EvaluationError> {
        if variables.is_empty() {
            return Ok(BigRational::one());
        }
        let evidence: Vec<_> = variables
            .iter()
            .map(|name| (self.by_name[name], assignment[name.as_str()]))
            .collect();
        let fixed: BTreeSet<_> = evidence.iter().map(|&(index, _)| index).collect();
        let order: Vec<_> = (0..self.cardinalities.len())
            .filter(|index| !fixed.contains(index))
            .collect();
        let (_, partition) = self.factors.eliminate(&[], &evidence, &order)?;
        Ok(partition
            .as_rational()
            .expect("finite sums of rationals are rational")
            .clone())
    }
}
