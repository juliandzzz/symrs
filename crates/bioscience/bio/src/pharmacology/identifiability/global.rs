use std::collections::{BTreeSet, HashSet};

use symrs::{RationalFunction, Symbol};
use symrs_stats::algebraic::RationalModel;

use super::jets::{Completion, JetAnalysis, LocalAnalysis, LocalIdentifiability, variables};
use super::{
    INTERNAL_SYMBOL_PREFIX, IdentifiabilityError, IdentifiabilityLimits, RationalOde, Result,
};

/// Generic classification over the complex numbers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GlobalIdentifiability {
    GloballyIdentifiable,
    /// Exactly `degree` distinct values of this parameter are generically possible.
    LocallyButNotGloballyIdentifiable {
        degree: u32,
    },
    Unidentifiable,
}

/// An exact generic classification for each parameter, not the degree of the
/// entire augmented tuple. Nuisance states can remain unidentifiable.
#[derive(Clone, Debug)]
pub struct GlobalAnalysis {
    local: LocalAnalysis,
    parameters: Vec<(Symbol, GlobalIdentifiability)>,
}

impl GlobalAnalysis {
    pub const fn local(&self) -> &LocalAnalysis {
        &self.local
    }

    pub fn parameters(&self) -> &[(Symbol, GlobalIdentifiability)] {
        &self.parameters
    }
}

impl RationalOde {
    /// Computes each parameter's degree over the differential field of known
    /// time, inputs and readouts. Degree one is the exact generic global criterion.
    ///
    /// The finite jet field used for elimination is certified to be closed under
    /// differentiation after adjoining the remaining (free) input jets.
    pub fn analyze_global(&self, limits: IdentifiabilityLimits) -> Result<GlobalAnalysis> {
        let analysis = self.analyze_jets(&[], Completion::DifferentialField, limits)?;
        let data = StableJetData::new(self.augmented_symbols(), &analysis);
        let parameters = analysis
            .local
            .parameters()
            .iter()
            .map(|(symbol, local)| {
                let classification = match local {
                    LocalIdentifiability::Unidentifiable => GlobalIdentifiability::Unidentifiable,
                    LocalIdentifiability::LocallyIdentifiable => {
                        data.classify(RationalFunction::variable(symbol.clone()), limits)?
                    }
                };
                Ok((symbol.clone(), classification))
            })
            .collect::<Result<_>>()?;
        Ok(GlobalAnalysis {
            local: analysis.local,
            parameters,
        })
    }

    /// Classifies a rational function of model parameters by its exact generic
    /// degree over the output differential field, without requiring the individual
    /// factors or any nuisance state to be identifiable.
    pub fn analyze_combination(
        &self,
        combination: &RationalFunction,
        limits: IdentifiabilityLimits,
    ) -> Result<GlobalIdentifiability> {
        let analysis = self.analyze_jets(&[], Completion::DifferentialField, limits)?;
        if !analysis.local.identifies_combination(combination, limits)? {
            return Ok(GlobalIdentifiability::Unidentifiable);
        }
        StableJetData::new(self.augmented_symbols(), &analysis)
            .classify(combination.clone(), limits)
    }
}

struct StableJetData {
    prefix: JetData,
    complete: JetData,
}

impl StableJetData {
    fn new<'a>(augmented: impl Iterator<Item = &'a Symbol>, analysis: &JetAnalysis) -> Self {
        let augmented: BTreeSet<_> = augmented.collect();
        Self {
            prefix: JetData::new(&augmented, &analysis.jets[..analysis.prefix_len]),
            complete: JetData::new(&augmented, &analysis.jets),
        }
    }

    fn classify(
        &self,
        candidate: RationalFunction,
        limits: IdentifiabilityLimits,
    ) -> Result<GlobalIdentifiability> {
        // The previous layer has the same transcendence degree, so the candidate
        // is already algebraic over it. If degree one, enlarging the field cannot
        // reverse this. Otherwise the lookahead can remove finite ambiguity.
        let early = self.prefix.classify(candidate.clone(), limits)?;
        if early == GlobalIdentifiability::GloballyIdentifiable || self.prefix == self.complete {
            return Ok(early);
        }
        self.complete.classify(candidate, limits)
    }
}

#[derive(PartialEq, Eq)]
struct JetData {
    source: Vec<Symbol>,
    data: Vec<(Symbol, RationalFunction)>,
}

impl JetData {
    fn new(augmented: &BTreeSet<&Symbol>, jets: &[RationalFunction]) -> Self {
        let known: BTreeSet<_> = jets
            .iter()
            .flat_map(variables)
            .filter(|&symbol| !augmented.contains(symbol))
            .cloned()
            .collect();
        let source = augmented
            .iter()
            .copied()
            .cloned()
            .chain(known.iter().cloned())
            .collect();
        let mut data = Vec::new();
        // Why: RationalFunction Eq/Hash inspect only its immutable compact core; OnceLock caches sparse views.
        #[allow(clippy::mutable_key_type)]
        let mut seen = HashSet::new();
        for function in known
            .into_iter()
            .map(RationalFunction::variable)
            .chain(jets.iter().cloned())
        {
            if function.as_rational().is_none() && seen.insert(function.clone()) {
                data.push((
                    Symbol::new(format!("{INTERNAL_SYMBOL_PREFIX}data:{}", data.len())),
                    function,
                ));
            }
        }
        Self { source, data }
    }

    fn classify(
        &self,
        candidate: RationalFunction,
        limits: IdentifiabilityLimits,
    ) -> Result<GlobalIdentifiability> {
        if candidate.as_rational().is_some() {
            return Ok(GlobalIdentifiability::GloballyIdentifiable);
        }
        // Eliminate the source variables from the saturated graph of (data, candidate).
        // The extra observable sorts first in lex order. Its least positive degree
        // among the reduced basis rows is the minimal polynomial degree over the
        // fraction field of the data image: the pure-data rows reduce its coefficients.
        let target = Symbol::new(format!("{INTERNAL_SYMBOL_PREFIX}candidate"));
        let mut observables = self.data.clone();
        observables.push((target.clone(), candidate));
        let ideal = RationalModel::new(self.source.clone(), observables)?
            .implicit_ideal(limits.algebraic)?;
        let degree = ideal
            .generators()
            .iter()
            .filter_map(|polynomial| {
                if polynomial.variables().first() != Some(&target) {
                    return None;
                }
                polynomial
                    .terms()
                    .map(|(powers, _)| powers[0])
                    .max()
                    .filter(|&degree| degree > 0)
            })
            .min()
            .ok_or(IdentifiabilityError::Certificate(
                "a locally identifiable coordinate has no algebraic relation",
            ))?;
        Ok(if degree == 1 {
            GlobalIdentifiability::GloballyIdentifiable
        } else {
            GlobalIdentifiability::LocallyButNotGloballyIdentifiable { degree }
        })
    }
}
