//! d-dimensional Dirac algebra, Clifford contraction, and exact gamma traces.
//!
//! Traces use the convention Tr(1) = 4 and are computed recursively with the
//! Caianiello/Wick contraction formula. Slashed momenta are handled natively and
//! Lorentz dummy indices are contracted by the abstract-index tensor engine, so
//! the same code covers four and symbolic d dimensions.

use symrs_core::Expr;
use thiserror::Error;

use crate::index::{Dimension, Dimensions, Index, IndexPosition, IndexSpace};
use crate::kinematics::Momentum;
use crate::tensor::{TensorError, TensorExpr, TensorFactor, TensorTerm};

mod chiral;

/// Prescription for gamma5 in Dirac traces and dummy-index contractions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Gamma5Scheme {
    /// Use the legacy nonchiral algebra; never assign a value to a chiral trace.
    #[default]
    StrictNoChiral,
    /// Use the anticommuting physical gamma5, requiring exactly four dimensions.
    FourDim,
    /// Anticommute gamma5; outside exactly four dimensions reject ambiguous odd traces.
    Ndr,
    /// Replace axial currents and standalone gamma5 by epsilon–Clifford products.
    Larin,
    /// Anticommute with physical gammas and commute with evanescent gammas.
    Bmhv,
}
/// One element of a Dirac chain.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum DiracElement {
    /// A gamma matrix carrying a Lorentz index.
    Gamma(Index),
    /// A slashed momentum p_slash.
    Slash(Momentum),
    /// The fifth gamma matrix.
    Gamma5,
    /// The left chiral projector (1 - gamma5) / 2.
    ProjL,
    /// The right chiral projector (1 + gamma5) / 2.
    ProjR,
}

/// Errors raised by Dirac algebra.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum DiracError {
    /// The caller cancelled this operation or reached its deadline.
    #[error(transparent)]
    Cancelled(#[from] symrs_core::Cancelled),
    /// A gamma matrix was given a non-Lorentz index.
    #[error("Dirac gamma matrices require Lorentz indices, found {0}")]
    NonLorentzGamma(IndexSpace),
    /// Traces with gamma5 or chiral projectors need an epsilon-tensor convention.
    #[error("gamma5 and chiral-projector traces are not supported in symbolic d")]
    ChiralTraceUnsupported,
    /// A contraction crossed gamma5 or a chiral projector.
    #[error("gamma contraction across gamma5 or a chiral projector is not supported")]
    ChiralContractionUnsupported,
    /// A contraction sandwiched a lower-index gamma matrix.
    #[error("gamma-index contraction requires upper-index gamma matrices in between")]
    LowerGammaInSandwich,
    /// The FourDim scheme requires dimension exactly four.
    #[error("the FourDim gamma5 scheme requires Lorentz dimension 4, found {0}")]
    FourDimRequiresFour(Dimension),
    /// Anticommuting gamma5 does not define this odd trace away from four dimensions.
    #[error(
        "ambiguous NDR trace with an odd number of gamma5 matrices and at least four gamma matrices away from d = 4; select Larin or BMHV"
    )]
    NdrAmbiguousTrace,
    /// A tensor contraction failed.
    #[error(transparent)]
    Tensor(TensorError),
}

impl From<TensorError> for DiracError {
    fn from(error: TensorError) -> Self {
        match error {
            TensorError::Cancelled(reason) => Self::Cancelled(reason),
            other => Self::Tensor(other),
        }
    }
}

/// A product of Dirac elements with a scalar coefficient.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiracChain {
    coefficient: Expr,
    elements: Vec<DiracElement>,
}

impl DiracChain {
    /// Creates a chain from elements, validating every gamma index.
    pub fn new(elements: Vec<DiracElement>) -> Result<Self, DiracError> {
        for element in &elements {
            if let DiracElement::Gamma(index) = element
                && !index.space().is_lorentz()
            {
                return Err(DiracError::NonLorentzGamma(index.space()));
            }
        }
        Ok(Self {
            coefficient: Expr::integer(1),
            elements,
        })
    }

    /// Creates a scalar chain.
    pub fn scalar(coefficient: Expr) -> Self {
        Self {
            coefficient,
            elements: Vec::new(),
        }
    }

    /// Creates a single gamma matrix.
    pub fn gamma(index: Index) -> Result<Self, DiracError> {
        Self::new(vec![DiracElement::Gamma(index)])
    }

    /// Creates a single slashed momentum.
    pub fn slash(momentum: Momentum) -> Self {
        Self {
            coefficient: Expr::integer(1),
            elements: vec![DiracElement::Slash(momentum)],
        }
    }

    /// Creates gamma5.
    pub fn gamma5() -> Self {
        Self {
            coefficient: Expr::integer(1),
            elements: vec![DiracElement::Gamma5],
        }
    }

    /// Creates the left chiral projector.
    pub fn proj_l() -> Self {
        Self {
            coefficient: Expr::integer(1),
            elements: vec![DiracElement::ProjL],
        }
    }

    /// Creates the right chiral projector.
    pub fn proj_r() -> Self {
        Self {
            coefficient: Expr::integer(1),
            elements: vec![DiracElement::ProjR],
        }
    }

    /// Returns the coefficient.
    pub fn coefficient(&self) -> &Expr {
        &self.coefficient
    }

    /// Returns the Dirac elements.
    pub fn elements(&self) -> &[DiracElement] {
        &self.elements
    }

    /// Returns whether the chain has no elements.
    pub fn is_empty(&self) -> bool {
        self.elements.is_empty()
    }

    /// Returns the number of Dirac elements.
    pub fn len(&self) -> usize {
        self.elements.len()
    }

    /// Multiplies the coefficient by a scalar.
    pub fn scale(&self, coefficient: Expr) -> Self {
        Self {
            coefficient: Expr::mul([self.coefficient.clone(), coefficient]),
            elements: self.elements.clone(),
        }
    }

    /// Multiplies two chains.
    pub fn product(&self, other: &Self) -> Self {
        let mut elements = self.elements.clone();
        elements.extend(other.elements.clone());
        Self {
            coefficient: Expr::mul([self.coefficient.clone(), other.coefficient.clone()]),
            elements,
        }
    }

    /// Contracts every internal gamma dummy index with the Clifford identities.
    pub fn contract_dummy(&self, dimensions: &Dimensions) -> Result<DiracSum, DiracError> {
        let mut work = vec![DiracTerm::new(
            self.coefficient.clone(),
            TensorExpr::one(),
            Self {
                coefficient: Expr::integer(1),
                elements: self.elements.clone(),
            },
        )];
        let mut reduced = Vec::new();
        while let Some(term) = work.pop() {
            let elements = term.chain.elements();
            if let Some((first, second)) = find_dummy_pair(elements) {
                let prefix = elements[..first].to_vec();
                let middle = elements[first + 1..second].to_vec();
                let suffix = elements[second + 1..].to_vec();
                for (coefficient, sandwich) in contract_sandwich(&middle, dimensions)? {
                    let mut new_elements = prefix.clone();
                    new_elements.extend(sandwich);
                    new_elements.extend(suffix.clone());
                    let chain = Self::new(new_elements)?;
                    work.push(DiracTerm::new(
                        Expr::mul([term.coefficient().clone(), coefficient]),
                        term.tensors().clone(),
                        chain,
                    ));
                }
            } else {
                reduced.push(term);
            }
        }
        let mut sum = DiracSum::zero();
        for term in reduced {
            let normalized = anticommute_normalize(&term.chain)?;
            for normalized_term in normalized.terms() {
                let tensors = term.tensors().mul(normalized_term.tensors());
                sum.push_expanded(
                    Expr::mul([
                        term.coefficient().clone(),
                        normalized_term.coefficient().clone(),
                    ]),
                    tensors,
                    normalized_term.chain().clone(),
                );
            }
        }
        sum.combine_like_terms();
        Ok(sum)
    }

    /// Contracts internal dummy indices with an explicit gamma5 prescription.
    pub fn contract_dummy_with_scheme(
        &self,
        dimensions: &Dimensions,
        scheme: Gamma5Scheme,
    ) -> Result<DiracSum, DiracError> {
        if scheme == Gamma5Scheme::StrictNoChiral {
            return self.contract_dummy(dimensions);
        }
        let words =
            chiral::contract_dummy(self.elements(), self.coefficient(), dimensions, scheme)?;
        let mut result = DiracSum::zero();
        for (coefficient, tensors, elements) in words {
            for term in Self::new(elements)?.anticommute()?.terms() {
                result.push_expanded(
                    Expr::mul([coefficient.clone(), term.coefficient().clone()]),
                    tensors.mul(term.tensors()).contract(dimensions)?,
                    term.chain().clone(),
                );
            }
        }
        result.canonicalize();
        Ok(result)
    }

    /// Reduces the chain to a canonical Clifford-ordered sum.
    pub fn anticommute(&self) -> Result<DiracSum, DiracError> {
        anticommute_normalize(self)
    }

    fn with_coefficient(&self, coefficient: Expr) -> Self {
        Self {
            coefficient,
            elements: self.elements.clone(),
        }
    }
}

/// One term of a Dirac sum: a tensor coefficient times a Dirac chain.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiracTerm {
    coefficient: Expr,
    tensors: TensorExpr,
    chain: DiracChain,
}

impl DiracTerm {
    /// Creates a term from a coefficient, tensor coefficient, and chain.
    pub fn new(coefficient: Expr, tensors: TensorExpr, chain: DiracChain) -> Self {
        Self {
            coefficient,
            tensors,
            chain: chain.with_coefficient(Expr::integer(1)),
        }
    }

    /// Returns the scalar coefficient.
    pub fn coefficient(&self) -> &Expr {
        &self.coefficient
    }

    /// Returns the tensor coefficient.
    pub fn tensors(&self) -> &TensorExpr {
        &self.tensors
    }

    /// Returns the Dirac chain.
    pub fn chain(&self) -> &DiracChain {
        &self.chain
    }
}

/// A sum of Dirac terms.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DiracSum {
    terms: Vec<DiracTerm>,
}

impl DiracSum {
    /// Creates the zero sum.
    pub fn zero() -> Self {
        Self { terms: Vec::new() }
    }

    /// Creates a scalar sum.
    pub fn scalar(value: Expr) -> Self {
        Self {
            terms: vec![DiracTerm::new(
                value,
                TensorExpr::one(),
                DiracChain::scalar(Expr::integer(1)),
            )],
        }
    }

    /// Creates a sum containing one term.
    pub fn from_term(term: DiracTerm) -> Self {
        Self { terms: vec![term] }
    }

    /// Returns the terms.
    pub fn terms(&self) -> &[DiracTerm] {
        &self.terms
    }

    /// Returns whether every term has zero coefficient.
    pub fn is_zero(&self) -> bool {
        self.terms
            .iter()
            .all(|term| *term.coefficient() == Expr::integer(0))
    }

    /// Adds two sums.
    pub fn add(&self, other: &Self) -> Self {
        let mut terms = self.terms.clone();
        terms.extend(other.terms.clone());
        Self { terms }
    }

    /// Multiplies every term by a scalar.
    pub fn scale(&self, coefficient: Expr) -> Self {
        Self {
            terms: self
                .terms
                .iter()
                .map(|term| {
                    DiracTerm::new(
                        Expr::mul([term.coefficient.clone(), coefficient.clone()]),
                        term.tensors.clone(),
                        term.chain.clone(),
                    )
                })
                .collect(),
        }
    }

    fn push_expanded(&mut self, coefficient: Expr, tensors: TensorExpr, chain: DiracChain) {
        for tensor_term in tensors.terms() {
            let term_coefficient =
                Expr::mul([coefficient.clone(), tensor_term.coefficient().clone()]);
            self.terms.push(DiracTerm::new(
                term_coefficient,
                TensorExpr::from_term(TensorTerm::new(
                    Expr::integer(1),
                    tensor_term.factors().to_vec(),
                )),
                chain.clone(),
            ));
        }
    }

    /// Combines algebraically identical terms.
    pub fn canonicalize(&mut self) {
        self.combine_like_terms();
    }

    fn combine_like_terms(&mut self) {
        let mut combined: std::collections::BTreeMap<(Vec<TensorFactor>, Vec<DiracElement>), Expr> =
            std::collections::BTreeMap::new();
        for term in self.terms.drain(..) {
            for tensor_term in term.tensors.terms() {
                let mut factors = tensor_term.factors().to_vec();
                factors.sort();
                let key = (factors, term.chain.elements().to_vec());
                let coefficient =
                    Expr::mul([term.coefficient.clone(), tensor_term.coefficient().clone()]);
                combined
                    .entry(key)
                    .and_modify(|existing| *existing += &coefficient)
                    .or_insert(coefficient);
            }
        }
        self.terms = combined
            .into_iter()
            .filter_map(|((factors, elements), coefficient)| {
                (coefficient != Expr::integer(0)).then(|| {
                    DiracTerm::new(
                        coefficient,
                        TensorExpr::from_term(TensorTerm::new(Expr::integer(1), factors)),
                        DiracChain {
                            coefficient: Expr::integer(1),
                            elements,
                        },
                    )
                })
            })
            .collect();
    }
}

fn find_dummy_pair(elements: &[DiracElement]) -> Option<(usize, usize)> {
    for first in 0..elements.len() {
        let DiracElement::Gamma(left) = &elements[first] else {
            continue;
        };
        for (second, element) in elements.iter().enumerate().skip(first + 1) {
            let DiracElement::Gamma(right) = element else {
                continue;
            };
            if left.space() == IndexSpace::Lorentz
                && left.same_leg(right)
                && left.position() != right.position()
            {
                return Some((first, second));
            }
        }
    }
    None
}

fn contract_sandwich(
    middle: &[DiracElement],
    dimensions: &Dimensions,
) -> Result<Vec<(Expr, Vec<DiracElement>)>, DiracError> {
    if middle.is_empty() {
        return Ok(vec![(
            dimensions.dimension(IndexSpace::Lorentz),
            Vec::new(),
        )]);
    }
    let first = middle[0].clone();
    match &first {
        DiracElement::Gamma5 | DiracElement::ProjL | DiracElement::ProjR => {
            return Err(DiracError::ChiralContractionUnsupported);
        }
        DiracElement::Gamma(index) if index.position() != IndexPosition::Upper => {
            return Err(DiracError::LowerGammaInSandwich);
        }
        DiracElement::Gamma(_) | DiracElement::Slash(_) => {}
    }
    let rest = &middle[1..];
    let mut results = Vec::new();
    let mut first_term = rest.to_vec();
    first_term.push(first.clone());
    results.push((Expr::integer(2), first_term));
    for (coefficient, elements) in contract_sandwich(rest, dimensions)? {
        let mut term = vec![first.clone()];
        term.extend(elements);
        results.push((Expr::mul([Expr::integer(-1), coefficient]), term));
    }
    Ok(results)
}

fn anticommute_normalize(chain: &DiracChain) -> Result<DiracSum, DiracError> {
    let variants = normalize_runs(chain.elements())?;
    let mut sum = DiracSum::zero();
    for (coefficient, factors, elements) in variants {
        let tensors = if factors.is_empty() {
            TensorExpr::one()
        } else {
            TensorExpr::from_term(TensorTerm::new(Expr::integer(1), factors))
        };
        sum.push_expanded(coefficient, tensors, DiracChain::new(elements)?);
    }
    sum.combine_like_terms();
    Ok(sum.scale(chain.coefficient().clone()))
}

type NormalizedRun = (Expr, Vec<TensorFactor>, Vec<DiracElement>);

fn normalize_runs(elements: &[DiracElement]) -> Result<Vec<NormalizedRun>, DiracError> {
    let mut start = 0;
    while start < elements.len() {
        if !matches!(&elements[start], DiracElement::Gamma(_)) {
            start += 1;
            continue;
        }
        let mut end = start;
        while end < elements.len()
            && matches!(
                &elements[end],
                DiracElement::Gamma(index) if index.position() == IndexPosition::Upper
            )
        {
            end += 1;
        }
        if end - start < 2 {
            start = end.max(start + 1);
            continue;
        }
        let run: Vec<Index> = elements[start..end]
            .iter()
            .filter_map(|element| match element {
                DiracElement::Gamma(index) => Some(index.clone()),
                _ => None,
            })
            .collect();
        if run.windows(2).all(|pair| pair[0] <= pair[1]) {
            start = end;
            continue;
        }
        let mut results = Vec::new();
        for (coefficient, factors, sorted) in sort_run(run)? {
            let mut new_elements = elements[..start].to_vec();
            new_elements.extend(sorted.into_iter().map(DiracElement::Gamma));
            new_elements.extend(elements[end..].iter().cloned());
            for (tail_coefficient, tail_factors, tail_elements) in normalize_runs(&new_elements)? {
                let mut combined_factors = factors.clone();
                combined_factors.extend(tail_factors);
                results.push((
                    Expr::mul([coefficient.clone(), tail_coefficient]),
                    combined_factors,
                    tail_elements,
                ));
            }
        }
        return Ok(results);
    }
    Ok(vec![(Expr::integer(1), Vec::new(), elements.to_vec())])
}

type SortedRun = (Expr, Vec<TensorFactor>, Vec<Index>);

fn sort_run(gammas: Vec<Index>) -> Result<Vec<SortedRun>, DiracError> {
    if gammas.windows(2).all(|pair| pair[0] <= pair[1]) {
        return Ok(vec![(Expr::integer(1), Vec::new(), gammas)]);
    }
    let Some(position) = gammas.windows(2).position(|pair| pair[0] > pair[1]) else {
        return Ok(vec![(Expr::integer(1), Vec::new(), gammas)]);
    };
    let left = gammas[position].clone();
    let right = gammas[position + 1].clone();
    let mut results = Vec::new();
    let mut removed = gammas[..position].to_vec();
    removed.extend(gammas[position + 2..].iter().cloned());
    let metric = TensorExpr::metric(left.clone(), right.clone())?;
    if let Some(metric) = metric.terms().first() {
        for (coefficient, mut factors, sorted) in sort_run(removed)? {
            factors.extend_from_slice(metric.factors());
            results.push((Expr::mul([Expr::integer(2), coefficient]), factors, sorted));
        }
    }
    let mut swapped = gammas[..position].to_vec();
    swapped.push(right);
    swapped.push(left);
    swapped.extend(gammas[position + 2..].iter().cloned());
    for (coefficient, factors, sorted) in sort_run(swapped)? {
        results.push((Expr::mul([Expr::integer(-1), coefficient]), factors, sorted));
    }
    Ok(results)
}

/// Computes an exact Dirac trace without choosing a gamma5 convention.
/// This preserves the legacy rejection of chiral traces.
pub fn dirac_trace(chain: &DiracChain, dimension: &Dimension) -> Result<TensorExpr, DiracError> {
    dirac_trace_with_scheme(chain, dimension, Gamma5Scheme::StrictNoChiral)
}

/// Computes a Dirac trace with `Tr(1) = 4` and an explicit gamma5 prescription.
/// The resulting Lorentz tensors are already contracted in the supplied dimension.
pub fn dirac_trace_with_scheme(
    chain: &DiracChain,
    dimension: &Dimension,
    scheme: Gamma5Scheme,
) -> Result<TensorExpr, DiracError> {
    chiral::trace(chain.elements(), chain.coefficient(), dimension, scheme)
}
