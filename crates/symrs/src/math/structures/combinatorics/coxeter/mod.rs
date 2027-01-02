//! Exact Coxeter systems, Bruhat order, and equal-parameter Hecke algebras.
//!
//! Word operations use the faithful Tits representation, including for
//! infinite systems. Generator indices are zero-based.

mod diagram;
mod geometry;
mod hecke;

use std::collections::BTreeSet;
use std::sync::Arc;

use num_rational::BigRational;
use num_traits::One;
use symrs_algebra::UniPolynomial;

pub use diagram::{CoxeterError, CoxeterMatrix, CoxeterType};
pub use geometry::RootSign;
pub use hecke::{HeckeAlgebra, HeckeElement, KazhdanLusztig, LaurentPolynomial};

use geometry::{Action, Geometry};

/// Bounds for materialized element sets and Hecke expansions.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CoxeterLimits {
    max_elements: usize,
}

impl CoxeterLimits {
    /// Removes configured work limits; representation and allocation failures still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_elements: usize::MAX,
        }
    }

    /// Set the maximum number of distinct elements retained during an
    /// enumeration, Bruhat interval, Hecke expansion, or KL cache.
    #[must_use]
    pub const fn with_max_elements(mut self, maximum: usize) -> Self {
        self.max_elements = maximum;
        self
    }

    fn check_insertion(self, current: usize) -> Result<(), CoxeterError> {
        if current < self.max_elements {
            Ok(())
        } else {
            Err(CoxeterError::ElementLimitExceeded {
                maximum: self.max_elements,
            })
        }
    }
}

impl Default for CoxeterLimits {
    fn default() -> Self {
        Self::unbounded()
    }
}

/// A Coxeter group with its distinguished simple generators.
#[derive(Clone, Debug)]
pub struct CoxeterGroup {
    matrix: Arc<CoxeterMatrix>,
    geometry: Arc<Geometry>,
    exponents: Option<Arc<[usize]>>,
    limits: CoxeterLimits,
}

/// An element identified by its Coxeter matrix and its canonical reduced word.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct CoxeterElement {
    matrix: Arc<CoxeterMatrix>,
    word: Vec<usize>,
}

impl CoxeterGroup {
    /// Construct a group from validated Coxeter data.
    pub fn new(matrix: CoxeterMatrix) -> Result<Self, CoxeterError> {
        let geometry = Geometry::new(&matrix)?;
        let exponents = matrix.finite_exponents().map(Arc::from);
        Ok(Self {
            matrix: Arc::new(matrix),
            geometry: Arc::new(geometry),
            exponents,
            limits: CoxeterLimits::default(),
        })
    }

    /// Construct the group of an integral generalized Cartan matrix.
    pub fn from_cartan(rows: &[impl AsRef<[i64]>]) -> Result<Self, CoxeterError> {
        Self::new(CoxeterMatrix::from_cartan(rows)?)
    }

    /// Construct a named Coxeter system.
    pub fn of_type(kind: CoxeterType) -> Result<Self, CoxeterError> {
        Self::new(CoxeterMatrix::of_type(kind)?)
    }

    /// Set resource limits without changing the underlying Coxeter system.
    #[must_use]
    pub fn with_limits(mut self, limits: CoxeterLimits) -> Self {
        self.limits = limits;
        self
    }

    pub fn matrix(&self) -> &CoxeterMatrix {
        &self.matrix
    }

    pub fn rank(&self) -> usize {
        self.matrix.rank()
    }

    pub fn is_finite(&self) -> bool {
        self.exponents.is_some()
    }

    /// The identity element, represented by the empty word.
    pub fn identity(&self) -> CoxeterElement {
        self.with_reduced_word(Vec::new())
    }

    /// The specified simple reflection.
    pub fn generator(&self, index: usize) -> Result<CoxeterElement, CoxeterError> {
        self.check_generator(index)?;
        Ok(self.with_reduced_word(vec![index]))
    }

    /// Evaluate a word whose letters are ordered from left to right in the product.
    pub fn element(&self, word: &[usize]) -> Result<CoxeterElement, CoxeterError> {
        for &s in word {
            crate::check_cancelled()?;
            self.check_generator(s)?;
        }
        self.reduce(self.geometry.action(word.iter().copied())?)
    }

    pub fn multiply(
        &self,
        left: &CoxeterElement,
        right: &CoxeterElement,
    ) -> Result<CoxeterElement, CoxeterError> {
        self.check_element(left)?;
        self.check_element(right)?;
        self.reduce(
            self.geometry
                .action(left.word.iter().chain(&right.word).copied())?,
        )
    }

    pub fn inverse(&self, element: &CoxeterElement) -> Result<CoxeterElement, CoxeterError> {
        self.check_element(element)?;
        self.reduce(self.inverse_action(element)?)
    }

    pub fn right_multiply(
        &self,
        element: &CoxeterElement,
        s: usize,
    ) -> Result<CoxeterElement, CoxeterError> {
        self.check_element(element)?;
        self.check_generator(s)?;
        Ok(self.right_step(element, s)?.0)
    }

    /// The sign of `element(α_s)` in the simple-root basis.
    pub fn root_sign(&self, element: &CoxeterElement, s: usize) -> Result<RootSign, CoxeterError> {
        self.check_element(element)?;
        self.check_generator(s)?;
        self.root_sign_same_system(element, s)
    }

    fn root_sign_same_system(
        &self,
        element: &CoxeterElement,
        s: usize,
    ) -> Result<RootSign, CoxeterError> {
        self.geometry
            .root_sign(&self.geometry.action(element.word.iter().copied())?, s)
    }

    pub fn left_descents(&self, element: &CoxeterElement) -> Result<Vec<usize>, CoxeterError> {
        self.check_element(element)?;
        self.descents(&self.inverse_action(element)?).collect()
    }

    pub fn right_descents(&self, element: &CoxeterElement) -> Result<Vec<usize>, CoxeterError> {
        self.check_element(element)?;
        self.descents(&self.geometry.action(element.word.iter().copied())?)
            .collect()
    }

    /// Whether `lower` precedes `upper` in strong Bruhat order.
    pub fn bruhat_leq(
        &self,
        lower: &CoxeterElement,
        upper: &CoxeterElement,
    ) -> Result<bool, CoxeterError> {
        self.check_element(lower)?;
        self.check_element(upper)?;
        self.bruhat_leq_same_system(lower, upper)
    }

    /// Elements of the closed strong Bruhat interval, in length then word order.
    pub fn bruhat_interval(
        &self,
        lower: &CoxeterElement,
        upper: &CoxeterElement,
    ) -> Result<Vec<CoxeterElement>, CoxeterError> {
        if !self.bruhat_leq(lower, upper)? {
            return Ok(Vec::new());
        }
        self.limits.check_insertion(0)?;
        if lower == upper {
            return Ok(vec![lower.clone()]);
        }
        let mut elements = BTreeSet::from([self.identity()]);
        for &s in &upper.word {
            let mut extensions = BTreeSet::new();
            for element in &elements {
                crate::check_cancelled()?;
                let (next, sign) = self.right_step(element, s)?;
                if sign == RootSign::Positive
                    && !elements.contains(&next)
                    && !extensions.contains(&next)
                {
                    self.limits
                        .check_insertion(elements.len() + extensions.len())?;
                    extensions.insert(next);
                }
            }
            elements.append(&mut extensions);
        }
        let mut result = Vec::new();
        for element in elements {
            if self.bruhat_leq_same_system(lower, &element)? {
                result.push(element);
            }
        }
        result.sort_unstable_by(|a, b| a.length().cmp(&b.length()).then(a.word.cmp(&b.word)));
        Ok(result)
    }

    /// Enumerate a finite group in breadth-first order. The whole group is materialized.
    pub fn elements(&self) -> Result<Vec<CoxeterElement>, CoxeterError> {
        let exponents = self
            .exponents
            .as_deref()
            .ok_or(CoxeterError::RequiresFiniteGroup)?;
        let maximum = self.limits.max_elements;
        let fits = exponents.iter().try_fold(1_usize, |order, &m| {
            order
                .checked_mul(m.checked_add(1)?)
                .filter(|&n| n <= maximum)
        });
        if fits.is_none() {
            return Err(CoxeterError::ElementLimitExceeded { maximum });
        }
        self.elements_up_to_length(usize::MAX)
    }

    /// Enumerate a bounded length ball, also valid for affine and other infinite systems.
    pub fn elements_up_to_length(
        &self,
        maximum: usize,
    ) -> Result<Vec<CoxeterElement>, CoxeterError> {
        let mut result = Vec::new();
        self.visit_layers(maximum, |mut layer| result.append(&mut layer))?;
        Ok(result)
    }

    /// For finite W, compute `Σ_{w∈W} q^length(w)` as a product of q-integers.
    pub fn poincare_polynomial(&self) -> Result<UniPolynomial, CoxeterError> {
        let exponents = self
            .exponents
            .as_deref()
            .ok_or(CoxeterError::RequiresFiniteGroup)?;
        exponents
            .iter()
            .try_fold(UniPolynomial::one(), |product, &m| {
                crate::check_cancelled()?;
                Ok(product * UniPolynomial::from_coefficients((0..=m).map(|_| BigRational::one())))
            })
    }

    /// Compute the truncation of the length generating series through `maximum`.
    pub fn poincare_truncation(&self, maximum: usize) -> Result<UniPolynomial, CoxeterError> {
        let mut counts = Vec::new();
        self.visit_layers(maximum, |layer| {
            counts.push(BigRational::from_integer(layer.len().into()))
        })?;
        Ok(UniPolynomial::from_coefficients(counts))
    }

    fn check_generator(&self, index: usize) -> Result<(), CoxeterError> {
        let rank = self.rank();
        if index < rank {
            Ok(())
        } else {
            Err(CoxeterError::GeneratorIndex { index, rank })
        }
    }

    fn check_element(&self, element: &CoxeterElement) -> Result<(), CoxeterError> {
        if Arc::ptr_eq(&self.matrix, &element.matrix) || self.matrix == element.matrix {
            Ok(())
        } else {
            Err(CoxeterError::DifferentSystem)
        }
    }

    fn check_expansion_insertion(&self, current: usize) -> Result<(), CoxeterError> {
        self.limits.check_insertion(current)
    }

    fn with_reduced_word(&self, word: Vec<usize>) -> CoxeterElement {
        CoxeterElement {
            matrix: Arc::clone(&self.matrix),
            word,
        }
    }

    fn reduce(&self, mut action: Action) -> Result<CoxeterElement, CoxeterError> {
        let mut word = Vec::new();
        loop {
            crate::check_cancelled()?;
            let Some(s) = self.descents(&action).next().transpose()? else {
                break;
            };
            word.push(s);
            self.geometry.reflect(&mut action, s);
        }
        word.reverse();
        Ok(self.with_reduced_word(word))
    }

    fn inverse_action(&self, element: &CoxeterElement) -> Result<Action, CoxeterError> {
        self.geometry.action(element.word.iter().rev().copied())
    }

    fn descents<'a>(
        &'a self,
        action: &'a Action,
    ) -> impl Iterator<Item = Result<usize, CoxeterError>> + 'a {
        (0..self.rank()).filter_map(move |s| {
            self.geometry
                .root_sign(action, s)
                .map(|sign| (sign == RootSign::Negative).then_some(s))
                .transpose()
        })
    }

    fn bruhat_leq_same_system(
        &self,
        lower: &CoxeterElement,
        upper: &CoxeterElement,
    ) -> Result<bool, CoxeterError> {
        let mut remaining = lower.length();
        if remaining > upper.length() {
            return Ok(false);
        }
        let mut action = self.geometry.action(lower.word.iter().copied())?;
        // Bruhat lifting along the fixed reduced expression of the upper word.
        for (i, &s) in upper.word.iter().enumerate().rev() {
            crate::check_cancelled()?;
            if remaining == 0 {
                return Ok(true);
            }
            if self.geometry.root_sign(&action, s)? == RootSign::Negative {
                self.geometry.reflect(&mut action, s);
                remaining -= 1;
            }
            if remaining > i {
                return Ok(false);
            }
        }
        Ok(remaining == 0)
    }

    fn right_step(
        &self,
        element: &CoxeterElement,
        s: usize,
    ) -> Result<(CoxeterElement, RootSign), CoxeterError> {
        if element.word.last() == Some(&s) {
            return Ok((
                self.with_reduced_word(element.word[..element.length() - 1].to_vec()),
                RootSign::Negative,
            ));
        }
        let mut action = self.geometry.action(element.word.iter().copied())?;
        let sign = self.geometry.root_sign(&action, s)?;
        self.geometry.reflect(&mut action, s);
        Ok((self.reduce(action)?, sign))
    }

    fn visit_layers(
        &self,
        maximum: usize,
        mut visit: impl FnMut(Vec<CoxeterElement>),
    ) -> Result<(), CoxeterError> {
        self.limits.check_insertion(0)?;
        let mut seen = 1;
        let mut layer = vec![self.identity()];
        for depth in 0..=maximum {
            crate::check_cancelled()?;
            if depth == maximum {
                visit(layer);
                break;
            }
            let mut next = Vec::new();
            for element in &layer {
                self.append_children(element, &mut next, seen)?;
            }
            seen += next.len();
            visit(layer);
            if next.is_empty() {
                break;
            }
            layer = next;
        }
        Ok(())
    }

    fn append_children(
        &self,
        element: &CoxeterElement,
        next: &mut Vec<CoxeterElement>,
        seen: usize,
    ) -> Result<(), CoxeterError> {
        let action = self.geometry.action(element.word.iter().copied())?;
        for s in 0..self.rank() {
            crate::check_cancelled()?;
            if self.geometry.root_sign(&action, s)? == RootSign::Negative {
                continue;
            }
            let mut child = action.clone();
            self.geometry.reflect(&mut child, s);
            if self.descents(&child).next().transpose()? != Some(s) {
                continue;
            }
            self.limits.check_insertion(seen + next.len())?;
            let mut word = element.word.clone();
            word.push(s);
            next.push(self.with_reduced_word(word));
        }
        Ok(())
    }
}

impl CoxeterElement {
    /// The colexicographically least reduced word, obtained by stripping the
    /// least right descent at each step.
    pub fn reduced_word(&self) -> &[usize] {
        &self.word
    }

    pub fn length(&self) -> usize {
        self.word.len()
    }
}

#[cfg(test)]
mod tests;
