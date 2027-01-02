//! The monomial and fundamental bases of QSym, and its graded dual NSym.
//!
//! A composition indexes `M` on the QSym side and the complete function `H`
//! on the NSym side. The two bases are dual; their products are different.

use num_rational::BigRational;
use num_traits::One;

use crate::math::hopf::core::{
    GradedBasis, GradedConnectedHopf, HopfBudget, HopfElement, TensorElement,
};
use crate::math::hopf::{HopfError, HopfLimits, Result};

/// An ordered sequence of positive parts, graded by their sum. The empty composition indexes 1.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Composition(Vec<usize>);

impl Composition {
    /// Rejects zero parts and total weights that do not fit in `usize`.
    pub fn new(parts: Vec<usize>) -> Result<Self> {
        if parts.contains(&0) {
            return Err(HopfError::Invalid("composition parts must be positive"));
        }
        parts
            .iter()
            .try_fold(0usize, |sum, &part| sum.checked_add(part))
            .ok_or(HopfError::LimitExceeded("degree"))?;
        Ok(Self(parts))
    }

    /// The parts, in composition order.
    #[must_use]
    pub fn parts(&self) -> &[usize] {
        &self.0
    }
}

impl GradedBasis for Composition {
    fn degree(&self) -> usize {
        self.0.iter().sum()
    }
}

/// An index in the fundamental QSym basis `F`.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Fundamental(Composition);

impl Fundamental {
    /// The composition labeling this fundamental basis vector.
    #[must_use]
    pub const fn index(&self) -> &Composition {
        &self.0
    }
}

impl From<Composition> for Fundamental {
    fn from(index: Composition) -> Self {
        Self(index)
    }
}

impl GradedBasis for Fundamental {
    fn degree(&self) -> usize {
        self.0.degree()
    }
}

/// QSym in the monomial basis, with quasi-shuffle product and deconcatenation.
#[derive(Clone, Copy, Debug, Default)]
pub struct QSym;

impl GradedConnectedHopf for QSym {
    type Basis = Composition;

    fn unit(&self) -> Composition {
        Composition::default()
    }

    fn multiply_basis(
        &self,
        left: &Composition,
        right: &Composition,
        budget: &mut HopfBudget,
    ) -> Result<HopfElement<Composition>> {
        check_product_degree(left, right, budget)?;
        quasi_shuffle(left.parts(), right.parts(), budget)
    }

    fn reduced_coproduct_basis(
        &self,
        index: &Composition,
        budget: &mut HopfBudget,
    ) -> Result<TensorElement<Composition>> {
        budget.check_degree(index.degree())?;
        let parts = index.parts();
        budget.check_terms(parts.len().saturating_sub(1))?;
        let mut result = TensorElement::new();
        for cut in 1..parts.len() {
            budget.spend(parts.len())?;
            let (left, right) = parts.split_at(cut);
            result.add_term(
                (Composition(left.to_vec()), Composition(right.to_vec())),
                BigRational::one(),
            );
        }
        Ok(result)
    }
}

/// NSym in the complete basis `H`, with concatenation product.
#[derive(Clone, Copy, Debug, Default)]
pub struct NSym;

impl GradedConnectedHopf for NSym {
    type Basis = Composition;

    fn unit(&self) -> Composition {
        Composition::default()
    }

    fn multiply_basis(
        &self,
        left: &Composition,
        right: &Composition,
        budget: &mut HopfBudget,
    ) -> Result<HopfElement<Composition>> {
        check_product_degree(left, right, budget)?;
        budget.check_terms(1)?;
        budget.spend(left.0.len() + right.0.len())?;
        let parts = left.0.iter().chain(&right.0).copied().collect();
        Ok(HopfElement::basis(Composition(parts)))
    }

    fn reduced_coproduct_basis(
        &self,
        index: &Composition,
        budget: &mut HopfBudget,
    ) -> Result<TensorElement<Composition>> {
        budget.check_degree(index.degree())?;
        split_parts(index.parts(), budget)
    }
}

/// Evaluates the graded pairing `⟨M_α, H_β⟩ = δ_{αβ}`, extended bilinearly.
#[must_use]
pub fn pair(qsym: &HopfElement<Composition>, nsym: &HopfElement<Composition>) -> BigRational {
    let (short, long) = if qsym.len() <= nsym.len() {
        (qsym, nsym)
    } else {
        (nsym, qsym)
    };
    short
        .terms()
        .map(|(index, coefficient)| coefficient * long.coefficient(index))
        .sum()
}

/// Expands `F_α` as the sum of `M_β` for compositions `β` refining `α`.
pub fn to_monomial(
    value: &HopfElement<Fundamental>,
    limits: HopfLimits,
) -> Result<HopfElement<Composition>> {
    change_basis(value, Fundamental::index, |index| index, false, limits)
}

/// Inverts the refinement expansion by Boolean-lattice Möbius inversion.
pub fn to_fundamental(
    value: &HopfElement<Composition>,
    limits: HopfLimits,
) -> Result<HopfElement<Fundamental>> {
    change_basis(value, |index| index, Fundamental, true, limits)
}

fn check_product_degree(
    left: &Composition,
    right: &Composition,
    budget: &HopfBudget,
) -> Result<()> {
    let degree = left
        .degree()
        .checked_add(right.degree())
        .ok_or(HopfError::LimitExceeded("degree"))?;
    budget.check_degree(degree)
}

fn quasi_shuffle(
    left: &[usize],
    right: &[usize],
    budget: &mut HopfBudget,
) -> Result<HopfElement<Composition>> {
    // Each path chooses the left part, right part, or their sum. Distinct paths may coincide.
    let mut frames = vec![(0, 0, 0)];
    let mut prefix = Vec::new();
    let mut result = HopfElement::new();
    while let Some((i, j, choice)) = frames.last_mut() {
        if *i == left.len() || *j == right.len() {
            let tail = left[*i..].iter().chain(&right[*j..]);
            budget.spend(prefix.len() + (left.len() - *i) + (right.len() - *j))?;
            let parts = prefix.iter().chain(tail).copied().collect();
            result.add_term(Composition(parts), BigRational::one());
            budget.check_terms(result.len())?;
        } else if let Some((di, dj, part)) = match *choice {
            0 => Some((1, 0, left[*i])),
            1 => Some((0, 1, right[*j])),
            2 => Some((1, 1, left[*i] + right[*j])),
            _ => None,
        } {
            budget.step()?;
            let next = (*i + di, *j + dj, 0);
            *choice += 1;
            frames.push(next);
            prefix.push(part);
            continue;
        }
        frames.pop();
        prefix.pop();
    }
    Ok(result)
}

fn split_parts(parts: &[usize], budget: &mut HopfBudget) -> Result<TensorElement<Composition>> {
    // ΔH_n = Σ_{i=0}^n H_i ⊗ H_{n−i}. Multiply one such sum per part in order.
    let mut result = TensorElement::new();
    budget.spend(parts.len())?;
    let mut cuts = vec![0; parts.len()];
    while advance_digits(&mut cuts, parts.iter().copied()) && cuts != parts {
        budget.spend(parts.len())?;
        let left = cuts.iter().copied().filter(|&i| i > 0).collect();
        let right = parts
            .iter()
            .zip(&cuts)
            .filter_map(|(&part, &i)| (i < part).then_some(part - i))
            .collect();
        result.add_term((Composition(left), Composition(right)), BigRational::one());
        budget.check_terms(result.len())?;
    }
    Ok(result)
}

fn change_basis<B: Ord, C: Ord>(
    value: &HopfElement<B>,
    index: impl Fn(&B) -> &Composition,
    label: impl Fn(Composition) -> C,
    invert: bool,
    limits: HopfLimits,
) -> Result<HopfElement<C>> {
    let mut budget = HopfBudget::new(limits);
    budget.check_terms(value.len())?;
    let mut result = HopfElement::new();
    for (basis, coefficient) in value.terms() {
        let alpha = index(basis);
        for_each_refinement(alpha, &mut budget, |beta, budget| {
            let odd = (beta.0.len() - alpha.0.len()) % 2 == 1;
            let weight = if invert && odd {
                -coefficient
            } else {
                coefficient.clone()
            };
            result.add_term(label(beta), weight);
            budget.check_terms(result.len())
        })?;
    }
    Ok(result)
}

fn for_each_refinement(
    alpha: &Composition,
    budget: &mut HopfBudget,
    mut visit: impl FnMut(Composition, &mut HopfBudget) -> Result<()>,
) -> Result<()> {
    let degree = alpha.degree();
    budget.check_degree(degree)?;
    if degree == 0 {
        budget.step()?;
        return visit(Composition::default(), budget);
    }
    budget.spend(degree)?;
    let mut optional = vec![1; degree - 1];
    let mut end = 0;
    for &part in &alpha.0[..alpha.0.len() - 1] {
        end += part;
        optional[end - 1] = 0;
    }
    let mut digits = vec![0; optional.len()];
    loop {
        budget.spend(degree)?;
        let mut parts = Vec::new();
        let mut start = 0;
        for (i, (&digit, &option)) in digits.iter().zip(&optional).enumerate() {
            if digit == 1 || option == 0 {
                parts.push(i + 1 - start);
                start = i + 1;
            }
        }
        parts.push(degree - start);
        visit(Composition(parts), budget)?;
        if !advance_digits(&mut digits, optional.iter().copied()) {
            return Ok(());
        }
    }
}

fn advance_digits(digits: &mut [usize], maxima: impl Iterator<Item = usize>) -> bool {
    for (digit, max) in digits.iter_mut().zip(maxima) {
        if *digit < max {
            *digit += 1;
            return true;
        }
        *digit = 0;
    }
    false
}

#[cfg(test)]
mod tests;
