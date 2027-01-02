use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};

use crate::ideal::ideals::{GradedIdeal, ModuleIdealLimits, PolynomialIdeal};
use crate::{GroebnerLimits, MonomialOrder};

use super::error::CommutativeAlgebraError as Error;

/// Bounds the graded basis, monomial pivot, and independent-set searches.
#[derive(Clone, Copy, Debug)]
pub struct HilbertLimits {
    module: ModuleIdealLimits,
    max_states: usize,
    max_numerator_degree: usize,
    max_depth: usize,
}

impl HilbertLimits {
    /// Removes work budgets; representation and allocation limits still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            module: ModuleIdealLimits::unbounded(),
            max_states: usize::MAX,
            max_numerator_degree: usize::MAX,
            max_depth: usize::MAX,
        }
    }

    /// Configures the Gröbner limits, search states, dense numerator degree, and search depth.
    pub const fn new(
        module: ModuleIdealLimits,
        max_states: usize,
        max_numerator_degree: usize,
        max_depth: usize,
    ) -> Self {
        Self {
            module,
            max_states,
            max_numerator_degree,
            max_depth,
        }
    }

    /// Sets the work limits for computing a degree-compatible initial ideal.
    #[must_use]
    pub const fn with_groebner(mut self, limits: GroebnerLimits) -> Self {
        self.module.groebner = limits;
        self
    }

    #[must_use]
    pub const fn with_max_states(mut self, value: usize) -> Self {
        self.max_states = value;
        self
    }

    #[must_use]
    pub const fn with_max_numerator_degree(mut self, value: usize) -> Self {
        self.max_numerator_degree = value;
        self
    }

    #[must_use]
    pub const fn with_max_depth(mut self, value: usize) -> Self {
        self.max_depth = value;
        self
    }
}

impl Default for HilbertLimits {
    fn default() -> Self {
        Self::new(ModuleIdealLimits::default(), 1_000_000, 1_048_576, 4_096)
    }
}

/// Total-degree Hilbert series of Q[x]/I: P(t)/(1-t)^n, with n the ambient dimension.
/// For a nonhomogeneous ideal this is the series of the associated graded quotient.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HilbertSeries {
    numerator: Vec<BigInt>,
    ambient_dimension: usize,
    reduced_numerator: Vec<BigInt>,
    dimension: Option<usize>,
}

impl HilbertSeries {
    /// Coefficients of P(t), in ascending order, over the ambient denominator.
    pub fn numerator(&self) -> &[BigInt] {
        &self.numerator
    }

    /// Exponent n of the ambient denominator (1-t)^n.
    pub fn denominator_exponent(&self) -> usize {
        self.ambient_dimension
    }

    /// Pole order at t=1, or `None` for the zero quotient (unit ideal).
    pub fn krull_dimension(&self) -> Option<usize> {
        self.dimension
    }

    /// Multiplicity (the affine degree), or zero for the zero quotient.
    pub fn degree(&self) -> BigInt {
        self.reduced_numerator.iter().sum()
    }

    /// Eventual dimension of each degree-d graded piece (the projective convention).
    pub fn hilbert_polynomial(&self) -> HilbertPolynomial {
        self.eventual_polynomial(0)
    }

    /// Eventual dimension of the degree-at-most-d affine filtered quotient.
    pub fn affine_hilbert_polynomial(&self) -> HilbertPolynomial {
        self.eventual_polynomial(1)
    }

    fn eventual_polynomial(&self, cumulative: usize) -> HilbertPolynomial {
        let mut coefficients = Vec::new();
        if let Some(order) = self
            .dimension
            .map(|dimension| dimension + cumulative)
            .filter(|&order| order != 0)
        {
            coefficients.resize(order, BigRational::zero());
            for (shift, multiplier) in self
                .reduced_numerator
                .iter()
                .enumerate()
                .filter(|(_, c)| !c.is_zero())
            {
                for (sum, coeff) in coefficients
                    .iter_mut()
                    .zip(shifted_binomial(shift, order - 1))
                {
                    *sum += coeff * multiplier;
                }
            }
        }
        trim(&mut coefficients);
        HilbertPolynomial { coefficients }
    }
}

/// An eventual dimension polynomial, represented exactly over Q.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct HilbertPolynomial {
    coefficients: Vec<BigRational>,
}

impl HilbertPolynomial {
    /// Exact power-basis coefficients in ascending order; empty for the zero polynomial.
    pub fn coefficients(&self) -> &[BigRational] {
        &self.coefficients
    }

    /// Evaluates the polynomial at degree d, whether or not d is in the stable range.
    pub fn evaluate(&self, degree: &BigInt) -> BigRational {
        self.coefficients
            .iter()
            .rev()
            .fold(BigRational::zero(), |value, c| value * degree + c)
    }
}

impl crate::groebner::ParametricIdeal {
    /// Filter by total degree in the polynomial variables only.
    pub fn hilbert_series_with_limits(
        &self,
        limits: HilbertLimits,
    ) -> Result<HilbertSeries, Error> {
        let graded =
            self.groebner_basis_with_limits(MonomialOrder::Grevlex, limits.module.groebner)?;
        series_from_initial(graded.initial_monomials(), self.variables().len(), limits)
    }
}

impl PolynomialIdeal {
    /// Computes the exact filtered Hilbert series of the quotient ring.
    pub fn hilbert_series(&self) -> Result<HilbertSeries, Error> {
        self.hilbert_series_with_limits(
            HilbertLimits::default().with_groebner(self.groebner_limits()),
        )
    }

    /// Computes the Hilbert series with explicit resource limits.
    pub fn hilbert_series_with_limits(
        &self,
        limits: HilbertLimits,
    ) -> Result<HilbertSeries, Error> {
        symrs_core::check_cancelled()?;
        let initial = self.hilbert_leading(limits.module.groebner)?;
        series_from_initial(initial, self.variables().len(), limits)
    }

    fn hilbert_leading(&self, limits: GroebnerLimits) -> Result<Vec<Vec<u32>>, Error> {
        if limits == self.groebner_limits() {
            return Ok(self.graded().initial_monomials());
        }
        // A degree-compatible normal form never raises total degree, so standard
        // monomials of degree <= d are a basis of each filtered piece.
        self.groebner_basis_with_limits(MonomialOrder::Grevlex, limits)?
            .leading_monomials(self.variables())
            .ok_or(Error::Invariant("graded basis escaped the ambient ring"))
    }

    /// Computes the eventual Hilbert polynomial for exact graded dimensions.
    pub fn hilbert_polynomial(&self) -> Result<HilbertPolynomial, Error> {
        Ok(self.hilbert_series()?.hilbert_polynomial())
    }

    /// Computes the eventual Hilbert polynomial for cumulative dimensions.
    pub fn affine_hilbert_polynomial(&self) -> Result<HilbertPolynomial, Error> {
        Ok(self.hilbert_series()?.affine_hilbert_polynomial())
    }

    /// Computes the dimension of the quotient, or `None` for the unit ideal.
    pub fn krull_dimension(&self) -> Result<Option<usize>, Error> {
        self.krull_dimension_with_limits(HilbertLimits::default())
    }

    /// Computes the quotient dimension with explicit resource limits.
    pub fn krull_dimension_with_limits(
        &self,
        limits: HilbertLimits,
    ) -> Result<Option<usize>, Error> {
        dimension(self.graded(), limits)
    }
}

/// Computes Krull dimension via maximal strongly independent variable sets of the leading ideal.
pub fn krull_dimension(ideal: &PolynomialIdeal) -> Result<Option<usize>, Error> {
    ideal.krull_dimension()
}

/// Searches for the smallest variable set hitting every leading-monomial support.
pub fn krull_dimension_with_limits(
    ideal: &PolynomialIdeal,
    limits: HilbertLimits,
) -> Result<Option<usize>, Error> {
    ideal.krull_dimension_with_limits(limits)
}

/// Computes the exact Hilbert numerator by monomial-ideal pivoting.
pub fn hilbert_series(ideal: &PolynomialIdeal) -> Result<HilbertSeries, Error> {
    ideal.hilbert_series()
}

/// Computes the exact filtered Hilbert series, using a degree-compatible initial ideal.
pub fn hilbert_series_with_limits(
    ideal: &PolynomialIdeal,
    limits: HilbertLimits,
) -> Result<HilbertSeries, Error> {
    ideal.hilbert_series_with_limits(limits)
}

/// Computes the projective (exact degree) Hilbert polynomial.
pub fn hilbert_polynomial(ideal: &PolynomialIdeal) -> Result<HilbertPolynomial, Error> {
    ideal.hilbert_polynomial()
}

/// Computes the affine (cumulative degree) Hilbert polynomial.
pub fn affine_hilbert_polynomial(ideal: &PolynomialIdeal) -> Result<HilbertPolynomial, Error> {
    ideal.affine_hilbert_polynomial()
}

fn dimension(ideal: &GradedIdeal, limits: HilbertLimits) -> Result<Option<usize>, Error> {
    symrs_core::check_cancelled()?;
    if ideal.is_unit_ideal() {
        return Ok(None);
    }
    let supports = ideal
        .initial_monomials()
        .into_iter()
        .map(|powers| {
            powers
                .into_iter()
                .enumerate()
                .filter_map(|(i, e)| (e != 0).then_some(i))
                .collect()
        })
        .collect();
    let codimension = cover(minimal_supports(supports)?, SearchBudget::new(limits))?;
    Ok(Some(ideal.ambient_dimension() - codimension))
}

fn series_from_initial(
    monomials: Vec<Vec<u32>>,
    ambient_dimension: usize,
    limits: HilbertLimits,
) -> Result<HilbertSeries, Error> {
    let numerator = numerator(minimal_monomials(monomials)?, SearchBudget::new(limits))?;
    let mut reduced_numerator = numerator.clone();
    let dimension = if numerator.is_empty() {
        None
    } else {
        let mut order = ambient_dimension;
        while reduced_numerator.iter().sum::<BigInt>().is_zero() {
            symrs_core::check_cancelled()?;
            order = order.checked_sub(1).ok_or(Error::Invariant(
                "Hilbert numerator vanishes past ambient order",
            ))?;
            let mut prefix = BigInt::zero();
            for coeff in &mut reduced_numerator {
                prefix += &*coeff;
                *coeff = prefix.clone();
            }
            trim(&mut reduced_numerator);
        }
        Some(order)
    };
    Ok(HilbertSeries {
        numerator,
        ambient_dimension,
        reduced_numerator,
        dimension,
    })
}

fn shifted_binomial(shift: usize, lower: usize) -> Vec<BigRational> {
    let mut result = vec![BigRational::one()];
    for factor in 1..=lower {
        let constant = BigInt::from(factor) - BigInt::from(shift);
        let divisor = BigInt::from(factor);
        let mut next = vec![BigRational::zero(); result.len() + 1];
        for (i, coefficient) in result.iter().enumerate() {
            next[i] += coefficient * &constant / &divisor;
            next[i + 1] += coefficient / &divisor;
        }
        result = next;
    }
    result
}

fn minimal_supports(mut supports: Vec<Vec<usize>>) -> Result<Vec<Vec<usize>>, Error> {
    supports.sort_unstable_by(|a, b| a.len().cmp(&b.len()).then_with(|| a.cmp(b)));
    let mut minimal = Vec::<Vec<usize>>::new();
    for support in supports {
        symrs_core::check_cancelled()?;
        if !minimal
            .iter()
            .any(|a| a.iter().all(|index| support.binary_search(index).is_ok()))
        {
            minimal.push(support);
        }
    }
    Ok(minimal)
}

// Keep the DFS path on the heap: the caller can disable the depth budget.
fn cover(mut supports: Vec<Vec<usize>>, mut budget: SearchBudget) -> Result<usize, Error> {
    struct Branch {
        supports: Vec<Vec<usize>>,
        next: usize,
        best: usize,
    }
    let mut memo = BTreeMap::new();
    let mut path = Vec::<Branch>::new();
    loop {
        symrs_core::check_cancelled()?;
        let mut cost = if supports.is_empty() {
            0
        } else if let Some(&known) = memo.get(&supports) {
            known
        } else {
            budget.charge(path.len())?;
            path.push(Branch {
                supports,
                next: 0,
                best: usize::MAX,
            });
            // No child visited yet: the first branch has no incumbent.
            usize::MAX
        };
        loop {
            let Some(parent) = path.last_mut() else {
                return Ok(cost);
            };
            parent.best = parent.best.min(cost.saturating_add(1));
            if let Some(index) = parent.supports[0].get(parent.next) {
                parent.next += 1;
                supports = parent
                    .supports
                    .iter()
                    .filter(|s| s.binary_search(index).is_err())
                    .cloned()
                    .collect();
                break;
            }
            let finished = path.pop().expect("visited branch");
            cost = finished.best;
            memo.insert(finished.supports, cost);
        }
    }
}

#[derive(Debug)]
struct SearchBudget {
    limits: HilbertLimits,
    used: usize,
}

impl SearchBudget {
    fn new(limits: HilbertLimits) -> Self {
        Self { limits, used: 0 }
    }

    fn charge(&mut self, depth: usize) -> Result<(), Error> {
        if self.used >= self.limits.max_states {
            return Err(Error::Limit {
                resource: "Hilbert search states",
                limit: self.limits.max_states,
            });
        }
        if depth > self.limits.max_depth {
            return Err(Error::Limit {
                resource: "Hilbert search depth",
                limit: self.limits.max_depth,
            });
        }
        self.used += 1;
        Ok(())
    }
}

type MonomialIdeal = Vec<Vec<u32>>;

fn numerator(initial: MonomialIdeal, mut budget: SearchBudget) -> Result<Vec<BigInt>, Error> {
    // Postorder evaluation of P(I) = P(I + (m)) + t^deg(m) P(I : m).
    enum Task {
        Visit(MonomialIdeal, usize),
        Combine(MonomialIdeal, usize),
    }
    let mut memo = BTreeMap::<MonomialIdeal, Vec<BigInt>>::new();
    let limit = budget.limits.max_numerator_degree;
    let mut tasks = vec![Task::Visit(initial, 0)];
    let mut results = Vec::new();
    while let Some(task) = tasks.pop() {
        symrs_core::check_cancelled()?;
        let (monomials, result) = match task {
            Task::Visit(monomials, depth) => {
                if let Some(known) = memo.get(&monomials) {
                    results.push(known.clone());
                    continue;
                }
                budget.charge(depth)?;
                if monomials.first().is_some_and(|m| m.iter().all(|&e| e == 0)) {
                    results.push(Vec::new());
                    continue;
                }
                if let Some(pivot) = find_pivot(&monomials) {
                    let shift = bounded_degree(&pivot, limit)?;
                    let colon = monomials
                        .iter()
                        .map(|m| {
                            m.iter()
                                .zip(&pivot)
                                .map(|(&e, &p)| e.saturating_sub(p))
                                .collect()
                        })
                        .collect();
                    let mut sum = monomials.clone();
                    sum.push(pivot);
                    tasks.push(Task::Combine(monomials, shift));
                    tasks.push(Task::Visit(minimal_monomials(colon)?, depth + 1));
                    tasks.push(Task::Visit(minimal_monomials(sum)?, depth + 1));
                    continue;
                }
                let mut result = vec![BigInt::one()];
                for m in &monomials {
                    symrs_core::check_cancelled()?;
                    let tail = result.iter().map(|c| -c).collect();
                    shifted_add(&mut result, tail, bounded_degree(m, limit)?, limit)?;
                }
                (monomials, result)
            }
            Task::Combine(monomials, shift) => {
                let tail = results.pop().expect("colon numerator");
                let mut result = results.pop().expect("sum numerator");
                shifted_add(&mut result, tail, shift, limit)?;
                (monomials, result)
            }
        };
        memo.insert(monomials, result.clone());
        results.push(result);
    }
    Ok(results.pop().expect("initial numerator"))
}

fn find_pivot(monomials: &[Vec<u32>]) -> Option<Vec<u32>> {
    let mut previous: Vec<Option<&Vec<u32>>> = vec![None; monomials.first()?.len()];
    for monomial in monomials {
        for (index, &exponent) in monomial.iter().enumerate() {
            if exponent != 0
                && let Some(other) = previous[index].replace(monomial)
            {
                return Some(
                    monomial
                        .iter()
                        .zip(other)
                        .map(|(&a, &b)| a.min(b))
                        .collect(),
                );
            }
        }
    }
    None
}

fn minimal_monomials(mut monomials: MonomialIdeal) -> Result<MonomialIdeal, Error> {
    monomials.sort_unstable();
    let mut minimal: MonomialIdeal = Vec::new();
    for m in monomials {
        symrs_core::check_cancelled()?;
        if !minimal
            .iter()
            .any(|a| a.iter().zip(&m).all(|(&x, &y)| x <= y))
        {
            minimal.push(m);
        }
    }
    Ok(minimal)
}

fn total_degree(powers: &[u32]) -> u64 {
    powers.iter().map(|&power| u64::from(power)).sum()
}

fn bounded_degree(powers: &[u32], limit: usize) -> Result<usize, Error> {
    usize::try_from(total_degree(powers))
        .ok()
        .filter(|&degree| degree <= limit)
        .ok_or(Error::Limit {
            resource: "Hilbert numerator degree",
            limit,
        })
}

fn shifted_add(
    target: &mut Vec<BigInt>,
    tail: Vec<BigInt>,
    shift: usize,
    limit: usize,
) -> Result<(), Error> {
    if tail.is_empty() {
        return Ok(());
    }
    let len = tail
        .len()
        .checked_add(shift)
        .filter(|&len| len - 1 <= limit)
        .ok_or(Error::Limit {
            resource: "Hilbert numerator degree",
            limit,
        })?;
    let capacity = crate::MAX_DENSE_WORKSPACE_BYTES / size_of::<BigInt>();
    if len > capacity {
        return Err(Error::Limit {
            resource: "Hilbert numerator allocation",
            limit: capacity,
        });
    }
    target
        .try_reserve_exact(len.saturating_sub(target.len()))
        .map_err(|_| Error::Limit {
            resource: "Hilbert numerator allocation",
            limit: len,
        })?;
    target.resize(target.len().max(len), BigInt::zero());
    for (out, add) in target[shift..].iter_mut().zip(tail) {
        *out += add;
    }
    trim(target);
    Ok(())
}

fn trim<T: Zero>(coeffs: &mut Vec<T>) {
    while coeffs.last().is_some_and(Zero::is_zero) {
        coeffs.pop();
    }
}
