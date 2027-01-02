use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use symrs_algebra::{Polynomial, RationalFunction, RationalFunctionMatrix};

use super::PolynomialForm;
use super::forms::evaluate;
use super::{
    EdsError, EdsLimits, ExteriorDifferentialSystem, Result, WorkGuard, combinations,
    flag_codimensions, matrix,
};

/// Result of Cartan's test for the supplied integral flag, not a global property of the EDS.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CartanVerdict {
    /// The integral-element locus is smooth locally and attains Cartan's bound.
    Ordinary,
    /// The integral-element locus is smooth locally but this flag misses the bound.
    Deficient,
    /// The graph equations are nonlinear in the plane variables; no verdict is inferred.
    UnsupportedNonlinearIntegralLocus,
    /// Constant rank and solvability near the point are not certified in the graph chart.
    UnsupportedIntegralLocusRank,
}

/// Polar codimensions `c₀, …, cₙ₋₁`, with characters `s₀ = c₀`,
/// `sᵢ = cᵢ − cᵢ₋₁` for `0 < i < n`, and `sₙ = dim(M) − n − cₙ₋₁`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CartanReport {
    pub polar_codimensions: Vec<usize>,
    pub characters: Vec<usize>,
    pub cartan_bound: usize,
    /// Codimension in the Grassmannian bundle, only when smoothness was certified.
    pub codimension: Option<usize>,
    pub verdict: CartanVerdict,
}

impl ExteriorDifferentialSystem {
    /// Applies Cartan's test to a rational integral flag with a coordinate independence condition.
    /// The test certifies codimension for affine-linear integral-plane graph equations
    /// of locally constant rank with no additional constraints on the base point.
    /// Polar data is exact also when a codimension verdict is unsupported.
    pub fn cartan_test(
        &self,
        point: &[BigRational],
        flag: &[Vec<BigRational>],
        independence: &[usize],
        limits: EdsLimits,
    ) -> Result<CartanReport> {
        let mut work = WorkGuard::with_limit(Some(limits.max_work));
        let dimension = self.coordinates.len();
        let n = flag.len();
        let forms = self.point_forms(point, flag, &mut work)?;
        let axes: BTreeSet<_> = independence.iter().copied().collect();
        if n == 0
            || independence.len() != n
            || axes.len() != n
            || axes.last().is_some_and(|&axis| axis >= dimension)
            || matrix(
                n,
                n,
                flag.iter()
                    .flat_map(|vector| independence.iter().map(|&axis| &vector[axis])),
            )?
            .rank()?
                != n
        {
            return Err(EdsError::Independence);
        }
        let codimensions = flag_codimensions(&forms, flag, dimension, &mut work)?;
        let mut chars = Vec::with_capacity(n + 1);
        let mut previous = 0;
        for &codimension in &codimensions {
            chars.push(codimension - previous);
            previous = codimension;
        }
        chars.push(dimension - n - previous);
        let bound = codimensions.iter().sum();
        let values = self.coordinates.iter().cloned().zip(point).collect();
        let chart = GraphChart::new(dimension, independence);
        let (codimension, verdict) = match chart.equations(&self.generators, &mut work)? {
            Some(equations) => match chart.certify_rank(&equations, &values)? {
                Some(rank) => {
                    debug_assert!(rank >= bound);
                    (
                        Some(rank),
                        if rank == bound {
                            CartanVerdict::Ordinary
                        } else {
                            CartanVerdict::Deficient
                        },
                    )
                }
                None => (None, CartanVerdict::UnsupportedIntegralLocusRank),
            },
            None => (None, CartanVerdict::UnsupportedNonlinearIntegralLocus),
        };
        Ok(CartanReport {
            polar_codimensions: codimensions,
            characters: chars,
            cartan_bound: bound,
            codimension,
            verdict,
        })
    }
}

enum Axis {
    Horizontal(usize),
    Vertical(usize),
}

struct GraphChart {
    axes: Vec<Axis>,
    n: usize,
    columns: usize,
}

impl GraphChart {
    fn new(dimension: usize, independence: &[usize]) -> Self {
        let n = independence.len();
        let mut vertical = 0;
        let axes = (0..dimension)
            .map(|axis| match independence.iter().position(|&i| i == axis) {
                Some(i) => Axis::Horizontal(i),
                None => {
                    let axis = Axis::Vertical(vertical);
                    vertical += 1;
                    axis
                }
            })
            .collect();
        Self {
            axes,
            n,
            columns: n * vertical,
        }
    }

    fn equations(
        &self,
        forms: &[PolynomialForm],
        work: &mut WorkGuard,
    ) -> Result<Option<Vec<Vec<Polynomial>>>> {
        let mut equations = Vec::new();
        for form in forms.iter().filter(|form| form.degree() <= self.n) {
            if form.coefficients().any(|(wedge, _)| {
                wedge
                    .iter()
                    .filter(|&&i| matches!(self.axes[i], Axis::Vertical(_)))
                    .count()
                    > 1
            }) {
                return Ok(None);
            }
            combinations(self.n, form.degree(), |subset| {
                let count = self.columns + 1;
                work.charge(
                    count.saturating_add(
                        form.coefficients()
                            .len()
                            .saturating_mul(subset.len().saturating_add(1)),
                    ),
                )?;
                let mut row = vec![Polynomial::zero(); count];
                for (wedge, coefficient) in form.coefficients() {
                    if let Some((index, sign)) = self.graph_monomial(wedge, subset) {
                        if sign {
                            row[index] += coefficient;
                        } else {
                            row[index] -= coefficient;
                        }
                    }
                }
                if row.iter().any(|p| !p.is_zero()) {
                    equations.push(row);
                }
                Ok(())
            })?;
        }
        Ok(Some(equations))
    }

    fn graph_monomial(&self, wedge: &[usize], subset: &[usize]) -> Option<(usize, bool)> {
        let mut columns = Vec::with_capacity(wedge.len());
        let mut vertical = None;
        for &axis in wedge {
            match self.axes[axis] {
                Axis::Horizontal(i) => {
                    subset.binary_search(&i).ok()?;
                    columns.push(i);
                }
                Axis::Vertical(row) => {
                    vertical = Some((row, columns.len()));
                    columns.push(self.n);
                }
            }
        }
        let mut index = self.columns;
        if let Some((row, position)) = vertical {
            let column = subset
                .iter()
                .find(|i| !columns.contains(i))
                .copied()
                .expect("one unmatched slot");
            columns[position] = column;
            index = row * self.n + column;
        }
        let inversions: usize = columns
            .iter()
            .enumerate()
            .map(|(i, value)| columns[..i].iter().filter(|x| *x > value).count())
            .sum();
        Some((index, inversions.is_multiple_of(2)))
    }

    // A nonzero specialized minor stays nonzero locally. Equality with the generic
    // augmented rank rules out additional equations on the base point.
    fn certify_rank(
        &self,
        equations: &[Vec<Polynomial>],
        point: &BTreeMap<crate::Symbol, &BigRational>,
    ) -> Result<Option<usize>> {
        let rows = equations.len();
        let specialized: Vec<_> = equations
            .iter()
            .flat_map(|row| row[..self.columns].iter().map(|p| evaluate(p, point)))
            .collect();
        let local = matrix(rows, self.columns, &specialized)?.rank()?;
        let augmented = RationalFunctionMatrix::new(
            rows,
            self.columns + 1,
            equations
                .iter()
                .flatten()
                .cloned()
                .map(RationalFunction::from_polynomial)
                .collect(),
        )?;
        Ok((augmented.rank()? == local).then_some(local))
    }
}
