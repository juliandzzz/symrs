//! Projective charts and endpoint monomialization.

use std::collections::{BTreeMap, BTreeSet};

use symrs_algebra::Polynomial;
use symrs_core::{Expr, Symbol};

use super::SectorError;
use crate::graph::{ExternalLeg, FeynmanGraph, SymanzikPolynomials};

/// Work budgets for chart construction, endpoint subtraction and cubature.
#[derive(Clone, Copy, Debug)]
pub struct SectorOptions {
    max_depth: usize,
    pub(super) max_charts: usize,
    pub(super) max_subtraction_branches: usize,
    pub(super) max_quadrature_points: usize,
}

impl Default for SectorOptions {
    fn default() -> Self {
        Self {
            max_depth: 64,
            max_charts: 32_768,
            max_subtraction_branches: 65_536,
            max_quadrature_points: 100_000_000,
        }
    }
}

impl SectorOptions {
    /// Remove configurable work limits. Arithmetic and allocation checks still apply.
    #[must_use]
    pub const fn unbounded() -> Self {
        Self {
            max_depth: usize::MAX,
            max_charts: usize::MAX,
            max_subtraction_branches: usize::MAX,
            max_quadrature_points: usize::MAX,
        }
    }

    /// Limit the number of blowups on a single path (excluding the primary projection).
    #[must_use]
    pub const fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }

    /// Limit the number of charts visited, counting internal nodes as well as leaves.
    #[must_use]
    pub const fn with_max_charts(mut self, max_charts: usize) -> Self {
        self.max_charts = max_charts;
        self
    }

    /// Limit the number of Taylor subtraction branches across all charts.
    #[must_use]
    pub const fn with_max_subtraction_branches(mut self, max_subtraction_branches: usize) -> Self {
        self.max_subtraction_branches = max_subtraction_branches;
        self
    }

    /// Limit the number of cubature points across all Laurent coefficients.
    #[must_use]
    pub const fn with_max_quadrature_points(mut self, max_quadrature_points: usize) -> Self {
        self.max_quadrature_points = max_quadrature_points;
        self
    }
}

/// A monomial factor `x^(constant_twice/2 + epsilon * ε)` in a chart.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct EndpointExponent {
    constant_twice: i64,
    epsilon: i64,
}

impl EndpointExponent {
    pub fn constant_twice(self) -> i64 {
        self.constant_twice
    }

    pub fn epsilon(self) -> i64 {
        self.epsilon
    }
}

/// An integrated unit-cube chart after factoring endpoint monomials.
#[derive(Clone, Debug)]
pub struct Sector {
    primary: usize,
    variables: Vec<Symbol>,
    exponents: Vec<EndpointExponent>,
    u: RegularPolynomial,
    f: RegularPolynomial,
}

impl Sector {
    /// Index of the largest original Feynman parameter, in edge order.
    pub fn primary_parameter(&self) -> usize {
        self.primary
    }

    pub fn variables(&self) -> &[Symbol] {
        &self.variables
    }

    /// The residual `U`, with a generically nonzero constant term.
    pub fn u(&self) -> &Expr {
        &self.u.expression
    }

    /// The residual `F`, with a generically nonzero constant term.
    pub fn f(&self) -> &Expr {
        &self.f.expression
    }

    /// Exponents of the chart coordinates, including the Jacobian.
    pub fn exponents(&self) -> &[EndpointExponent] {
        &self.exponents
    }

    pub(super) fn euclidean_coefficients(&self) -> impl Iterator<Item = (&Expr, bool)> {
        [&self.u, &self.f].into_iter().flat_map(|poly| {
            poly.coefficients
                .iter()
                .enumerate()
                .map(|(i, coefficient)| (coefficient, i == poly.constant))
        })
    }
}

/// A deterministic decomposition of a scalar integral.
#[derive(Clone, Debug)]
pub struct SectorDecomposition {
    pub(super) options: SectorOptions,
    sectors: Vec<Sector>,
    powers: Vec<u32>,
    loops: u32,
    u_power_twice: i64,
    gamma_argument_twice: i64,
}

impl SectorDecomposition {
    /// Computes the graph polynomials, then constructs endpoint-resolved charts.
    /// The cut callback returns Minkowski momentum squares, as in `FeynmanGraph::symanzik`.
    pub fn from_graph(
        graph: &FeynmanGraph,
        cut_invariant: impl Fn(&[&ExternalLeg]) -> Expr,
        powers: &[u32],
        dimension: i32,
        options: SectorOptions,
    ) -> Result<Self, SectorError> {
        Self::from_symanzik(&graph.symanzik(cut_invariant)?, powers, dimension, options)
    }

    /// Constructs one primary chart per propagator, then recursively resolves endpoints.
    /// Scaleless inputs have no sectors and represent zero in dimensional regularization.
    pub fn from_symanzik(
        polynomials: &SymanzikPolynomials,
        powers: &[u32],
        dimension: i32,
        options: SectorOptions,
    ) -> Result<Self, SectorError> {
        symrs_core::check_cancelled()?;
        let parameters: Vec<_> = polynomials.parameters().cloned().collect();
        if parameters.len() != powers.len() {
            return Err(SectorError::PropagatorCount {
                expected: parameters.len(),
                actual: powers.len(),
            });
        }
        if let Some(index) = powers.iter().position(|&power| power == 0) {
            return Err(SectorError::ZeroPropagatorPower { index });
        }
        if parameters.is_empty() {
            return Err(SectorError::InvalidSymanzik);
        }
        let u = polynomials.sector_u(&parameters)?;
        let loops = u.homogeneous_degree()?;
        let nu_twice: i128 = powers.iter().map(|&power| 2 * i128::from(power)).sum();
        let dimension = i128::from(dimension);
        let gamma = nu_twice - i128::from(loops) * dimension;
        let gamma_argument_twice = i64::try_from(gamma).map_err(|_| SectorError::Overflow)?;
        let u_power_twice = i64::try_from(gamma - dimension).map_err(|_| SectorError::Overflow)?;
        let mut result = Self {
            options,
            sectors: Vec::new(),
            powers: powers.to_vec(),
            loops,
            u_power_twice,
            gamma_argument_twice,
        };
        if polynomials.is_scaleless() {
            return Ok(result);
        }
        let f = polynomials.sector_f(&parameters);
        if Some(f.homogeneous_degree()?) != loops.checked_add(1) {
            return Err(SectorError::InvalidSymanzik);
        }
        let mut budget = options.max_charts;
        for primary in 0..parameters.len() {
            let chart = Chart {
                u: u.project(primary),
                f: f.project(primary),
                measure: except(powers, primary).into_iter().map(i64::from).collect(),
                u_monomial: vec![0; parameters.len() - 1],
                f_monomial: vec![0; parameters.len() - 1],
                ancestry: Some(Vec::new()),
                depth: 0,
            };
            result.resolve(primary, except(&parameters, primary), chart, &mut budget)?;
        }
        Ok(result)
    }

    pub fn sectors(&self) -> &[Sector] {
        &self.sectors
    }

    pub(super) fn powers(&self) -> &[u32] {
        &self.powers
    }

    pub(super) fn loop_count(&self) -> u32 {
        self.loops
    }

    pub(super) fn residual_powers_twice(&self) -> (i64, i64) {
        (self.u_power_twice, -self.gamma_argument_twice)
    }

    fn resolve(
        &mut self,
        primary: usize,
        variables: Vec<Symbol>,
        initial: Chart,
        budget: &mut usize,
    ) -> Result<(), SectorError> {
        let mut pending = vec![initial];
        while let Some(mut chart) = pending.pop() {
            symrs_core::check_cancelled()?;
            *budget = budget
                .checked_sub(1)
                .ok_or(SectorError::ResourceLimit("chart count"))?;
            chart.u.factor_monomial(&mut chart.u_monomial)?;
            chart.f.factor_monomial(&mut chart.f_monomial)?;
            let Some(center) = chart.blowup_center(self.options.max_depth) else {
                self.sectors
                    .push(self.finish_chart(primary, &variables, chart)?);
                continue;
            };
            if chart.depth >= self.options.max_depth {
                return Err(SectorError::DepthLimit(self.options.max_depth));
            }
            for &pivot in center.iter().rev() {
                pending.push(chart.blowup(&center, pivot)?);
            }
        }
        Ok(())
    }

    fn finish_chart(
        &self,
        primary: usize,
        variables: &[Symbol],
        chart: Chart,
    ) -> Result<Sector, SectorError> {
        let (u_power, f_power) = self.residual_powers_twice();
        let loops = i128::from(self.loops);
        let exponents = chart
            .measure
            .into_iter()
            .zip(chart.u_monomial)
            .zip(chart.f_monomial)
            .map(|((measure, u), f)| {
                let (u, f) = (i128::from(u), i128::from(f));
                let constant = 2 * (i128::from(measure) - 1)
                    + u * i128::from(u_power)
                    + f * i128::from(f_power);
                let slope = u * (loops + 1) - f * loops;
                Ok(EndpointExponent {
                    constant_twice: i64::try_from(constant).map_err(|_| SectorError::Overflow)?,
                    epsilon: i64::try_from(slope).map_err(|_| SectorError::Overflow)?,
                })
            })
            .collect::<Result<_, SectorError>>()?;
        Ok(Sector {
            primary,
            variables: variables.to_vec(),
            exponents,
            u: chart.u.into_regular(variables)?,
            f: chart.f.into_regular(variables)?,
        })
    }
}

#[derive(Clone)]
struct Chart {
    u: ParameterPolynomial,
    f: ParameterPolynomial,
    // Exponent of x_i in the measure, plus one. This absorbs the Jacobian.
    measure: Vec<i64>,
    u_monomial: Vec<u32>,
    f_monomial: Vec<u32>,
    ancestry: Option<Vec<Support>>,
    depth: usize,
}

impl Chart {
    fn blowup_center(&mut self, max_depth: usize) -> Option<Vec<usize>> {
        let unresolved = [&self.u, &self.f]
            .into_iter()
            .find(|poly| poly.constant_index().is_none())?;
        if let Some(ancestry) = &mut self.ancestry {
            let shape = Support::new(&self.u, &self.f);
            if self.depth < (max_depth / 2).min(8) && !ancestry.contains(&shape) {
                ancestry.push(shape);
                return Some(unresolved.minimal_hitting_set());
            }
            self.ancestry = None;
        }
        Some(unresolved.binomial_center().into())
    }

    fn blowup(&self, center: &[usize], pivot: usize) -> Result<Self, SectorError> {
        let mut child = self.clone();
        child.depth += 1;
        child.u.blowup(center, pivot)?;
        child.f.blowup(center, pivot)?;
        child.u_monomial[pivot] = checked_sum(center.iter().map(|&i| self.u_monomial[i]))?;
        child.f_monomial[pivot] = checked_sum(center.iter().map(|&i| self.f_monomial[i]))?;
        child.measure[pivot] = center.iter().try_fold(0_i64, |sum, &i| {
            sum.checked_add(self.measure[i])
                .ok_or(SectorError::Overflow)
        })?;
        Ok(child)
    }
}

#[derive(Clone, Eq, PartialEq)]
struct Support([Vec<Vec<u32>>; 2]);

impl Support {
    fn new(u: &ParameterPolynomial, f: &ParameterPolynomial) -> Self {
        Self([u, f].map(|p| {
            let mut powers: Vec<_> = p.0.iter().map(|term| term.powers.clone()).collect();
            powers.sort_unstable();
            powers
        }))
    }
}

#[derive(Clone)]
struct ParameterPolynomial(Vec<Term>);

#[derive(Clone)]
struct Term {
    powers: Vec<u32>,
    coefficient: Expr,
}

#[derive(Clone, Debug)]
struct RegularPolynomial {
    expression: Expr,
    coefficients: Vec<Expr>,
    constant: usize,
}

impl ParameterPolynomial {
    fn from_polynomial(polynomial: &Polynomial, parameters: &[Symbol]) -> Self {
        let parameter_set: BTreeSet<_> = parameters.iter().collect();
        let variables = polynomial.variables();
        let coordinates: Vec<_> = parameters
            .iter()
            .map(|x| variables.binary_search(x).ok())
            .collect();
        let others: Vec<_> = variables
            .iter()
            .enumerate()
            .filter(|(_, x)| !parameter_set.contains(x))
            .collect();
        let mut grouped: BTreeMap<Vec<u32>, Vec<Expr>> = BTreeMap::new();
        for (powers, coefficient) in polynomial.terms() {
            let key = coordinates
                .iter()
                .map(|i| i.map_or(0, |i| powers[i]))
                .collect();
            let coefficient = Expr::mul(
                std::iter::once(Expr::from_normalized_rational(coefficient.clone())).chain(
                    others
                        .iter()
                        .filter(|(i, _)| powers[*i] > 0)
                        .map(|&(i, x)| {
                            Expr::pow(Expr::symbol(x.name()), powers[i])
                                .expect("nonnegative symbolic power")
                        }),
                ),
            );
            grouped.entry(key).or_default().push(coefficient);
        }
        Self(
            grouped
                .into_iter()
                .filter_map(|(powers, values)| {
                    let coefficient = Expr::add(values);
                    (!coefficient.is_zero()).then_some(Term {
                        powers,
                        coefficient,
                    })
                })
                .collect(),
        )
    }

    fn homogeneous_degree(&self) -> Result<u32, SectorError> {
        let mut terms = self.0.iter();
        let first = terms.next().ok_or(SectorError::InvalidSymanzik)?;
        let degree = checked_sum(first.powers.iter().copied())?;
        for term in terms {
            if checked_sum(term.powers.iter().copied())? != degree {
                return Err(SectorError::InvalidSymanzik);
            }
        }
        Ok(degree)
    }

    fn project(&self, primary: usize) -> Self {
        // Homogeneity makes this projection injective on the original support.
        Self(
            self.0
                .iter()
                .map(|term| Term {
                    powers: except(&term.powers, primary),
                    coefficient: term.coefficient.clone(),
                })
                .collect(),
        )
    }

    fn factor_monomial(&mut self, monomial: &mut [u32]) -> Result<(), SectorError> {
        for (i, factor) in monomial.iter_mut().enumerate() {
            symrs_core::check_cancelled()?;
            let min = self
                .0
                .iter()
                .map(|term| term.powers[i])
                .min()
                .expect("nonzero polynomial");
            *factor = factor.checked_add(min).ok_or(SectorError::Overflow)?;
            for term in &mut self.0 {
                term.powers[i] -= min;
            }
        }
        Ok(())
    }

    fn constant_index(&self) -> Option<usize> {
        self.0
            .iter()
            .position(|term| term.powers.iter().all(|&power| power == 0))
    }

    fn minimal_hitting_set(&self) -> Vec<usize> {
        let mut center: Vec<_> = (0..self.0[0].powers.len()).collect();
        for idx in (0..center.len()).rev() {
            if self.0.iter().all(|term| {
                center
                    .iter()
                    .enumerate()
                    .any(|(j, &i)| j != idx && term.powers[i] > 0)
            }) {
                center.remove(idx);
            }
        }
        center
    }

    fn binomial_center(&self) -> [usize; 2] {
        // Resolve incomparable pairs in fixed order. A monomial substitution
        // preserves previously established divisibility, and extraction shifts
        // both exponent vectors by the same amount.
        for (i, a) in self.0.iter().enumerate() {
            for b in &self.0[i + 1..] {
                let differences = a
                    .powers
                    .iter()
                    .zip(&b.powers)
                    .map(|(&a, &b)| i64::from(a) - i64::from(b))
                    .enumerate();
                let (p, max) = differences
                    .clone()
                    .max_by_key(|&(_, diff)| diff)
                    .expect("chart variables");
                let (n, min) = differences
                    .min_by_key(|&(_, diff)| diff)
                    .expect("chart variables");
                if max > 0 && min < 0 {
                    // Either pivot replaces one extremal entry with max + min.
                    // Both sign-specific (maximum magnitude, multiplicity) pairs
                    // are nonincreasing and one strictly decreases in each child.
                    return [p.min(n), p.max(n)];
                }
            }
        }
        unreachable!("a divisibility chain has a least monomial, already factored")
    }

    fn blowup(&mut self, center: &[usize], pivot: usize) -> Result<(), SectorError> {
        for term in &mut self.0 {
            term.powers[pivot] = checked_sum(center.iter().map(|&i| term.powers[i]))?;
        }
        Ok(())
    }

    fn into_regular(self, variables: &[Symbol]) -> Result<RegularPolynomial, SectorError> {
        let constant = self.constant_index().expect("resolved polynomial");
        let mut expressions = Vec::with_capacity(self.0.len());
        let mut coefficients = Vec::with_capacity(self.0.len());
        for Term {
            powers,
            coefficient,
        } in self.0
        {
            let mut factors = vec![coefficient.clone()];
            for (variable, power) in variables.iter().zip(powers) {
                if power > 0 {
                    factors.push(Expr::pow(Expr::symbol(variable.name()), power)?);
                }
            }
            expressions.push(Expr::mul(factors));
            coefficients.push(coefficient);
        }
        Ok(RegularPolynomial {
            expression: Expr::add(expressions),
            coefficients,
            constant,
        })
    }
}

fn except<T: Clone>(values: &[T], skipped: usize) -> Vec<T> {
    values[..skipped]
        .iter()
        .chain(&values[skipped + 1..])
        .cloned()
        .collect()
}

fn checked_sum(mut values: impl Iterator<Item = u32>) -> Result<u32, SectorError> {
    values.try_fold(0_u32, |sum, value| {
        sum.checked_add(value).ok_or(SectorError::Overflow)
    })
}

impl SymanzikPolynomials {
    fn sector_u(&self, parameters: &[Symbol]) -> Result<ParameterPolynomial, SectorError> {
        if self.u().is_zero() {
            return Err(SectorError::InvalidSymanzik);
        }
        Ok(ParameterPolynomial::from_polynomial(self.u(), parameters))
    }

    fn sector_f(&self, parameters: &[Symbol]) -> ParameterPolynomial {
        ParameterPolynomial::from_polynomial(self.f(), parameters)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strategy_a_cycle_switches_to_terminating_pair_descent() {
        let polynomial = |powers: Vec<Vec<u32>>| {
            ParameterPolynomial(
                powers
                    .into_iter()
                    .map(|powers| Term {
                        powers,
                        coefficient: Expr::integer(1),
                    })
                    .collect(),
            )
        };
        let mut chart = Chart {
            u: polynomial(vec![vec![0, 0, 0]]),
            f: polynomial(vec![vec![0, 2, 0], vec![1, 0, 2]]),
            measure: vec![1; 3],
            u_monomial: vec![0; 3],
            f_monomial: vec![0; 3],
            ancestry: Some(Vec::new()),
            depth: 0,
        };
        for (center, pivot) in [([0, 1], 0), ([0, 2], 0)] {
            assert_eq!(chart.blowup_center(16).unwrap(), center);
            chart = chart.blowup(&center, pivot).unwrap();
            chart.f.factor_monomial(&mut chart.f_monomial).unwrap();
        }
        assert_eq!(chart.blowup_center(16).unwrap(), [1, 2]);
        assert!(chart.ancestry.is_none());
        let mut decomposition = SectorDecomposition {
            options: SectorOptions::default().with_max_depth(2),
            sectors: Vec::new(),
            powers: vec![1; 4],
            loops: 1,
            u_power_twice: 0,
            gamma_argument_twice: 4,
        };
        let variables = ["x2", "x3", "x4"].map(Symbol::new).to_vec();
        assert!(matches!(
            decomposition.resolve(0, variables.clone(), chart.clone(), &mut 100),
            Err(SectorError::DepthLimit(2))
        ));
        decomposition.options = SectorOptions::default().with_max_depth(16);
        decomposition
            .resolve(0, variables, chart, &mut 100)
            .unwrap();
        assert!(!decomposition.sectors().is_empty());
        assert!(decomposition.sectors().iter().all(|sector| {
            sector
                .euclidean_coefficients()
                .filter(|(_, constant)| *constant)
                .count()
                == 2
        }));
    }
}
