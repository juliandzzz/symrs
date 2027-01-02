//! Graph pullback of a polynomial EDS and the first prolongation of its symbol.

use super::super::polynomial::{compact, partial};
use super::super::{DiffAlgebraLimits, DifferentialRing, Ranking, ThomasDecomposition, rifsimp};
use super::forms::evaluate;
use super::{
    CartanReport, CartanVerdict, EdsError, EdsLimits, ExteriorDifferentialSystem, Result,
    combinations, matrix,
};
use crate::Symbol;
use num_rational::BigRational;
use num_traits::Zero;
use std::collections::{BTreeMap, BTreeSet};
use symrs_algebra::{Polynomial, RationalFunction, RationalFunctionMatrix};
use symrs_core::WorkGuard;

/// A first-order differential system in a fixed graph chart.
#[derive(Clone, Debug)]
pub struct PdeTableau {
    ring: DifferentialRing,
    equations: Vec<Polynomial>,
    coordinates: Vec<Symbol>,
}

/// Exact symbol data at a rational first jet and the supplied horizontal flag.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TableauReport {
    /// Tableau characters s₁,…,sₙ, successive rank increments on restriction.
    pub characters: Vec<usize>,
    pub symbol_rank: usize,
    pub prolongation_rank: usize,
    pub prolongation_dimension: usize,
    /// The upper bound Σ i sᵢ on the dimension of the first prolongation.
    pub cartan_bound: usize,
    /// Nonzero contractions of the affine source with a left-kernel basis.
    pub obstructions: Vec<BigRational>,
}

impl TableauReport {
    /// Equality in Cartan’s test for this flag, with solvable first prolongation.
    /// This does not certify constant rank in a neighbourhood.
    pub fn is_involutive(&self) -> bool {
        self.cartan_bound == self.prolongation_dimension && self.obstructions.is_empty()
    }
}

/// Polar characters s₀,…,sₙ, symbol test, and differential completion.
#[derive(Clone, Debug)]
pub struct CartanKahlerReport {
    pub polar: CartanReport,
    pub tableau: TableauReport,
    pub completion: ThomasDecomposition,
}

impl CartanKahlerReport {
    /// Both flag tests passed and the differential system is consistent.
    /// This is not a claim that every jet in the chart has an analytic lift.
    pub fn is_involutive(&self) -> bool {
        self.polar.verdict == CartanVerdict::Ordinary
            && self.tableau.is_involutive()
            && !self.completion.components().is_empty()
    }
}

impl ExteriorDifferentialSystem {
    /// Pull back each closed generator to a graph. A wedge coefficient pulls
    /// back by the corresponding minor, including wedges with multiple fields.
    pub fn lower(
        &self,
        independence: &[usize],
        ranking: Ranking,
        limits: EdsLimits,
    ) -> Result<PdeTableau> {
        let axes: BTreeSet<_> = independence.iter().copied().collect();
        if axes.is_empty()
            || axes.len() != independence.len()
            || axes.len() == self.coordinates.len()
            || axes.last().is_some_and(|&a| a >= self.coordinates.len())
        {
            return Err(EdsError::Independence);
        }
        let fields = self
            .coordinates
            .iter()
            .enumerate()
            .filter(|(i, _)| !axes.contains(i))
            .map(|(_, x)| x.clone())
            .collect();
        let ring = DifferentialRing::new(
            independence
                .iter()
                .map(|&i| self.coordinates[i].clone())
                .collect(),
            fields,
            ranking,
        )?;
        let mut work = WorkGuard::with_limit(Some(limits.max_work));
        let n = axes.len();
        work.charge(n.saturating_mul(self.coordinates.len()))?;
        let mut graph = Vec::new();
        for (row, coordinate) in self.coordinates.iter().enumerate() {
            let mut values = Vec::new();
            for (j, &axis) in independence.iter().enumerate() {
                values.push(if axes.contains(&row) {
                    if row == axis {
                        RationalFunction::one()
                    } else {
                        RationalFunction::zero()
                    }
                } else {
                    RationalFunction::variable(ring.first_jet(coordinate, j)?)
                });
            }
            graph.push(values);
        }
        let mut equations = Vec::new();
        for form in self.generators() {
            let k = form.degree();
            combinations(n, k, |columns| {
                let mut equation = Polynomial::zero();
                for (wedge, coefficient) in form.coefficients() {
                    work.charge(k.saturating_mul(k).saturating_add(1))?;
                    let entries = wedge
                        .iter()
                        .flat_map(|&row| columns.iter().map(move |&col| (row, col)))
                        .map(|(i, j)| graph[i][j].clone())
                        .collect();
                    let minor = RationalFunctionMatrix::new(k, k, entries)?.determinant()?;
                    debug_assert_eq!(minor.denominator(), &Polynomial::one());
                    equation += coefficient.mul(minor.numerator())?;
                }
                if !equation.is_zero() {
                    equations.push(compact(equation));
                }
                Ok(())
            })?;
        }
        Ok(PdeTableau {
            ring,
            equations,
            coordinates: self.coordinates.clone(),
        })
    }

    /// Compare the polar bound and symmetric symbol prolongation on the same flag.
    pub fn cartan_kahler(
        &self,
        point: &[BigRational],
        flag: &[Vec<BigRational>],
        independence: &[usize],
        limits: EdsLimits,
        differential: DiffAlgebraLimits,
    ) -> Result<CartanKahlerReport> {
        let polar = self.cartan_test(point, flag, independence, limits)?;
        let pde = self.lower(independence, Ranking::Orderly, limits)?;
        let tableau = pde.cartan_test(point, flag, limits)?;
        let completion = pde.complete(differential)?;
        Ok(CartanKahlerReport {
            polar,
            tableau,
            completion,
        })
    }
}

impl PdeTableau {
    /// Use axes followed by fields as ambient coordinates for the point and flag.
    pub fn new(ring: DifferentialRing, equations: Vec<Polynomial>) -> Result<Self> {
        for equation in &equations {
            for variable in equation.variables() {
                if ring.jet(variable)?.is_some_and(|jet| jet.order() > 1) {
                    return Err(EdsError::NotFirstOrder);
                }
            }
        }
        let coordinates = ring.graph_layout();

        Ok(Self {
            ring,
            equations,
            coordinates,
        })
    }

    pub const fn ring(&self) -> &DifferentialRing {
        &self.ring
    }
    pub fn equations(&self) -> &[Polynomial] {
        &self.equations
    }

    /// Complete globally in the selected ranking, even when no integral flag is known.
    pub fn complete(&self, limits: DiffAlgebraLimits) -> Result<ThomasDecomposition> {
        Ok(rifsimp(&self.ring, &self.equations, &[], limits)?)
    }

    /// The graph is recovered by solving for its slopes in the supplied, possibly
    /// non-coordinate basis. EDS-derived tableaux use the original ambient order.
    pub fn cartan_test(
        &self,
        point: &[BigRational],
        flag: &[Vec<BigRational>],
        limits: EdsLimits,
    ) -> Result<TableauReport> {
        let layout = self.ring.graph_layout();
        let (axes, fields) = layout.split_at(self.ring.dimension());

        let (n, m) = (axes.len(), fields.len());
        let dimension = self.coordinates.len();
        if point.len() != dimension || flag.len() != n || flag.iter().any(|v| v.len() != dimension)
        {
            return Err(EdsError::Dimension);
        }
        let mut work = WorkGuard::with_limit(Some(limits.max_work));
        work.charge(n.saturating_mul(dimension))?;
        let positions: BTreeMap<_, _> = self
            .coordinates
            .iter()
            .enumerate()
            .map(|(i, x)| (x, i))
            .collect();
        let project = |coordinates: &[Symbol]| {
            let indices: Vec<_> = coordinates.iter().map(|x| positions[x]).collect();
            matrix(
                n,
                indices.len(),
                flag.iter()
                    .flat_map(|v| indices.iter().map(move |&i| &v[i])),
            )
        };
        let horizontal = project(axes)?;
        if horizontal.rank()? != n {
            return Err(EdsError::Independence);
        }
        let slopes = horizontal.solve(&project(fields)?)?;
        let mut values: BTreeMap<_, _> = self
            .coordinates
            .iter()
            .cloned()
            .zip(point.iter().cloned())
            .collect();
        let mut jets = Vec::new();
        for (i, x) in fields.iter().enumerate() {
            for j in 0..n {
                let symbol = self.ring.first_jet(x, j)?;
                values.insert(
                    symbol.clone(),
                    slopes[(j, i)].as_rational().expect("rational input"),
                );
                jets.push(symbol);
            }
        }
        let mut seconds = Vec::new();
        for x in fields {
            for i in 0..n {
                work.charge(n - i)?;
                for j in i..n {
                    let mut orders = vec![0; n];
                    orders[i] += 1;
                    orders[j] += 1;
                    let symbol = self.ring.symbol(x, &orders)?;
                    values.insert(symbol.clone(), BigRational::zero());
                    seconds.push(symbol);
                }
            }
        }
        let values = values.iter().map(|(x, q)| (x.clone(), q)).collect();
        let (symbol, residual) = linearization(&self.equations, &jets, &values, &mut work)?;
        if residual.iter().any(|q| !q.is_zero()) {
            return Err(EdsError::NotIntegral);
        }
        let (symbol_rank, characters, cartan_bound) =
            symbol_characters(symbol, &horizontal, m, &mut work)?;
        let mut prolonged = Vec::new();
        for p in &self.equations {
            work.charge(n)?;
            for i in 0..n {
                prolonged.push(self.ring.derivative_axis(p, i)?);
            }
        }
        let (rows, source) = linearization(&prolonged, &seconds, &values, &mut work)?;
        let operator = matrix(rows.len(), seconds.len(), rows.iter().flatten())?;
        let relations = operator.transpose()?.nullspace_basis()?;
        let prolongation_rank = rows.len() - relations.columns();
        let compatibility = relations
            .transpose()?
            .mul(&matrix(source.len(), 1, &source)?)?;
        let obstructions = compatibility
            .entries()
            .iter()
            .filter(|v| !v.is_zero())
            .map(|v| v.as_rational().expect("rational input"))
            .collect();
        Ok(TableauReport {
            characters,
            symbol_rank,
            prolongation_rank,
            prolongation_dimension: seconds.len() - prolongation_rank,
            cartan_bound,
            obstructions,
        })
    }
}

fn symbol_characters(
    mut symbol: Vec<Vec<BigRational>>,
    horizontal: &RationalFunctionMatrix,
    m: usize,
    work: &mut WorkGuard,
) -> Result<(usize, Vec<usize>, usize)> {
    let n = horizontal.rows();
    let columns = n.checked_mul(m).ok_or(EdsError::Dimension)?;
    let symbol_rank = matrix(symbol.len(), columns, symbol.iter().flatten())?.rank()?;
    let mut previous = symbol_rank;
    let mut characters = Vec::new();
    let mut cartan_bound = 0usize;
    for (i, axis) in horizontal.iter_rows().enumerate() {
        work.charge(m.saturating_mul(columns))?;
        for field in 0..m {
            let mut row = vec![BigRational::zero(); columns];
            for (j, a) in axis.iter().enumerate() {
                row[field * n + j] = a.as_rational().expect("rational input");
            }
            symbol.push(row);
        }
        let rank = matrix(symbol.len(), columns, symbol.iter().flatten())?.rank()?;
        let character = rank - previous;
        characters.push(character);
        cartan_bound = (i + 1)
            .checked_mul(character)
            .and_then(|v| v.checked_add(cartan_bound))
            .ok_or(EdsError::Dimension)?;
        previous = rank;
    }
    Ok((symbol_rank, characters, cartan_bound))
}

fn linearization(
    equations: &[Polynomial],
    jets: &[Symbol],
    values: &BTreeMap<Symbol, &BigRational>,
    work: &mut WorkGuard,
) -> Result<(Vec<Vec<BigRational>>, Vec<BigRational>)> {
    let mut rows = Vec::new();
    let mut source = Vec::new();
    for p in equations {
        work.charge(jets.len())?;
        source.push(evaluate(p, values));
        let row = jets
            .iter()
            .map(|x| match p.variables().binary_search(x) {
                Ok(i) => evaluate(&partial(p, i), values),
                Err(_) => BigRational::zero(),
            })
            .collect();
        rows.push(row);
    }
    Ok((rows, source))
}
