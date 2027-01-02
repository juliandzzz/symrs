//! Exact monomial gauge equations for normalized trivalent bases.

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs::{Expr, exp, pi, sqrt};
use symrs_algebra::linear::normal_forms::{DenseMatrix, integer_smith_form};
use symrs_core::ExactConstant;

use super::exact_expr::{expr_zero_status, phase_argument};
use super::{FSymbolKey, FusionCategory, expr_conj, expr_is_zero, expr_simplify};
use crate::topological_order::error::{Result, TopologicalOrderError};

type Vertex = (usize, usize, usize);

/// Nonzero basis-change factors `u_ab^c` indexed by fusion vertices `(a,b,c)`.
pub type VertexGauge = BTreeMap<Vertex, Expr>;

/// Outcome of an exact equivalence check at fixed object indices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GaugeEquivalenceResult {
    /// Verified normalized gauge taking the first associator to the second.
    Equivalent(VertexGauge),
    /// A fusion-rule, support or gauge-invariant mismatch.
    Inequivalent(String),
    /// Some needed exact arithmetic was outside the supported scalar domain.
    Undetermined(String),
}

impl GaugeEquivalenceResult {
    /// Whether a normalized exact gauge was found and verified.
    pub const fn is_equivalent(&self) -> bool {
        matches!(self, Self::Equivalent(_))
    }

    /// The witness, when the categories are gauge equivalent.
    pub const fn gauge_factors(&self) -> Option<&VertexGauge> {
        match self {
            Self::Equivalent(factors) => Some(factors),
            _ => None,
        }
    }
}

pub(super) fn apply(category: &FusionCategory, gauge: &VertexGauge) -> Result<FusionCategory> {
    for (&(a, b, c), factor) in gauge {
        for object in [a, b, c] {
            category.ring().check_object(object)?;
        }
        if category.ring().n(a, b, c) != 1 || expr_zero_status(factor) != Some(false) {
            return Err(TopologicalOrderError::InvalidFSymbol {
                detail: format!(
                    "gauge factor ({a},{b},{c}) must be admissible and provably nonzero"
                ),
            });
        }
        if is_unit_vertex((a, b, c)) && !expr_is_zero(&(factor - Expr::integer(1))) {
            return Err(TopologicalOrderError::InvalidFSymbol {
                detail: format!("unit gauge factor ({a},{b},{c}) must equal one"),
            });
        }
    }
    let symbols = category
        .f_symbols
        .iter()
        .map(|(&key, value)| {
            let mut factors = vec![value.clone()];
            for (vertex, power) in vertex_powers(key) {
                if let Some(factor) = gauge.get(&vertex) {
                    factors.push(nonzero_power(factor, &power)?);
                }
            }
            Ok((key, expr_simplify(&Expr::mul(factors))))
        })
        .collect::<Result<_>>()?;
    FusionCategory::new(category.ring().clone(), symbols)
}

pub(super) fn compare(
    first: &FusionCategory,
    second: &FusionCategory,
) -> Result<GaugeEquivalenceResult> {
    if first.ring.rules != second.ring.rules || first.ring.duals != second.ring.duals {
        return Ok(GaugeEquivalenceResult::Inequivalent(
            "fusion rules differ at fixed indices".into(),
        ));
    }
    if first.f_symbols == second.f_symbols {
        return Ok(GaugeEquivalenceResult::Equivalent(VertexGauge::new()));
    }
    let mut system = GaugeSystem::new(first);
    if let Some(verdict) = system.insert_equations(first, second)? {
        return Ok(verdict);
    }
    let witness = match system.solve()? {
        GaugeEquivalenceResult::Equivalent(witness) => witness,
        verdict => return Ok(verdict),
    };
    let transformed = first.apply_gauge(&witness)?;
    if let Some((key, _)) = transformed
        .f_symbols
        .iter()
        .find(|&(key, value)| !expr_is_zero(&(value - &second.f_symbols[key])))
    {
        return Ok(GaugeEquivalenceResult::Undetermined(format!(
            "could not certify the reconstructed gauge at {key:?}"
        )));
    }
    Ok(GaugeEquivalenceResult::Equivalent(witness))
}

struct GaugeSystem {
    columns: BTreeMap<Vertex, usize>,
    equations: BTreeMap<Vec<BigInt>, Expr>,
}

impl GaugeSystem {
    fn new(category: &FusionCategory) -> Self {
        let columns = category
            .ring()
            .admissible_triples()
            .into_iter()
            .filter(|&v| !is_unit_vertex(v))
            .enumerate()
            .map(|(index, v)| (v, index))
            .collect();
        Self {
            columns,
            equations: BTreeMap::new(),
        }
    }

    fn insert_equations(
        &mut self,
        first: &FusionCategory,
        second: &FusionCategory,
    ) -> Result<Option<GaugeEquivalenceResult>> {
        let mut undetermined = None;
        for (&key, source) in &first.f_symbols {
            let target = &second.f_symbols[&key];
            match (expr_zero_status(source), expr_zero_status(target)) {
                (Some(true), Some(true)) => continue,
                (Some(true), Some(false)) | (Some(false), Some(true)) => {
                    return Ok(Some(GaugeEquivalenceResult::Inequivalent(format!(
                        "associator support differs at {key:?}"
                    ))));
                }
                (Some(false), Some(false)) => (),
                _ => {
                    undetermined.get_or_insert_with(|| {
                        format!("could not certify associator support at {key:?}")
                    });
                    continue;
                }
            }
            let powers = vertex_powers(key);
            if powers.is_empty() {
                match expr_zero_status(&(source - target)) {
                    Some(true) => (),
                    Some(false) => {
                        return Ok(Some(GaugeEquivalenceResult::Inequivalent(format!(
                            "gauge-invariant coefficient differs at {key:?}"
                        ))));
                    }
                    None => {
                        undetermined.get_or_insert_with(|| {
                            format!("could not certify invariant coefficient at {key:?}")
                        });
                    }
                }
                continue;
            }
            let ratio = expr_simplify(&(target * nonzero_power(source, &BigInt::from(-1))?));
            let mut row = vec![BigInt::zero(); self.columns.len()];
            for (vertex, power) in powers {
                row[self.columns[&vertex]] = power;
            }
            if let Some(previous) = self.equations.get(&row) {
                match expr_zero_status(&(&ratio - previous)) {
                    Some(true) => (),
                    Some(false) => {
                        return Ok(Some(GaugeEquivalenceResult::Inequivalent(format!(
                            "equal gauge monomials give different ratios at {key:?}"
                        ))));
                    }
                    None => {
                        undetermined.get_or_insert_with(|| {
                            format!("could not compare repeated gauge monomial at {key:?}")
                        });
                    }
                }
            } else {
                self.equations.insert(row, ratio);
            }
        }
        Ok(undetermined.map(GaugeEquivalenceResult::Undetermined))
    }

    fn solve(self) -> Result<GaugeEquivalenceResult> {
        if self.equations.is_empty() {
            return Ok(GaugeEquivalenceResult::Equivalent(VertexGauge::new()));
        }
        let equation_count = self.equations.len();
        let (rows, ratios): (Vec<_>, Vec<_>) = self.equations.into_iter().unzip();
        let matrix = DenseMatrix::new(
            equation_count,
            self.columns.len(),
            rows.into_iter().flatten().collect(),
        )
        .map_err(gauge_algebra_error)?;
        // S = U M V, so gauge coordinates are u = y^V and diagonal equations are y^S = r^U.
        let (diagonal, left, right) = integer_smith_form(&matrix).map_err(gauge_algebra_error)?;
        let transformed = transform_monomials(&left, &ratios)?;
        let rank = (0..matrix.rows().min(matrix.cols()))
            .take_while(|&i| !diagonal[(i, i)].is_zero())
            .count();
        let mut unknown = None;
        for (i, ratio) in transformed.iter().enumerate().skip(rank) {
            match expr_zero_status(&(ratio - Expr::integer(1))) {
                Some(true) => (),
                Some(false) => {
                    return Ok(GaugeEquivalenceResult::Inequivalent(format!(
                        "Smith invariant differs at equation {i}"
                    )));
                }
                None => {
                    unknown.get_or_insert(i);
                }
            }
        }
        if let Some(i) = unknown {
            return Ok(GaugeEquivalenceResult::Undetermined(format!(
                "could not certify Smith invariant at equation {i}"
            )));
        }
        let mut smith_coordinates = vec![Expr::integer(1); self.columns.len()];
        for (i, ratio) in transformed.iter().take(rank).enumerate() {
            let Some(root) = certified_root(ratio, &diagonal[(i, i)])? else {
                return Ok(GaugeEquivalenceResult::Undetermined(format!(
                    "exact Smith-coordinate root unavailable at equation {i}"
                )));
            };
            smith_coordinates[i] = root;
        }
        let factors = transform_monomials(&right, &smith_coordinates)?;
        Ok(GaugeEquivalenceResult::Equivalent(
            self.columns
                .into_iter()
                .filter(|&(_, i)| !expr_is_zero(&(&factors[i] - Expr::integer(1))))
                .map(|(vertex, i)| (vertex, factors[i].clone()))
                .collect(),
        ))
    }
}

fn is_unit_vertex((a, b, _): Vertex) -> bool {
    a == 0 || b == 0
}

fn vertex_powers(k: FSymbolKey) -> Vec<(Vertex, BigInt)> {
    let factors = [
        ((k.a, k.b, k.e), 1),
        ((k.e, k.c, k.d), 1),
        ((k.b, k.c, k.f), -1),
        ((k.a, k.f, k.d), -1),
    ];
    let mut powers = BTreeMap::<_, i8>::new();
    for (vertex, delta) in factors {
        if !is_unit_vertex(vertex) {
            *powers.entry(vertex).or_default() += delta;
        }
    }
    powers
        .into_iter()
        .filter(|&(_, power)| power != 0)
        .map(|(vertex, power)| (vertex, BigInt::from(power)))
        .collect()
}

fn transform_monomials(matrix: &DenseMatrix<BigInt>, values: &[Expr]) -> Result<Vec<Expr>> {
    (0..matrix.rows())
        .map(|i| {
            let factors = values
                .iter()
                .enumerate()
                .filter(|&(j, _)| !matrix[(i, j)].is_zero())
                .map(|(j, value)| nonzero_power(value, &matrix[(i, j)]))
                .collect::<Result<Vec<_>>>()?;
            Ok(expr_simplify(&Expr::mul(factors)))
        })
        .collect()
}

fn certified_root(value: &Expr, degree: &BigInt) -> Result<Option<Expr>> {
    if degree.is_one() {
        return Ok(Some(value.clone()));
    }
    if expr_is_zero(&(value - Expr::integer(1))) {
        return Ok(Some(Expr::integer(1)));
    }
    let reciprocal = BigRational::new(BigInt::one(), degree.clone());
    let imaginary = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    if let Some(angle) = phase_argument(value) {
        return Ok(Some(exp(&imaginary
            * pi()
            * Expr::from_normalized_rational(angle * &reciprocal))));
    }
    let phase = exp(&imaginary * pi() * Expr::from_normalized_rational(reciprocal.clone()));
    let mut candidates = Vec::new();
    if let Ok(root) = Expr::pow_rational(value.clone(), reciprocal.clone()) {
        candidates.push(root);
    }
    if let Ok(root) = Expr::pow_rational(-value.clone(), reciprocal) {
        candidates.push(phase * root);
    }
    if *degree == BigInt::from(2) {
        let conjugate = expr_conj(value);
        let half = Expr::rational(1, 2).expect("nonzero constant denominator");
        let magnitude = sqrt(expr_simplify(&(value * &conjugate)));
        let real = (&conjugate + value) * &half;
        let real_root = sqrt((magnitude + real) * &half);
        if expr_zero_status(&real_root) == Some(false) {
            let imaginary_component = (value - conjugate) * half;
            candidates.push(
                real_root.clone()
                    + imaginary_component
                        * nonzero_power(&(Expr::integer(2) * real_root), &BigInt::from(-1))?,
            );
        }
    }
    for candidate in candidates {
        let powered = Expr::pow(candidate.clone(), degree.clone()).map_err(gauge_algebra_error)?;
        if expr_is_zero(&(powered - value)) {
            return Ok(Some(expr_simplify(&candidate)));
        }
    }
    Ok(None)
}

fn nonzero_power(value: &Expr, power: &BigInt) -> Result<Expr> {
    // All bases have been certified to be defined and nonzero before monomial arithmetic.
    Expr::pow(value.without_conditions(), power.clone())
        .map(|powered| powered.without_conditions())
        .map_err(gauge_algebra_error)
}

fn gauge_algebra_error(error: impl std::fmt::Display) -> TopologicalOrderError {
    TopologicalOrderError::AlgebraFailure {
        detail: error.to_string(),
    }
}
