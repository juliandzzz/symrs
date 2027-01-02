//! Exact braidings, ribbon data, and modular tensor categories.

pub mod catalog;
mod hexagon;
mod modular;
mod solver;

use std::collections::{BTreeMap, btree_map::Entry};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs::{ExactConstant, Expr, exp, pi};

use crate::topological_order::error::{Result, TopologicalOrderError};
use crate::topological_order::fusion::{
    FusionCategory, FusionRing, expr_conj, expr_is_zero, expr_simplify, expr_zero_status,
    phase_argument,
};

pub use catalog::{
    antisemion_category, deligne_product, double_semion_mtc, fibonacci_mtc, ising_mtc,
    semion_category, su2_k_mtc, svec_category, toric_code_mtc, zn_modular_category,
};
pub use hexagon::{HexagonKind, HexagonReport, HexagonResidual};
pub use modular::ModularData;
pub use solver::solve_hexagon;

/// The coefficient `R_c^{ab}` for braiding `a` over `b` in channel `c`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct RSymbolKey {
    pub a: usize,
    pub b: usize,
    pub c: usize,
}

impl RSymbolKey {
    const fn new(a: usize, b: usize, c: usize) -> Self {
        Self { a, b, c }
    }

    fn admissible(self, ring: &FusionRing) -> bool {
        [self.a, self.b, self.c].iter().all(|&a| a < ring.rank())
            && ring.n(self.a, self.b, self.c) == 1
    }
}

/// Exact braiding coefficients keyed by oriented fusion channel.
pub type RSymbols = BTreeMap<RSymbolKey, Expr>;

/// A commutative, multiplicity-free fusion category with normalized braiding coefficients.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BraidedCategory {
    fusion: FusionCategory,
    braiding: RSymbols,
}

impl BraidedCategory {
    /// Checks admissibility, completeness, invertibility and vacuum normalization.
    /// Omitted admissible vacuum entries are filled with one.
    pub fn new(fusion: FusionCategory, mut braiding: RSymbols) -> Result<Self> {
        let ring = fusion.ring();
        if !ring.is_commutative() {
            return Err(invalid_braiding(
                "braiding requires a commutative fusion ring".into(),
            ));
        }
        if let Some(key) = braiding.keys().find(|&&key| !key.admissible(ring)) {
            return Err(invalid_braiding(format!("inadmissible index {key:?}")));
        }
        for (a, b, c) in ring.admissible_triples() {
            let key = RSymbolKey::new(a, b, c);
            let vacuum_input = a == 0 || b == 0;
            let value = match braiding.entry(key) {
                Entry::Vacant(entry) if vacuum_input => entry.insert(Expr::integer(1)),
                Entry::Vacant(_) => {
                    return Err(invalid_braiding(format!("missing braiding entry {key:?}")));
                }
                Entry::Occupied(entry) => entry.into_mut(),
            };
            if vacuum_input {
                if !expr_is_zero(&(&*value - Expr::integer(1))) {
                    return Err(invalid_braiding(format!(
                        "vacuum braiding is not one at {key:?}"
                    )));
                }
                *value = Expr::integer(1);
            } else if (phase_argument(value).is_none()) && expr_zero_status(value) != Some(false) {
                return Err(invalid_braiding(format!(
                    "could not certify {key:?} nonzero"
                )));
            }
        }
        Ok(Self { fusion, braiding })
    }

    /// Also certifies associator coherence and both hexagons; unitarity is separate.
    pub fn new_verified(fusion: FusionCategory, braiding: RSymbols) -> Result<Self> {
        let category = Self::new(fusion, braiding)?;
        let hexagons = category.verify_hexagon()?;
        if let Some(failure) = category.fusion.verify_pentagon()?.residuals().first() {
            return Err(TopologicalOrderError::InvalidFSymbol {
                detail: format!(
                    "pentagon fails at {:?}: {}",
                    failure.indices(),
                    failure.residual()
                ),
            });
        }
        if let Some(failure) = hexagons.residuals().first() {
            return Err(invalid_braiding(format!(
                "{:?} hexagon fails at {:?}: {}",
                failure.kind(),
                failure.indices(),
                failure.residual()
            )));
        }
        Ok(category)
    }

    /// The underlying associator and fusion rules.
    pub fn fusion_category(&self) -> &FusionCategory {
        &self.fusion
    }

    /// The ring of simple-object isomorphism classes.
    pub fn ring(&self) -> &FusionRing {
        self.fusion.ring()
    }

    /// The coefficient of `a` over `b`; zero for an inadmissible channel.
    pub fn r_symbol(&self, a: usize, b: usize, c: usize) -> Expr {
        self.braiding
            .get(&RSymbolKey::new(a, b, c))
            .cloned()
            .unwrap_or_else(|| Expr::integer(0))
    }

    /// The monodromy eigenvalue `R_c^{ab} R_c^{ba}`.
    pub fn double_braid(&self, a: usize, b: usize, c: usize) -> Expr {
        let product = self.r_symbol(a, b, c) * self.r_symbol(b, a, c);
        if let Some(angle) = phase_argument(&product) {
            return phase(angle.numer().clone(), angle.denom() * 2u8);
        }
        expr_simplify(&product)
    }

    /// Ribbon twists from the quantum trace of the self-braiding, in object order.
    pub fn topological_twists(&self) -> Result<Vec<Expr>> {
        self.twists_with_dimensions(&self.ring().quantum_dimensions()?)
    }

    /// The twist of the specified simple object.
    pub fn topological_twist(&self, a: usize) -> Result<Expr> {
        self.ring().check_object(a)?;
        self.twist_with_dimensions(a, &self.ring().quantum_dimensions()?)
    }

    /// Certifies the unit and duality conditions and the ribbon balancing equation.
    pub fn verify_balancing(&self) -> Result<bool> {
        Ok(self.balanced(&self.topological_twists()?))
    }

    /// Certifies that the associators and braiding coefficients are unitary.
    pub fn verify_unitarity(&self) -> Result<bool> {
        let braiding_unitary = self.braiding.values().all(|value| {
            phase_argument(value).is_some()
                || expr_is_zero(&(value * expr_conj(value) - Expr::integer(1)))
        });
        Ok(braiding_unitary && self.fusion.verify_unitarity()?.is_valid())
    }

    /// Whether the vacuum is the only transparent simple object.
    pub fn is_modular(&self) -> Result<bool> {
        Ok(self.mueger_center()? == [0])
    }

    /// Whether every simple object is transparent.
    pub fn is_symmetric(&self) -> Result<bool> {
        Ok(self.mueger_center()?.len() == self.ring().rank())
    }

    /// The transparent simple objects: every channel has trivial monodromy.
    pub fn mueger_center(&self) -> Result<Vec<usize>> {
        let mut transparent = vec![true; self.ring().rank()];
        for (a, b, c) in self.ring().admissible_triples() {
            if transparent[a] {
                let monodromy = self.double_braid(a, b, c);
                let trivial = phase_argument(&monodromy).map_or_else(
                    || expr_zero_status(&(monodromy - Expr::integer(1))),
                    |angle| Some(angle.is_zero()),
                );
                match trivial {
                    Some(true) => {}
                    Some(false) => transparent[a] = false,
                    None => {
                        return Err(TopologicalOrderError::AlgebraFailure {
                            detail: format!(
                                "could not decide transparency in channel ({a}, {b}, {c})"
                            ),
                        });
                    }
                }
            }
        }
        Ok(transparent
            .into_iter()
            .enumerate()
            .filter_map(|(a, yes)| yes.then_some(a))
            .collect())
    }

    fn twists_with_dimensions(&self, dimensions: &[Expr]) -> Result<Vec<Expr>> {
        (0..self.ring().rank())
            .map(|a| self.twist_with_dimensions(a, dimensions))
            .collect()
    }

    fn twist_with_dimensions(&self, a: usize, dimensions: &[Expr]) -> Result<Expr> {
        let channels = self.ring().fuse(a, a);
        if self.ring().is_pointed()
            && let [(c, 1)] = channels.as_slice()
        {
            return Ok(self.r_symbol(a, a, *c));
        }
        let trace = Expr::add(
            channels
                .into_iter()
                .map(|(c, _)| &dimensions[c] * self.r_symbol(a, a, c)),
        );
        let twist = expr_simplify(&(trace * inverse(&dimensions[a])?));
        if self.ring().is_self_dual(a) {
            // In a ribbon category the vacuum self-braid is the Frobenius–Schur sign
            // times the inverse twist. Certify the shorter phase form against the trace.
            if let Some(angle) = phase_argument(&self.r_symbol(a, a, 0)) {
                let denominator = angle.denom() * 2u8;
                for numerator in [-angle.numer(), angle.denom() - angle.numer()] {
                    let candidate = phase(numerator, denominator.clone());
                    if expr_is_zero(&(&twist - &candidate)) {
                        return Ok(candidate);
                    }
                }
            }
        }
        Ok(twist)
    }

    fn balanced(&self, twists: &[Expr]) -> bool {
        expr_is_zero(&(&twists[0] - Expr::integer(1)))
            && twists.iter().enumerate().all(|(a, twist)| {
                (phase_argument(twist).is_some() || expr_zero_status(twist) == Some(false))
                    && expr_is_zero(&(twist - &twists[self.ring().dual(a)]))
            })
            && self
                .ring()
                .admissible_triples()
                .into_iter()
                .all(|(a, b, c)| {
                    let product = self.double_braid(a, b, c) * &twists[a] * &twists[b];
                    if let (Some(left), Some(right)) =
                        (phase_argument(&product), phase_argument(&twists[c]))
                    {
                        left == right
                    } else {
                        expr_is_zero(&(product - &twists[c]))
                    }
                })
    }
}

fn phase(numerator: impl Into<BigInt>, denominator: impl Into<BigInt>) -> Expr {
    let denominator = denominator.into();
    let mut numerator = numerator.into() % &denominator;
    if numerator.is_negative() {
        numerator += &denominator;
    }
    let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
    if numerator.is_zero() {
        Expr::integer(1)
    } else if &numerator * 2u8 == denominator {
        Expr::integer(-1)
    } else if &numerator * 4u8 == denominator {
        i
    } else if &numerator * 4u8 == &denominator * 3u8 {
        -i
    } else {
        let turns = BigRational::new(numerator * 2u8, denominator);
        exp(Expr::mul([Expr::from_normalized_rational(turns), pi(), i]))
    }
}

fn inverse(value: &Expr) -> Result<Expr> {
    if let Some(angle) = phase_argument(value) {
        return Ok(phase(-angle.numer(), angle.denom() * 2u8));
    }
    if expr_zero_status(value) != Some(false) {
        return Err(TopologicalOrderError::AlgebraFailure {
            detail: format!("could not certify nonzero divisor {value}"),
        });
    }
    // The exact test certified both the scalar and its incoming domain conditions.
    Ok(Expr::pow(value.clone(), -1)
        .expect("certified nonzero divisor")
        .without_conditions())
}

fn invalid_braiding(detail: String) -> TopologicalOrderError {
    TopologicalOrderError::InvalidRSymbol { detail }
}

#[cfg(test)]
mod tests;
