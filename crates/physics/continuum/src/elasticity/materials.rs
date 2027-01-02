//! Crystal stiffness families, stability, and high-symmetry acoustic modes.

use symrs::math::{PredicateDecision, REAL_POSITIVE_DOMAIN_PREDICATE, is_exact_positive};
use symrs::{Assumptions, DomainCondition, Predicate};
use symrs_core::Expr;

use crate::symbolic::{integer, normalize, ratio};

use super::{ElasticityError, Stiffness, pair_index, symmetric_matrix};

/// The Lamé parameters of an isotropic elastic material.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LameParameters {
    /// The first Lamé parameter `λ`.
    pub lambda: Expr,
    /// The shear modulus `μ`.
    pub mu: Expr,
}

/// Young’s modulus and Poisson’s ratio of an isotropic elastic material.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct YoungPoissonParameters {
    /// Young’s modulus `E`.
    pub young_modulus: Expr,
    /// Poisson’s ratio `ν`.
    pub poisson_ratio: Expr,
}

/// Independent engineering stiffness constants for a cubic crystal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CubicElasticity {
    /// Normal stiffness along each axis.
    pub c11: Expr,
    /// Coupling between distinct normal axes.
    pub c12: Expr,
    /// Shear stiffness for each axis pair.
    pub c44: Expr,
}

/// Five independent engineering constants of a transversely isotropic material
/// (including hexagonal crystals), with the symmetry axis along `z`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransverselyIsotropicElasticity {
    /// Basal-plane normal stiffness.
    pub c11: Expr,
    /// Coupling between the two basal-plane normal axes.
    pub c12: Expr,
    /// Normal coupling between basal-plane and axial directions.
    pub c13: Expr,
    /// Normal stiffness along `z`.
    pub c33: Expr,
    /// Shear stiffness for planes containing `z`.
    pub c44: Expr,
}

/// Nine independent engineering constants of an orthotropic material in its principal axes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OrthotropicElasticity {
    /// Normal stiffness along `x`.
    pub c11: Expr,
    /// Normal stiffness along `y`.
    pub c22: Expr,
    /// Normal stiffness along `z`.
    pub c33: Expr,
    /// Normal coupling of `x` and `y`.
    pub c12: Expr,
    /// Normal coupling of `x` and `z`.
    pub c13: Expr,
    /// Normal coupling of `y` and `z`.
    pub c23: Expr,
    /// Engineering shear stiffness in `yz`.
    pub c44: Expr,
    /// Engineering shear stiffness in `xz`.
    pub c55: Expr,
    /// Engineering shear stiffness in `xy`.
    pub c66: Expr,
}

/// A high-symmetry propagation direction in the cubic crystal frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CubicDirection {
    /// The `[100]` direction.
    D100,
    /// The `[110]` direction.
    D110,
    /// The `[111]` direction.
    D111,
}

/// An exact Christoffel eigenpair for a unit propagation direction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AcousticMode {
    /// The eigenvalue `ρ v²`, where `ρ` is density and `v` the phase speed.
    pub eigenvalue: Expr,
    /// A nonzero integer polarization vector, not normalized.
    pub polarization: [i64; 3],
}

impl LameParameters {
    /// Builds the isotropic stiffness `λ δ_ij δ_kl + μ (δ_ik δ_jl + δ_il δ_jk)`.
    pub fn stiffness(&self) -> Stiffness {
        CubicElasticity {
            c11: &self.lambda + integer(2) * &self.mu,
            c12: self.lambda.clone(),
            c44: self.mu.clone(),
        }
        .stiffness()
    }

    /// Converts to `(E, ν)` on the domain `λ + μ ≠ 0`.
    ///
    /// # Errors
    /// Returns [`ElasticityError::SingularIsotropicParameters`] for a recognized zero denominator.
    pub fn to_young_poisson(&self) -> Result<YoungPoissonParameters, ElasticityError> {
        let inv_sum = parameter_reciprocal(&self.lambda + &self.mu)?;
        Ok(YoungPoissonParameters {
            young_modulus: &self.mu
                * (integer(3) * &self.lambda + integer(2) * &self.mu)
                * &inv_sum,
            poisson_ratio: &self.lambda * ratio(1, 2) * inv_sum,
        })
    }
}

impl YoungPoissonParameters {
    /// Converts to `(λ, μ)` on the domain `(1 + ν)(1 − 2ν) ≠ 0`.
    ///
    /// # Errors
    /// Returns [`ElasticityError::SingularIsotropicParameters`] for a recognized zero denominator.
    pub fn to_lame(&self) -> Result<LameParameters, ElasticityError> {
        let nu = &self.poisson_ratio;
        let inv_plus = parameter_reciprocal(integer(1) + nu)?;
        let inv_minus = parameter_reciprocal(integer(1) - integer(2) * nu)?;
        Ok(LameParameters {
            lambda: &self.young_modulus * nu * &inv_plus * &inv_minus,
            mu: &self.young_modulus
                * ratio(1, 2)
                * inv_plus.with_conditions(inv_minus.domain_conditions().iter().cloned()),
        })
    }
}

impl CubicElasticity {
    /// Builds the stiffness in the cubic crystal frame.
    pub fn stiffness(&self) -> Stiffness {
        orthotropic_stiffness([&self.c11; 3], [&self.c12; 3], [&self.c44; 3])
    }

    /// Returns `[C44, C11 − C12, C11 + 2 C12]`, each of which must be strictly
    /// positive for Born stability of an unstressed cubic crystal.
    pub fn born_margins(&self) -> [Expr; 3] {
        [
            self.c44.clone(),
            &self.c11 - &self.c12,
            &self.c11 + integer(2) * &self.c12,
        ]
    }

    /// Returns the exact positivity decision for each Born margin, using sign
    /// facts carried by the margin's domain conditions.
    ///
    /// # Errors
    /// Propagates failures when normalizing the margins.
    pub fn born_margin_decisions(&self) -> Result<[PredicateDecision; 3], ElasticityError> {
        let [shear, difference, bulk] = self.born_margins();
        Ok([
            positive_margin(&shear)?,
            positive_margin(&difference)?,
            positive_margin(&bulk)?,
        ])
    }

    /// Tests positive definiteness by the cubic Born criteria.
    /// Returns `Unknown` if no criterion is disproved but some sign is unresolved.
    ///
    /// # Errors
    /// Propagates failures when normalizing the margins.
    pub fn born_stability(&self) -> Result<PredicateDecision, ElasticityError> {
        Ok(self
            .born_margin_decisions()?
            .into_iter()
            .fold(PredicateDecision::True, |decision, margin| {
                decision.and(margin)
            }))
    }

    /// Returns the longitudinal mode first, followed by two transverse modes.
    /// At degeneracy the returned polarizations still form an orthogonal basis.
    pub fn acoustic_modes(&self, direction: CubicDirection) -> [AcousticMode; 3] {
        let Self { c11, c12, c44 } = self;
        let (eigenvalues, polarizations) = match direction {
            CubicDirection::D100 => (
                [c11.clone(), c44.clone(), c44.clone()],
                [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            ),
            CubicDirection::D110 => (
                [
                    (c11 + c12 + integer(2) * c44) * ratio(1, 2),
                    (c11 - c12) * ratio(1, 2),
                    c44.clone(),
                ],
                [[1, 1, 0], [1, -1, 0], [0, 0, 1]],
            ),
            CubicDirection::D111 => {
                let longitudinal = (c11 + integer(2) * c12 + integer(4) * c44) * ratio(1, 3);
                let transverse = (c11 - c12 + c44) * ratio(1, 3);
                (
                    [longitudinal, transverse.clone(), transverse],
                    [[1, 1, 1], [1, -1, 0], [1, 1, -2]],
                )
            }
        };
        let [first, second, third] = eigenvalues;
        [
            AcousticMode {
                eigenvalue: first,
                polarization: polarizations[0],
            },
            AcousticMode {
                eigenvalue: second,
                polarization: polarizations[1],
            },
            AcousticMode {
                eigenvalue: third,
                polarization: polarizations[2],
            },
        ]
    }
}

impl CubicDirection {
    /// Returns the integer direction vector before normalization.
    pub const fn miller_indices(self) -> [i64; 3] {
        match self {
            Self::D100 => [1, 0, 0],
            Self::D110 => [1, 1, 0],
            Self::D111 => [1, 1, 1],
        }
    }
}

impl TransverselyIsotropicElasticity {
    /// Builds the stiffness with `C66 = (C11 − C12)/2` and `C55 = C44`.
    pub fn stiffness(&self) -> Stiffness {
        let c66 = (&self.c11 - &self.c12) * ratio(1, 2);
        orthotropic_stiffness(
            [&self.c11, &self.c11, &self.c33],
            [&self.c13, &self.c13, &self.c12],
            [&self.c44, &self.c44, &c66],
        )
    }
}

impl OrthotropicElasticity {
    /// Builds the stiffness in the orthotropic principal axes.
    pub fn stiffness(&self) -> Stiffness {
        orthotropic_stiffness(
            [&self.c11, &self.c22, &self.c33],
            [&self.c23, &self.c13, &self.c12],
            [&self.c44, &self.c55, &self.c66],
        )
    }
}

fn positive_margin(margin: &Expr) -> Result<PredicateDecision, ElasticityError> {
    let margin = normalize(margin)?;
    let direct = is_exact_positive(&margin);
    if direct != PredicateDecision::Unknown {
        return Ok(direct);
    }
    let Some(assumptions) = domain_sign_assumptions(&margin) else {
        return Ok(PredicateDecision::Unknown);
    };
    Ok(assumptions.decide(&Predicate::positive(margin)))
}

fn domain_sign_assumptions(expression: &Expr) -> Option<Assumptions> {
    let mut assumptions = Assumptions::new();
    for node in expression.subexprs() {
        for condition in node.domain_conditions() {
            let DomainCondition::Predicate { name, args } = condition else {
                continue;
            };
            let [argument] = &args[..] else {
                continue;
            };
            let predicate = match name.as_ref() {
                "real.positive" | REAL_POSITIVE_DOMAIN_PREDICATE => {
                    Predicate::positive(argument.clone())
                }
                "real.nonnegative" => Predicate::nonnegative(argument.clone()),
                "real.negative" => Predicate::negative(argument.clone()),
                "real.nonpositive" => Predicate::nonpositive(argument.clone()),
                "real.zero" => Predicate::equal(argument.clone(), integer(0)),
                "real.nonzero" => Predicate::not_equal(argument.clone(), integer(0)),
                _ => continue,
            };
            assumptions.assume(predicate, true).ok()?;
        }
    }
    Some(assumptions)
}

fn parameter_reciprocal(denominator: Expr) -> Result<Expr, ElasticityError> {
    Expr::pow(normalize(&denominator)?, -1)
        .map_err(|_| ElasticityError::SingularIsotropicParameters)
}

fn orthotropic_stiffness(normal: [&Expr; 3], cross: [&Expr; 3], shear: [&Expr; 3]) -> Stiffness {
    Stiffness::from_symmetric_voigt(symmetric_matrix(|row, column| {
        match (row == column, column < 3) {
            (true, true) => normal[row].clone(),
            (false, true) => cross[pair_index(row, column) - 3].clone(),
            (true, false) => shear[row - 3].clone(),
            (false, false) => integer(0),
        }
    }))
}
