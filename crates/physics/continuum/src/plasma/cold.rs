//! Collisionless cold-plasma dispersion in the Stix convention.

use symrs_core::{ExactConstant, Expr, ExprError};
use thiserror::Error;

use super::{square, square_root};
use crate::symbolic::{integer, ratio};

/// One species, specified by its squared plasma frequency and signed cyclotron frequency.
///
/// The inputs are real, with `plasma_frequency_squared >= 0` and
/// `cyclotron_frequency = q B_0/m` (negative for electrons when `B_0 > 0`).
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ColdSpecies {
    plasma_frequency_squared: Expr,
    cyclotron_frequency: Expr,
}

/// Relative dielectric tensor for `B_0` along `+z` and phase `exp(i(k·x - ωt))`.
///
/// The transverse block is `[[S, -iD], [iD, S]]` with `R = S + D`, `L = S - D`.
/// All tensor and dispersion outputs retain the frequency restrictions of the
/// full dielectric, even at angles where an individual polarization decouples.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StixDielectric {
    r: Expr,
    l: Expr,
    p: Expr,
}

/// A decoupled transverse polarization at parallel or perpendicular incidence.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ColdMode {
    /// Perpendicular ordinary wave, with its electric field parallel to the background field.
    Ordinary,
    /// Perpendicular extraordinary wave, with its electric field in the transverse plane.
    Extraordinary,
    /// Parallel right-hand wave (`R`, polarization vector `(1, i, 0)`).
    RightHand,
    /// Parallel left-hand wave (`L`, polarization vector `(1, -i, 0)`).
    LeftHand,
}

/// A decoupled refractive-index relation `denominator * n² = numerator`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ColdModeDispersion {
    numerator: Expr,
    denominator: Expr,
}

/// The Appleton–Hartree determinant `A (n²)² - B n² + C` before clearing any frequency poles.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct AppletonHartree {
    a: Expr,
    b: Expr,
    c: Expr,
    discriminant: Expr,
}

/// Algebraic finite `n²` solutions of an Appleton–Hartree determinant on its domain.
///
/// A negative `n²` is evanescent, not a propagating wave in the real lossless model.
/// In a degenerate geometry the determinant may also contain longitudinal solutions.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ColdRoots {
    /// Two quadratic roots, which can coincide. The denominator `2A` must be nonzero.
    Quadratic {
        /// The root with the positive square-root term in the numerator.
        plus: Expr,
        /// The root with the negative square-root term in the numerator.
        minus: Expr,
    },
    /// `A = 0`, `B != 0`: the finite root `C/B`, not the branch lost at resonance.
    Linear(Expr),
    /// `A = B = 0`: no finite root when `C != 0`; no branch selection when `C = 0`.
    Constant(Expr),
}

/// A frequency excluded from the cold-plasma dielectric.
#[derive(Clone, Copy, Debug, Error, Eq, PartialEq)]
pub enum ColdFrequencyError {
    /// Zero frequency, at which the refractive index itself is undefined.
    #[error("cold-plasma frequency must be nonzero")]
    ZeroFrequency,
    /// A pole of an active species, given by its zero-based index in the input slice.
    #[error("frequency is a cyclotron pole of species {species_index}")]
    CyclotronPole {
        /// Index of the first species exhibiting the pole.
        species_index: usize,
    },
}

impl ColdSpecies {
    /// Specifies a species without taking the absolute value of its cyclotron frequency.
    #[must_use]
    pub fn new(plasma_frequency_squared: Expr, cyclotron_frequency: Expr) -> Self {
        Self {
            plasma_frequency_squared,
            cyclotron_frequency,
        }
    }

    /// Squared plasma frequency.
    #[must_use]
    pub fn plasma_frequency_squared(&self) -> &Expr {
        &self.plasma_frequency_squared
    }

    /// Signed cyclotron frequency.
    #[must_use]
    pub fn cyclotron_frequency(&self) -> &Expr {
        &self.cyclotron_frequency
    }

    /// Returns the candidate pole frequencies of the `R` and `L` susceptibilities, in that order.
    ///
    /// These are `-Ω` and `+Ω` for nonzero density and magnetization, not roots of the
    /// dispersion relation. Returns `None` when either quantity is exactly zero.
    #[must_use]
    pub fn cyclotron_poles(&self) -> Option<[Expr; 2]> {
        let active = self.plasma_frequency_squared.pow_i64(-1).ok()?;
        let magnetized = self.cyclotron_frequency.pow_i64(-1).ok()?;
        let pole = self.cyclotron_frequency.with_conditions(
            active
                .domain_conditions()
                .iter()
                .chain(magnetized.domain_conditions())
                .cloned(),
        );
        Some([-&pole, pole])
    }
}

impl StixDielectric {
    /// Forms `R = 1 - Σ ω_p²/[ω(ω + Ω)]`, `L = 1 - Σ ω_p²/[ω(ω - Ω)]`,
    /// and `P = 1 - Σ ω_p²/ω²`, retaining the separate frequency guards.
    ///
    /// The frequency is real and nonzero and the full tensor is only defined off the
    /// active species' cyclotron poles. A species with exactly zero `ω_p²` is omitted.
    /// Use a specialized input (including zero-weight species) to compute any separate
    /// limiting model; substitution into a generically guarded result does not remove a pole.
    ///
    /// # Errors
    /// Returns [`ColdFrequencyError`] when `ω` or either active linear cyclotron
    /// denominator is exactly zero. Symbolic denominators instead carry nonzero guards.
    pub fn new(omega: &Expr, species: &[ColdSpecies]) -> Result<Self, ColdFrequencyError> {
        let inverse = omega
            .pow_i64(-1)
            .map_err(|_| ColdFrequencyError::ZeroFrequency)?;
        let seed = integer(1).with_conditions(inverse.domain_conditions().iter().cloned());
        let mut r = vec![seed.clone()];
        let mut l = vec![seed.clone()];
        let mut p = vec![seed];
        for (species_index, species) in species.iter().enumerate() {
            let weight = &species.plasma_frequency_squared;
            if weight.is_zero() {
                r.push(weight.clone());
                l.push(weight.clone());
                p.push(weight.clone());
                continue;
            }
            let scaled = -weight * &inverse;
            let cyclotron = &species.cyclotron_frequency;
            let pole = ColdFrequencyError::CyclotronPole { species_index };
            r.push(scaled.div(&(omega + cyclotron)).map_err(|_| pole)?);
            l.push(scaled.div(&(omega - cyclotron)).map_err(|_| pole)?);
            p.push(&scaled * &inverse);
        }
        let [r, l, p] = shared_tensor_domain([Expr::add(r), Expr::add(l), Expr::add(p)]);
        Ok(Self { r, l, p })
    }

    /// Returns the Stix entries `[S, D, P]`. In particular, `D` changes sign under `Ω → -Ω`.
    #[must_use]
    pub fn stix_parameters(&self) -> [Expr; 3] {
        [self.s(), ratio(1, 2) * (&self.r - &self.l), self.p.clone()]
    }

    /// Returns the Cartesian dielectric matrix in the right-handed basis with `B_0` along `+z`.
    #[must_use]
    pub fn tensor(&self) -> [[Expr; 3]; 3] {
        let [s, d, p] = self.stix_parameters();
        let off_diagonal = Expr::exact_constant(ExactConstant::ImaginaryUnit) * d;
        let zero = integer(0).with_conditions(p.domain_conditions().iter().cloned());
        [
            [s.clone(), -&off_diagonal, zero.clone()],
            [off_diagonal, s, zero.clone()],
            [zero.clone(), zero, p],
        ]
    }

    /// Builds the Appleton–Hartree determinant for the real angle with cosine `cos_theta`.
    ///
    /// The caller supplies `-1 <= cos_theta <= 1`; the determinant uses `sin²θ = 1 - cos²θ`.
    /// This does not divide by its leading coefficient, so it remains valid at `A = 0`.
    #[must_use]
    pub fn appleton_hartree(&self, cos_theta: &Expr) -> AppletonHartree {
        let [s, d, p] = self.stix_parameters();
        let rl = &self.r * &self.l;
        let cos_sq = square(cos_theta);
        let sin_sq = 1 - &cos_sq;
        let ps = &p * &s;
        AppletonHartree {
            a: &s * &sin_sq + &p * &cos_sq,
            b: &rl * &sin_sq + &ps * (1 + &cos_sq),
            c: &p * &rl,
            discriminant: square(&((&rl - &ps) * &sin_sq)) + 4 * square(&(&p * &d)) * cos_sq,
        }
    }

    /// Builds the exact decoupled relation for the selected polarization.
    ///
    /// Parallel circular modes do not divide by `P`; `P = 0` is a separate longitudinal
    /// condition. The ordinary mode likewise remains decoupled from the extraordinary pole.
    #[must_use]
    pub fn mode(&self, mode: ColdMode) -> ColdModeDispersion {
        let numerator = match mode {
            ColdMode::Ordinary => self.p.clone(),
            ColdMode::Extraordinary => &self.r * &self.l,
            ColdMode::RightHand => self.r.clone(),
            ColdMode::LeftHand => self.l.clone(),
        };
        let denominator = if mode == ColdMode::Extraordinary {
            self.s()
        } else {
            integer(1).with_conditions(numerator.domain_conditions().iter().cloned())
        };
        ColdModeDispersion {
            numerator,
            denominator,
        }
    }

    fn s(&self) -> Expr {
        ratio(1, 2) * (&self.r + &self.l)
    }
}

impl ColdModeDispersion {
    /// Returns the finite `n²`: `P`, `RL/S`, `R`, or `L` for the O, X, R, or L mode.
    ///
    /// # Errors
    /// Returns [`ExprError::UndefinedZeroPower`] for X when `S` is exactly zero, including
    /// when `RL` also vanishes. No limit or branch is inferred from `0/0`.
    pub fn n_squared(&self) -> Result<Expr, ExprError> {
        self.numerator.div(&self.denominator)
    }

    /// Returns `(numerator, denominator)` on the dielectric domain. A cutoff requires the
    /// numerator to vanish with denominator nonzero; a pole requires the reverse.
    /// If both vanish, the relation alone does not classify the point.
    #[must_use]
    pub fn boundary_factors(&self) -> (&Expr, &Expr) {
        (&self.numerator, &self.denominator)
    }
}

impl AppletonHartree {
    /// Returns `[A, B, C]` for the convention `A (n²)² - B n² + C`.
    ///
    /// `C = PRL = 0` detects `n² = 0` on the dielectric domain; polarization must be
    /// checked to distinguish cutoffs from longitudinal degeneracies. `A = 0` is the
    /// resonance condition: at an isolated zero of `A` with `B != 0`, one root diverges
    /// while the other can remain finite. When `A = B = 0` inspect `C` and take limits
    /// on the original domain rather than interpreting the loss of degree as a mode.
    #[must_use]
    pub fn coefficients(&self) -> [&Expr; 3] {
        [&self.a, &self.b, &self.c]
    }

    /// Evaluates the determinant without clearing frequency denominators.
    #[must_use]
    pub fn determinant(&self, n_squared: &Expr) -> Expr {
        &self.a * square(n_squared) - &self.b * n_squared + &self.c
    }

    /// Returns finite algebraic roots on the regular dielectric domain.
    ///
    /// The square root is real and nonnegative for physical real inputs. An unresolved
    /// symbolic `A` (or `B` in the linear case) yields a nonzero guard, not a claim that
    /// the denominator never vanishes. Rebuild with specialized inputs to select a
    /// degree-drop case; only zeros recognized by the expression constructors branch here.
    ///
    /// # Errors
    /// Returns an [`ExprError`] if a root expression cannot be constructed, for instance
    /// if a nonphysical input produces an exactly negative discriminant.
    pub fn finite_roots(&self) -> Result<ColdRoots, ExprError> {
        if self.a.is_zero() {
            return if !self.b.is_zero() {
                Ok(ColdRoots::Linear(self.c.div(&self.b)?))
            } else {
                Ok(ColdRoots::Constant(self.determinant(&integer(0))))
            };
        }
        let f = square_root(self.discriminant.clone())?;
        let denominator = 2 * &self.a;
        Ok(ColdRoots::Quadratic {
            plus: (&self.b + &f).div(&denominator)?,
            minus: (&self.b - &f).div(&denominator)?,
        })
    }
}

fn shared_tensor_domain(entries: [Expr; 3]) -> [Expr; 3] {
    let conditions: Vec<_> = entries
        .iter()
        .flat_map(Expr::domain_conditions)
        .cloned()
        .collect();
    entries.map(|entry| entry.with_conditions(conditions.iter().cloned()))
}
