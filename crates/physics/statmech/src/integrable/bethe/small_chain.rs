use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_algebra::{AlgebraicNumber, AlgebraicNumberField};
use symrs_core::{ExactConstant, Expr};

use super::{BetheError, validate_sector};

/// Total coordinate phase `p = exp(2π i n/L)`, where `n` is the mode index.
/// In particular `ψ(x₁+1,…,xₘ+1) = p ψ(x₁,…,xₘ)` modulo the chain length.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Momentum {
    sites: usize,
    mode: usize,
}

impl Momentum {
    pub(super) fn six_site(mode: usize) -> Self {
        Self { sites: 6, mode }
    }

    /// The mode index `n`, between 0 and `L−1`.
    pub fn mode(self) -> usize {
        self.mode
    }

    /// The chain length `L`.
    pub fn sites(self) -> usize {
        self.sites
    }

    /// The exact phase as a symbolic exponential.
    pub fn phase(self) -> Expr {
        Expr::apply(
            "Exp",
            [Expr::mul([
                Expr::from_normalized_rational(BigRational::new(
                    (2 * self.mode).into(),
                    self.sites.into(),
                )),
                Expr::exact_constant(ExactConstant::Pi),
                Expr::exact_constant(ExactConstant::ImaginaryUnit),
            ])],
        )
    }

    fn relative_hopping(self) -> i32 {
        let distance = self.mode.min(self.sites - self.mode);
        if self.sites == 4 {
            [4, 2, 0][distance]
        } else {
            [4, 3, 1, 0][distance]
        }
    }
}

/// A family of exact Bethe wavefunctions, one for each root of its monic energy polynomial.
/// Distinct families can give the same energy; count them separately.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BetheFamily {
    momentum: Momentum,
    energy: Vec<BigRational>,
    wave: BetheWave,
    lowering: usize,
    spin_flipped: bool,
}

impl BetheFamily {
    /// The total coordinate momentum.
    pub fn momentum(&self) -> Momentum {
        self.momentum
    }

    /// Monic polynomial in the energy, coefficients in ascending degree order.
    /// It need not be irreducible; each root labels a different wave in the family.
    pub fn energy_polynomial(&self) -> &[BigRational] {
        &self.energy
    }

    /// The seed wave, before any global spin lowering or flip.
    pub fn wave(&self) -> &BetheWave {
        &self.wave
    }

    /// Number of global `S⁻` applications to the seed (XXX only).
    /// This represents infinite-rapidity descendants rather than extra finite roots.
    pub fn lowering(&self) -> usize {
        self.lowering
    }

    /// Whether to exchange down and up throughout the lowered wave.
    pub fn is_spin_flipped(&self) -> bool {
        self.spin_flipped
    }
}

/// Exact seed data for reconstructing a family eigenvector up to scale.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BetheWave {
    /// All sites up.
    Vacuum,
    /// A one-magnon wave with amplitude `p^x`.
    PlaneWave,
    /// A pair for `p ≠ −1`. Entry `r−1` is the ascending polynomial `wᵣ(E)`.
    /// For `1 ≤ r ≤ L/2`, `ψ(x,x+r) = p^x wᵣ(E)/(1+p⁻¹)^(r−1)`.
    /// Extend by `v_(L−r)=p^(−r)vᵣ` for `ψ(x,x+r)=p^x vᵣ`.
    /// Away from repeated momenta, the two plane waves have `z₁z₂ = p` and
    /// `z₁+z₂ = (E+4Δ)/(1+p⁻¹)`; the coordinate formula also covers coalescence.
    RelativePair(Vec<Vec<BigRational>>),
    /// A pair at `p = −1`, with `vᵣ=1` at the specified separation and zero
    /// at other separations through `L/2`. Extend as for `RelativePair`.
    CompactPair {
        /// The occupied separation in the relative wave.
        separation: usize,
    },
    /// Three regular XXX magnons: `Q(x) = x³ + b x + c`, with `x = 2λ/i`.
    /// The field generator for mode 3 is the energy and must be embedded at the
    /// selected root. For modes 1 and 5 it is the total phase `p`.
    /// Use the three roots of `Q` and the adjacent exchange ratios to form the wave.
    BaxterCubic {
        /// Coefficient `b` of `x`.
        linear: AlgebraicNumber,
        /// Constant coefficient `c`.
        constant: AlgebraicNumber,
    },
    /// Physical six-site XXX singular triplet `Q(x)=x(x²−1)` at total phase 1.
    /// Sum `(-1)^(j+t)` over occupied bonds `(j,j+1 mod 6)` with remaining
    /// magnon at `t`. This finite wave does not substitute into pole denominators.
    SingularXxxTriple,
    /// Half-filled free XXZ chain: the wave is the Slater determinant of the
    /// three modes (an odd number of magnons gives periodic single-particle modes).
    FreeFermionTriple {
        /// Three distinct mode indices at length 6.
        modes: [usize; 3],
    },
}

/// Construct a complete exact Bethe basis for the supported small-chain sectors.
///
/// Supports every sector at `L = 4` for rational `Δ`, and at `L = 6` every
/// sector except `M = 3` for arbitrary rational `Δ`. At `L = 6, M = 3`,
/// the supported anisotropies are `Δ = 0` (free fermions) and `Δ = 1` (XXX).
///
/// The two-magnon relative recurrence spans each translation eigenspace; at
/// `p = −1` the hopping vanishes, and independent compact waves replace it.
/// Spin flip relates `M` and `L−M`. In the six-site XXX middle sector, SU(2)
/// descendants account for 15 states; the other five are four regular
/// cubic Baxter states and one explicitly constructed singular state.
/// This is completeness of wavefunctions in those finite sectors, not an
/// enumeration of all algebraic roots of the cleared Bethe equations.
///
/// # Errors
/// Returns an error for unsupported sizes/anisotropies, an invalid magnon count,
/// or a failure in constructing the exact Baxter number fields.
pub fn small_chain_solutions(
    sites: usize,
    magnons: usize,
    delta: &BigRational,
) -> Result<Vec<BetheFamily>, BetheError> {
    validate_small_sector(sites, magnons)?;
    let flipped = magnons > sites / 2;
    let mut families = match magnons.min(sites - magnons) {
        0 => vec![vacuum(sites)],
        1 => one_magnon(sites, delta),
        2 => two_magnons(sites, delta, false),
        _ if delta.is_one() => xxx_half_filled(delta)?,
        _ if delta.is_zero() => free_half_filled(),
        _ => return Err(BetheError::UnsupportedHalfFilledXxz),
    };
    if flipped {
        for family in &mut families {
            family.spin_flipped = true;
        }
    }
    Ok(families)
}

pub(super) fn validate_small_sector(sites: usize, magnons: usize) -> Result<(), BetheError> {
    validate_sector(sites, magnons)?;
    if !matches!(sites, 4 | 6) {
        return Err(BetheError::UnsupportedSize(sites));
    }
    Ok(())
}

fn vacuum(sites: usize) -> BetheFamily {
    BetheFamily::seed(Momentum { sites, mode: 0 }, linear(q(0)), BetheWave::Vacuum)
}

fn one_magnon(sites: usize, delta: &BigRational) -> Vec<BetheFamily> {
    momenta(sites)
        .map(|p| BetheFamily::seed(p, linear(one_magnon_energy(p, delta)), BetheWave::PlaneWave))
        .collect()
}

fn two_magnons(sites: usize, delta: &BigRational, highest_weight: bool) -> Vec<BetheFamily> {
    let mut families = Vec::new();
    for p in momenta(sites) {
        if p.mode == sites / 2 {
            families.push(BetheFamily::seed(
                p,
                linear(-delta * q(2)),
                BetheWave::CompactPair { separation: 1 },
            ));
            if !highest_weight {
                families.push(BetheFamily::seed(
                    p,
                    linear(-delta * q(4)),
                    BetheWave::CompactPair { separation: 2 },
                ));
            }
            continue;
        }
        let mut family = relative_pair(p, delta);
        if highest_weight {
            // The one-magnon descendant, or the vacuum descendant at p = 1,
            // is the unique state of that energy in this Jacobi problem.
            family.energy = divide_linear(&family.energy, &one_magnon_energy(p, delta));
        }
        if family.energy.len() > 1 {
            families.push(family);
        }
    }
    families
}

fn relative_pair(p: Momentum, delta: &BigRational) -> BetheFamily {
    let half = p.sites / 2;
    let g = q(p.relative_hopping());
    let bulk_shift = delta * q(4);
    let mut w = vec![vec![q(1)], vec![delta * q(2), q(1)]];
    while w.len() < half {
        let n = w.len();
        w.push(jacobi_step(&w[n - 1], &w[n - 2], &bulk_shift, &g));
    }
    let energy = if p.mode.is_multiple_of(2) {
        // p^(L/2)=1: reflection doubles the last hopping contribution.
        jacobi_step(&w[half - 1], &w[half - 2], &bulk_shift, &(g * q(2)))
    } else {
        // p^(L/2)=-1: the midpoint amplitude is forced to vanish.
        w[half - 1].clone()
    };
    BetheFamily::seed(p, energy, BetheWave::RelativePair(w))
}

fn xxx_half_filled(delta: &BigRational) -> Result<Vec<BetheFamily>, BetheError> {
    let mut vacuum = vacuum(6);
    vacuum.lowering = 3;
    let magnons = one_magnon(6, delta)
        .into_iter()
        .filter(|family| family.momentum.mode != 0)
        .map(|mut family| {
            family.lowering = 2;
            family
        });
    let pairs = two_magnons(6, delta, true).into_iter().map(|mut family| {
        family.lowering = 1;
        family
    });
    let mut families: Vec<_> = std::iter::once(vacuum)
        .chain(magnons)
        .chain(pairs)
        .collect();
    families.extend(xxx_baxter_singlets()?);
    Ok(families)
}

fn xxx_baxter_singlets() -> Result<[BetheFamily; 4], BetheError> {
    // The discrete Wronskian Q(x−1)P(x+1)−Q(x+1)P(x−1)=2x^6
    // with monic quartic P and [x³]P=0 gives Q=x³+bx+c,
    // c(3b+1)=0 and 2c²=(b+1)(b²+10b/3−3).
    // The b=-1 branch is singular; all others are checked by the Wronskian.
    let phase_field = AlgebraicNumberField::new([1, -1, 1].map(Into::into).to_vec())?;
    let p = phase_field.generator();
    let one = phase_field.one();
    let b = phase_field.from_rational(-q(1) / q(3));
    let c = p
        .add(&one)?
        .multiply(&one.subtract(&p)?.inverse()?)?
        .multiply(&phase_field.from_rational(q(2) / q(3)))?;
    let phase_pair = |mode| {
        BetheFamily::seed(
            Momentum { sites: 6, mode },
            linear(q(-4)),
            BetheWave::BaxterCubic {
                linear: b.clone(),
                constant: c.clone(),
            },
        )
    };

    let energy_field = AlgebraicNumberField::new([12, 10, 1].map(Into::into).to_vec())?;
    let e = energy_field.generator();
    let b = energy_field
        .from_rational(q(-12))
        .subtract(&e)?
        .multiply(&e.add(&energy_field.from_rational(q(4)))?.inverse()?)?;
    Ok([
        BetheFamily::seed(
            Momentum { sites: 6, mode: 0 },
            linear(q(-6)),
            BetheWave::SingularXxxTriple,
        ),
        phase_pair(1),
        BetheFamily::seed(
            Momentum { sites: 6, mode: 3 },
            vec![q(12), q(10), q(1)],
            BetheWave::BaxterCubic {
                linear: b,
                constant: energy_field.zero(),
            },
        ),
        phase_pair(5),
    ])
}

fn free_half_filled() -> Vec<BetheFamily> {
    let mut families = Vec::new();
    for a in 0..6 {
        for b in a + 1..6 {
            for c in b + 1..6 {
                let modes = [a, b, c];
                let p = Momentum {
                    sites: 6,
                    mode: (a + b + c) % 6,
                };
                let energy = modes
                    .into_iter()
                    .map(|mode| Momentum { sites: 6, mode }.relative_hopping() - 2)
                    .sum();
                families.push(BetheFamily::seed(
                    p,
                    linear(q(energy)),
                    BetheWave::FreeFermionTriple { modes },
                ));
            }
        }
    }
    families
}

impl BetheFamily {
    fn seed(momentum: Momentum, energy: Vec<BigRational>, wave: BetheWave) -> Self {
        Self {
            momentum,
            energy,
            wave,
            lowering: 0,
            spin_flipped: false,
        }
    }
}

fn momenta(sites: usize) -> impl Iterator<Item = Momentum> {
    (0..sites).map(move |mode| Momentum { sites, mode })
}

fn one_magnon_energy(p: Momentum, delta: &BigRational) -> BigRational {
    q(p.relative_hopping() - 2) - delta * q(2)
}

fn q(n: i32) -> BigRational {
    BigRational::from_integer(n.into())
}

fn linear(root: BigRational) -> Vec<BigRational> {
    vec![-root, q(1)]
}

fn jacobi_step(
    previous: &[BigRational],
    earlier: &[BigRational],
    shift: &BigRational,
    weight: &BigRational,
) -> Vec<BigRational> {
    let mut next = vec![BigRational::zero(); previous.len() + 1];
    for (i, coefficient) in previous.iter().enumerate() {
        next[i] += shift * coefficient;
        next[i + 1] += coefficient;
    }
    for (i, coefficient) in earlier.iter().enumerate() {
        next[i] -= weight * coefficient;
    }
    next
}

fn divide_linear(polynomial: &[BigRational], root: &BigRational) -> Vec<BigRational> {
    let mut quotient = vec![BigRational::zero(); polynomial.len() - 1];
    let mut coefficient = BigRational::zero();
    for i in (0..quotient.len()).rev() {
        coefficient = &polynomial[i + 1] + root * coefficient;
        quotient[i] = coefficient.clone();
    }
    debug_assert!((&polynomial[0] + root * coefficient).is_zero());
    quotient
}
