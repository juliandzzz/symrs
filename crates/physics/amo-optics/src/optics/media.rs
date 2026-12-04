//! Exact plane-wave dispersion in anisotropic and bi-isotropic media.

use num_rational::BigRational;
use symrs::{cos, sin};
use symrs_core::{Expr, ExprError, expand};

/// An exact Cartesian three-by-three tensor, indexed by row then column.
pub type Tensor3 = [[Expr; 3]; 3];

/// Factors of the uniaxial Fresnel determinant for optic axis `z`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct UniaxialSheets {
    ordinary: Expr,
    extraordinary: Expr,
}

/// Bi-isotropic constitutive parameters, with the `exp(i k·r−iωt)` convention.
/// In normalized units, `D = εE + (τ+iκ)H` and `B = (τ−iκ)E + μH`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BiIsotropic {
    epsilon: Expr,
    mu: Expr,
    tellegen: Expr,
    chirality: Expr,
}

/// Circular electric polarizations for a right-handed transverse frame.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Helicity {
    /// `e₁ + i e₂`, an eigenvector of `k̂ ×` with eigenvalue `−i`.
    Positive,
    /// `e₁ − i e₂`, an eigenvector of `k̂ ×` with eigenvalue `+i`.
    Negative,
}

/// The Maxwell electric-field matrix `ε + [n×] μ⁻¹ [n×]`, where `n=ck/ω`.
/// `inverse_mu` is the inverse relative permeability tensor, not `μ` itself.
/// Assumes nonzero frequency and invertible permeability; no tensor symmetry
/// is required. Its null space is the plane-wave electric polarization space.
pub fn fresnel_matrix(epsilon: &Tensor3, inverse_mu: &Tensor3, n: &[Expr; 3]) -> Tensor3 {
    let [x, y, z] = n;
    let cross = [
        [Expr::integer(0), neg(z), y.clone()],
        [z.clone(), Expr::integer(0), neg(x)],
        [neg(y), x.clone(), Expr::integer(0)],
    ];
    let mu_cross = multiply(inverse_mu, &cross);
    let wave = multiply(&cross, &mu_cross);
    std::array::from_fn(|i| {
        std::array::from_fn(|j| Expr::add([epsilon[i][j].clone(), wave[i][j].clone()]))
    })
}

/// Exact Fresnel dispersion equation (the returned expression equals zero).
/// When `n` consists of independent symbols and the tensors are constant
/// in `n`, its degree in `n` is at most four.
pub fn fresnel_determinant(
    epsilon: &Tensor3,
    inverse_mu: &Tensor3,
    n: &[Expr; 3],
) -> Result<Expr, ExprError> {
    let [[a, b, c], [d, e, f], [g, h, i]] = fresnel_matrix(epsilon, inverse_mu, n);
    expand(&Expr::add([
        Expr::mul([a, minor(&e, &f, &h, &i)]),
        Expr::mul([b, minor(&f, &d, &i, &g)]),
        Expr::mul([c, minor(&d, &e, &g, &h)]),
    ]))
}

/// Constructs the ordinary and extraordinary sheets for
/// `ε = diag(ε_perp, ε_perp, ε_parallel)` and scalar relative `μ ≠ 0`.
/// The electric-field determinant is `ordinary * extraordinary / μ²`.
pub fn uniaxial_sheets(
    epsilon_perp: &Expr,
    epsilon_parallel: &Expr,
    mu: &Expr,
    n: &[Expr; 3],
) -> Result<UniaxialSheets, ExprError> {
    let [x, y, z] = n;
    let transverse = Expr::add([square(x)?, square(y)?]);
    let axial = square(z)?;
    let mu_epsilon_perp = Expr::mul([mu.clone(), epsilon_perp.clone()]);
    let guard = Expr::pow(mu.clone(), -1)?;
    let ordinary = Expr::add([transverse.clone(), axial.clone(), neg(&mu_epsilon_perp)])
        .with_conditions(guard.domain_conditions().iter().cloned());
    let extraordinary = Expr::add([
        Expr::mul([epsilon_perp.clone(), transverse]),
        Expr::mul([epsilon_parallel.clone(), axial]),
        Expr::mul([Expr::integer(-1), mu_epsilon_perp, epsilon_parallel.clone()]),
    ])
    .with_conditions(guard.domain_conditions().iter().cloned());
    Ok(UniaxialSheets {
        ordinary,
        extraordinary,
    })
}

/// The nonnegative ordinary and extraordinary indices at angle `theta`
/// from the optic axis `z`, for real material parameters and angle.
/// An exactly negative squared index or a pole is rejected; symbolic
/// real-branch and nonzero-domain conditions are retained.
pub fn uniaxial_indices(
    epsilon_perp: &Expr,
    epsilon_parallel: &Expr,
    mu: &Expr,
    theta: &Expr,
) -> Result<[Expr; 2], ExprError> {
    let ordinary_squared = Expr::mul([mu.clone(), epsilon_perp.clone()]);
    let denominator = Expr::add([
        Expr::mul([epsilon_perp.clone(), square(&sin(theta))?]),
        Expr::mul([epsilon_parallel.clone(), square(&cos(theta))?]),
    ]);
    let extraordinary_squared = Expr::mul([
        ordinary_squared.clone(),
        epsilon_parallel.clone(),
        Expr::pow(denominator, -1)?,
    ]);
    let nonzero_mu = Expr::pow(mu.clone(), -1)?;
    let half = BigRational::new(1.into(), 2.into());
    Ok([
        Expr::pow_rational(ordinary_squared, half.clone())?
            .with_conditions(nonzero_mu.domain_conditions().iter().cloned()),
        Expr::pow_rational(extraordinary_squared, half)?
            .with_conditions(nonzero_mu.domain_conditions().iter().cloned()),
    ])
}

impl UniaxialSheets {
    /// The ordinary sheet `n² − με_perp = 0`.
    pub fn ordinary(&self) -> &Expr {
        &self.ordinary
    }

    /// The extraordinary sheet `ε_perp(n_x²+n_y²) + ε_parallel n_z² − με_perp ε_parallel = 0`.
    pub fn extraordinary(&self) -> &Expr {
        &self.extraordinary
    }
}

impl BiIsotropic {
    /// Parameters in constitutive order `(ε, μ, τ, κ)`.
    pub fn new(epsilon: Expr, mu: Expr, tellegen: Expr, chirality: Expr) -> Self {
        Self {
            epsilon,
            mu,
            tellegen,
            chirality,
        }
    }

    /// Borrowed parameters in constitutive order `(ε, μ, τ, κ)`.
    #[must_use]
    pub fn parameters(&self) -> [&Expr; 4] {
        [&self.epsilon, &self.mu, &self.tellegen, &self.chirality]
    }

    /// The shifted dispersion polynomial `(n ∓ κ)² − (εμ − τ²) = 0` for
    /// the specified helicity. It is valid also for complex material parameters.
    /// This describes transverse modes, even at a longitudinal degeneracy.
    pub fn dispersion(&self, n: &Expr, helicity: Helicity) -> Result<Expr, ExprError> {
        let shifted = Expr::add([n.clone(), neg(&self.helicity_shift(helicity))]);
        Ok(Expr::add([square(&shifted)?, neg(&self.radicand()?)]))
    }

    /// The real branch `sqrt(εμ − τ²) ± κ` connected to the positive-index
    /// branch for zero coupling and positive `ε, μ`. Assumes real material
    /// parameters; rejects a known negative radicand and otherwise preserves
    /// the square-root domain guard. Does not select a direction of energy flow.
    pub fn refractive_index(&self, helicity: Helicity) -> Result<Expr, ExprError> {
        let common = Expr::pow_rational(self.radicand()?, BigRational::new(1.into(), 2.into()))?;
        Ok(Expr::add([common, self.helicity_shift(helicity)]))
    }

    fn helicity_shift(&self, helicity: Helicity) -> Expr {
        match helicity {
            Helicity::Positive => self.chirality.clone(),
            Helicity::Negative => neg(&self.chirality),
        }
    }

    fn radicand(&self) -> Result<Expr, ExprError> {
        Ok(Expr::add([
            Expr::mul([self.epsilon.clone(), self.mu.clone()]),
            neg(&square(&self.tellegen)?),
        ]))
    }
}

fn multiply(a: &Tensor3, b: &Tensor3) -> Tensor3 {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            Expr::add((0..3).map(|k| Expr::mul([a[i][k].clone(), b[k][j].clone()])))
        })
    })
}

fn minor(a: &Expr, b: &Expr, c: &Expr, d: &Expr) -> Expr {
    Expr::add([
        Expr::mul([a.clone(), d.clone()]),
        Expr::mul([Expr::integer(-1), b.clone(), c.clone()]),
    ])
}

fn square(x: &Expr) -> Result<Expr, ExprError> {
    Expr::pow(x.clone(), 2)
}

fn neg(x: &Expr) -> Expr {
    Expr::mul([Expr::integer(-1), x.clone()])
}

#[cfg(test)]
mod tests;
