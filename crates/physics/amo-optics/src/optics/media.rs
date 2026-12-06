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
mod tests {
    use super::*;

    #[test]
    fn exact_anisotropic_fresnel_determinant_has_no_degree_six_term() {
        let [[a, b, c], [d, e, f], [g, h, i]] =
            names([["a", "b", "c"], ["d", "e", "f"], ["g", "h", "i"]]);
        let eps = [[a, b, c], [d, e, f], [g, h, i]];
        let mu_inv = names([["p", "q", "r"], ["s", "t", "u"], ["v", "w", "y"]]);
        let n = ["n_x", "n_y", "n_z"].map(Expr::symbol);
        let det = fresnel_determinant(&eps, &mu_inv, &n).unwrap();
        let poly = symrs_algebra::Polynomial::from_expr(&det).unwrap();
        let degree = poly
            .terms()
            .map(|(powers, _)| {
                powers
                    .iter()
                    .zip(poly.variables())
                    .filter(|(_, s)| s.name().starts_with("n_"))
                    .map(|(power, _)| power)
                    .sum::<u32>()
            })
            .max();
        assert_eq!(degree, Some(4));
    }

    #[test]
    fn uniaxial_sheet_product_matches_exact_determinant() {
        let [e_o, e_a, mu] = ["epsilon_o", "epsilon_a", "mu"].map(Expr::symbol);
        let n = ["x", "y", "z"].map(Expr::symbol);
        let eps = diagonal([e_o.clone(), e_o.clone(), e_a.clone()]);
        let mu_inv = diagonal(std::array::from_fn(|_| Expr::pow(mu.clone(), -1).unwrap()));
        let sheets = uniaxial_sheets(&e_o, &e_a, &mu, &n).unwrap();
        let det = fresnel_determinant(&eps, &mu_inv, &n).unwrap();
        let difference = Expr::add([
            Expr::mul([square(&mu).unwrap(), det]),
            Expr::mul([
                Expr::integer(-1),
                sheets.ordinary().clone(),
                sheets.extraordinary().clone(),
            ]),
        ]);
        assert!(expand(&difference).unwrap().is_zero());

        let n_axis = [Expr::integer(0), Expr::integer(0), Expr::symbol("z")];
        let on_axis = uniaxial_sheets(&e_o, &e_a, &mu, &n_axis).unwrap();
        assert!(
            expand(&Expr::add([
                on_axis.extraordinary().clone(),
                Expr::mul([Expr::integer(-1), e_a, on_axis.ordinary().clone()]),
            ]))
            .unwrap()
            .is_zero()
        );
    }

    #[test]
    fn anisotropic_permeability_changes_the_transverse_modes() {
        let eps = diagonal([2, 3, 5].map(Expr::integer));
        let mu_inv = diagonal([7, 11, 13].map(Expr::integer));
        let n = [Expr::integer(0), Expr::integer(0), Expr::symbol("n")];
        let n_sq = square(&n[2]).unwrap();
        let expected = Expr::mul([
            Expr::integer(5),
            Expr::add([
                Expr::integer(2),
                Expr::mul([Expr::integer(-11), n_sq.clone()]),
            ]),
            Expr::add([Expr::integer(3), Expr::mul([Expr::integer(-7), n_sq])]),
        ]);
        assert_eq!(
            fresnel_determinant(&eps, &mu_inv, &n).unwrap(),
            expand(&expected).unwrap()
        );
    }

    #[test]
    fn tellegen_shifts_common_index_and_chirality_splits_helicities() {
        let [epsilon, mu, tau, kappa] = [5, 5, 3, 2].map(Expr::integer);
        let medium = BiIsotropic::new(epsilon.clone(), mu.clone(), tau.clone(), kappa);
        for (helicity, expected) in [(Helicity::Positive, 6), (Helicity::Negative, 2)] {
            let index = medium.refractive_index(helicity).unwrap();
            assert_eq!(index, Expr::integer(expected));
            assert!(medium.dispersion(&index, helicity).unwrap().is_zero());
        }
        let tellegen_only = BiIsotropic::new(epsilon, mu, tau, Expr::integer(0));
        assert_eq!(
            tellegen_only.refractive_index(Helicity::Positive),
            tellegen_only.refractive_index(Helicity::Negative)
        );
        let evanescent = BiIsotropic::new(
            Expr::integer(1),
            Expr::integer(1),
            Expr::integer(2),
            Expr::integer(0),
        );
        assert!(evanescent.refractive_index(Helicity::Positive).is_err());
    }

    #[test]
    fn uniaxial_indices_match_axis_and_transverse_limits() {
        let angle = Expr::symbol("theta");
        let [ordinary, extraordinary] = uniaxial_indices(
            &Expr::integer(4),
            &Expr::integer(9),
            &Expr::integer(1),
            &angle,
        )
        .unwrap();
        assert_eq!(ordinary, Expr::integer(2));
        let program = symrs::compile(&extraordinary.without_conditions(), ["theta"]).unwrap();
        let along_axis = program.eval_point_f64(&[0.0]).unwrap();
        let across_axis = program
            .eval_point_f64(&[std::f64::consts::FRAC_PI_2])
            .unwrap();
        assert!((along_axis - 2.0).abs() < 1e-14);
        assert!((across_axis - 3.0).abs() < 1e-14);
    }

    fn diagonal(values: [Expr; 3]) -> Tensor3 {
        std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                if i == j {
                    values[i].clone()
                } else {
                    Expr::integer(0)
                }
            })
        })
    }

    fn names(rows: [[&str; 3]; 3]) -> Tensor3 {
        rows.map(|row| row.map(Expr::symbol))
    }
}
