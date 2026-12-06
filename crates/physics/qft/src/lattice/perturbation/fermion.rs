use num_rational::BigRational;
use symrs_core::Expr;

use super::domain_wall::DomainWall;
use super::spin;
use super::{
    Matrix4, Momentum, PerturbationError, hat_momentum, i, inverse_denominator, reject_rational,
    sine_momentum, square,
};

/// Maximum fifth extent for the symbolic Shamir kernel and block propagator.
pub const MAX_FIFTH_EXTENT: usize = 128;

/// A fermion discretization in lattice units with a real, dimensionless mass.
///
/// Dirac bases use Hermitian Euclidean gamma matrices and
/// gamma_5 = gamma_0 gamma_1 gamma_2 gamma_3 = diag(1,1,-1,-1).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FermionAction {
    mass: Expr,
    discretization: Discretization,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Discretization {
    Wilson { r: Expr, clover: Option<Expr> },
    Staggered,
    DomainWall { height: Expr, extent: usize },
    Overlap { rho: Expr },
}

impl FermionAction {
    /// Wilson fermion with real Wilson parameter r; r = 0 gives the naive kernel.
    pub fn wilson(mass: Expr, r: Expr) -> Self {
        Self {
            mass,
            discretization: Discretization::Wilson { r, clover: None },
        }
    }

    /// Wilson plus -c_sw/2 sum_(mu<nu) sigma_mu_nu F_mu_nu; c_sw = r at tree level.
    /// The clover field strength vanishes in the free kernel.
    pub fn clover(mass: Expr, r: Expr, c_sw: Expr) -> Self {
        Self {
            mass,
            discretization: Discretization::Wilson {
                r,
                clover: Some(c_sw),
            },
        }
    }

    /// One-component staggered fermion with phases eta_mu(x) = (-1)^sum_(nu<mu) x_nu.
    pub fn staggered(mass: Expr) -> Self {
        Self {
            mass,
            discretization: Discretization::Staggered,
        }
    }

    /// Shamir domain-wall fermion with r = 1, 0 < height < 2 and a boundary mass.
    pub fn domain_wall(
        height: Expr,
        fifth_extent: usize,
        mass: Expr,
    ) -> Result<Self, PerturbationError> {
        single_flavor_height(&height, "domain-wall height")?;
        if !(1..=MAX_FIFTH_EXTENT).contains(&fifth_extent) {
            return Err(PerturbationError::Parameter {
                name: "fifth extent",
                range: "in 1..=128",
            });
        }
        Ok(Self {
            mass,
            discretization: Discretization::DomainWall {
                height,
                extent: fifth_extent,
            },
        })
    }

    /// Neuberger overlap with a Wilson kernel at mass -rho, r = 1 and 0 < rho < 2.
    /// The massive operator is (1 - mass/(2 rho)) D_ov(0) + mass.
    pub fn overlap(rho: Expr, mass: Expr) -> Result<Self, PerturbationError> {
        single_flavor_height(&rho, "overlap rho")?;
        Ok(Self {
            mass,
            discretization: Discretization::Overlap { rho },
        })
    }

    /// Discretization name: wilson, clover, staggered, domain_wall, or overlap.
    pub fn kind(&self) -> &'static str {
        match &self.discretization {
            Discretization::Wilson { clover: None, .. } => "wilson",
            Discretization::Wilson {
                clover: Some(_), ..
            } => "clover",
            Discretization::Staggered => "staggered",
            Discretization::DomainWall { .. } => "domain_wall",
            Discretization::Overlap { .. } => "overlap",
        }
    }

    /// Bare mass in lattice units (boundary mixing mass for Shamir domain wall).
    pub fn mass(&self) -> &Expr {
        &self.mass
    }

    /// Extent of the fifth dimension, when present.
    pub fn fifth_extent(&self) -> Option<usize> {
        match self.discretization {
            Discretization::DomainWall { extent, .. } => Some(extent),
            _ => None,
        }
    }

    /// Color-stripped free kernel. For staggered fermions, supply a reduced-zone momentum
    /// and get a 16×16 matrix in the p+pi*A corner basis (direction 0 is the low bit).
    /// Shamir domain wall requires a zero-based fifth-coordinate pair (row, column) and
    /// returns that 4×4 block. All other discretizations return a single 4×4 spin matrix.
    pub fn kernel(
        &self,
        momentum: &Momentum,
        fifth: Option<(usize, usize)>,
    ) -> Result<Vec<Vec<Expr>>, PerturbationError> {
        self.free_matrix(momentum, fifth, false)
    }

    /// Color-stripped inverse of the free kernel, in the same basis as [`Self::kernel`].
    /// Domain-wall blocks come from the full five-dimensional inverse, not from individual
    /// block inversions. The overlap inverse is not contact-term subtracted.
    pub fn propagator(
        &self,
        momentum: &Momentum,
        fifth: Option<(usize, usize)>,
    ) -> Result<Vec<Vec<Expr>>, PerturbationError> {
        self.free_matrix(momentum, fifth, true)
    }

    pub(super) fn wilson_parameters(&self) -> Result<(&Expr, Option<&Expr>), PerturbationError> {
        match &self.discretization {
            Discretization::Wilson { r, clover } => Ok((r, clover.as_ref())),
            _ => Err(PerturbationError::UnsupportedVertex),
        }
    }

    fn free_matrix(
        &self,
        momentum: &Momentum,
        fifth: Option<(usize, usize)>,
        invert: bool,
    ) -> Result<Vec<Vec<Expr>>, PerturbationError> {
        let sine = sine_momentum(momentum);
        if let Discretization::DomainWall { height, extent } = &self.discretization {
            let (row, column) = fifth.ok_or(PerturbationError::MissingFifthCoordinates)?;
            if row >= *extent || column >= *extent {
                return Err(PerturbationError::FifthCoordinates {
                    row,
                    column,
                    extent: *extent,
                });
            }
            let domain_wall = DomainWall::new(
                *extent,
                &self.mass,
                1 - height + wilson_term(momentum),
                &sine,
            );
            return Ok(rows(if invert {
                domain_wall.propagator(row, column)?
            } else {
                domain_wall.kernel(row, column)
            }));
        }
        if fifth.is_some() {
            return Err(PerturbationError::UnexpectedFifthCoordinates);
        }
        let (scalar, vector) = match &self.discretization {
            Discretization::Wilson { r, .. } => (&self.mass + r * wilson_term(momentum), sine),
            Discretization::Staggered => return staggered_matrix(&self.mass, &sine, invert),
            Discretization::Overlap { rho } => {
                overlap_coefficients(&self.mass, rho, wilson_term(momentum), sine)?
            }
            Discretization::DomainWall { .. } => {
                unreachable!("handled before matching four-dimensional kernels")
            }
        };
        Ok(rows(dirac_matrix(&scalar, vector, invert)?))
    }
}

fn dirac_matrix(
    scalar: &Expr,
    vector: Momentum,
    invert: bool,
) -> Result<Matrix4, PerturbationError> {
    if !invert {
        return Ok(spin::dirac(scalar, &vector));
    }
    let denominator = square(scalar) + vector.iter().map(square).sum::<Expr>();
    let inverse = inverse_denominator(&denominator)?;
    Ok(spin::dirac(scalar, &vector.map(|value| -value))
        .map(|row| row.map(|value| value * &inverse)))
}

fn overlap_coefficients(
    mass: &Expr,
    rho: &Expr,
    wilson_term: Expr,
    sine: Momentum,
) -> Result<(Expr, Momentum), PerturbationError> {
    let b = wilson_term - rho;
    let norm_squared = square(&b) + sine.iter().map(square).sum::<Expr>();
    if norm_squared.is_zero() {
        return Err(PerturbationError::SingularKernel);
    }
    let norm = Expr::pow_rational(norm_squared, BigRational::new(1.into(), 2.into()))?;
    let scale = rho - super::half() * mass;
    let vector_scale = scale.div(&norm)?;
    // Preserve the Wilson sign exactly at all corners, where sqrt(b^2) = |b|.
    let scalar = mass + scale + b * &vector_scale;
    Ok((scalar, sine.map(|value| value * &vector_scale)))
}

fn staggered_matrix(
    mass: &Expr,
    sine: &Momentum,
    invert: bool,
) -> Result<Vec<Vec<Expr>>, PerturbationError> {
    let inverse = if invert {
        inverse_denominator(&(square(mass) + sine.iter().map(square).sum::<Expr>()))?
    } else {
        Expr::integer(1)
    };
    let mut result = vec![vec![Expr::integer(0); 16]; 16];
    for corner in 0..16 {
        result[corner][corner] = mass * &inverse;
        for (mu, sin) in sine.iter().enumerate() {
            let row = corner ^ ((1 << mu) - 1);
            let positive = (corner & (1 << mu) == 0) != invert;
            let phase = if positive { i() } else { -i() };
            result[row][corner] += phase * sin * &inverse;
        }
    }
    Ok(result)
}

fn wilson_term(momentum: &Momentum) -> Expr {
    // sum_mu (1 - cos p_mu) = hat(p)^2 / 2.
    super::half() * hat_momentum(momentum).iter().map(square).sum::<Expr>()
}

fn single_flavor_height(value: &Expr, name: &'static str) -> Result<(), PerturbationError> {
    let zero = BigRational::from_integer(0.into());
    let two = BigRational::from_integer(2.into());
    reject_rational(
        value,
        |value| value <= &zero || value >= &two,
        name,
        "strictly between 0 and 2",
    )
}

fn rows(matrix: Matrix4) -> Vec<Vec<Expr>> {
    matrix.into_iter().map(Vec::from).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use symrs::pi;

    #[test]
    fn wilson_doubles_and_clover_has_same_free_kernel() {
        let k = [pi(), Expr::integer(0), pi(), Expr::integer(0)];
        let wilson = FermionAction::wilson(Expr::integer(1), Expr::integer(1));
        let clover = FermionAction::clover(Expr::integer(1), Expr::integer(1), Expr::integer(1));
        let kernel = wilson.kernel(&k, None).unwrap();
        assert_eq!(kernel, clover.kernel(&k, None).unwrap());
        assert_eq!(kernel[0][0], Expr::integer(5));
        assert_eq!(
            wilson.propagator(&k, None).unwrap()[2][2],
            Expr::rational(1, 5).unwrap()
        );
    }

    #[test]
    fn overlap_one_light_corner_and_heavy_doubler() {
        let action = FermionAction::overlap(Expr::integer(1), Expr::integer(0)).unwrap();
        let mut k = std::array::from_fn(|_| Expr::integer(0));
        assert!(action.kernel(&k, None).unwrap()[0][0].is_zero());
        assert!(matches!(
            action.propagator(&k, None),
            Err(PerturbationError::SingularKernel)
        ));
        k[0] = pi();
        assert_eq!(action.kernel(&k, None).unwrap()[3][3], Expr::integer(2));
    }

    #[test]
    fn staggered_corner_phases_and_inverse_denominator() {
        let action = FermionAction::staggered(Expr::integer(2));
        let k = [
            Expr::integer(0),
            pi() * super::super::half(),
            Expr::integer(0),
            Expr::integer(0),
        ];
        let kernel = action.kernel(&k, None).unwrap();
        let inverse = action.propagator(&k, None).unwrap();
        assert_eq!(kernel.len(), 16);
        assert_eq!(kernel[1][0], i());
        assert_eq!(kernel[3][2], -i());
        assert_eq!(inverse[1][0], -i() * Expr::rational(1, 5).unwrap());
    }
}
