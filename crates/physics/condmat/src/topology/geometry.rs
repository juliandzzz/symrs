//! Exact two-level band geometry in real momentum coordinates.

use num_rational::BigRational;
use symrs::math::DifferentiationError;
use symrs::{ExactConstant, Expr, ExprError, Symbol, differentiate};
use thiserror::Error;

/// The ± eigenbranches of `d₀ I + d·σ`.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Band {
    Plus,
    Minus,
}

/// Hermitian two-band Bloch Hamiltonian. All four scalar expressions are real.
#[derive(Clone, Debug)]
pub struct TwoBand {
    pub scalar: Expr,
    pub pauli: [Expr; 3],
}

/// Pullback of the quantum geometric tensor to two coordinate directions.
#[derive(Clone, Debug)]
pub struct QuantumGeometry {
    /// (g_μμ, g_μν, g_νν).
    pub metric: [Expr; 3],
    /// Ω_μν for A = i⟨u|∂u⟩.
    pub curvature: Expr,
}

#[derive(Debug, Error)]
pub enum GeometryError {
    #[error(transparent)]
    Derivative(#[from] DifferentiationError),
    #[error(transparent)]
    Expression(#[from] ExprError),
}

impl TwoBand {
    pub fn energies(&self) -> Result<[Expr; 2], ExprError> {
        let radius = Expr::pow_rational(
            dot(&self.pauli, &self.pauli),
            BigRational::new(1.into(), 2.into()),
        )?;
        Ok([&self.scalar - &radius, &self.scalar + radius])
    }

    /// Computes g and Ω by differentiating d, without eigenvectors or gauge choices.
    /// Degenerate bands are excluded: inverse powers retain nonzero domain conditions.
    pub fn geometry(
        &self,
        band: Band,
        mu: &Symbol,
        nu: &Symbol,
    ) -> Result<QuantumGeometry, GeometryError> {
        let d = &self.pauli;
        let radius2 = dot(d, d);
        let a = gradient(d, mu)?;
        let b = gradient(d, nu)?;
        let dx = cross(d, &a);
        let dy = cross(d, &b);
        let inverse = (4 * &radius2 * &radius2).pow_i64(-1)?;
        let metric = [
            dot(&dx, &dx) * &inverse,
            dot(&dx, &dy) * &inverse,
            dot(&dy, &dy) * inverse,
        ];
        let orientation = match band {
            Band::Plus => -1,
            Band::Minus => 1,
        };
        let curvature = (dot(d, &cross(&a, &b)) * orientation)
            * Expr::pow_rational(radius2, BigRational::new((-3).into(), 2.into()))?;
        Ok(QuantumGeometry {
            metric,
            curvature: curvature.div(&2.into())?,
        })
    }
}

impl QuantumGeometry {
    /// Q_μν = g_μν − iΩ_μν/2.
    pub fn off_diagonal(&self) -> Result<Expr, ExprError> {
        Ok(&self.metric[1]
            - Expr::exact_constant(ExactConstant::ImaginaryUnit) * self.curvature.div(&2.into())?)
    }

    /// Sum-of-squares witness for (tr g)² − Ω². For a two-level projector
    /// 4 det g = Ω² (the two derivatives of the unit Bloch vector are tangent to S²).
    pub fn trace_bound_squares(&self) -> [Expr; 2] {
        [&self.metric[0] - &self.metric[2], 2 * &self.metric[1]]
    }
}

fn gradient(d: &[Expr; 3], coordinate: &Symbol) -> Result<[Expr; 3], DifferentiationError> {
    Ok([
        differentiate(&d[0], coordinate)?,
        differentiate(&d[1], coordinate)?,
        differentiate(&d[2], coordinate)?,
    ])
}

fn dot(a: &[Expr; 3], b: &[Expr; 3]) -> Expr {
    Expr::add(a.iter().zip(b).map(|(x, y)| x * y))
}

fn cross(a: &[Expr; 3], b: &[Expr; 3]) -> [Expr; 3] {
    std::array::from_fn(|i| {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        &a[j] * &b[k] - &a[k] * &b[j]
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::topology::symbolic_bloch::{Hopping, fourier_hamiltonian};
    use symrs::{ExprExt, sym};

    #[test]
    fn tilted_massive_dirac_cone_has_exact_band_selective_curvature() -> Result<(), GeometryError> {
        let (x, y) = (sym("x"), sym("y"));
        let model = TwoBand {
            scalar: 8 * &x,
            pauli: [2 * &x, 3 * &y, 2.into()],
        };
        for (band, sign) in [(Band::Plus, -1), (Band::Minus, 1)] {
            let q = model.geometry(band, &Symbol::new("x"), &Symbol::new("y"))?;
            let at = |e: &Expr| {
                e.subs([(&x, 0_i64), (&y, 0_i64)])
                    .map(|v| v.as_rational().cloned())
            };
            let rational = |n: i64, d: i64| Some(BigRational::new(n.into(), d.into()));
            assert_eq!(at(&q.curvature)?, rational(3 * sign, 4));
            assert_eq!(at(&q.metric[0])?, rational(1, 4));
            assert_eq!(at(&q.metric[1])?, rational(0, 1));
            assert_eq!(at(&q.metric[2])?, rational(9, 16));
            assert_eq!(at(&q.trace_bound_squares()[0])?, rational(-5, 16));
        }
        Ok(())
    }

    #[test]
    fn degenerate_bands_have_no_quantum_geometry() {
        assert!(
            TwoBand {
                scalar: 1.into(),
                pauli: [0.into(), 0.into(), 0.into()]
            }
            .geometry(Band::Plus, &Symbol::new("x"), &Symbol::new("y"))
            .is_err()
        );
    }

    #[test]
    fn fourier_hopping_is_paired_with_its_conjugate()
    -> Result<(), crate::topology::symbolic_bloch::BlochError> {
        let h = fourier_hamiltonian(
            &[0.into(), 2.into()],
            &[Hopping {
                orbitals: (0, 1),
                cell: [0],
                amplitude: [1.into(), 3.into()],
            }],
            &[sym("k")],
        )?;
        let i = Expr::exact_constant(ExactConstant::ImaginaryUnit);
        assert_eq!(h.entry(0, 1)?, 1 + 3 * &i);
        assert_eq!(h.entry(1, 0)?, 1 - 3 * &i);
        Ok(())
    }
}
