//! Geroch–Held–Penrose calculus on a normalized four-dimensional null tetrad.
//! A type `(p,q)` field transforms by `λ^p conjugate(λ)^q`. In particular
//! `l,n,m,m̄` transform with types `(1,1),(-1,-1),(1,-1),(-1,1)`.

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs::math::{DifferentiationError, differentiate_with_symbolic_functions as diff};
use symrs::simplification::complex_conjugate;
use symrs_core::{Cancelled, ExactConstant, Expr, check_cancelled, int};
use symrs_diffgeom::{
    Chart, ComplexExpr, CoordinateTensor, DifferentialForm, FormError, GeometryError, MetricTensor,
    NullTetrad, PetrovError, Signature, WeylScalars,
};
use thiserror::Error;

/// Integral dyad exponents; both spin and boost may be half-integral.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GhpType {
    pub p: BigInt,
    pub q: BigInt,
}

/// A component in the current spin frame, together with its transformation law.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GhpScalar {
    pub value: Expr,
    pub weight: GhpType,
}

/// The four weighted directional derivatives, in Newman–Penrose tetrad order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Direction {
    Thorn,
    ThornPrime,
    Eth,
    EthPrime,
}

/// Tetrad and the boost and spin parts of its Levi-Civita connection.
#[derive(Clone, Debug)]
pub struct GhpFrame {
    chart: Chart,
    vectors: [Vector; 4],
    boost: Vector,
    spin: Vector,
}

#[derive(Debug, Error)]
pub enum GhpError {
    #[error("expected GHP type {expected:?}, found {actual:?}")]
    TypeMismatch {
        expected: Box<GhpType>,
        actual: Box<GhpType>,
    },
    #[error("Maxwell field strength must be a two-form, got degree {0}")]
    MaxwellDegree(isize),
    #[error(transparent)]
    Geometry(#[from] GeometryError),
    #[error(transparent)]
    Tetrad(#[from] PetrovError),
    #[error(transparent)]
    Form(#[from] FormError),
    #[error(transparent)]
    Differentiation(#[from] DifferentiationError),
    #[error(transparent)]
    Cancelled(#[from] Cancelled),
}

impl GhpType {
    pub fn new(p: impl Into<BigInt>, q: impl Into<BigInt>) -> Self {
        Self {
            p: p.into(),
            q: q.into(),
        }
    }

    pub fn boost(&self) -> BigRational {
        BigRational::new(&self.p + &self.q, 2.into())
    }

    pub fn spin(&self) -> BigRational {
        BigRational::new(&self.p - &self.q, 2.into())
    }

    /// Interchange the two dyad legs.
    #[must_use]
    pub fn prime(&self) -> Self {
        Self::new(-&self.p, -&self.q)
    }

    fn combine(&self, rhs: &Self) -> Self {
        Self::new(&self.p + &rhs.p, &self.q + &rhs.q)
    }
}

impl GhpScalar {
    /// Reject mismatches in either exponent, even for zero-valued components.
    pub fn require(&self, expected: &GhpType) -> Result<&Expr, GhpError> {
        if &self.weight != expected {
            return Err(GhpError::TypeMismatch {
                expected: Box::new(expected.clone()),
                actual: Box::new(self.weight.clone()),
            });
        }
        Ok(&self.value)
    }

    pub fn sum(&self, rhs: &Self) -> Result<Self, GhpError> {
        Ok(Self {
            value: &self.value + rhs.require(&self.weight)?,
            weight: self.weight.clone(),
        })
    }

    #[must_use]
    pub fn product(&self, rhs: &Self) -> Self {
        Self {
            value: &self.value * &rhs.value,
            weight: self.weight.combine(&rhs.weight),
        }
    }

    #[must_use]
    pub fn conjugate(&self) -> Self {
        Self {
            value: complex_conjugate(&self.value, None),
            weight: GhpType::new(self.weight.q.clone(), self.weight.p.clone()),
        }
    }
}

impl Direction {
    /// The output type is the input type plus this shift.
    pub fn shift(self) -> GhpType {
        match self {
            Self::Thorn => GhpType::new(1, 1),
            Self::ThornPrime => GhpType::new(-1, -1),
            Self::Eth => GhpType::new(1, -1),
            Self::EthPrime => GhpType::new(-1, 1),
        }
    }
}

impl GhpFrame {
    /// Derive `A = n·∇l/(n·l)` and `B = m̄·∇m/(m̄·m)` from the metric.
    /// Both Lorentzian signatures are supported. Each frame vector inherits
    /// the regular domain of the metric and of the complete tetrad.
    pub fn new(metric: &MetricTensor, tetrad: &NullTetrad) -> Result<Self, GhpError> {
        tetrad.validate(metric)?;
        let spatial_sign = if metric.signature()? == Signature::new(3, 1) {
            1
        } else {
            -1
        };
        let vectors = tetrad
            .vectors()
            .each_ref()
            .map(|v| v.each_ref().map(complex_value));
        let domain: Vec<_> = metric
            .domain_conditions()
            .iter()
            .chain(vectors.iter().flatten().flat_map(Expr::domain_conditions))
            .cloned()
            .collect();
        let vectors = vectors.map(|v| v.map(|e| e.with_conditions(domain.iter().cloned())));
        let [l, n, m, m_bar] = &vectors;
        let connection = metric.connection()?;
        let connection_form =
            |v: &Vector, dual: &Vector, sign: i64| -> Result<Vector, GeometryError> {
                let vector = CoordinateTensor::vector(metric.chart().clone(), v.to_vec())?;
                let covector = CoordinateTensor::vector(metric.chart().clone(), dual.to_vec())?
                    .lower_index(0, metric)?;
                let projected = connection
                    .covariant_derivative(&vector)?
                    .contract_with(&covector, &[(0, 0)])?;
                let mut form = std::array::from_fn(|_| int(0));
                for (k, entry) in form.iter_mut().enumerate() {
                    *entry = sign * projected.component(&[k])?;
                }
                Ok(form)
            };
        Ok(Self {
            chart: metric.chart().clone(),
            boost: connection_form(l, n, -spatial_sign)?,
            spin: connection_form(m, m_bar, spatial_sign)?,
            vectors,
        })
    }

    /// Apply `X·(∂ − b A − s B)` to a field of boost b and spin s.
    pub fn derivative(
        &self,
        direction: Direction,
        field: &GhpScalar,
    ) -> Result<GhpScalar, GhpError> {
        let gradient = self.gradient(field, &self.potential(&field.weight))?;
        let vector = &self.vectors[direction as usize];
        Ok(GhpScalar {
            value: Expr::add(vector.iter().zip(gradient).map(|(v, d)| v * d)),
            weight: field.weight.combine(&direction.shift()),
        })
    }

    /// The first-order operator `[X,Y] = XY − YX`, including the curvature
    /// `−d(b A + s B)(X,Y)` and the type shifts of the intermediate fields.
    /// No second derivatives of the input are constructed.
    pub fn commutator(
        &self,
        x: Direction,
        y: Direction,
        field: &GhpScalar,
    ) -> Result<GhpScalar, GhpError> {
        let weight = field.weight.combine(&x.shift()).combine(&y.shift());
        let ax = self.potential(&x.shift());
        let ay = self.potential(&y.shift());
        let a = self.potential(&field.weight);
        let gradient = self.gradient(field, &a)?;
        let x = &self.vectors[x as usize];
        let y = &self.vectors[y as usize];
        let mut terms = Vec::new();
        for (i, coordinate) in self.chart.coordinates().iter().enumerate() {
            check_cancelled()?;
            for j in 0..4 {
                let d_y = diff(&y[j], coordinate)? - &ay[i] * &y[j];
                let d_x = diff(&x[j], coordinate)? - &ax[i] * &x[j];
                let area = &x[i] * &y[j] - &x[j] * &y[i];
                terms.push((&x[i] * d_y - &y[i] * d_x) * &gradient[j]);
                terms.push(-area * diff(&a[j], coordinate)? * &field.value);
            }
        }
        Ok(GhpScalar {
            value: Expr::add(terms),
            weight,
        })
    }

    /// Project a covariant rank-two tensor, e.g. the Einstein tensor or a
    /// stress tensor, onto any pair of legs of this tetrad.
    pub fn component(
        &self,
        tensor: &CoordinateTensor,
        x: Direction,
        y: Direction,
    ) -> Result<GhpScalar, GhpError> {
        let (actual_upper, actual_lower) = tensor.variance();
        if (actual_upper, actual_lower) != (0, 2) {
            return Err(GeometryError::Variance {
                expected_upper: 0,
                expected_lower: 2,
                actual_upper,
                actual_lower,
            }
            .into());
        }
        let leg = |d: Direction| {
            CoordinateTensor::vector(self.chart.clone(), self.vectors[d as usize].to_vec())
        };
        let projected = tensor
            .contract_with(&leg(x)?, &[(0, 0)])?
            .contract_with(&leg(y)?, &[(0, 0)])?;
        Ok(GhpScalar {
            value: projected.component(&[])?.clone(),
            weight: x.shift().combine(&y.shift()),
        })
    }

    /// Maxwell scalars `F(l,m)`, `(F(l,n) + F(m̄,m))/2`, `F(m̄,n)`.
    pub fn maxwell_scalars(&self, field: &DifferentialForm) -> Result<[GhpScalar; 3], GhpError> {
        if field.chart() != &self.chart {
            return Err(GeometryError::ChartMismatch.into());
        }
        if field.degree() != 2 {
            return Err(GhpError::MaxwellDegree(field.degree()));
        }
        let [l, n, m, m_bar] = &self.vectors;
        let pair = |x: &Vector, y: &Vector| {
            field
                .interior_product(x)?
                .interior_product(y)?
                .coefficient(&[])
        };
        let half = Expr::from_normalized_rational(BigRational::new(1.into(), 2.into()));
        let values = [
            pair(l, m)?,
            half * (pair(l, n)? + pair(m_bar, m)?),
            pair(m_bar, n)?,
        ];
        Ok(spinor_components(values))
    }

    fn potential(&self, weight: &GhpType) -> Vector {
        let boost = Expr::from_normalized_rational(weight.boost());
        let spin = Expr::from_normalized_rational(weight.spin());
        std::array::from_fn(|i| &boost * &self.boost[i] + &spin * &self.spin[i])
    }

    fn gradient(&self, field: &GhpScalar, potential: &Vector) -> Result<Vector, GhpError> {
        let mut gradient = std::array::from_fn(|_| int(0));
        for (i, coordinate) in self.chart.coordinates().iter().enumerate() {
            check_cancelled()?;
            gradient[i] = diff(&field.value, coordinate)? - &potential[i] * &field.value;
        }
        Ok(gradient)
    }
}

/// Attach the dyad types `(4−2j,0)` to the NP Weyl scalars `Ψ_j`.
pub fn weyl_scalars(scalars: &WeylScalars) -> [GhpScalar; 5] {
    spinor_components(scalars.components().each_ref().map(complex_value))
}

fn spinor_components<const N: usize>(values: [Expr; N]) -> [GhpScalar; N] {
    let mut p = BigInt::from(N) - 1u32;
    values.map(|value| {
        let weight = GhpType::new(p.clone(), 0);
        p -= 2;
        GhpScalar { value, weight }
    })
}

fn complex_value(z: &ComplexExpr) -> Expr {
    z.real() + Expr::exact_constant(ExactConstant::ImaginaryUnit) * z.imaginary()
}

type Vector = [Expr; 4];

#[cfg(test)]
mod tests;
