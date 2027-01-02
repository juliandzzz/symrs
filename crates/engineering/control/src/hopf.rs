//! Exact derivatives and first Lyapunov coefficient at a Hopf candidate.

use std::collections::HashMap;

use num_traits::Signed;
use symrs::math::SymbolicMatrixError;
use symrs::real_geometry::formula::RealFormula;
use symrs::{Expr, Symbol, SymbolicExprMatrix, differentiate, substitute};
use thiserror::Error;

use super::ControlError;
use super::exact::{domain_formula, field, validate_states};

/// An input or spectral obstruction to computing the coefficient exactly.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum HopfError {
    #[error("{0} is not a specialized rational value")]
    NonRational(&'static str),
    #[error("the domain conditions do not hold for {0}")]
    InvalidDomain(&'static str),
    #[error("the supplied point is not an equilibrium")]
    NotEquilibrium,
    #[error("the Hopf frequency must be strictly positive")]
    InvalidFrequency,
    #[error("the supplied nonzero mode must satisfy A q = i ω q")]
    InvalidMode,
    #[error("the Hopf linear system at {0} is singular")]
    SingularLinearSystem(&'static str),
    #[error(transparent)]
    Control(#[from] ControlError),
    #[error(transparent)]
    Matrix(#[from] SymbolicMatrixError),
}

/// The classification from the sign of the first Lyapunov coefficient,
/// assuming the simple pair crosses the imaginary axis transversely and the
/// remaining spectrum is off the imaginary axis.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HopfCriticality {
    Supercritical,
    Subcritical,
    Degenerate,
}

/// The exact first Lyapunov coefficient and its sign classification.
#[derive(Clone, Debug)]
pub struct HopfResult {
    coefficient: Expr,
    criticality: HopfCriticality,
}

impl HopfResult {
    pub fn coefficient(&self) -> &Expr {
        &self.coefficient
    }

    pub fn criticality(&self) -> HopfCriticality {
        self.criticality
    }
}

/// The first three exact derivatives in the expansion
/// `F(x₀+z) = A z + B(z,z)/2 + C(z,z,z)/6 + O(‖z‖⁴)`.
#[derive(Clone, Debug)]
pub struct HopfDerivatives {
    a: SymbolicExprMatrix,
    b: Tensor<2>,
    c: Tensor<3>,
}

impl HopfDerivatives {
    /// Differentiates the vector field at a specified equilibrium. The point,
    /// field value, and derivative values must specialize to exact rationals.
    /// Substitute the bifurcation parameter and any other parameters first.
    #[allow(clippy::mutable_key_type)] // Expr keys only cache their derived hash.
    pub fn new(
        states: &[Symbol],
        vector_field: &[Expr],
        equilibrium: &[Expr],
    ) -> Result<Self, HopfError> {
        validate_states(states, vector_field.len())?;
        if equilibrium.len() != states.len() {
            return Err(ControlError::Shape("equilibrium").into());
        }
        let point = states
            .iter()
            .zip(equilibrium)
            .map(|(state, value)| {
                Ok((
                    Expr::symbol(state.name()),
                    rational(value, "equilibrium coordinate")?,
                ))
            })
            .collect::<Result<HashMap<_, _>, HopfError>>()?;
        for component in vector_field {
            if !specialize(component, &point, "vector field at equilibrium")?.is_zero() {
                return Err(HopfError::NotEquilibrium);
            }
        }
        let n = states.len();
        let mut a = Vec::new();
        let mut b = Vec::with_capacity(n);
        let mut c = Vec::with_capacity(n);
        for (i, component) in vector_field.iter().enumerate() {
            let (mut second, mut third) = (Vec::new(), Vec::new());
            for (j, x_j) in states.iter().enumerate() {
                let d1 = differentiate(component, x_j).map_err(ControlError::from)?;
                a.push((i, j, specialize(&d1, &point, "Jacobian entry")?));
                if d1.is_zero() {
                    continue;
                }
                for (k, x_k) in states.iter().enumerate().skip(j) {
                    let d2 = differentiate(&d1, x_k).map_err(ControlError::from)?;
                    record(
                        &mut second,
                        [j, k],
                        specialize(&d2, &point, "second derivative")?,
                    );
                    if d2.is_zero() {
                        continue;
                    }
                    for (l, x_l) in states.iter().enumerate().skip(k) {
                        let d3 = differentiate(&d2, x_l).map_err(ControlError::from)?;
                        record(
                            &mut third,
                            [j, k, l],
                            specialize(&d3, &point, "third derivative")?,
                        );
                    }
                }
            }
            b.push(second);
            c.push(third);
        }
        Ok(Self {
            a: SymbolicExprMatrix::from_triplets(n, n, a)?,
            b,
            c,
        })
    }

    pub fn jacobian(&self) -> &SymbolicExprMatrix {
        &self.a
    }

    /// Contracts the second derivative with real directions `u` and `v`.
    pub fn bilinear(&self, u: &[Expr], v: &[Expr]) -> Result<Vec<Expr>, HopfError> {
        contract_real(&self.b, [u, v])
    }

    /// Contracts the third derivative with real directions `u`, `v`, and `w`.
    pub fn trilinear(&self, u: &[Expr], v: &[Expr], w: &[Expr]) -> Result<Vec<Expr>, HopfError> {
        contract_real(&self.c, [u, v, w])
    }

    /// Computes `Re(G₂₁)/(2ω)` for a positive rational `ω` and critical right
    /// mode `q` (each component is `[real, imaginary]`, both rational).
    /// The amplitude coordinate uses `z = q w + conj(q w) + O(|w|²)`; mode
    /// scaling by `c` scales the coefficient by `|c|²`. In particular,
    /// `q = (1, −i)/2` gives `w = z₁ + i z₂` for the unit planar rotation.
    pub fn first_lyapunov_coefficient(
        &self,
        omega: &Expr,
        mode: &[[Expr; 2]],
    ) -> Result<HopfResult, HopfError> {
        let omega = rational(omega, "Hopf frequency")?;
        let frequency = omega.as_rational().expect("rational specialization");
        if !frequency.is_positive() {
            return Err(HopfError::InvalidFrequency);
        }
        let q = self.critical_mode(&omega, mode)?;
        let q_bar = q.iter().map(Complex::conjugate).collect::<Vec<_>>();

        let h11 = LinearSystem::new(&self.a, &Expr::integer(0))
            .solve(&contract_complex(&self.b, [&q, &q_bar]), "zero frequency")?;
        let h20 = LinearSystem::new(&self.a, &Expr::mul([Expr::integer(2), omega.clone()]))
            .solve(&contract_complex(&self.b, [&q, &q]), "second harmonic")?;
        let cubic = contract_complex(&self.c, [&q, &q, &q_bar]);
        let mean = contract_complex(&self.b, [&q, &h11]);
        let second_harmonic = contract_complex(&self.b, [&q_bar, &h20]);
        let forcing = cubic
            .iter()
            .zip(&mean)
            .zip(&second_harmonic)
            .map(|((c, b), d)| c.add(&b.scale(&Expr::integer(2))).add(d))
            .collect::<Vec<_>>();

        // The bordering recovers the projection onto q without eigenvector phase choices:
        // (iωI−A)w + q G₂₁ = forcing, with w[pivot] = 0.
        let g21 = LinearSystem::new(&self.a, &omega).project(&q, &forcing)?;
        let divisor = frequency * num_rational::BigRational::from_integer(2.into());
        let coefficient = field(&g21.re)?
            .as_rational()
            .expect("rational linear solve")
            / divisor;
        let criticality = if coefficient.is_negative() {
            HopfCriticality::Supercritical
        } else if coefficient.is_positive() {
            HopfCriticality::Subcritical
        } else {
            HopfCriticality::Degenerate
        };
        Ok(HopfResult {
            coefficient: Expr::from_normalized_rational(coefficient),
            criticality,
        })
    }

    fn critical_mode(&self, omega: &Expr, mode: &[[Expr; 2]]) -> Result<Vec<Complex>, HopfError> {
        if mode.len() != self.a.rows() {
            return Err(ControlError::Shape("critical mode").into());
        }
        let q = mode
            .iter()
            .map(|[real, imaginary]| {
                Ok(Complex {
                    re: rational(real, "mode component")?,
                    im: rational(imaginary, "mode component")?,
                })
            })
            .collect::<Result<Vec<_>, HopfError>>()?;
        let mut aq = vec![Complex::zero(); q.len()];
        for (i, j, entry) in self.a.iter_stored() {
            aq[i] = aq[i].add(&q[j].scale(entry));
        }
        let iomega = Complex {
            re: Expr::integer(0),
            im: omega.clone(),
        };
        if q.iter().all(Complex::is_zero)
            || aq.iter().zip(&q).any(|(lhs, rhs)| *lhs != iomega.mul(rhs))
        {
            return Err(HopfError::InvalidMode);
        }
        Ok(q)
    }
}

#[allow(clippy::mutable_key_type)] // Expr keys only cache their derived hash.
fn specialize(
    expression: &Expr,
    point: &HashMap<Expr, Expr>,
    quantity: &'static str,
) -> Result<Expr, HopfError> {
    rational(
        &substitute(expression, point).map_err(ControlError::from)?,
        quantity,
    )
}

fn rational(expression: &Expr, quantity: &'static str) -> Result<Expr, HopfError> {
    if domain_formula(expression.domain_conditions())? != RealFormula::True {
        return Err(HopfError::InvalidDomain(quantity));
    }
    let field_value = match field(expression) {
        Err(ControlError::UnsupportedScalar) => return Err(HopfError::NonRational(quantity)),
        other => other?,
    };
    let value = field_value
        .as_rational()
        .ok_or(HopfError::NonRational(quantity))?;
    Ok(Expr::from_normalized_rational(value))
}

#[derive(Clone, Debug)]
struct Derivative<const N: usize> {
    indices: [usize; N],
    value: Expr,
}

// One collection of nonzero, symmetric partials per output component.
type Tensor<const N: usize> = Vec<Vec<Derivative<N>>>;

fn record<const N: usize>(derivatives: &mut Vec<Derivative<N>>, indices: [usize; N], value: Expr) {
    if !value.is_zero() {
        derivatives.push(Derivative { indices, value });
    }
}

fn contract_real<const N: usize>(
    tensor: &Tensor<N>,
    directions: [&[Expr]; N],
) -> Result<Vec<Expr>, HopfError> {
    if directions.iter().any(|vector| vector.len() != tensor.len()) {
        return Err(ControlError::Shape("multilinear direction").into());
    }
    let domain = directions
        .iter()
        .flat_map(|vector| vector.iter())
        .flat_map(|expr| expr.domain_conditions().iter().cloned())
        .collect::<Vec<_>>();
    Ok(tensor
        .iter()
        .map(|terms| {
            Expr::add(terms.iter().flat_map(|term| {
                permutations(term.indices).map(|indices| {
                    Expr::mul(
                        [term.value.clone()]
                            .into_iter()
                            .chain(directions.iter().zip(indices).map(|(v, i)| v[i].clone())),
                    )
                })
            }))
            .with_conditions(domain.iter().cloned())
        })
        .collect())
}

fn contract_complex<const N: usize>(
    tensor: &Tensor<N>,
    directions: [&[Complex]; N],
) -> Vec<Complex> {
    tensor
        .iter()
        .map(|terms| {
            terms
                .iter()
                .flat_map(|term| {
                    permutations(term.indices).map(|indices| {
                        directions
                            .iter()
                            .zip(indices)
                            .fold(Complex::real(term.value.clone()), |acc, (v, i)| {
                                acc.mul(&v[i])
                            })
                    })
                })
                .fold(Complex::zero(), |acc, next| acc.add(&next))
        })
        .collect()
}

fn permutations<const N: usize>(indices: [usize; N]) -> impl Iterator<Item = [usize; N]> {
    std::iter::successors(Some(indices), |&previous| {
        let mut next = previous;
        let pivot = (0..N - 1).rev().find(|&i| next[i] < next[i + 1])?;
        let swap = (pivot + 1..N)
            .rev()
            .find(|&i| next[pivot] < next[i])
            .expect("an ascending pair exists");
        next.swap(pivot, swap);
        next[pivot + 1..].reverse();
        Some(next)
    })
}

#[derive(Clone, Debug, Eq, PartialEq)]
struct Complex {
    re: Expr,
    im: Expr,
}

impl Complex {
    fn real(re: Expr) -> Self {
        Self {
            re,
            im: Expr::integer(0),
        }
    }

    fn zero() -> Self {
        Self::real(Expr::integer(0))
    }

    fn is_zero(&self) -> bool {
        self.re.is_zero() && self.im.is_zero()
    }

    fn conjugate(&self) -> Self {
        Self {
            re: self.re.clone(),
            im: neg(&self.im),
        }
    }

    fn add(&self, rhs: &Self) -> Self {
        Self {
            re: Expr::add([self.re.clone(), rhs.re.clone()]),
            im: Expr::add([self.im.clone(), rhs.im.clone()]),
        }
    }

    fn scale(&self, scalar: &Expr) -> Self {
        Self {
            re: Expr::mul([self.re.clone(), scalar.clone()]),
            im: Expr::mul([self.im.clone(), scalar.clone()]),
        }
    }

    fn mul(&self, rhs: &Self) -> Self {
        self.scale(&rhs.re).add(&Self {
            re: Expr::mul([neg(&self.im), rhs.im.clone()]),
            im: Expr::mul([self.re.clone(), rhs.im.clone()]),
        })
    }
}

// Interleave real/imaginary parts, reducing complex solves to the existing
// exact real rational matrix elimination.
struct LinearSystem {
    size: usize,
    entries: Vec<(usize, usize, Expr)>,
}

impl LinearSystem {
    fn new(a: &SymbolicExprMatrix, frequency: &Expr) -> Self {
        let mut system = Self {
            size: a.rows(),
            entries: Vec::new(),
        };
        for (i, j, entry) in a.iter_stored() {
            system.insert(i, j, &Complex::real(neg(entry)));
        }
        let shift = Complex {
            re: Expr::integer(0),
            im: frequency.clone(),
        };
        for i in 0..a.rows() {
            system.insert(i, i, &shift);
        }
        system
    }

    fn insert(&mut self, i: usize, j: usize, value: &Complex) {
        self.entries.extend([
            (2 * i, 2 * j, value.re.clone()),
            (2 * i + 1, 2 * j + 1, value.re.clone()),
            (2 * i, 2 * j + 1, neg(&value.im)),
            (2 * i + 1, 2 * j, value.im.clone()),
        ]);
    }

    fn project(mut self, mode: &[Complex], forcing: &[Complex]) -> Result<Complex, HopfError> {
        let pivot = mode
            .iter()
            .position(|v| !v.is_zero())
            .expect("validated critical mode");
        for (row, value) in mode.iter().enumerate() {
            self.insert(row, self.size, value);
        }
        self.insert(self.size, pivot, &Complex::real(Expr::integer(1)));
        self.size += 1;
        let mut rhs = forcing.to_vec();
        rhs.push(Complex::zero());
        Ok(self
            .solve(&rhs, "critical eigenvalue")?
            .pop()
            .expect("bordered system"))
    }

    fn solve(self, rhs: &[Complex], context: &'static str) -> Result<Vec<Complex>, HopfError> {
        let matrix = SymbolicExprMatrix::from_triplets(2 * self.size, 2 * self.size, self.entries)?;
        let values = rhs.iter().enumerate().flat_map(|(i, value)| {
            [
                (2 * i, 0, value.re.clone()),
                (2 * i + 1, 0, value.im.clone()),
            ]
        });
        let rhs = SymbolicExprMatrix::from_triplets(2 * self.size, 1, values)?;
        let solution = matrix.solve(&rhs).map_err(|error| match error {
            SymbolicMatrixError::Inconsistent | SymbolicMatrixError::Underdetermined => {
                HopfError::SingularLinearSystem(context)
            }
            other => other.into(),
        })?;
        (0..self.size)
            .map(|i| {
                Ok(Complex {
                    re: solution.entry(2 * i, 0)?,
                    im: solution.entry(2 * i + 1, 0)?,
                })
            })
            .collect()
    }
}

fn neg(expression: &Expr) -> Expr {
    Expr::mul([Expr::integer(-1), expression.clone()])
}
