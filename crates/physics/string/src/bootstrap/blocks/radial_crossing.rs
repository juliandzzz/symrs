//! Exact derivatives of a radial truncation, over Q(sqrt(2)).

use super::{BlockError, CrossingParity, RadialExpansion, q};
use num_rational::BigRational as Q;
use num_traits::{Signed, Zero};

/// A mixed crossing derivative of a truncated radial block.
///
/// Its exact value is `(4 rho*)^delta 2^(-2 phi) (a + b sqrt(2))`, with
/// `rho* = 3 - 2 sqrt(2)` and `[a,b]` returned by [`Self::coefficients`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RadialCrossingDerivative {
    order: (usize, usize),
    coefficient: Quadratic,
}

impl RadialExpansion {
    /// Derivatives of the radial truncation at `z=zbar=1/2` in any dimension
    /// covered by this expansion, ordered by `(m,n)` with `m <= n` and
    /// `m + n <= lambda`. Exact here refers to the finite radial truncation,
    /// not a bound on the omitted tail of the full block.
    ///
    /// # Errors
    /// Requires a nonnegative external dimension and derivative order at most 16.
    pub fn crossing_derivatives(
        &self,
        phi: &Q,
        lambda: usize,
        parity: CrossingParity,
    ) -> Result<Vec<RadialCrossingDerivative>, BlockError> {
        if phi.is_negative() {
            return Err(BlockError::ScalingDimension);
        }
        if lambda > 16 {
            return Err(BlockError::Size);
        }
        let twist = (&self.delta - q(self.spin)) / q(2);
        let log_rho_derivative = log_rho_jet(lambda);
        let jets: Vec<_> = (0..=self.spin + self.order())
            .map(|i| monomial_jet(&(&twist + q(i)), phi, &log_rho_derivative))
            .collect();
        let rho = Quadratic { a: q(3), b: -q(2) };
        let levels: Vec<_> = self
            .levels
            .iter()
            .scan(Quadratic::rational(q(1)), |power, level| {
                let weighted = level
                    .iter()
                    .map(|coefficient| power.scale(coefficient))
                    .collect::<Vec<_>>();
                *power = power.multiply(&rho);
                Some(weighted)
            })
            .collect();
        let mut entries = Vec::new();
        for m in 0..=lambda / 2 {
            for n in m..=lambda - m {
                let even = (m + n) % 2 == 0;
                let mut coefficient = Quadratic::default();
                if even == (parity == CrossingParity::Symmetric) {
                    for level in &levels {
                        let degree = level.len() - 1;
                        for (i, factor) in level.iter().enumerate() {
                            if factor.is_zero() {
                                continue;
                            }
                            let derivative = jets[i][m].multiply(&jets[degree - i][n]);
                            coefficient.add(&factor.multiply(&derivative));
                        }
                    }
                    coefficient = coefficient.scale(&q(2));
                }
                entries.push(RadialCrossingDerivative {
                    order: (m, n),
                    coefficient,
                });
            }
        }
        Ok(entries)
    }
}

impl RadialCrossingDerivative {
    /// Partial derivative indices `(m,n)`.
    pub fn order(&self) -> (usize, usize) {
        self.order
    }

    /// Rational and `sqrt(2)` coefficients in the common normalization.
    pub fn coefficients(&self) -> [&Q; 2] {
        [&self.coefficient.a, &self.coefficient.b]
    }
}

fn log_rho_jet(order: usize) -> Vec<Q> {
    // rho'/rho = 1/(z sqrt(1-z)) = 2 sqrt(2)/((1+2x) sqrt(1-2x)).
    let mut result = Vec::with_capacity(order);
    let mut binomial = q(1);
    let mut previous = q(0);
    for k in 0..order {
        previous = q(2) * (&binomial - previous);
        result.push(previous.clone());
        binomial *= q(2 * k + 1) / q(k + 1);
    }
    result
}

fn monomial_jet(exponent: &Q, phi: &Q, log_rho_derivative: &[Q]) -> Vec<Quadratic> {
    let mut logarithmic = Vec::with_capacity(log_rho_derivative.len());
    let mut external = -q(2) * phi;
    for rho in log_rho_derivative {
        logarithmic.push(Quadratic {
            a: external.clone(),
            b: exponent * rho,
        });
        external *= q(2);
    }
    let mut out = vec![Quadratic::rational(q(1))];
    let mut factorial = q(1);
    for n in 0..logarithmic.len() {
        let mut coefficient = Quadratic::default();
        for k in 0..=n {
            coefficient.add(&logarithmic[k].multiply(&out[n - k]));
        }
        out.push(coefficient.scale(&q(n + 1).recip()));
    }
    for (n, term) in out.iter_mut().enumerate().skip(1) {
        factorial *= q(n);
        *term = term.scale(&factorial);
    }
    out
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct Quadratic {
    a: Q,
    b: Q,
}

impl Quadratic {
    fn rational(a: Q) -> Self {
        Self { a, b: Q::zero() }
    }

    fn multiply(&self, rhs: &Self) -> Self {
        Self {
            a: &self.a * &rhs.a + q(2) * &self.b * &rhs.b,
            b: &self.a * &rhs.b + &self.b * &rhs.a,
        }
    }

    fn scale(&self, scale: &Q) -> Self {
        Self {
            a: &self.a * scale,
            b: &self.b * scale,
        }
    }

    fn add(&mut self, rhs: &Self) {
        self.a += &rhs.a;
        self.b += &rhs.b;
    }

    fn is_zero(&self) -> bool {
        self.a.is_zero() && self.b.is_zero()
    }
}
