use symrs::{Expr, ExprError};
use thiserror::Error;

/// A finite moment prefix, with `m₀ = 1` implicit.
///
/// Coefficients are exact scalar expressions. Positivity or existence of a
/// representing measure is not checked: the identities are formal.
/// For order `n`, the transform and convolution recurrences use `O(n³)`
/// scalar operations and store `O(n²)` formal coefficients, not counting
/// the size of the expressions themselves.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Moments {
    coefficients: Vec<Expr>,
}

/// A finite formal power series prefix in order of increasing degree.
/// Coefficients past the returned prefix are unknown, not zero.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FormalSeries {
    coefficients: Vec<Expr>,
}

/// Failure to construct a formal S-transform.
#[derive(Clone, Debug, Eq, Error, PartialEq)]
#[non_exhaustive]
pub enum STransformError {
    #[error("the S-transform requires at least one moment")]
    MissingFirstMoment,
    #[error("the S-transform is not defined by ordinary reversion at zero first moment")]
    ZeroFirstMoment,
    #[error(transparent)]
    Expression(#[from] ExprError),
}

impl Moments {
    /// Construct a prefix from `[m₁, m₂, …, mₙ]`.
    pub fn from_coefficients(coefficients: Vec<Expr>) -> Self {
        Self { coefficients }
    }

    /// The stored coefficients `[m₁, m₂, …, mₙ]`, excluding `m₀ = 1`.
    pub fn coefficients(&self) -> &[Expr] {
        &self.coefficients
    }

    /// Apply `mₙ = Σ_{π ∈ NC(n)} ∏_{B ∈ π} κ_{|B|}`.
    ///
    /// Decomposing at the block containing vertex zero gives the equivalent
    /// recurrence `M(t) = 1 + Σ_{j ≥ 1} κⱼ (t M(t))ʲ`, so this does not
    /// enumerate the lattice. The supplied slice starts at `κ₁`.
    pub fn from_free_cumulants(cumulants: &[Expr]) -> Self {
        let mut powers = CompositionPowers::default();
        let mut previous_moment = Expr::integer(1);
        let mut coefficients = Vec::with_capacity(cumulants.len());
        for _ in cumulants {
            let row = powers.push(|_| previous_moment);
            previous_moment = contracted(row, cumulants);
            coefficients.push(previous_moment.clone());
        }
        Self { coefficients }
    }

    /// Exact Möbius inversion of the non-crossing moment relation.
    ///
    /// Returns `[κ₁, κ₂, …, κₙ]`. Triangular inversion of the same
    /// partition recurrence avoids enumerating all partitions.
    pub fn free_cumulants(&self) -> Vec<Expr> {
        self.cumulants_through(self.coefficients.len())
    }

    /// `R(w) = Σ_{n ≥ 1} κₙ wⁿ⁻¹`, so a prefix through `mₙ` determines
    /// coefficients through degree `n − 1`. The compositional inverse of the
    /// Cauchy transform `G(z) = 1/z + m₁/z² + ⋯` at infinity is `1/w + R(w)`.
    pub fn r_transform(&self) -> FormalSeries {
        FormalSeries {
            coefficients: self.free_cumulants(),
        }
    }

    /// `S(w) = (1 + w) χ(w)/w`, with `χ` the reversion of `Σ_{n ≥ 1} mₙ tⁿ`.
    ///
    /// A prefix through `mₙ` determines `S` through degree `n − 1`.
    /// The first moment must be nonzero; if it is symbolic, returned
    /// coefficients inherit its nonzero condition from `Expr`.
    pub fn s_transform(&self) -> Result<FormalSeries, STransformError> {
        let Some((mean, higher)) = self.coefficients.split_first() else {
            return Err(STransformError::MissingFirstMoment);
        };
        if mean.is_zero() {
            return Err(STransformError::ZeroFirstMoment);
        }
        let inverse_mean = Expr::pow(mean.clone(), -1)?;
        let mut powers = CompositionPowers::default();
        let mut previous_inverse = Expr::integer(0);
        let mut coefficients = Vec::with_capacity(self.coefficients.len());
        for degree in 1..=self.coefficients.len() {
            // The nonlinear part of [w^degree] ψ(χ(w)) is known at this step.
            let row = powers.push(|nonlinear| {
                let target = Expr::integer(usize::from(degree == 1));
                Expr::mul([
                    inverse_mean.clone(),
                    difference(target, contracted(nonlinear, higher)),
                ])
            });
            let inverse = row[0].clone();
            coefficients.push(Expr::add([inverse.clone(), previous_inverse]));
            previous_inverse = inverse;
        }
        Ok(FormalSeries { coefficients })
    }

    /// Moment prefix of `X + Y` when `X` and `Y` are free.
    /// The output has the shorter of the two input lengths.
    pub fn free_additive_convolution(&self, other: &Self) -> Self {
        let order = self.coefficients.len().min(other.coefficients.len());
        let cumulants = self
            .cumulants_through(order)
            .into_iter()
            .zip(other.cumulants_through(order))
            .map(|(left, right)| Expr::add([left, right]))
            .collect::<Vec<_>>();
        Self::from_free_cumulants(&cumulants)
    }

    /// Tracial moment prefix of `XY` when `X` and `Y` are free.
    /// For positive free operators this is also the prefix for `X^(1/2) Y X^(1/2)`.
    ///
    /// Uses `Σ_{π ∈ NC(n)} κ_π(X) m_{K(π)}(Y)`; valid even at zero first
    /// moment. The output has the shorter of the two input lengths.
    pub fn free_multiplicative_convolution(&self, other: &Self) -> Self {
        let order = self.coefficients.len().min(other.coefficients.len());
        let cumulants = self.cumulants_through(order);
        let coefficients = product_moments(&cumulants, &other.coefficients[..order]);
        Self { coefficients }
    }

    fn cumulants_through(&self, order: usize) -> Vec<Expr> {
        let mut powers = CompositionPowers::default();
        let mut previous_moment = Expr::integer(1);
        let mut cumulants = Vec::with_capacity(order);
        for moment in &self.coefficients[..order] {
            let row = powers.push(|_| previous_moment);
            cumulants.push(difference(moment.clone(), contracted(row, &cumulants)));
            previous_moment = moment.clone();
        }
        cumulants
    }
}

impl FormalSeries {
    /// The known coefficients from constant term upward.
    pub fn coefficients(&self) -> &[Expr] {
        &self.coefficients
    }

    /// The polynomial consisting of the known terms, with the supplied indeterminate.
    pub fn truncation_polynomial(&self, variable: &Expr) -> Expr {
        let Some((leading, rest)) = self.coefficients.split_last() else {
            return Expr::integer(0);
        };
        rest.iter()
            .rev()
            .fold(leading.clone(), |value, coefficient| {
                Expr::add([Expr::mul([variable.clone(), value]), coefficient.clone()])
            })
    }
}

// Row n − 1 stores [tⁿ] A(t)ʲ for j = 1..=n and A(0) = 0.
#[derive(Default)]
struct CompositionPowers {
    rows: Vec<Vec<Expr>>,
}

impl CompositionPowers {
    fn push(&mut self, solve_linear: impl FnOnce(&[Expr]) -> Expr) -> &[Expr] {
        let degree = self.rows.len() + 1;
        let mut row = Vec::with_capacity(degree);
        for power in 2..=degree {
            let coefficient = Expr::add((1..=degree - power + 1).map(|split| {
                Expr::mul([
                    self.rows[split - 1][0].clone(),
                    self.rows[degree - split - 1][power - 2].clone(),
                ])
            }));
            row.push(coefficient);
        }
        let linear = solve_linear(&row);
        row.insert(0, linear);
        self.rows.push(row);
        &self.rows[degree - 1]
    }
}

fn contracted(left: &[Expr], right: &[Expr]) -> Expr {
    Expr::add(
        left.iter()
            .zip(right)
            .map(|(a, b)| Expr::mul([a.clone(), b.clone()])),
    )
}

fn difference(left: Expr, right: Expr) -> Expr {
    Expr::add([left, Expr::mul([Expr::integer(-1), right])])
}

fn product_moments(cumulants: &[Expr], moments: &[Expr]) -> Vec<Expr> {
    let Some((first_cumulant, higher_cumulants)) = cumulants.split_first() else {
        return Vec::new();
    };
    let order = cumulants.len();
    let mut left = Vec::with_capacity(order);
    let mut right = Vec::with_capacity(order);
    left.push(first_cumulant.clone());
    right.push(moments[0].clone());
    let mut left_powers = CompositionPowers::default();
    let mut right_powers = CompositionPowers::default();
    // The cycles of (π, K(π)) are vertices of a plane bipartite graph with
    // one edge per label. Their product is the long cycle, so it is connected;
    // the cycle count is n + 1, so it is a tree. Rooting at edge 0 recovers the
    // labels from the contour order. A planted vertex of degree k therefore
    // has k − 1 ordered opposite-color subtrees.
    for degree in 1..order {
        let right_row = right_powers.push(|_| left[degree - 1].clone());
        let left_row = left_powers.push(|_| right[degree - 1].clone());
        left.push(contracted(left_row, higher_cumulants));
        right.push(contracted(right_row, &moments[1..]));
    }
    // Joining two planted vertices at the root edge gives t · left(t) · right(t).
    (1..=order)
        .map(|degree| {
            Expr::add(
                left[..degree]
                    .iter()
                    .zip(right[..degree].iter().rev())
                    .map(|(a, b)| Expr::mul([a.clone(), b.clone()])),
            )
        })
        .collect()
}
