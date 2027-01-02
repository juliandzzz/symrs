//! Exact centered Gaussian functionals over symbolic score expressions.

use num_bigint::BigInt;
use symrs::math::SymbolicMatrixError;
use symrs::{DomainCondition, Expr, ExprView, SymbolicExprMatrix, substitute};

use super::KernelError;

const EXPECTATION: &str = "symrs_ml::scaling::CenteredGaussianExpectation";
const COVARIANCE: &str = "symrs_ml::scaling::GaussianCovariance";
const AXES: &str = "symrs_ml::scaling::GaussianAxes";
const AXIS: &str = "symrs_ml::scaling::GaussianAxis";

/// An inspectable exact integral functional embedded in a SymRS `Expr`.
///
/// For `m` coordinates, covariance `Σ`, and integrand `f`, its value is
/// `(2π)^(-m/2) ∫_{R^m} f(Σ^(1/2) z) exp(-zᵀz/2) dz`. The real PSD square
/// root pushes independent standard normals forward, so this definition
/// requires neither an inverse covariance nor a score-space density and
/// includes singular PSD laws. The functional is left unevaluated.
///
/// This view describes one application node, which may be nested inside
/// other `Expr` operations such as the final affine projection. Coordinates
/// are scoped named applications, not free SymRS symbols.
#[derive(Clone, Copy, Debug)]
pub struct GaussianExpectation<'a> {
    coordinates: &'a [Expr],
    covariance: &'a [Expr],
    integrand: &'a Expr,
    conditions: &'a [DomainCondition],
}

impl<'a> GaussianExpectation<'a> {
    /// Recognizes the exact functional node and checks its encoded dimensions.
    /// The module reserves its expression heads; decoding does not certify
    /// the semantic validity of user-constructed nodes with those heads.
    pub fn from_expr(expression: &'a Expr) -> Option<Self> {
        let [axes, covariance, integrand] = named_arguments(expression, EXPECTATION)? else {
            return None;
        };
        let coordinates = named_arguments(axes, AXES)?;
        let covariance = named_arguments(covariance, COVARIANCE)?;
        if coordinates.is_empty()
            || coordinates.len().checked_mul(coordinates.len())? != covariance.len()
        {
            return None;
        }
        Some(Self {
            coordinates,
            covariance,
            integrand,
            conditions: expression.domain_conditions(),
        })
    }

    /// The formal score coordinates in the covariance axis order.
    pub fn coordinates(self) -> &'a [Expr] {
        self.coordinates
    }

    /// The square covariance in row-major order.
    pub fn covariance(self) -> &'a [Expr] {
        self.covariance
    }

    /// The exact real score-space integrand.
    pub fn integrand(self) -> &'a Expr {
        self.integrand
    }

    /// Forms `f(L z)` exactly, without integration. `L` may be rectangular
    /// (e.g. a thin factor of a singular covariance). It must satisfy
    /// `L Lᵀ = Σ`; this identity is a caller precondition, not tested here.
    /// Independent standard normal coordinates for `z` produce the same
    /// pushforward law as the PSD square root.
    ///
    /// # Errors
    /// Rejects inconsistent dimensions or an undefined scalar substitution.
    pub fn pullback(
        self,
        factor: &SymbolicExprMatrix,
        normal: &[Expr],
    ) -> Result<Expr, KernelError> {
        let expected = (self.coordinates.len(), normal.len());
        if factor.shape() != expected {
            return Err(KernelError::GaussianFactorShape {
                actual: factor.shape(),
                expected,
            });
        }
        let substitutions = self
            .coordinates
            .iter()
            .enumerate()
            .map(|(row, coordinate)| {
                let terms = normal
                    .iter()
                    .enumerate()
                    .map(|(column, draw)| Ok(Expr::mul([factor.entry(row, column)?, draw.clone()])))
                    .collect::<Result<Vec<_>, SymbolicMatrixError>>()?;
                Ok((coordinate.clone(), Expr::add(terms)))
            })
            .collect::<Result<Vec<_>, SymbolicMatrixError>>()?;
        let result = substitute(self.integrand, &substitutions.into_iter().collect())?;
        Ok(result.with_conditions(
            self.conditions
                .iter()
                .chain(factor.domain_conditions())
                .chain(normal.iter().flat_map(|value| value.domain_conditions()))
                .cloned(),
        ))
    }
}

pub(super) fn gaussian_moment(axes: &[Expr], covariance: &[Expr], integrand: Expr) -> Expr {
    if axes.is_empty() || integrand.is_zero() {
        return integrand;
    }
    Expr::apply(
        EXPECTATION,
        [
            Expr::apply(AXES, axes.iter().cloned()),
            Expr::apply(COVARIANCE, covariance.iter().cloned()),
            integrand,
        ],
    )
}

pub(super) fn gaussian_axis(scope: &Expr, index: usize) -> Expr {
    Expr::apply(AXIS, [scope.clone(), Expr::integer(index)])
}

pub(super) fn fresh_axis_scope<'a>(
    grams: impl IntoIterator<Item = &'a SymbolicExprMatrix>,
) -> Expr {
    // The core substitutes structural expression nodes. A new scope keeps an
    // outer pullback from matching the bound coordinates of upstream integrals.
    let grams: Vec<_> = grams.into_iter().collect();
    let entries = grams
        .iter()
        .flat_map(|gram| gram.iter_stored().map(|(_, _, value)| value.clone()));
    let conditions = grams
        .iter()
        .flat_map(|gram| gram.domain_conditions().iter().cloned());
    let roots = Expr::apply(AXES, entries).with_conditions(conditions);
    let mut next = BigInt::from(0);
    roots.visit_unique(|node| {
        if let Some([scope, _]) = named_arguments(node, AXIS)
            && let Some(scope) = scope.as_rational().filter(|value| value.is_integer())
        {
            let scope = scope.to_integer();
            if scope >= next {
                next = scope + 1;
            }
        }
    });
    Expr::integer(next)
}

fn named_arguments<'a>(expression: &'a Expr, head: &str) -> Option<&'a [Expr]> {
    match expression.view() {
        ExprView::Function { function, args } if function.name() == head => Some(args),
        _ => None,
    }
}
