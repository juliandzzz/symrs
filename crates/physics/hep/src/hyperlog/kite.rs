//! Four-dimensional Euclidean kite periods with both masses adjacent at an internal vertex.

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_core::{Expr, Symbol};
use thiserror::Error;

use super::integrate::{IntegrationError, IntegrationOptions, integrate_zero_to_infinity};

#[derive(Debug, Error)]
#[non_exhaustive]
pub enum KiteError {
    #[error("kite requires positive Euclidean momentum squared and nonnegative masses squared")]
    InvalidKinematics,
    #[error(transparent)]
    Integration(#[from] IntegrationError),
}

/// The finite scalar kite with unit propagator powers and measure
/// `d⁴k/π² d⁴l/π²`, at Euclidean momentum squared `rho`.
///
/// The only potentially massive lines are `x1,x2` in the edge order of
/// [`crate::FeynmanGraph::massive_kite`]: their dual propagators are
/// `k²+m1²` and `l²+m2²`. The others are `(l−p)²`, `(k−p)²`, `(k−l)²`.
/// Gaussian Schwinger integration gives `U = det M` for
/// `M = [[x1+x4+x5, -x5], [-x5, x2+x3+x5]]`. With `j = (x4,x3)`,
/// `F = U (x1 m1² + x2 m2²) + rho ((x3+x4) U − jᵀ adj(M) j)`.
/// The common Schwinger scale integration therefore produces `1/(U F)`
/// in the projective gauge `x5=1`, with no extra normalization factor.
///
/// In the massless case each radial ordering contributes the moment
/// `∫₀¹ log(t) log(1−t) dt/t = Σₙ n⁻³ = ζ(3)`, giving `6 ζ(3)/rho`. With masses,
/// in six radial orderings produces one-dimensional logarithmic integrals
/// evaluated here by exact linear-pole hyperlogarithm integration.
pub fn kite_period(
    rho: &BigRational,
    masses_squared: [&BigRational; 2],
) -> Result<Expr, KiteError> {
    let [first, second] = masses_squared;
    if !rho.is_positive() || first.is_negative() || second.is_negative() {
        return Err(KiteError::InvalidKinematics);
    }
    if first.is_zero() && second.is_zero() {
        return Ok(Expr::mul([
            exact(BigRational::from_integer(6.into()) / rho),
            Expr::apply("Zeta", [Expr::integer(3)]),
        ]));
    }
    let [a, b] = [first / rho, second / rho];
    let angular = Expr::add([ordered_radial(&a, &b)?, ordered_radial(&b, &a)?]);
    Ok(Expr::mul([exact(rho.recip()), angular]))
}

fn ordered_radial(a: &BigRational, b: &BigRational) -> Result<Expr, IntegrationError> {
    // The Gegenbauer coefficient product is t=min(x,y,1)/max(x,y,1);
    // angular orthogonality leaves ∑ t^n/(n+1) = −log(1−t)/t.
    // On x<y the three ranges set t=x, t=x/y and t=1/y respectively.
    let zero = BigRational::zero();
    let one = BigRational::one();
    let a_const = exact(a.clone());
    let b_const = exact(b.clone());
    let plus_a = exact(&one + a);
    let plus_b = exact(&one + b);
    let low = integrate_interval(&zero, &one, |t| {
        quotient(
            log_ratio(plus_b.clone(), Expr::add([t.clone(), b_const.clone()])),
            Expr::add([t.clone(), a_const.clone()]),
        )
    })?;
    let high = integrate_interval(&zero, &one, |t| {
        quotient(
            log_ratio(
                Expr::add([Expr::integer(1), Expr::mul([a_const.clone(), t.clone()])]),
                Expr::mul([plus_a.clone(), t.clone()]),
            ),
            Expr::mul([
                t.clone(),
                Expr::add([Expr::integer(1), Expr::mul([b_const.clone(), t.clone()])]),
            ]),
        )
    })?;
    let middle = middle_radial(a, b)?;
    Ok(Expr::add([low, middle, high]))
}

fn middle_radial(a: &BigRational, b: &BigRational) -> Result<Expr, IntegrationError> {
    let zero = BigRational::zero();
    let one = BigRational::one();
    let plus_a = exact(&one + a);
    let plus_b = exact(&one + b);
    if a.is_zero() {
        return integrate_interval(&zero, &one, |t| {
            quotient(
                log_ratio(
                    Expr::add([Expr::integer(1), Expr::mul([exact(b.clone()), t.clone()])]),
                    Expr::mul([plus_b, t.clone()]),
                ),
                t.clone(),
            )
        });
    }
    let main = integrate_interval(&zero, &one, |t| {
        quotient(
            log_ratio(plus_a.clone(), Expr::add([t.clone(), exact(a.clone())])),
            t.clone(),
        )
    })?;
    if b.is_zero() {
        return Ok(main);
    }
    let root = a / b;
    let correction = |t: &Expr| {
        let product = Expr::mul([
            Expr::add([t.clone(), exact(a.clone())]),
            Expr::add([Expr::integer(1), Expr::mul([exact(b.clone()), t.clone()])]),
        ]);
        quotient(
            log_ratio(
                Expr::mul([plus_a.clone(), plus_b.clone(), t.clone()]),
                product,
            ),
            Expr::add([
                exact(root.clone()),
                Expr::mul([Expr::integer(-1), t.clone()]),
            ]),
        )
    };
    let correction = if root > one {
        integrate_interval(&zero, &one, correction)?
    } else {
        // The log vanishes at t=a/b. Using that point as the tangential
        // basepoint removes the apparent pole without choosing a branch cut.
        let lower = integrate_interval(&root, &zero, correction)?;
        if root == one {
            lower
        } else {
            Expr::add([lower, integrate_interval(&root, &one, correction)?])
        }
    };
    Ok(Expr::add([main, correction]))
}

fn integrate_interval(
    start: &BigRational,
    end: &BigRational,
    kernel: impl FnOnce(&Expr) -> Expr,
) -> Result<Expr, IntegrationError> {
    let name = Symbol::new("symrs::hep::kite::radial");
    let x = Expr::symbol(name.name());
    let projective = Expr::add([Expr::integer(1), x.clone()]);
    let t = quotient(
        Expr::add([exact(start.clone()), Expr::mul([exact(end.clone()), x])]),
        projective.clone(),
    );
    let one_minus_t = Expr::add([Expr::integer(1), Expr::mul([Expr::integer(-1), t.clone()])]);
    let integrand = Expr::mul([
        exact((end - start).abs()),
        Expr::pow(projective, -2).expect("nonzero projective denominator"),
        Expr::integer(-1),
        Expr::apply("Log", [one_minus_t]),
        kernel(&t),
    ]);
    integrate_zero_to_infinity(&integrand, &name, &IntegrationOptions::default())
}

fn log_ratio(numerator: Expr, denominator: Expr) -> Expr {
    Expr::apply("Log", [quotient(numerator, denominator)])
}

fn quotient(numerator: Expr, denominator: Expr) -> Expr {
    Expr::mul([
        numerator,
        Expr::pow(denominator, -1).expect("nonzero radial denominator"),
    ])
}

fn exact(value: BigRational) -> Expr {
    Expr::from_normalized_rational(value)
}
