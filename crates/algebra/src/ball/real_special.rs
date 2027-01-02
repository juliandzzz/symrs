//! Real branches certified by the complex special-function kernels.

use num_rational::BigRational;
use num_traits::{One, Signed, Zero};

use crate::ball::{ComplexBall, Error, RealBall, Result};

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::RealBall {}
}

/// Certified real branches of special functions evaluated via complex rectangles.
pub trait RealBallSpecialFunctions: sealed::Sealed + Clone + Into<ComplexBall> {
    /// Encloses the real error function.
    fn erf(&self) -> Result<RealBall> {
        self.clone().into().erf()?.into_real()
    }

    /// Encloses the real complementary error function.
    fn erfc(&self) -> Result<RealBall> {
        self.clone().into().erfc()?.into_real()
    }

    /// Encloses the real imaginary error function.
    fn erfi(&self) -> Result<RealBall> {
        self.clone().into().erfi()?.into_real()
    }

    /// Real generalized hypergeometric series in its certified convergence region.
    fn hypergeometric_pfq(&self, upper: &[RealBall], lower: &[RealBall]) -> Result<RealBall> {
        let lift = |xs: &[RealBall]| {
            xs.iter()
                .cloned()
                .map(ComplexBall::from_real)
                .collect::<Vec<_>>()
        };
        self.clone()
            .into()
            .hypergeometric_pfq(&lift(upper), &lift(lower))?
            .into_real()
    }

    /// Real Liₙ(x) for integer n and x ≤ 1. At x = 1, n must exceed one.
    fn polylog(&self, order: i32) -> Result<RealBall> {
        let z: ComplexBall = self.clone().into();
        let x = z.real();
        let upper = x.upper();
        if upper > BigRational::one() || (upper.is_one() && order <= 1) {
            return Err(Error::Domain("outside the real polylogarithm branch"));
        }
        // Li₀(x) has the sign of x, so Liₙ′(x) = Liₙ₋₁(x)/x is positive
        // inductively for n ≥ 1. Endpoints also cover boxes meeting x = 1.
        if order > 0 && !x.radius().is_zero() {
            let endpoint = |t| RealBall::from_rational(&t, x.precision()).polylog(order);
            return Ok(endpoint(x.lower())?.hull(&endpoint(upper)?));
        }
        z.polylog(order)?.into_real()
    }

    /// Encloses Γ(x) on intervals avoiding every nonpositive integer.
    fn gamma(&self) -> Result<RealBall> {
        self.clone().into().gamma()?.into_real()
    }

    /// Encloses the real branch of log Γ(x) on strictly positive intervals.
    fn ln_gamma(&self) -> Result<RealBall> {
        let z: ComplexBall = self.clone().into();
        if !z.real().is_strictly_positive() {
            return Err(Error::Domain("log gamma requires a positive interval"));
        }
        z.ln_gamma()?.into_real()
    }

    /// Complete elliptic integral K(m) for real parameters m < 1.
    fn elliptic_k(&self) -> Result<RealBall> {
        self.clone().into().elliptic_k()?.into_real()
    }

    /// Complete elliptic integral E(m) for real parameters m ≤ 1.
    fn elliptic_e(&self) -> Result<RealBall> {
        self.clone().into().elliptic_e()?.into_real()
    }

    /// Encloses J_ν(x) on the real axis. Negative x requires integer ν.
    /// For noninteger ν, zero is supported only at x = 0 with ν > 0.
    fn bessel_j(&self, order: &RealBall) -> Result<RealBall> {
        let z: ComplexBall = self.clone().into();
        if z.real().lower().is_negative() && order.exact_integer().is_none() {
            return Err(Error::Domain(
                "negative Bessel argument requires integer order",
            ));
        }
        z.bessel_j(&ComplexBall::from_real(order.clone()))?
            .into_real()
    }
}

impl RealBallSpecialFunctions for RealBall {}
