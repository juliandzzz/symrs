use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, Signed, Zero};
use symrs_core::Expr;

use super::{WorkError, divide_by_positive, exp_rational, validate_beta};

/// One action in a driven overdamped harmonic trap of fixed stiffness.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HarmonicAction {
    /// Instantaneously translate the trap center by the signed displacement.
    Shift(BigRational),
    /// Hold the center fixed, retaining this fraction of the position offset.
    ///
    /// For an Ornstein–Uhlenbeck hold of duration `t` and drag `gamma`,
    /// retention is `exp(-stiffness*t/gamma)`. Zero denotes complete
    /// relaxation and one denotes no relaxation.
    Relax(BigRational),
}

/// Translations and equilibrium Langevin holds of a harmonic trap.
///
/// The potential is `stiffness * (x - center)^2 / 2`. The position starts in
/// Gibbs equilibrium and remains Gaussian. A hold of retention `r` maps the
/// offset `q` to `r*q` plus independent Gaussian noise of variance
/// `(1 - r^2)/(beta*stiffness)`. A shift does work but does not move the
/// particle; a hold exchanges heat but does no work.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HarmonicDrive {
    beta: BigRational,
    stiffness: BigRational,
    actions: Vec<HarmonicAction>,
}

/// Exact Gaussian work law; variance zero means a point mass at the mean.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GaussianWork {
    mean: BigRational,
    variance: BigRational,
}

impl HarmonicDrive {
    /// Constructs a protocol at positive inverse temperature and stiffness.
    ///
    /// # Errors
    /// Returns [`WorkError`] for nonpositive `beta` or `stiffness`, or
    /// a retention outside the closed unit interval.
    pub fn new(
        beta: BigRational,
        stiffness: BigRational,
        actions: Vec<HarmonicAction>,
    ) -> Result<Self, WorkError> {
        validate_beta(&beta)?;
        if !stiffness.is_positive() {
            return Err(WorkError::NonPositiveStiffness);
        }
        for (action, step) in actions.iter().enumerate() {
            if let HarmonicAction::Relax(r) = step
                && (r.is_negative() || r > &BigRational::one())
            {
                return Err(WorkError::InvalidRetention { action });
            }
        }
        Ok(Self {
            beta,
            stiffness,
            actions,
        })
    }

    /// Propagates first and second moments of position and accumulated work.
    #[must_use]
    pub fn forward(&self) -> GaussianWork {
        self.propagate(self.actions.iter(), false)
    }

    /// Restarts at the terminal equilibrium and propagates the reversed protocol.
    #[must_use]
    pub fn reverse(&self) -> GaussianWork {
        self.propagate(self.actions.iter().rev(), true)
    }

    /// Returns the free-energy change, zero by translation invariance of the
    /// equilibrium partition integral.
    #[must_use]
    pub fn free_energy_change(&self) -> BigRational {
        BigRational::zero()
    }

    /// Checks the Jarzynski identity in both directions using the Gaussian
    /// moment-generating exponents and the endpoint free-energy difference.
    #[must_use]
    pub fn verify_jarzynski(&self) -> bool {
        let t = -&self.beta;
        let expected = &t * self.free_energy_change();
        self.forward().mgf_exponent(&t) == expected && self.reverse().mgf_exponent(&t) == -expected
    }

    /// Checks `p_F(w) = exp(beta * (w - delta_F)) * p_R(-w)` by comparing
    /// Gaussian normalizers and the coefficients of their log-density kernels.
    /// For point masses, compares the reflected atom locations and weights.
    #[must_use]
    pub fn verify_crooks(&self) -> bool {
        let f = self.forward();
        let r = self.reverse();
        if f.variance != r.variance {
            return false;
        }
        let expected_constant = -&self.beta * self.free_energy_change();
        if let (Some([f0, f1, f2]), Some([r0, r1, r2])) = (f.log_kernel(), r.log_kernel()) {
            f0 - r0 == expected_constant && f1 + r1 == self.beta && f2 == r2
        } else {
            f.mean == -r.mean && &self.beta * &f.mean + expected_constant == BigRational::zero()
        }
    }

    fn propagate<'a>(
        &self,
        actions: impl Iterator<Item = &'a HarmonicAction>,
        reverse: bool,
    ) -> GaussianWork {
        let mut state = HarmonicMoments::default();
        let position_variance = (&self.stiffness * &self.beta).recip();
        for action in actions {
            match action {
                HarmonicAction::Shift(d) if reverse => {
                    state.shift(&-d, &self.stiffness, &position_variance);
                }
                HarmonicAction::Shift(d) => state.shift(d, &self.stiffness, &position_variance),
                HarmonicAction::Relax(r) => state.relax(r),
            }
        }
        GaussianWork {
            mean: state.mean_work,
            variance: state.variance_work,
        }
    }
}

impl GaussianWork {
    #[must_use]
    pub fn mean(&self) -> &BigRational {
        &self.mean
    }

    #[must_use]
    pub fn variance(&self) -> &BigRational {
        &self.variance
    }

    /// Returns `E[exp(t W)]` as an exact expression.
    #[must_use]
    pub fn moment_generating_function(&self, t: &BigRational) -> Expr {
        exp_rational(self.mgf_exponent(t))
    }

    /// Returns the probability density at `work`, or `None` for a point mass.
    #[must_use]
    pub fn density_at(&self, work: &BigRational) -> Option<Expr> {
        let [c0, c1, c2] = self.log_kernel()?;
        let exponential = exp_rational(c0 + work * (c1 + work * c2));
        let denominator = symrs::sqrt(
            Expr::from_normalized_rational(&self.variance * BigInt::from(2)) * symrs::pi(),
        );
        Some(divide_by_positive(exponential, denominator))
    }

    /// Returns the probability of the singleton `{work}` (zero in the continuous case).
    #[must_use]
    pub fn mass_at(&self, work: &BigRational) -> BigRational {
        if self.variance.is_zero() && self.mean == *work {
            BigRational::one()
        } else {
            BigRational::zero()
        }
    }

    fn mgf_exponent(&self, t: &BigRational) -> BigRational {
        t * &self.mean + (t * t * &self.variance) / BigInt::from(2)
    }

    fn log_kernel(&self) -> Option<[BigRational; 3]> {
        if self.variance.is_zero() {
            return None;
        }
        let c2 = -(&self.variance * BigInt::from(2)).recip();
        let c1 = &self.mean / &self.variance;
        let c0 = &c2 * &self.mean * &self.mean;
        Some([c0, c1, c2])
    }
}

#[derive(Default)]
struct HarmonicMoments {
    mean_offset: BigRational,
    mean_work: BigRational,
    variance_work: BigRational,
    covariance: BigRational,
}

impl HarmonicMoments {
    fn shift(&mut self, d: &BigRational, stiffness: &BigRational, position_var: &BigRational) {
        // The shift maps q to q - d and adds k*d*(d/2 - q) to the work.
        let kd = stiffness * d;
        self.mean_work += &kd * (d / BigInt::from(2) - &self.mean_offset);
        self.variance_work += &kd * (&kd * position_var - &self.covariance * BigInt::from(2));
        self.covariance -= &kd * position_var;
        self.mean_offset -= d;
    }

    fn relax(&mut self, r: &BigRational) {
        // The OU innovation leaves the position variance at its Gibbs value.
        self.mean_offset *= r;
        self.covariance *= r;
    }
}
