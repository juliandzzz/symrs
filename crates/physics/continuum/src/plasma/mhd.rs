//! Friedrichs wave-normal dispersion of homogeneous ideal MHD.

use symrs_core::{Expr, ExprError};

use super::{square, square_root};

/// Ideal-MHD dispersion in the fluid rest frame, without entropy/contact modes.
///
/// The variables are `k_parallel` and `k_perpendicular` relative to the background
/// magnetic field, and the nonnegative squared sound and Alfvén speeds.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FriedrichsDispersion {
    alfven_squared: Expr,
    magnetosonic_sum: Expr,
    magnetosonic_product: Expr,
    magnetosonic_discriminant: Expr,
}

/// The three distinct wave families represented by their squared angular frequencies.
///
/// Coincident values are retained (for example at parallel incidence), as are zero
/// values of the wave families at perpendicular incidence. Nonzero frequencies have
/// both signs in the fluid rest frame.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct MhdBranches {
    /// Shear Alfvén wave.
    pub alfven_squared: Expr,
    /// Fast magnetosonic wave.
    pub fast_squared: Expr,
    /// Slow magnetosonic wave.
    pub slow_squared: Expr,
}

impl FriedrichsDispersion {
    /// Builds the dispersion for a real wave vector and real nonnegative squared speeds.
    ///
    /// The formula does not divide by `|k|` or by a speed, so it includes zero wave
    /// vector, parallel and perpendicular incidence, and vanishing speeds.
    #[must_use]
    pub fn new(
        k_parallel: &Expr,
        k_perpendicular: &Expr,
        sound_speed_squared: &Expr,
        alfven_speed_squared: &Expr,
    ) -> Self {
        let parallel_squared = square(k_parallel);
        let perpendicular_squared = square(k_perpendicular);
        let k_squared = &parallel_squared + &perpendicular_squared;
        let alfven_squared = alfven_speed_squared * &parallel_squared;
        let sound_term = sound_speed_squared * &k_squared;
        Self {
            magnetosonic_sum: &k_squared * (alfven_speed_squared + sound_speed_squared),
            magnetosonic_product: &sound_term * &alfven_squared,
            magnetosonic_discriminant: square(
                &(&k_squared * (alfven_speed_squared - sound_speed_squared)),
            ) + 4
                * sound_term
                * alfven_speed_squared
                * perpendicular_squared,
            alfven_squared,
        }
    }

    /// Returns the monic Friedrichs polynomial in `u = ω²`:
    /// `(u - v_A² k_parallel²) (u² - |k|² (c_s² + v_A²) u + c_s² v_A² |k|² k_parallel²)`.
    #[must_use]
    pub fn polynomial(&self, omega_squared: &Expr) -> Expr {
        (omega_squared - &self.alfven_squared)
            * (square(omega_squared) - &self.magnetosonic_sum * omega_squared
                + &self.magnetosonic_product)
    }

    /// Returns the exact shear Alfvén, fast, and slow squared frequencies.
    ///
    /// # Errors
    /// Returns an [`ExprError`] if the square root cannot be constructed (e.g. an exactly
    /// negative discriminant from nonphysical inputs). With the stated real inputs its
    /// radicand is `|k|⁴ (v_A² - c_s²)² + 4 |k|² k_perpendicular² c_s² v_A² >= 0`.
    pub fn branches(&self) -> Result<MhdBranches, ExprError> {
        let discriminant_root = square_root(self.magnetosonic_discriminant.clone())?;
        let half = crate::symbolic::ratio(1, 2);
        Ok(MhdBranches {
            alfven_squared: self.alfven_squared.clone(),
            fast_squared: &half * (&self.magnetosonic_sum + &discriminant_root),
            slow_squared: half * (&self.magnetosonic_sum - &discriminant_root),
        })
    }
}
