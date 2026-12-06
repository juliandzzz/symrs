//! Tree-level scattering and worldsheet periods in exact arithmetic.
//!
//! [`klt`] contracts ordered trees with field or untruncated sine momentum kernels.
//! [`chy`] evaluates the four- and five-point scattering equations in a fixed gauge.
//! [`form_factors`] expands the analytic disk and sphere gamma ratios without their
//! field-theory poles. [`mzv`] uses increasing summation indices (the **last**
//! index is at least two); its [`motivic`](mzv::motivic) alphabet is fixed through weight eight.
//! [`modular`] uses `q = exp(2πiτ)`, indexing Fourier monomials in twenty-fourths.
//!
//! ```
//! use symrs_string::amplitudes::{
//!     form_factors::{veneziano, virasoro_shapiro},
//!     mzv::{Mzv, motivic::{FAlphabet, phi}},
//! };
//! use num_rational::BigRational;
//!
//! assert_eq!(veneziano(8).single_valued(), virasoro_shapiro(8));
//! let period = Mzv::new(vec![3, 5])?.reduce()?;
//! let expected = FAlphabet::zeta_product(&[3, 5])?
//!     .scaled(&BigRational::from_integer((-10).into()));
//! assert_eq!(phi(&period)?.single_valued(), expected);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod chy;
pub mod form_factors;
pub mod klt;
pub mod modular;
pub mod mzv;

#[cfg(test)]
mod tests;
