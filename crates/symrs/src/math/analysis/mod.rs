pub mod calculus;
pub mod complex;
pub mod distributions;
pub mod fourier_series;
pub mod integral_transforms;
pub mod laurent;
pub mod limits;
pub mod multivariate_series;
pub mod radii_poly;
pub mod residue;
pub mod series;
pub mod taylor_series_extensions;
pub mod transseries;
pub mod vector_calculus;

#[cfg(test)]
mod tests {
    use super::{
        laurent::*,
        limits::*,
        multivariate_series::{MultivariateTaylorError, multivariate_taylor},
        series::*,
        taylor_series_extensions::*,
    };
    use crate::{CancellationToken, Cancelled, Expr, Symbol, with_cancellation};

    #[test]
    fn cancelled_expansions_report_the_interrupt_before_allocating() {
        let token = CancellationToken::new();
        let variable = Symbol::new("x");
        let x = Expr::from(&variable);
        token.cancel();
        with_cancellation(&token, || {
            let reason = Cancelled::requested();
            assert_eq!(
                taylor_series(&x, &variable, usize::MAX),
                Err(SeriesError::Cancelled(reason))
            );
            assert_eq!(
                rational_taylor_series_at_point(&x, &variable, &Default::default(), 0),
                Err(RationalTaylorSeriesAtPointError::Cancelled(reason))
            );
            assert_eq!(
                multivariate_taylor(&x, &[(variable.clone(), Expr::integer(0))], 5),
                Err(MultivariateTaylorError::Cancelled(reason))
            );
            assert_eq!(
                laurent_series(&x, &variable, 1),
                Err(LaurentError::Cancelled(reason))
            );
            assert_eq!(
                limit(
                    &x,
                    &variable,
                    LimitDirection::Both,
                    LimitLimits::unbounded()
                ),
                Err(LimitError::Cancelled(reason))
            );
            assert_eq!(
                limit_at(
                    &x,
                    &variable,
                    LimitTarget::PositiveInfinity,
                    LimitLimits::default()
                ),
                Err(LimitError::Cancelled(reason))
            );
        });
        assert!(taylor_series(&x, &variable, 1).is_ok());
    }
}
