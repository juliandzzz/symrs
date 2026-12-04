use std::collections::BTreeSet;

use super::{FundamentalSolution, GreenError, GreenLimits, SpacetimeCoordinates, difference, sym};
use crate::{Expr, Symbol};
use num_rational::BigRational;

/// Exact zero-initial-data Duhamel convolution, not an evaluated quadrature.
///
/// For `t > 0`, pair the entire kernel (including any shell) at `(radius, lag)`
/// against `forcing` in `dξ ds`, over `ξ ∈ ℝᵈ` and `0 <= s <= t`. The named
/// source coordinates are bound; the field coordinates and `t` are free.
/// For a shell this denotes retarded distributional convolution, not a
/// pointwise function or a choice of half-weight for endpoint deltas.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct DuhamelConvolution {
    pub kernel: FundamentalSolution,
    pub radius: Expr,
    pub lag: Expr,
    pub forcing: Expr,
    pub source_space: Vec<Symbol>,
    pub source_time: Symbol,
    /// The upper time limit `t`; the lower limit is zero.
    pub field_time: Symbol,
}

impl DuhamelConvolution {
    /// Binds a forcing expression in source coordinates for retarded convolution.
    /// Distributional convolution requires the usual regularity and growth of the forcing;
    /// no convergence or regularity of an arbitrary forcing expression is certified.
    ///
    /// # Errors
    /// Returns an error for elliptic kernels, mismatched dimensions, captured or
    /// repeated coordinates, invalid limits, or failed exact operations.
    pub fn new(
        kernel: &FundamentalSolution,
        field_space: &[Symbol],
        source_space: &[Symbol],
        source_time: Symbol,
        forcing: Expr,
        limits: GreenLimits,
    ) -> Result<DuhamelConvolution, GreenError> {
        limits.validate()?;
        limits.dimension(kernel.dimension())?;
        let SpacetimeCoordinates::RadialTime { radius, time } = kernel.coordinates() else {
            return Err(GreenError::NotRetarded);
        };
        if field_space.len() != kernel.dimension() as usize
            || source_space.len() != field_space.len()
        {
            return Err(GreenError::InvalidCoordinates);
        }
        limits.expressions([&forcing])?;
        let mut occupied = BTreeSet::from([radius, time]);
        let names = || field_space.iter().chain(source_space).chain([&source_time]);
        if names().any(|name| !occupied.insert(name))
            || kernel
                .operator()
                .parameter_expressions()
                .any(|p| names().any(|name| p.contains_symbol(name)))
            || field_space
                .iter()
                .chain([radius, time])
                .any(|name| forcing.contains_symbol(name))
        {
            return Err(GreenError::InvalidCoordinates);
        }
        let squares = field_space
            .iter()
            .zip(source_space)
            .map(|(x, xi)| Expr::pow(difference(sym(x), sym(xi)), 2));
        let radius = Expr::pow_rational(
            Expr::add(squares.collect::<Result<Vec<_>, _>>()?),
            BigRational::new(1.into(), 2.into()),
        )?;
        let lag = difference(sym(time), sym(&source_time));
        limits.expressions(
            [&radius, &lag, &forcing]
                .into_iter()
                .chain(kernel.regular_part().map(|(_, body)| body))
                .chain(kernel.shell()),
        )?;
        Ok(Self {
            kernel: kernel.clone(),
            radius,
            lag,
            forcing,
            source_space: source_space.to_vec(),
            source_time,
            field_time: time.clone(),
        })
    }
}
