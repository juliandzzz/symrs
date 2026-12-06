//! Exact multi-parameter Pfaffian systems and exact rational path pullback.
//!
//! A [`MultiParameterDifferentialEquation`] stores one square coefficient
//! matrix `A_k(lambda, eps)` per flow parameter with the column-vector
//! convention `dI = sum_k A_k I dlambda_k`.  Compatibility requires
//! `d_i A_j - d_j A_i + A_j A_i - A_i A_j = 0`: differentiating
//! `dI = A I` gives `d(dI) = (dA - A∧A) I`, so `dA = A∧A` for a column
//! vector.  In components `A∧A = sum_{i<j} [A_i, A_j] dlambda_i∧dlambda_j`,
//! while `dA = sum_{i<j} (d_i A_j - d_j A_i) dlambda_i∧dlambda_j`, hence
//! `d_i A_j - d_j A_i = A_i A_j - A_j A_i` and the residual above vanishes.
//! The opposite sign belongs to the row-vector convention `dI = I A` and is
//! incompatible with the column transport of [`super::DifferentialEquationSystem`].
//!
//! A [`ParameterPath`] is a piecewise complex-rational curve.  Every
//! coordinate is an exact pair of real rational functions of the segment
//! coordinate `t`; [`MultiParameterDifferentialEquation::pullback_along_segment`]
//! substitutes that curve exactly into the Pfaffian system and applies the
//! chain rule.  No floating point enters the pullback.  Complex coordinates
//! are Gaussian rational functions, and a real coefficient `N/D` is evaluated
//! through the exact conjugate quotient
//! `(N_re + i N_im)/(D_re + i D_im) = ((N_re D_re + N_im D_im) +
//! i (N_im D_re - N_re D_im))/(D_re^2 + D_im^2)`.

mod gaussian;
mod path;
mod system;

pub use gaussian::ComplexRational;
pub use path::{ParameterPath, PathSegment};
pub use system::MultiParameterDifferentialEquation;

use rayon::prelude::*;

use super::FlowError;

/// Local path coordinate symbol.
const PATH_PARAMETER: &str = "t";

/// The canonical local path coordinate.
fn path_parameter() -> symrs_algebra::Symbol {
    symrs_algebra::Symbol::new(PATH_PARAMETER)
}

/// Runs `map` over `items` in order, in parallel when requested and worthwhile.
pub(super) fn parallel_map<T, U>(
    items: &[T],
    threads: usize,
    map: impl Fn(&T) -> Result<U, FlowError> + Sync + Send,
) -> Result<Vec<U>, FlowError>
where
    T: Sync,
    U: Send,
{
    if threads == 1 || items.len() < 2 {
        return items.iter().map(map).collect();
    }
    let map = &map;
    let run = || items.par_iter().map(map).collect::<Vec<_>>();
    let ordered = if threads > 1 {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|error| {
                FlowError::InvalidInput(format!("cannot build flow worker pool: {error}"))
            })?;
        pool.install(run)
    } else {
        run()
    };
    ordered.into_iter().collect()
}

#[cfg(test)]
mod tests {
    use num_bigint::BigInt;
    use num_rational::BigRational;
    use symrs_algebra::{RationalFunction, Symbol};

    use crate::flow::de_system::DifferentialEquationSystem;
    use crate::flow::series::{Complex64, LaurentSeries};
    use crate::flow::transport::{EvaluationOptions, ThresholdPrescription};
    use crate::ibp::{
        CacheReductionOptions, IbpReductionCache, IntegralFamily, IntegralId, SeedBounds,
    };

    use super::{ComplexRational, MultiParameterDifferentialEquation, ParameterPath, PathSegment};

    fn rational(numerator: i64, denominator: i64) -> RationalFunction {
        RationalFunction::from_rational(BigRational::new(
            BigInt::from(numerator),
            BigInt::from(denominator),
        ))
    }

    fn variable(symbol: &Symbol) -> RationalFunction {
        RationalFunction::variable(symbol.clone())
    }

    fn multiply(
        left: &[Vec<RationalFunction>],
        right: &[Vec<RationalFunction>],
    ) -> Vec<Vec<RationalFunction>> {
        let size = left.len();
        let mut product = vec![vec![RationalFunction::zero(); size]; size];
        for row in 0..size {
            for column in 0..size {
                let mut sum = RationalFunction::zero();
                for middle in 0..size {
                    sum = sum
                        .add(&left[row][middle].mul(&right[middle][column]).unwrap())
                        .unwrap();
                }
                product[row][column] = sum;
            }
        }
        product
    }

    #[test]
    fn noncommuting_pure_gauge_connection_is_flat() {
        // U = [[1, x], [y, 1]]; A_i = (d_i U) U^-1 is flat with dA = A∧A.
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let epsilon = Symbol::new("eps");
        let xv = variable(&x);
        let yv = variable(&y);
        let denominator = RationalFunction::one().sub(&xv.mul(&yv).unwrap()).unwrap();
        let inverse = RationalFunction::one().div(&denominator).unwrap();
        let zero = RationalFunction::zero();
        let a_x = vec![
            vec![inverse.mul(&yv).unwrap().neg(), inverse.clone()],
            vec![zero.clone(), zero.clone()],
        ];
        let a_y = vec![
            vec![zero.clone(), zero.clone()],
            vec![inverse.clone(), inverse.mul(&xv).unwrap().neg()],
        ];

        let system = MultiParameterDifferentialEquation::from_matrices(
            vec![x, y],
            epsilon,
            vec![a_x.clone(), a_y.clone()],
        )
        .expect("noncommuting Pfaffian data");
        system
            .verify_integrability()
            .expect("pure-gauge connection is flat in the column convention");
        assert_ne!(
            multiply(&a_x, &a_y),
            multiply(&a_y, &a_x),
            "the flat connection must actually be noncommuting"
        );
    }

    #[test]
    fn noncommuting_nonflat_connection_is_rejected() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let epsilon = Symbol::new("eps");
        let zero = RationalFunction::zero();
        let one = RationalFunction::one();
        let a_x = vec![
            vec![zero.clone(), one.clone()],
            vec![zero.clone(), zero.clone()],
        ];
        let a_y = vec![vec![zero.clone(), zero.clone()], vec![one, zero]];
        let system =
            MultiParameterDifferentialEquation::from_matrices(vec![x, y], epsilon, vec![a_x, a_y])
                .expect("nonflat Pfaffian data");
        assert!(system.verify_integrability().is_err());
    }

    #[test]
    fn complex_flat_scalar_connection_passes() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let epsilon = Symbol::new("eps");
        let xv = variable(&x);
        let yv = variable(&y);
        let zero = RationalFunction::zero();
        let real = vec![vec![vec![zero.clone()]], vec![vec![zero.clone()]]];
        let imaginary = vec![
            vec![vec![
                RationalFunction::one()
                    .div(&RationalFunction::one().add(&xv).unwrap())
                    .unwrap(),
            ]],
            vec![vec![
                rational(2, 1)
                    .div(&RationalFunction::one().add(&yv).unwrap())
                    .unwrap(),
            ]],
        ];
        let system = MultiParameterDifferentialEquation::from_complex_matrices(
            vec![x, y],
            epsilon,
            real,
            imaginary,
        )
        .expect("complex scalar connection");
        system
            .verify_integrability()
            .expect("scalar complex connection is flat");
    }

    #[test]
    fn pullback_of_real_path_matches_the_chain_rule() {
        let x = Symbol::new("x");
        let y = Symbol::new("y");
        let epsilon = Symbol::new("eps");
        let xv = variable(&x);
        let yv = variable(&y);
        let a_x = RationalFunction::one()
            .div(&RationalFunction::one().add(&xv).unwrap())
            .unwrap();
        let a_y = rational(2, 1)
            .div(&RationalFunction::one().add(&yv).unwrap())
            .unwrap();
        let system = MultiParameterDifferentialEquation::from_matrices(
            vec![x, y],
            epsilon,
            vec![vec![vec![a_x]], vec![vec![a_y]]],
        )
        .expect("flat scalar connection");
        let segment = PathSegment::linear(
            vec![Complex64::ZERO, Complex64::ZERO],
            vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)],
            ThresholdPrescription::Straight,
        )
        .expect("real linear segment");
        let pulled = system
            .pullback_along_segment(&segment)
            .expect("exact real pullback");
        assert_eq!(pulled.parameter(), Symbol::new("t"));
        assert!(pulled.imaginary_matrix().is_none());

        let t = RationalFunction::variable(Symbol::new("t"));
        let first = RationalFunction::one()
            .div(&RationalFunction::one().add(&t).unwrap())
            .unwrap();
        let second = rational(4, 1)
            .div(
                &RationalFunction::one()
                    .add(&rational(2, 1).mul(&t).unwrap())
                    .unwrap(),
            )
            .unwrap();
        assert_eq!(pulled.matrix(), &[vec![first.add(&second).unwrap()]]);
    }

    #[test]
    fn pullback_of_complex_segment_uses_exact_gaussian_quotient() {
        let x = Symbol::new("x");
        let epsilon = Symbol::new("eps");
        let xv = variable(&x);
        let system = MultiParameterDifferentialEquation::from_matrices(
            vec![x],
            epsilon,
            vec![vec![vec![RationalFunction::one().div(&xv).unwrap()]]],
        )
        .expect("single-parameter system");
        // x(t) = 1 + i t; 1/x = (1 - i t)/(1 + t^2).
        let segment = PathSegment::linear(
            vec![Complex64::new(1.0, 0.0)],
            vec![Complex64::new(1.0, 1.0)],
            ThresholdPrescription::Straight,
        )
        .expect("complex linear segment");
        let pulled = system
            .pullback_along_segment(&segment)
            .expect("exact complex pullback");
        let t = RationalFunction::variable(Symbol::new("t"));
        let denominator = RationalFunction::one().add(&t.mul(&t).unwrap()).unwrap();
        let expected_real = t.div(&denominator).unwrap();
        let expected_imaginary = RationalFunction::one().div(&denominator).unwrap();
        assert_eq!(pulled.matrix(), &[vec![expected_real]]);
        assert_eq!(
            pulled.imaginary_matrix(),
            Some(&[vec![expected_imaginary]][..])
        );
    }

    #[test]
    fn pullback_keeps_the_regulator_symbolic() {
        let x = Symbol::new("x");
        let epsilon = Symbol::new("eps");
        let xv = variable(&x);
        let entry = RationalFunction::variable(epsilon.clone())
            .div(&RationalFunction::one().add(&xv).unwrap())
            .unwrap();
        let system = MultiParameterDifferentialEquation::from_matrices(
            vec![x],
            epsilon.clone(),
            vec![vec![vec![entry]]],
        )
        .expect("regulator-dependent system");
        let segment = PathSegment::linear(
            vec![Complex64::ZERO],
            vec![Complex64::ONE],
            ThresholdPrescription::Straight,
        )
        .expect("real segment");
        let pulled = system
            .pullback_along_segment(&segment)
            .expect("exact pullback");
        let t = RationalFunction::variable(Symbol::new("t"));
        let expected = RationalFunction::variable(epsilon)
            .div(&RationalFunction::one().add(&t).unwrap())
            .unwrap();
        assert_eq!(pulled.matrix(), &[vec![expected]]);
        assert!(pulled.imaginary_matrix().is_none());
    }

    #[test]
    fn piecewise_path_samples_and_batches_in_order() {
        let path = ParameterPath::linear(
            &[
                vec![Complex64::ZERO, Complex64::ZERO],
                vec![Complex64::new(1.0, 0.0), Complex64::ZERO],
                vec![Complex64::new(1.0, 0.0), Complex64::new(1.0, 0.0)],
            ],
            &[
                ThresholdPrescription::Straight,
                ThresholdPrescription::Upper,
            ],
        )
        .expect("two-segment path");
        assert_eq!(
            path.evaluate(0.25).unwrap(),
            vec![Complex64::new(0.5, 0.0), Complex64::ZERO]
        );
        assert_eq!(
            path.evaluate(0.75).unwrap(),
            vec![Complex64::new(1.0, 0.0), Complex64::new(0.5, 0.0)]
        );
        let batch = path.evaluate_batch(&[0.25, 0.75], 2).unwrap();
        assert_eq!(batch[0], path.evaluate(0.25).unwrap());
        assert_eq!(batch[1], path.evaluate(0.75).unwrap());
    }

    #[test]
    fn segment_continuity_is_exact_not_f64_proximity() {
        let third =
            RationalFunction::from_rational(BigRational::new(BigInt::from(1), BigInt::from(3)));
        let constant = ComplexRational::new(third, RationalFunction::zero());
        let first = PathSegment::rational(vec![constant], ThresholdPrescription::Straight)
            .expect("constant rational segment");
        let second = PathSegment::linear(
            vec![Complex64::new(1.0 / 3.0, 0.0)],
            vec![Complex64::ONE],
            ThresholdPrescription::Straight,
        )
        .expect("dyadic linear segment");
        assert!(ParameterPath::new(vec![first, second], vec![0.0, 0.5, 1.0]).is_err());
    }

    #[test]
    fn zero_connection_transports_a_boundary_unchanged() {
        let x = Symbol::new("x");
        let epsilon = Symbol::new("eps");
        let system = MultiParameterDifferentialEquation::from_matrices(
            vec![x],
            epsilon,
            vec![vec![vec![RationalFunction::zero()]]],
        )
        .expect("zero system");
        let path = ParameterPath::linear(
            &[vec![Complex64::ZERO], vec![Complex64::new(1.0, 0.0)]],
            &[ThresholdPrescription::Straight],
        )
        .expect("single-segment path");
        let boundary = vec![LaurentSeries::new(0, vec![Complex64::ONE]).unwrap()];
        let options = EvaluationOptions {
            epsilon_order: 0,
            ..EvaluationOptions::default()
        };
        let (values, errors) = system
            .evaluate_path(&boundary, &path, options)
            .expect("zero transport");
        assert_eq!(values, boundary);
        assert!(errors.iter().all(|error| error.is_finite()));
    }

    #[test]
    fn multi_parameter_family_matches_single_parameter_extraction() {
        let rho = Symbol::new("rho");
        let epsilon = Symbol::new("eps");
        let family = IntegralFamily::massless_bubble(variable(&rho));
        let basis = [IntegralId::new(vec![1, 1])];
        let bounds = SeedBounds::new(2, 0);
        let multi = MultiParameterDifferentialEquation::from_family(
            &family,
            &basis,
            vec![rho.clone()],
            epsilon.clone(),
            bounds,
        )
        .expect("multi-parameter bubble flow");
        let single = DifferentialEquationSystem::from_family(&family, &basis, rho, epsilon, bounds)
            .expect("single-parameter bubble flow");
        assert_eq!(&multi.matrices()[0], single.matrix());
    }

    #[test]
    fn equal_mass_two_parameter_family_is_integrable() {
        let mass = Symbol::new("m2");
        let rho = Symbol::new("rho");
        let epsilon = Symbol::new("eps");
        let family = IntegralFamily::equal_mass_bubble(variable(&mass), variable(&rho).neg());
        let basis = [IntegralId::new(vec![1, 0]), IntegralId::new(vec![1, 1])];
        let system = MultiParameterDifferentialEquation::from_family(
            &family,
            &basis,
            vec![mass, rho],
            epsilon,
            SeedBounds::new(2, 1),
        )
        .expect("two-parameter equal-mass bubble flow");
        assert_eq!(system.dimension(), 2);
        system
            .verify_integrability()
            .expect("an IBP-derived multi-parameter system must be flat");
    }

    #[test]
    fn cached_two_parameter_flow_reuses_the_union_of_exact_reductions() {
        let mass = Symbol::new("m2");
        let rho = Symbol::new("rho");
        let epsilon = Symbol::new("eps");
        let family = IntegralFamily::equal_mass_bubble(variable(&mass), variable(&rho).neg());
        let parameters = vec![mass, rho];
        let basis = [IntegralId::new(vec![1, 0]), IntegralId::new(vec![1, 1])];
        let options = CacheReductionOptions {
            bounds: SeedBounds::new(2, 1),
            ..CacheReductionOptions::default()
        };
        let uncached = MultiParameterDifferentialEquation::from_family(
            &family,
            &basis,
            parameters.clone(),
            epsilon.clone(),
            options.bounds,
        )
        .unwrap();
        let cache = IbpReductionCache::new();
        let build = || {
            MultiParameterDifferentialEquation::from_family_cached(
                &family,
                &basis,
                parameters.clone(),
                epsilon.clone(),
                &cache,
                &options,
            )
            .unwrap()
        };
        let cold = build();
        let warm = build();
        assert_eq!(cold.matrices(), uncached.matrices());
        assert_eq!(warm.matrices(), uncached.matrices());
        assert_eq!(warm.basis(), uncached.basis());
        assert_eq!(uncached.cache_stats(), None);
        let cold = cold.cache_stats().unwrap();
        let warm = warm.cache_stats().unwrap();
        assert!(cold.laporta_targets > 0);
        assert!(warm.hits > cold.hits);
        assert_eq!(warm.hits, cold.hits + cold.misses);
        assert_eq!(warm.misses, 0);
        assert_eq!(warm.laporta_targets, 0);
    }
}
