use std::collections::BTreeSet;

use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::One;

use super::super::{Orbital, TensorEquation, TensorFactor, TensorInput, TensorTerm};
use super::{
    ContractionError, ContractionLimits, generate_c99_kernel, generate_rust_kernel,
    plan_contractions,
};
use Orbital::{Occupied as O, Virtual as V};
use TensorInput::{Fock, Kronecker, Singles};

#[cfg(unix)]
mod emission;

#[test]
fn preserves_distinct_bivariate_tradeoffs() {
    let equation = equation(
        &[O, V],
        term(
            &[V, O],
            &[(Fock, &[0, 2]), (Fock, &[2, 3]), (Fock, &[3, 1])],
        ),
    );
    let plans = plan_contractions(&equation, ContractionLimits::default()).unwrap();
    let best = |o, v| {
        plans[0]
            .iter()
            .min_by_key(|p| p.flops().evaluate(o, v))
            .unwrap()
            .flops()
            .terms()
    };
    assert_eq!(best(2, 7).get(&[2, 1]), Some(&4));
    assert_eq!(best(7, 2).get(&[1, 2]), Some(&4));
    assert_eq!(best(2, 7).get(&[1, 2]), None);
    assert_eq!(best(7, 2).get(&[2, 1]), None);
}

#[test]
fn balanced_ranking_combines_equal_degrees_before_comparison() {
    use super::OrbitalPolynomial;

    let cubic = OrbitalPolynomial::monomial([1, 2], 1);
    let quadratic =
        OrbitalPolynomial::monomial([2, 0], 2).add(&OrbitalPolynomial::monomial([1, 1], 1));
    assert!(cubic.evaluate(2, 2) < quadratic.evaluate(2, 2));
    assert_eq!(quadratic.balanced_coefficients(), [(2, 3)]);
    assert!(quadratic.balanced_coefficients() < cubic.balanced_coefficients());
}

#[test]
fn compares_with_all_ordered_trees_at_concrete_sizes() {
    let networks = [
        equation(
            &[O, V],
            term(
                &[V, O],
                &[(Fock, &[0, 2]), (Fock, &[2, 3]), (Fock, &[3, 1])],
            ),
        ),
        equation(
            &[O, V],
            term(
                &[V, O, V],
                &[
                    (Fock, &[0, 2]),
                    (Fock, &[2, 3]),
                    (Singles, &[2, 0]),
                    (Kronecker, &[2, 4]),
                    (Fock, &[3, 1]),
                ],
            ),
        ),
        equation(
            &[],
            term(
                &[O, V, V],
                &[(Fock, &[0, 0]), (Fock, &[2, 2]), (Kronecker, &[1, 2])],
            ),
        ),
        equation(&[O, V], term(&[], &[])),
    ];
    for equation in networks {
        let plans = plan_contractions(&equation, ContractionLimits::default()).unwrap();
        let term = &equation.terms[0];
        let factor_count = term.factors.len();
        let init = (0..factor_count).collect::<Vec<_>>();
        for o in 0..=4 {
            for v in 0..=4 {
                let context = Concrete {
                    output: &equation.output_spaces,
                    term,
                    dims: [o, v],
                };
                let output_size = context
                    .output
                    .iter()
                    .map(|&space| context.dimension(space))
                    .product::<usize>();
                let all = concrete_schedules(&context, &init);
                assert_eq!(all.len(), [1, 1, 2, 12, 120, 1680][factor_count]);
                let retained = plans[0]
                    .iter()
                    .map(|p| (p.flops().evaluate(o, v), p.scratch_at(o, v)))
                    .collect::<Vec<_>>();
                for schedule in &all {
                    let flops = BigUint::from(schedule.flops + 2 * output_size);
                    let peak = BigUint::from(schedule.peak);
                    assert!(retained.iter().any(|(f, p)| *f <= flops && *p <= peak));
                }
            }
        }
    }
}

#[test]
fn explicit_limits_allow_wide_terms_and_axes() {
    const LIMITS: ContractionLimits = ContractionLimits::unbounded()
        .with_max_axes(65)
        .with_max_factors(17);
    let axes = equation(&[O; 65], term(&[], &[(Fock, &[0, 64])]));
    let plans = plan_contractions(&axes, LIMITS).unwrap();
    assert!(
        matches!(plans[0][0].tree(), super::ContractionTree::Factor { kept, .. } if kept == &[0, 64])
    );
    let factors = equation(&[O], term(&[], &[(Fock, &[0, 0][..]); 17]));
    assert_eq!(
        plan_contractions(&factors, LIMITS.with_max_candidates(1)),
        Err(ContractionError::SearchLimit { limit: 1 }),
    );
    let unaddressable = equation(
        &[O],
        term(&[], &[(Fock, &[0, 0][..]); usize::BITS as usize - 1]),
    );
    assert!(matches!(
        plan_contractions(&unaddressable, ContractionLimits::default()),
        Err(ContractionError::SubsetOverflow { .. })
    ));
    let overflow = equation(
        &[O],
        term(&[], &[(Fock, &[0, 0][..]); usize::BITS as usize]),
    );
    assert!(matches!(
        plan_contractions(&overflow, ContractionLimits::default()),
        Err(ContractionError::SubsetOverflow { .. })
    ));
}

#[test]
fn mutable_metadata_and_explicit_limits_fail_closed() {
    let limits = ContractionLimits::default();
    let bad = [
        equation(&[V], term(&[], &[(Kronecker, &[0])])),
        equation(&[V], term(&[], &[(Fock, &[0, 1])])),
        equation(&[O, V], term(&[], &[(Singles, &[0, 1])])),
        equation(&[V], term(&[O], &[])),
        equation(
            &[],
            TensorTerm {
                coefficient: BigRational::new_raw(0.into(), 0.into()),
                ..term(&[], &[])
            },
        ),
    ];
    for equation in bad {
        let error = plan_contractions(&equation, limits).unwrap_err();
        assert_eq!(
            generate_c99_kernel(&equation, "test", limits),
            Err(error.clone())
        );
        assert_eq!(generate_rust_kernel(&equation, "test", limits), Err(error));
    }
    let wide = equation(&[], term(&[O], &[(Kronecker, &[0, 0]), (Fock, &[0, 0])]));
    assert!(matches!(
        plan_contractions(&wide, limits.with_max_factors(1)),
        Err(ContractionError::FactorLimit { .. })
    ));
    assert!(matches!(
        plan_contractions(&wide, limits.with_max_axes(0)),
        Err(ContractionError::AxisLimit { .. })
    ));
    assert!(matches!(
        plan_contractions(&wide, limits.with_max_candidates(1)),
        Err(ContractionError::SearchLimit { .. })
    ));
    assert_eq!(
        generate_rust_kernel(&wide, "malicious()", limits),
        Err(ContractionError::KernelName)
    );
}

#[test]
fn emission_rejects_inexact_integer_conversion_but_keeps_symbolic_cost() {
    let limits = ContractionLimits::default();
    let mut scalar = equation(&[], term(&[], &[]));
    scalar.terms[0].coefficient = BigRational::new(BigInt::from(-(1i64 << 53)), 3.into());
    let c = generate_c99_kernel(&scalar, "scalar", limits).unwrap();
    assert!(c.contains("(double) (-9007199254740992LL) / (double) (3LL)"));
    let rust = generate_rust_kernel(&scalar, "scalar", limits).unwrap();
    assert!(rust.contains("(-9007199254740992.0_f64) / (3.0_f64)"));
    scalar.terms[0].coefficient = BigRational::new(1.into(), BigInt::from((1u64 << 53) + 1));
    assert!(plan_contractions(&scalar, limits).is_ok());
    assert_eq!(
        generate_c99_kernel(&scalar, "scalar", limits),
        Err(ContractionError::CoefficientRange { term: 0 })
    );
    assert_eq!(
        generate_rust_kernel(&scalar, "scalar", limits),
        Err(ContractionError::CoefficientRange { term: 0 })
    );
}

fn term(dummy: &[Orbital], factors: &[(TensorInput, &[usize])]) -> TensorTerm {
    TensorTerm {
        coefficient: BigRational::one(),
        dummy_spaces: dummy.to_vec(),
        factors: factors
            .iter()
            .map(|&(tensor, axes)| TensorFactor {
                tensor,
                axes: axes.to_vec(),
            })
            .collect(),
    }
}

fn equation(output: &[Orbital], term: TensorTerm) -> TensorEquation {
    TensorEquation {
        output_spaces: output.to_vec(),
        terms: vec![term],
    }
}

struct Concrete<'a> {
    output: &'a [Orbital],
    term: &'a TensorTerm,
    dims: [usize; 2],
}

impl Concrete<'_> {
    fn dimension(&self, orbital: Orbital) -> usize {
        self.dims[usize::from(orbital == V)]
    }

    fn size(&self, axes: &BTreeSet<usize>) -> usize {
        axes.iter()
            .map(|&axis| {
                let space = self
                    .output
                    .get(axis)
                    .copied()
                    .unwrap_or_else(|| self.term.dummy_spaces[axis - self.output.len()]);
                self.dimension(space)
            })
            .product()
    }
}

#[derive(Default)]
struct Schedule {
    open: BTreeSet<usize>,
    flops: usize,
    live: usize,
    peak: usize,
}

fn concrete_schedules(context: &Concrete<'_>, indices: &[usize]) -> Vec<Schedule> {
    let all: BTreeSet<_> = indices
        .iter()
        .flat_map(|&f| context.term.factors[f].axes.iter().copied())
        .collect();
    let outside: BTreeSet<_> = context
        .term
        .factors
        .iter()
        .enumerate()
        .filter(|(index, _)| !indices.contains(index))
        .flat_map(|(_, f)| f.axes.iter().copied())
        .collect();
    let open = all
        .iter()
        .copied()
        .filter(|axis| *axis < context.output.len() || outside.contains(axis))
        .collect::<BTreeSet<_>>();
    if indices.len() <= 1 {
        if open == all {
            return vec![Schedule {
                open,
                ..Schedule::default()
            }];
        }
        let size = context.size(&open);
        return vec![Schedule {
            open,
            flops: context.size(&all),
            live: size,
            peak: size,
        }];
    }
    let live = context.size(&open);
    let mut schedules = Vec::new();
    for subset in 1..(1 << indices.len()) - 1 {
        let (left, right): (Vec<_>, Vec<_>) = indices
            .iter()
            .enumerate()
            .partition(|(bit, _)| subset & (1 << bit) != 0);
        let left = left.into_iter().map(|(_, x)| *x).collect::<Vec<_>>();
        let right = right.into_iter().map(|(_, x)| *x).collect::<Vec<_>>();
        let left = concrete_schedules(context, &left);
        let right = concrete_schedules(context, &right);
        for a in &left {
            for b in &right {
                let operand_axes = a.open.union(&b.open).copied().collect::<BTreeSet<_>>();
                let iterations = context.size(&operand_axes);
                let local_flops = if operand_axes == open {
                    iterations
                } else {
                    2 * iterations
                };
                schedules.push(Schedule {
                    open: open.clone(),
                    flops: a.flops + b.flops + local_flops,
                    live,
                    peak: a.peak.max(a.live + b.peak).max(a.live + b.live + live),
                });
            }
        }
    }
    schedules
}
