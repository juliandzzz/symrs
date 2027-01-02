use super::*;

#[test]
fn product_of_two_two_forms_has_the_exact_wick_signs() -> Result<(), GammaError> {
    let algebra = GammaAlgebra::new(GammaSignature::lorentzian(10)?);
    let [a, b, c, d] = ["a", "b", "c", "d"].map(Index::contravariant);
    let result = algebra.product(&[a.clone(), b.clone()], &[c.clone(), d.clone()])?;
    let terms = [
        term(1, &[&a, &b, &c, &d], &[]),
        term(-1, &[&b, &d], &[(&a, &c)]),
        term(1, &[&b, &c], &[(&a, &d)]),
        term(1, &[&a, &d], &[(&b, &c)]),
        term(-1, &[&a, &c], &[(&b, &d)]),
        term(1, &[], &[(&a, &d), (&b, &c)]),
        term(-1, &[], &[(&a, &c), (&b, &d)]),
    ];
    assert_eq!(result.terms, Terms::from(terms));
    let rational = BigRational::new(1.into(), 3.into());
    let scaled = result.clone().scaled(rational.clone())?;
    assert_eq!(
        scaled
            .to_tensor_sum(&TensorMetric::new("g"), "Gamma")?
            .terms()
            .len(),
        7
    );
    for (coefficient, monomial) in scaled.terms() {
        assert_eq!(*coefficient, &result.terms[monomial] * &rational);
    }
    let zero = result
        .scaled(BigRational::zero())?
        .to_tensor_sum(&TensorMetric::new("g"), "Gamma")?;
    assert!(zero.is_zero());
    assert_eq!(zero.free_indices(), &[a, b, c, d]);
    Ok(())
}

#[test]
fn products_match_independent_orthonormal_clifford_reduction() -> Result<(), GammaError> {
    for dimension in 1..=5 {
        for negatives in [0, 1, dimension] {
            let algebra = GammaAlgebra::new(GammaSignature::new(dimension - negatives, negatives)?);
            for left in 0..1 << dimension {
                for right in 0..1 << dimension {
                    let a = basis_indices('a', left, dimension);
                    let b = basis_indices('b', right, dimension);
                    let result = algebra.product(&a, &b)?;
                    let (mask, mut sign) = concrete_product(left, right, negatives);
                    for index in a.iter().chain(&b) {
                        sign *= raising_sign(index, negatives);
                    }
                    assert_eq!(
                        evaluate(&result, negatives),
                        BTreeMap::from([(mask, integer(sign))]),
                        "D={dimension}, q={negatives}, left={left:b}, right={right:b}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn gamma_chains_contract_dummy_paths_loops_and_self_traces() -> Result<(), GammaError> {
    let algebra = GammaAlgebra::new(GammaSignature::lorentzian(11)?);
    let [a, b, c, d, x, y] = ["a", "b", "c", "d", "x", "y"].map(Index::contravariant);
    let [a_lower, b_lower, c_lower, x_lower, y_lower] =
        ["a", "b", "c", "x", "y"].map(Index::covariant);
    let sandwich = algebra.contract(
        &[
            std::slice::from_ref(&a),
            &[b.clone(), c.clone()],
            std::slice::from_ref(&a_lower),
        ],
        &[],
    )?;
    assert_eq!(sandwich.terms, Terms::from([term(7, &[&b, &c], &[])]));
    let sandwich_two = algebra.contract(
        &[
            &[a.clone(), b.clone()],
            &[c.clone(), d.clone()],
            &[a_lower.clone(), b_lower.clone()],
        ],
        &[],
    )?;
    assert_eq!(sandwich_two.terms, Terms::from([term(-38, &[&c, &d], &[])]));
    let raised = algebra.contract(&[std::slice::from_ref(&a_lower)], &[[a.clone(), b.clone()]])?;
    assert_eq!(raised.terms, Terms::from([term(1, &[&b], &[])]));
    let bridged = algebra.contract(
        &[],
        &[[a.clone(), b.clone()], [b_lower.clone(), c_lower.clone()]],
    )?;
    assert_eq!(
        bridged.terms,
        Terms::from([term(1, &[], &[(&a, &c_lower)])])
    );
    let loops = algebra.contract(
        &[],
        &[
            [a.clone(), b.clone()],
            [a_lower.clone(), b_lower.clone()],
            [x, x_lower],
            [y_lower, y],
        ],
    )?;
    assert_eq!(loops.terms, Terms::from([term(11 * 11 * 11, &[], &[])]));
    let vanishing =
        algebra.contract(&[&[a.clone(), b.clone(), c.clone()]], &[[a_lower, b_lower]])?;
    assert!(vanishing.is_zero());
    assert_eq!(
        vanishing
            .to_tensor_sum(&TensorMetric::new("g"), "Gamma")?
            .free_indices(),
        &[c]
    );
    Ok(())
}

#[test]
fn analytic_sandwich_matches_explicit_basis_sums() -> Result<(), GammaError> {
    for dimension in 1..=7 {
        for negatives in [0, 1, dimension] {
            let algebra = GammaAlgebra::new(GammaSignature::new(dimension - negatives, negatives)?);
            for r in 0..=dimension {
                let middle = (1 << r) - 1;
                for k in 0..=dimension {
                    let reference: i64 = (0usize..1 << dimension)
                        .filter(|&outer| outer.count_ones() as usize == k)
                        .map(|outer| {
                            let (combined, left) = concrete_product(outer, middle, negatives);
                            let (mask, right) = concrete_product(combined, outer, negatives);
                            assert_eq!(mask, middle);
                            let lowering =
                                sign_i64((outer & ((1 << negatives) - 1)).count_ones() % 2 == 1);
                            left * right * lowering
                        })
                        .sum();
                    let factorial: i64 = (1..=k as i64).product();
                    assert_eq!(
                        algebra.sandwich_coefficient(k, r),
                        BigInt::from(factorial * reference)
                    );
                }
            }
        }
    }
    let large = GammaAlgebra::new(GammaSignature::euclidean(256)?);
    assert_eq!(large.sandwich_coefficient(2, 0), BigInt::from(-256 * 255));
    assert_eq!(large.sandwich_coefficient(1, 200), BigInt::from(256 - 400));
    assert_eq!(
        large.sandwich_coefficient(32, 0),
        (225..=256).map(BigInt::from).product()
    );
    Ok(())
}

#[test]
fn ordinary_and_chiral_traces_have_exact_spinor_dimensions_and_epsilon_phases()
-> Result<(), GammaError> {
    let mink = GammaAlgebra::new(GammaSignature::lorentzian(10)?);
    let eucl = GammaAlgebra::new(GammaSignature::euclidean(10)?);
    let metric = TensorMetric::new("g");
    let (a, b) = (Index::contravariant("a"), Index::covariant("b"));
    let (real, imaginary) = mink
        .trace(&[std::slice::from_ref(&a), std::slice::from_ref(&b)])?
        .to_tensor_sums(&metric, "eps")?;
    assert!(imaginary.is_zero());
    assert_eq!(
        real.terms().next(),
        Some((
            &integer(32),
            &TensorProduct::new(vec![TensorMetric::identity("a", "b")])?
        ))
    );
    let (real, imaginary) = mink
        .trace(&[&[a], &[Index::covariant("a")]])?
        .to_tensor_sums(&metric, "eps")?;
    assert_eq!(
        real.terms().next(),
        Some((&integer(320), &TensorProduct::new(vec![])?))
    );
    assert!(imaginary.is_zero());

    let ten: Vec<_> = (0..10)
        .map(|i| Index::contravariant(format!("a{i:02}")))
        .collect();
    let eleven: Vec<_> = (0..11)
        .map(|i| Index::contravariant(format!("a{i:02}")))
        .collect();
    assert_trace(&mink.trace(&[&ten])?, 0, 0, &ten)?;
    assert_trace(&mink.chiral_trace(&[&ten[..4], &ten[4..]])?, 32, 0, &ten)?;
    assert_trace(&eucl.chiral_trace(&[&ten])?, 0, -32, &ten)?;
    assert_trace(&mink.weyl_trace(&[&ten], true)?, 16, 0, &ten)?;
    assert_trace(&mink.weyl_trace(&[&ten], false)?, -16, 0, &ten)?;
    assert_trace(&eucl.weyl_trace(&[&ten], true)?, 0, -16, &ten)?;
    assert_trace(
        &eucl.weyl_trace(&[&ten], false)?.scaled(integer(3))?,
        0,
        48,
        &ten,
    )?;
    let (real, imaginary) = mink
        .weyl_trace(&[], false)?
        .to_tensor_sums(&metric, "eps")?;
    assert_eq!(
        real.terms().next(),
        Some((&integer(16), &TensorProduct::new(vec![])?))
    );
    assert!(imaginary.is_zero());
    let mink11 = GammaAlgebra::new(GammaSignature::lorentzian(11)?);
    let eucl11 = GammaAlgebra::new(GammaSignature::euclidean(11)?);
    assert_trace(&mink11.trace(&[&eleven])?, 32, 0, &eleven)?;
    assert_trace(&eucl11.trace(&[&eleven])?, 0, -32, &eleven)?;
    let mut reversed = eleven.clone();
    reversed.swap(0, 1);
    assert_trace(&mink11.trace(&[&reversed])?, -32, 0, &eleven)?;
    assert_eq!(
        mink11.chiral_trace(&[&eleven]),
        Err(GammaError::OddChiralTrace)
    );
    assert_eq!(
        mink11.weyl_trace(&[&eleven], true),
        Err(GammaError::OddChiralTrace)
    );
    Ok(())
}

#[test]
fn hodge_phases_agree_with_oriented_volume_multiplication() -> Result<(), GammaError> {
    for dimension in 1..=11 {
        for negatives in [0, 1, dimension] {
            let signature = GammaSignature::new(dimension - negatives, negatives)?;
            let algebra = GammaAlgebra::new(signature);
            let full = (1usize << dimension) - 1;
            for mask in 0..=full {
                let complement = full ^ mask;
                let (out, direct) = concrete_product(mask, full, negatives);
                assert_eq!(out, complement);
                let (_, epsilon) = concrete_product(mask, complement, 0);
                let lowering =
                    sign_i64((complement & ((1 << negatives) - 1)).count_ones() % 2 == 1);
                let direct_phase = shift_sign(signature.volume_phase_exponent(), direct);
                let hodge_phase = shift_sign(
                    algebra.hodge_phase(mask.count_ones() as usize)?.exponent(),
                    epsilon * lowering,
                );
                assert_eq!(
                    direct_phase, hodge_phase,
                    "D={dimension}, q={negatives}, A={mask:b}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn hodge_tensor_preserves_slots_and_uses_fresh_normalized_dummies() -> Result<(), GammaError> {
    let algebra = GammaAlgebra::new(GammaSignature::lorentzian(5)?);
    let a = Index::covariant("z");
    let b = Index::contravariant("_gamma_hodge_0");
    let (phase, tensor) = algebra.hodge_dual(&[a.clone(), b.clone()], "Gamma", "eps")?;
    assert_eq!(phase, GammaPhase::I);
    assert_eq!(tensor.free_indices(), &[b.clone(), a.clone()]);
    let (coefficient, product) = tensor.terms().next().expect("one Hodge term");
    assert_eq!(*coefficient, BigRational::new(1.into(), 6.into()));
    let [epsilon, gamma] = product.factors() else {
        panic!("epsilon and gamma factors")
    };
    assert_eq!(epsilon.head().name(), "eps");
    assert_eq!(gamma.head().name(), "Gamma");
    assert_eq!(&epsilon.indices()[..2], &[a.clone(), b]);
    for (upper, lower) in epsilon.indices()[2..].iter().zip(gamma.indices()) {
        assert_eq!(upper.name(), lower.name());
        assert_ne!(upper.name(), Some("_gamma_hodge_0"));
        assert_eq!(upper.variance(), Variance::Contravariant);
        assert_eq!(lower.variance(), Variance::Covariant);
    }
    let (_, zero) = algebra.hodge_dual(&[a, Index::contravariant("z")], "Gamma", "eps")?;
    assert!(zero.is_zero());
    assert_eq!(
        GammaAlgebra::new(GammaSignature::euclidean(usize::MAX)?).hodge_dual(&[], "Gamma", "eps"),
        Err(GammaError::HodgeAllocation {
            dimension: usize::MAX
        })
    );
    Ok(())
}

#[test]
fn symbolic_weight_keeps_scalar_domain_guard_even_for_zero()
-> Result<(), Box<dyn std::error::Error>> {
    let algebra = GammaAlgebra::new(GammaSignature::lorentzian(11)?);
    let x = Expr::symbol("x");
    let prefactor = Expr::pow(x.clone(), -1)?;
    let a = Index::contravariant("a");
    let a_lower = Index::covariant("a");
    let product = algebra.product(std::slice::from_ref(&a), std::slice::from_ref(&a_lower))?;
    let (conditions, mut terms) = product.weighted_terms(&prefactor);
    assert_eq!(conditions, &[DomainCondition::NonZero(x)]);
    let (value, monomial) = terms.next().expect("scalar gamma monomial");
    assert!(monomial.blade().is_empty());
    assert!(monomial.metrics().is_empty());
    assert_eq!(value, Expr::mul([Expr::integer(11), prefactor.clone()]));
    let zero = algebra.product(&[a, a_lower], &[])?;
    let (zero_conditions, zero_terms) = zero.weighted_terms(&prefactor);
    assert_eq!(zero_terms.len(), 0);
    assert_eq!(zero_conditions, conditions);
    Ok(())
}

#[test]
fn spinor_classification_and_bilinear_signs_include_d10_and_d11() -> Result<(), GammaError> {
    use Sign::{Negative, Positive};
    let d10 = GammaSignature::lorentzian(10)?.spinors();
    let d11 = GammaSignature::lorentzian(11)?.spinors();
    assert_eq!(d10.dimension(), BigInt::from(32));
    assert_eq!(d11.dimension(), BigInt::from(32));
    assert!(d10.supports_majorana_weyl());
    assert!(d11.supports_majorana());
    assert!(!d11.supports_weyl());
    let c10 = d10.charge_conjugation();
    let alt10 = d10
        .alternate_charge_conjugation()
        .expect("second even-dimensional C");
    assert_eq!((c10.transpose_sign(), c10.symmetry()), (Negative, Negative));
    assert_eq!(
        (alt10.transpose_sign(), alt10.symmetry()),
        (Positive, Positive)
    );
    let c11 = d11.charge_conjugation();
    assert_eq!((c11.transpose_sign(), c11.symmetry()), (Negative, Negative));
    assert_eq!(d11.alternate_charge_conjugation(), None);
    for rank in 0..=11 {
        let expected = if [1, 2, 5, 6, 9, 10].contains(&rank) {
            Positive
        } else {
            Negative
        };
        assert_eq!(c11.bilinear_symmetry(rank), expected);
    }
    for (rank, expected) in [
        (1, Positive),
        (3, Negative),
        (5, Positive),
        (7, Negative),
        (9, Positive),
    ] {
        assert_eq!(d10.bilinear_pairs_same_chirality(rank), Some(true));
        assert_eq!(c10.bilinear_symmetry(rank), expected);
        assert_eq!(alt10.bilinear_symmetry(rank), expected);
    }
    assert_eq!(d10.bilinear_pairs_same_chirality(2), Some(false));
    assert_eq!(d11.bilinear_pairs_same_chirality(2), None);
    let e10 = GammaSignature::euclidean(10)?.spinors();
    assert_eq!(e10.reality(), SpinorReality::Complex);
    assert!(!e10.supports_majorana_weyl());
    let d6 = GammaSignature::lorentzian(6)?.spinors();
    assert_eq!(d6.reality(), SpinorReality::Pseudoreal);
    assert!(d6.supports_symplectic_majorana_weyl());
    assert!(!d6.supports_majorana());
    assert!(d6.supports_symplectic_majorana());
    assert!(
        GammaSignature::euclidean(3)?
            .spinors()
            .supports_symplectic_majorana()
    );
    assert!(!d11.supports_symplectic_majorana());
    assert!(e10.supports_symplectic_majorana());
    assert_eq!(
        GammaAlgebra::new(GammaSignature::lorentzian(11)?).sandwich_blade_sum(2, 2),
        BigInt::from(-19)
    );
    Ok(())
}

#[test]
fn validates_dimensions_abstract_indices_and_matching_limits() -> Result<(), GammaError> {
    assert_eq!(
        GammaSignature::euclidean(0),
        Err(GammaError::InvalidDimension)
    );
    assert_eq!(
        GammaSignature::new(usize::MAX, 1),
        Err(GammaError::InvalidDimension)
    );
    let largest = GammaSignature::euclidean(usize::MAX)?;
    assert_eq!(largest.dimension(), usize::MAX);
    assert_eq!(largest.volume_phase(), GammaPhase::I);
    let algebra = GammaAlgebra::new(GammaSignature::euclidean(2)?);
    let [a, b, c] = ["a", "b", "c"].map(Index::contravariant);
    assert_eq!(
        algebra.product(std::slice::from_ref(&a), std::slice::from_ref(&a)),
        Err(GammaError::InvalidContraction {
            label: "a".to_owned()
        })
    );
    assert_eq!(
        algebra.contract(
            &[
                &[a.clone(), Index::covariant("a")],
                std::slice::from_ref(&a)
            ],
            &[]
        ),
        Err(GammaError::InvalidContraction {
            label: "a".to_owned()
        })
    );
    assert!(algebra.product(&[a.clone(), b.clone(), c], &[])?.is_zero());
    assert_eq!(
        algebra.hodge_phase(3),
        Err(GammaError::RankExceedsDimension {
            rank: 3,
            dimension: 2
        })
    );
    assert_eq!(
        algebra.with_match_limit(1).product(&[a], &[b]),
        Err(GammaError::MatchLimit { limit: 1 })
    );
    Ok(())
}

type Terms = BTreeMap<GammaMonomial, BigRational>;

fn term(
    coefficient: i64,
    blade: &[&Index],
    metrics: &[(&Index, &Index)],
) -> (GammaMonomial, BigRational) {
    (
        GammaMonomial {
            blade: blade.iter().map(|&index| index.clone()).collect(),
            metrics: metrics
                .iter()
                .map(|&(a, b)| [a.clone(), b.clone()])
                .collect(),
        },
        integer(coefficient),
    )
}

fn integer(value: i64) -> BigRational {
    BigRational::from_integer(BigInt::from(value))
}

fn basis_indices(prefix: char, mask: usize, dimension: usize) -> Vec<Index> {
    (0..dimension)
        .filter(|&axis| mask & (1 << axis) != 0)
        .map(|axis| {
            let variance = if (axis + usize::from(prefix == 'a')) % 2 == 0 {
                Variance::Covariant
            } else {
                Variance::Contravariant
            };
            Index::new(format!("{prefix}{axis}"), variance)
        })
        .collect()
}

fn axis(index: &Index) -> usize {
    index.name().expect("named index")[1..]
        .parse()
        .expect("basis label")
}

fn raising_sign(index: &Index, negatives: usize) -> i64 {
    sign_i64(axis(index) < negatives && index.variance() == Variance::Covariant)
}

fn evaluate(expansion: &GammaExpansion, negatives: usize) -> BTreeMap<usize, BigRational> {
    let mut output = BTreeMap::new();
    for (coefficient, monomial) in expansion.terms() {
        let mut scalar = coefficient.clone();
        for [a, b] in monomial.metrics() {
            if axis(a) != axis(b) {
                scalar = BigRational::zero();
                break;
            }
            if axis(a) < negatives && a.variance() == b.variance() {
                scalar = -scalar;
            }
        }
        let mut mask = 0usize;
        for index in monomial.blade() {
            let bit = 1 << axis(index);
            if mask & bit != 0 {
                scalar = BigRational::zero();
                break;
            }
            let orientation = sign_i64((mask >> (axis(index) + 1)).count_ones() % 2 == 1);
            scalar *= BigInt::from(orientation * raising_sign(index, negatives));
            mask |= bit;
        }
        *output.entry(mask).or_insert_with(BigRational::zero) += scalar;
    }
    output.retain(|_, coefficient| !coefficient.is_zero());
    output
}

// Direct reduction inserts right-hand generators into an ordered Clifford word.
fn concrete_product(left: usize, right: usize, negatives: usize) -> (usize, i64) {
    let mut word: Vec<_> = (0..usize::BITS as usize)
        .filter(|&axis| left & (1 << axis) != 0)
        .collect();
    let mut sign = 1;
    for axis in (0..usize::BITS as usize).filter(|&axis| right & (1 << axis) != 0) {
        let insertion = word.partition_point(|&slot| slot <= axis);
        sign *= sign_i64((word.len() - insertion) % 2 == 1);
        if insertion > 0 && word[insertion - 1] == axis {
            word.remove(insertion - 1);
            sign *= sign_i64(axis < negatives);
        } else {
            word.insert(insertion, axis);
        }
    }
    (word.iter().fold(0, |mask, axis| mask | (1 << axis)), sign)
}

fn sign_i64(odd: bool) -> i64 {
    if odd { -1 } else { 1 }
}

fn shift_sign(phase: u8, sign: i64) -> u8 {
    (phase + if sign == -1 { 2 } else { 0 }) % 4
}

fn assert_trace(
    trace: &GammaTrace,
    real: i64,
    imag: i64,
    indices: &[Index],
) -> Result<(), GammaError> {
    let (real_part, imaginary_part) = trace.to_tensor_sums(&TensorMetric::new("g"), "eps")?;
    for (part, coefficient) in [(real_part, real), (imaginary_part, imag)] {
        assert_eq!(part.free_indices(), indices);
        if coefficient == 0 {
            assert!(part.is_zero());
        } else {
            assert_eq!(part.terms().len(), 1);
            let (value, product) = part.terms().next().expect("one epsilon term");
            assert_eq!(*value, integer(coefficient));
            assert_eq!(product.factors().len(), 1);
            assert_eq!(product.factors()[0].head().name(), "eps");
            assert_eq!(product.factors()[0].indices(), indices);
        }
    }
    Ok(())
}
