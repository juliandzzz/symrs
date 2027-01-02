use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::{One, ToPrimitive, Zero};

use super::fierz::{Chirality, FierzBasis, FierzCoefficient, FierzError, Statistics};
use super::gamma::GammaSignature;

#[test]
fn dirac_rearrangement_matches_independent_cl_3_1_matrices() {
    let basis = FierzBasis::dirac(GammaSignature::lorentzian(4).unwrap());
    let unit = [[1, 0], [0, 1]];
    let x = [[0, 1], [1, 0]];
    let z = [[1, 0], [0, -1]];
    let e = [[0, 1], [-1, 0]];
    let gammas = [tensor(e, unit), tensor(x, unit), tensor(z, x), tensor(z, z)];
    for a in 0..16 {
        for b in 0..16 {
            check_components(&basis, &gammas, &axes(a), &axes(b), None);
        }
    }
    check_components(&basis, &gammas, &[3, 0, 2], &[1, 0], None);
}

#[test]
fn all_weyl_rearrangements_match_split_signature_chiral_blocks() {
    let unit = [[1, 0], [0, 1]];
    let x = [[0, 1], [1, 0]];
    let z = [[1, 0], [0, -1]];
    let e = [[0, 1], [-1, 0]];
    let gammas = [tensor(e, unit), tensor(z, e), tensor(x, unit), tensor(z, x)];
    let eigensigns = [-1, 1, 1, -1];
    let omega = blade(&gammas, &[0, 1, 2, 3]);
    for (i, &v) in eigensigns.iter().enumerate() {
        assert_eq!(omega[i][i], v);
    }
    for (row_a, sign_a) in [(Chirality::Positive, 1), (Chirality::Negative, -1)] {
        for (row_b, sign_b) in [(Chirality::Positive, 1), (Chirality::Negative, -1)] {
            let basis = FierzBasis::weyl(GammaSignature::new(2, 2).unwrap(), row_a, row_b).unwrap();
            for a in 0..16 {
                for b in 0..16 {
                    check_components(&basis, &gammas, &axes(a), &axes(b), Some((sign_a, sign_b)));
                }
            }
        }
    }
}

#[test]
fn imaginary_dual_phases_match_pauli_blocks() {
    // Γ⁰=X, Γ¹=Y gives K=−Z, and (Γ¹)₁₀=i while (Γ⁰)₁₀=1.
    let basis = FierzBasis::weyl(
        GammaSignature::euclidean(2).unwrap(),
        Chirality::Positive,
        Chirality::Positive,
    )
    .unwrap();
    let cells: Vec<_> = basis
        .rearrange(&[1], &[], Statistics::Commuting)
        .unwrap()
        .collect();
    assert_eq!(cells.len(), 1);
    assert!(cells[0].left.is_empty());
    assert_eq!(cells[0].right, [0]);
    assert_eq!(
        cells[0].coefficient,
        FierzCoefficient::Imaginary(BigRational::one())
    );
    // In odd Euclidean D=3 choose Γ²=−Z, so K=1 and W=−i.
    let dirac = FierzBasis::dirac(GammaSignature::euclidean(3).unwrap());
    let scalar = dirac
        .rearrange(&[0, 1, 2], &[], Statistics::Commuting)
        .unwrap()
        .next()
        .unwrap();
    assert!(scalar.left.is_empty() && scalar.right.is_empty());
    assert_eq!(
        scalar.coefficient,
        FierzCoefficient::Imaginary(BigRational::new((-1).into(), 2.into()))
    );
}

#[test]
fn contracted_fierz_is_an_involution_in_d4_d10_and_d11() {
    for d in [4, 10, 11] {
        let basis = FierzBasis::dirac(GammaSignature::lorentzian(d).unwrap());
        let highest = if d % 2 == 0 { d } else { d / 2 };
        let transform: Vec<_> = (0..=highest)
            .map(|p| basis.contracted(p, Statistics::Grassmann).unwrap())
            .collect();
        for p in 0..=highest {
            for q in 0..=highest {
                let value: BigRational = transform[p]
                    .iter()
                    .map(|(r, v)| v * &transform[*r][q].1)
                    .sum();
                assert_eq!(
                    value,
                    BigRational::from_integer(BigInt::from(u8::from(p == q))),
                    "D={d}, p={p}, q={q}"
                );
            }
        }
    }
}

#[test]
fn ten_dimensional_chiral_vector_weights_agree_with_component_trace_sum() {
    let d = 10;
    let basis = FierzBasis::weyl(
        GammaSignature::lorentzian(d).unwrap(),
        Chirality::Positive,
        Chirality::Positive,
    )
    .unwrap();
    let weights = basis.contracted(1, Statistics::Commuting).unwrap();
    assert_eq!(
        weights.iter().map(|(r, _)| *r).collect::<Vec<_>>(),
        [1, 3, 5]
    );
    for (r, weight) in weights {
        let chosen: Vec<_> = (0..r).collect();
        let mut sum = BigRational::zero();
        for p in 0..d {
            let term = basis
                .rearrange(&[p], &[p], Statistics::Commuting)
                .unwrap()
                .find(|t| t.left == chosen)
                .unwrap();
            assert_eq!(term.right, chosen);
            let FierzCoefficient::Real(coeff) = term.coefficient else {
                panic!("real contracted trace")
            };
            sum += if p == 0 { -coeff } else { coeff };
        }
        assert_eq!(-sum, weight); // Γ_I has one lowered timelike index.
    }
}

#[test]
fn invalid_projections_axes_and_antisymmetric_zeros_are_distinct() {
    let sig = GammaSignature::euclidean(3).unwrap();
    assert!(matches!(
        FierzBasis::weyl(sig, Chirality::Positive, Chirality::Negative),
        Err(FierzError::OddWeyl(3))
    ));
    let basis = FierzBasis::dirac(sig);
    assert!(matches!(
        basis.rearrange(&[3], &[], Statistics::Commuting),
        Err(FierzError::Axis {
            axis: 3,
            dimension: 3
        })
    ));
    assert!(basis.contracted(4, Statistics::Grassmann).is_err());
    assert!(
        basis
            .rearrange(&[1, 1], &[0], Statistics::Grassmann)
            .unwrap()
            .next()
            .is_none()
    );
}

#[test]
fn gram_factors_reproduce_symbolic_two_plane_curvature() {
    use super::effective::{t8_gluon_kinematic, t8_graviton_kinematic};
    use symrs_algebra::Polynomial;
    use symrs_core::Expr;
    let dot = |a: &u8, b: &u8| match a + b {
        0 => Expr::symbol("kk"),
        1 => Expr::symbol("ke"),
        _ => Expr::symbol("ee"),
    };
    let area = dot(&0, &0) * dot(&1, &1) - dot(&0, &1) * dot(&0, &1);
    let f4 = t8_gluon_kinematic([(&0, &1); 4], dot);
    assert_eq!(
        Polynomial::from_expr(&f4).unwrap(),
        Polynomial::from_expr(&(Expr::integer(24) * &area * &area)).unwrap()
    );
    let r4 = t8_graviton_kinematic([(&0, &1, &1); 4], dot);
    assert_eq!(
        Polynomial::from_expr(&r4).unwrap(),
        Polynomial::from_expr(&(Expr::integer(36) * &area * &area * &area * &area)).unwrap()
    );
    let gauged = t8_gluon_kinematic([(&0, &0), (&0, &1), (&0, &1), (&0, &1)], dot);
    assert!(Polynomial::from_expr(&gauged).unwrap().is_zero());
}

#[test]
fn graviton_gram_formula_matches_independent_coordinate_expansion() {
    use super::effective::{MetricSign, linearized_riemann, t8_graviton_kinematic, t8_t8_r4};
    use symrs_core::Expr;
    let vectors: [[BigRational; 4]; 12] = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            let n = (i * i + 5 * j * j + 2 * i * j + 3 * j + 1) % 13;
            BigRational::from_integer((n as i32 - 6).into())
        })
    });
    let modes: [_; 4] =
        std::array::from_fn(|i| (&vectors[3 * i], &vectors[3 * i + 1], &vectors[3 * i + 2]));
    let signature = [
        MetricSign::Negative,
        MetricSign::Positive,
        MetricSign::Positive,
        MetricSign::Positive,
    ];
    let half = BigRational::new(1.into(), 2.into());
    let curvatures = modes.map(|(k, e, f)| {
        let h = std::array::from_fn(|i| {
            std::array::from_fn(|j| (&e[i] * &f[j] + &f[i] * &e[j]) * &half)
        });
        linearized_riemann(k, h).unwrap()
    });
    let direct = t8_t8_r4(&signature, curvatures.each_ref());
    let gram = t8_graviton_kinematic(modes, |v, w| {
        Expr::from_normalized_rational(
            (0..4)
                .map(|i| {
                    if i == 0 {
                        -&v[i] * &w[i]
                    } else {
                        &v[i] * &w[i]
                    }
                })
                .sum(),
        )
    });
    assert!(!direct.is_zero());
    assert_eq!(gram.as_rational(), Some(&direct));
}

#[test]
fn covariant_crossed_tensors_carry_free_indices_and_weyl_half_weights() {
    use symrs_tensor::{Index, TensorMetric, TensorProduct};
    let sig = GammaSignature::euclidean(4).unwrap();
    let metric = TensorMetric::new("eta");
    let up_a = [Index::contravariant("a")];
    let low_i = [Index::covariant("i")];
    let cw = FierzBasis::dirac(sig)
        .abstract_channel([&up_a, &[]], [&low_i, &[]], Statistics::Commuting)
        .unwrap()
        .unwrap();
    let (real, imaginary) = cw.to_tensor_sums(&metric, "epsilon").unwrap();
    assert!(imaginary.is_zero());
    let (q, tensor) = real.terms().next().unwrap();
    assert_eq!(q, &BigRational::new(1.into(), 4.into()));
    assert_eq!(
        tensor,
        &TensorProduct::new(vec![TensorMetric::identity("a", "i")]).unwrap()
    );
    for chirality in [Chirality::Positive, Chirality::Negative] {
        let basis = FierzBasis::weyl(sig, chirality, chirality).unwrap();
        let ij = ["i", "j"].map(Index::covariant);
        let kl = ["k", "l"].map(Index::covariant);
        let value = basis
            .abstract_channel([&[], &[]], [&ij, &kl], Statistics::Commuting)
            .unwrap()
            .unwrap();
        let (tensor, imag) = value.to_tensor_sums(&metric, "epsilon").unwrap();
        assert!(imag.is_zero());
        assert_eq!(tensor.terms().len(), 3);
        let (weight, _) = tensor
            .terms()
            .find(|(_, p)| p.factors().len() == 1)
            .unwrap();
        let sign = if chirality == Chirality::Positive {
            1
        } else {
            -1
        };
        assert_eq!(*weight, BigRational::new(sign.into(), 32.into()));
        assert!(
            basis
                .abstract_channel([&[], &[]], [&low_i, &[]], Statistics::Commuting)
                .unwrap()
                .is_none()
        );
    }
}

#[test]
fn native_geometry_adapter_preserves_wedge_normalization_and_chart() {
    use super::effective::NsNsBackground;
    use symrs_core::{Expr, Symbol};
    use symrs_diffgeom::{Chart, DifferentialForm, FormError, GeometryError, MetricTensor};
    let chart = Chart::new(vec![Symbol::new("x"), Symbol::new("y")]).unwrap();
    let g = MetricTensor::new(
        chart.clone(),
        vec![
            vec![Expr::integer(4), Expr::integer(0)],
            vec![Expr::integer(0), Expr::integer(1)],
        ],
    )
    .unwrap();
    let b = DifferentialForm::new(chart.clone(), 2, [(vec![1, 0], Expr::integer(2))]).unwrap();
    let ns = NsNsBackground::from_geometry(&g, &b, Expr::integer(0)).unwrap();
    assert_eq!(ns.two_form().entry(0, 1).unwrap(), Expr::integer(-2));
    assert_eq!(
        ns.buscher(0).unwrap().metric().entry(0, 1).unwrap(),
        Expr::rational(-1, 2).unwrap()
    );
    let other = Chart::new(vec![Symbol::new("z"), Symbol::new("y")]).unwrap();
    assert!(matches!(
        NsNsBackground::from_geometry(&g, &DifferentialForm::zero(other, 2), Expr::integer(0)),
        Err(FormError::Geometry(GeometryError::ChartMismatch))
    ));
    assert!(matches!(
        NsNsBackground::from_geometry(&g, &DifferentialForm::zero(chart, 1), Expr::integer(0)),
        Err(FormError::BasisDegree {
            degree: 1,
            arity: 2
        })
    ));
}

#[test]
fn four_dimensional_closed_traces_agree_with_hep_dirac_engine() {
    use super::gamma::GammaAlgebra;
    use symrs_hep::{Dimension, DiracChain, DiracElement, Index as HepIndex, dirac_trace};
    use symrs_tensor::{Index, TensorMetric};
    let algebra = GammaAlgebra::new(GammaSignature::lorentzian(4).unwrap());
    for lower in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let names = ["a", "b", "c"];
        let hep = DiracChain::new(
            names
                .map(HepIndex::lorentz)
                .into_iter()
                .chain(lower.map(|i| HepIndex::lorentz_down(names[i])))
                .map(DiracElement::Gamma)
                .collect(),
        )
        .unwrap();
        let reference = dirac_trace(&hep, &Dimension::exact(4))
            .unwrap()
            .scalar_value()
            .unwrap();
        let legs: Vec<_> = names
            .map(Index::contravariant)
            .into_iter()
            .chain(lower.map(|i| Index::covariant(names[i])))
            .collect();
        let word: Vec<_> = legs.iter().map(std::slice::from_ref).collect();
        let (real, imaginary) = algebra
            .trace(&word)
            .unwrap()
            .to_tensor_sums(&TensorMetric::new("g"), "epsilon")
            .unwrap();
        assert!(imaginary.is_zero() && real.free_indices().is_empty());
        let coefficient: BigRational = real
            .terms()
            .map(|(weight, scalar)| {
                assert!(scalar.factors().is_empty());
                weight.clone()
            })
            .sum();
        assert_eq!(Some(&coefficient), reference.as_rational());
    }
}

type Matrix4 = [[i32; 4]; 4];

fn check_components(
    basis: &FierzBasis,
    gammas: &[Matrix4; 4],
    a: &[usize],
    b: &[usize],
    projection: Option<(i32, i32)>,
) {
    let ma = blade(gammas, a);
    let mb = blade(gammas, b);
    let n: i32 = if projection.is_some() { 2 } else { 4 };
    let cells: Vec<_> = basis
        .rearrange(a, b, Statistics::Grassmann)
        .unwrap()
        .map(|cell| {
            let FierzCoefficient::Real(w) = cell.coefficient else {
                panic!("real frame trace")
            };
            (
                blade(gammas, &cell.left),
                blade(gammas, &cell.right),
                (w * BigInt::from(n)).to_integer().to_i32().unwrap(),
            )
        })
        .collect();
    assert_eq!(cells.len(), (n * n) as usize);
    let eigensigns = [-1, 1, 1, -1];
    for i in 0..4 {
        for j in 0..4 {
            for k in 0..4 {
                for l in 0..4 {
                    if projection.is_some_and(|(x, y)| eigensigns[i] != x || eigensigns[k] != y) {
                        continue;
                    }
                    let crossed: i32 = cells
                        .iter()
                        .map(|(left, right, w)| w * left[i][l] * right[k][j])
                        .sum();
                    assert_eq!(
                        crossed,
                        -n * ma[i][j] * mb[k][l],
                        "a={a:?}, b={b:?}, ijkl={i}{j}{k}{l}"
                    );
                }
            }
        }
    }
}

fn axes(bits: u8) -> Vec<usize> {
    (0..4).filter(|i| bits & (1 << i) != 0).collect()
}

fn blade(gammas: &[Matrix4; 4], axes: &[usize]) -> Matrix4 {
    axes.iter().fold(
        std::array::from_fn(|i| std::array::from_fn(|j| i32::from(i == j))),
        |m, &axis| {
            std::array::from_fn(|i| {
                std::array::from_fn(|j| (0..4).map(|k| m[i][k] * gammas[axis][k][j]).sum())
            })
        },
    )
}

fn tensor(a: [[i32; 2]; 2], b: [[i32; 2]; 2]) -> Matrix4 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[i / 2][j / 2] * b[i % 2][j % 2]))
}
