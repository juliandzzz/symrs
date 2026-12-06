use super::*;

#[test]
fn stabilizers_have_exact_group_geometry() {
    for (p, double_name, single_name, order) in [
        ([0, 0, 0], "O_h^D", "O_h", 96),
        ([0, 0, -3], "Dic4", "D4", 16),
        ([1, 0, -1], "Dic2", "D2", 8),
        ([-2, 2, -2], "Dic3", "D3", 12),
        ([3, -3, 5], "C4", "C2", 4),
        ([1, 2, 0], "C4", "C2", 4),
        ([i64::MIN, 2, 3], "C2", "C1", 2),
    ] {
        for double in [false, true] {
            let group = CubicGroup::new(p, double);
            assert_eq!(group.name(), if double { double_name } else { single_name });
            assert_eq!(group.order(), if double { order } else { order / 2 });
            assert_eq!(group.elements[0].q, Quaternion::IDENTITY);
            assert_eq!(group.multiply(0, 0), Ok(0));
            for (i, a) in group.elements.iter().enumerate() {
                assert_eq!(
                    a.rotation().map(|row| row
                        .into_iter()
                        .zip(p)
                        .map(|(r, v)| i128::from(r) * i128::from(v))
                        .sum::<i128>()),
                    p.map(i128::from)
                );
                assert!((0..group.order()).any(|j| group.multiply(i, j) == Ok(0)));
                for (j, b) in group.elements.iter().enumerate() {
                    let product = group.elements[group.multiply(i, j).unwrap()];
                    let l = a.rotation();
                    let r = b.rotation();
                    assert_eq!(
                        product.rotation(),
                        std::array::from_fn(|row| std::array::from_fn(|col| (0..3)
                            .map(|k| l[row][k] * r[k][col])
                            .sum::<i8>()))
                    );
                }
            }
        }
    }
}

#[test]
fn exact_characters_are_orthonormal_and_complete() {
    for (p, double_count, single_count) in [
        ([0, 0, 0], 16, 10),
        ([1, 0, 0], 7, 5),
        ([0, 1, 1], 5, 4),
        ([1, 1, 1], 6, 3),
        ([1, 2, 0], 4, 2),
        ([1, 2, 3], 2, 1),
    ] {
        for double in [false, true] {
            let group = CubicGroup::new(p, double);
            assert_eq!(
                group.irreps.len(),
                if double { double_count } else { single_count }
            );
            assert_eq!(
                group
                    .irreps
                    .iter()
                    .map(|row| usize::from(row.dimension).pow(2))
                    .sum::<usize>(),
                group.order()
            );
            for row in &group.irreps {
                assert_eq!(row.values[0], Exact::integer(row.dimension));
                assert_eq!(
                    group.decompose(|element| {
                        let index = group.elements.iter().position(|&e| e == element).unwrap();
                        row.values[index].clone()
                    }),
                    BTreeMap::from([(row.name, 1)])
                );
                for i in 0..group.order() {
                    for j in 0..group.order() {
                        assert_eq!(
                            row.values[group.multiply(i, j).unwrap()],
                            row.values[group.multiply(j, i).unwrap()]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn known_subductions_and_dimension_sums() {
    let rest = CubicGroup::new([0; 3], true);
    for (degree, expected) in [
        (0, vec![("A1g", 1)]),
        (1, vec![("G1g", 1)]),
        (2, vec![("T1g", 1)]),
        (3, vec![("Hg", 1)]),
        (4, vec![("Eg", 1), ("T2g", 1)]),
        (5, vec![("G2g", 1), ("Hg", 1)]),
        (8, vec![("A1g", 1), ("Eg", 1), ("T1g", 1), ("T2g", 1)]),
    ] {
        assert_eq!(
            subduce_spin(&rest, degree, 1).unwrap(),
            expected.into_iter().collect()
        );
    }
    assert_eq!(
        subduce_spin(&rest, 1, -1).unwrap(),
        BTreeMap::from([("G1u", 1)])
    );
    for (p, spinor) in [([1, 0, 0], "G1"), ([1, 1, 0], "G"), ([1, 1, 1], "G")] {
        let group = CubicGroup::new(p, true);
        assert_eq!(
            subduce_spin(&group, 0, 1).unwrap(),
            BTreeMap::from([("A1", 1)])
        );
        assert_eq!(
            subduce_spin(&group, 0, -1).unwrap(),
            BTreeMap::from([("A2", 1)])
        );
        assert_eq!(
            subduce_spin(&group, 1, 1).unwrap(),
            BTreeMap::from([(spinor, 1)])
        );
    }
    for p in [
        [0; 3],
        [1, 0, 0],
        [1, 1, 0],
        [1, 1, 1],
        [1, 2, 0],
        [1, 2, 3],
    ] {
        let group = CubicGroup::new(p, true);
        let dimensions = group.irrep_dimensions();
        for degree in (0..=24).chain([u32::MAX]) {
            for parity in [1, -1] {
                let counts = subduce_spin(&group, degree, parity).unwrap();
                assert_eq!(
                    counts
                        .into_iter()
                        .map(|(irrep, m)| m * u64::from(dimensions[irrep]))
                        .sum::<u64>(),
                    u64::from(degree) + 1
                );
            }
        }
    }
}

#[test]
fn derivative_subduction_and_projectors() {
    let rest = CubicGroup::new([0; 3], true);
    let scalar_derivative = LatticeInterpolator::new(0, 1, 1).unwrap();
    assert_eq!(
        scalar_derivative.subduce(&rest).unwrap(),
        BTreeMap::from([("T1u", 1)])
    );
    let spinor_derivative = LatticeInterpolator::new(1, 1, 1).unwrap();
    assert_eq!(
        spinor_derivative.subduce(&rest).unwrap(),
        BTreeMap::from([("G1u", 1), ("Hu", 1)])
    );
    let g1 = spinor_derivative.exact_projector(&rest, "G1u").unwrap();
    let h = spinor_derivative.exact_projector(&rest, "Hu").unwrap();
    assert_eq!(matrix_product(&g1, &g1), g1);
    assert_eq!(matrix_product(&h, &h), h);
    assert_eq!(matrix_product(&h, &g1), vec![vec![Exact::default(); 6]; 6]);
    assert_eq!(trace(&g1), Exact::integer(2));
    assert_eq!(trace(&h), Exact::integer(4));
    let mirror = CubicGroup::new([1, 2, 0], true);
    let spinor = LatticeInterpolator::new(1, 1, 0).unwrap();
    for name in ["F1", "F2"] {
        let projection = spinor.exact_projector(&mirror, name).unwrap();
        assert_eq!(matrix_product(&projection, &projection), projection);
        assert_eq!(trace(&projection), Exact::integer(1));
    }
    assert_eq!(
        mirror.projector("F1").unwrap()[2],
        Expr::mul([
            Expr::from_normalized_rational(num_rational::BigRational::new((-1).into(), 4.into())),
            Expr::exact_constant(symrs_core::ExactConstant::ImaginaryUnit)
        ])
    );
}

#[test]
fn reject_invalid_spin_parity_irrep_and_dense_dimensions() {
    let group = CubicGroup::new([0; 3], false);
    assert_eq!(
        subduce_spin(&group, 1, 1),
        Err(IrrepError::HalfSpinOnSingleCover)
    );
    assert_eq!(
        subduce_spin(&group, 0, 0),
        Err(IrrepError::InvalidParity(0))
    );
    assert_eq!(
        group.projector("G1g"),
        Err(IrrepError::UnknownIrrep("G1g".to_owned()))
    );
    assert_eq!(
        group.multiply(group.order(), 0),
        Err(IrrepError::ElementIndex {
            index: 48,
            order: 48
        })
    );
    assert_eq!(
        spin_projector(&group, "A1g", 64, 1),
        Err(IrrepError::DenseDimensionLimit { dimension: 65 })
    );
    assert_eq!(
        LatticeInterpolator::new(0, 1, 41),
        Err(IrrepError::DimensionOverflow)
    );
}

#[test]
fn spin_and_derivative_matrices_realize_group_multiplication() {
    for group in [
        CubicGroup::new([0; 3], true),
        CubicGroup::new([1, 0, 0], true),
        CubicGroup::new([0; 3], false),
    ] {
        let degree = if group.double_cover() { 1 } else { 2 };
        let operator = LatticeInterpolator::new(degree, -1, 1).unwrap();
        let actions = (0..group.order())
            .map(|i| operator.exact_action(&group, i).unwrap())
            .collect::<Vec<_>>();
        for (i, a) in actions.iter().enumerate() {
            assert_eq!(trace(a), operator.character(group.elements[i]));
            for (j, b) in actions.iter().enumerate().step_by(7) {
                assert_eq!(matrix_product(a, b), actions[group.multiply(i, j).unwrap()]);
            }
        }
    }
}

fn matrix_product(a: &[Vec<Exact>], b: &[Vec<Exact>]) -> Vec<Vec<Exact>> {
    (0..a.len())
        .map(|i| {
            (0..a.len())
                .map(|j| {
                    let mut sum = Exact::default();
                    for k in 0..a.len() {
                        sum += &a[i][k] * &b[k][j];
                    }
                    sum
                })
                .collect()
        })
        .collect()
}

fn trace(matrix: &[Vec<Exact>]) -> Exact {
    let mut sum = Exact::default();
    for (i, row) in matrix.iter().enumerate() {
        sum += row[i].clone();
    }
    sum
}
