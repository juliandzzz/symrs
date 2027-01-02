use super::form_factors::{FormFactorSeries, veneziano, virasoro_shapiro};
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::Expr;

fn coefficient(
    series: &FormFactorSeries,
    weight: u32,
    s_power: u32,
    indices: &[u32],
) -> BigRational {
    series
        .terms(weight)
        .expect("requested truncation")
        .find_map(|(s, _, z, c)| (s == s_power && z == indices).then_some(c.clone()))
        .unwrap_or_default()
}

#[test]
fn disk_beta_function_coefficients() {
    let disk = veneziano(12);
    assert_eq!(disk.coefficient(0), Some(Expr::integer(1)));
    assert_eq!(disk.coefficient(1), Some(Expr::integer(0)));
    assert_eq!(disk.coefficient(13), None);
    assert_eq!(coefficient(&disk, 2, 1, &[2]), -BigRational::one());
    assert_eq!(
        coefficient(&disk, 4, 2, &[4]),
        BigRational::new((-3).into(), 2.into())
    );
    assert_eq!(
        coefficient(&disk, 4, 2, &[2, 2]),
        BigRational::new(1.into(), 2.into())
    );
    assert_eq!(
        coefficient(&disk, 12, 6, &[2; 6]),
        BigRational::new(1.into(), 720.into())
    );
    assert_eq!(
        coefficient(&disk, 12, 6, &[12]),
        BigRational::from_integer((-77).into())
    );
}

#[test]
fn sphere_gamma_ratio_coefficients() {
    let sphere = virasoro_shapiro(12);
    assert!(sphere.terms(4).expect("in range").next().is_none());
    assert_eq!(
        coefficient(&sphere, 3, 1, &[3]),
        BigRational::from_integer((-2).into())
    );
    assert_eq!(
        coefficient(&sphere, 6, 3, &[3, 3]),
        BigRational::from_integer(4.into())
    );
    assert_eq!(
        coefficient(&sphere, 8, 2, &[3, 5]),
        BigRational::from_integer(4.into())
    );
    assert_eq!(
        coefficient(&sphere, 10, 2, &[5, 5]),
        BigRational::from_integer(2.into())
    );
    for n in 1..=12 {
        for (s, t, z, c) in sphere.terms(n).expect("in range") {
            assert!(s > 0 && t > 0 && !c.is_zero());
            assert!(z.iter().all(|index| !index.is_multiple_of(2)));
            assert_eq!(coefficient(&sphere, n, t, z), *c);
        }
    }
}

/// Coefficientwise in Q[s,t]: no numerical specialization can hide an incorrect crossing term.
#[test]
fn the_single_valued_disk_is_the_sphere_through_weight_eight() {
    use super::mzv::motivic::FAlphabet;

    assert_eq!(veneziano(14).single_valued(), virasoro_shapiro(14));

    let disk = veneziano(8);
    let sphere = virasoro_shapiro(8);
    for n in 0..=8 {
        let f_coefficients = |series: &FormFactorSeries| {
            let mut polynomials = vec![FAlphabet::default(); n as usize + 1];
            for (s_power, _, indices, c) in series.terms(n).expect("in range") {
                let value = FAlphabet::zeta_product(indices).expect("total weight at most eight");
                polynomials[s_power as usize] += &value.scaled(c);
            }
            polynomials
        };
        let open = f_coefficients(&disk);
        let closed = f_coefficients(&sphere);
        for (s_power, (a, b)) in open.iter().zip(closed).enumerate() {
            assert_eq!(a.single_valued(), b, "weight {n}, s power {s_power}");
        }
    }
}

#[test]
fn five_point_chy_residue_matrix_inverts_the_klt_kernel() {
    use super::{
        chy::ChyKinematics,
        klt::{Mandelstam, MomentumKernel},
    };

    let matrix = [
        [0, -5, -11, 3, 13],
        [-5, 0, 6, 3, -4],
        [-11, 6, 0, 4, 1],
        [3, 3, 4, 0, -10],
        [13, -4, 1, -10, 0],
    ];
    let invariants = Mandelstam::new(
        matrix
            .map(|row| row.map(|n| BigRational::from_integer(n.into())).to_vec())
            .to_vec(),
    )
    .expect("massless conserving matrix");
    let chy = ChyKinematics::new(&invariants).expect("five legs");
    let solutions = chy.rational_solutions().expect("simple rational roots");
    assert_eq!(solutions.len(), 2);
    let permutations = [[1, 2], [2, 1]];
    for p in permutations {
        for q in permutations {
            let mut product = BigRational::zero();
            for r in permutations {
                let left = [0, p[0], p[1], 3, 4];
                let right = [0, r[0], r[1], 4, 3];
                let residue: BigRational = solutions
                    .iter()
                    .map(|z| {
                        chy.double_partial_residue(z, &left, &right)
                            .expect("nonsingular solution")
                    })
                    .sum();
                let kernel = MomentumKernel::new(5, 0, &r, &q)
                    .expect("valid permutations")
                    .evaluate(&invariants)
                    .expect("five legs");
                product += residue * kernel;
            }
            // det(∂E/∂z) with these opposing KLT tails gives −S^{-1} at five points.
            assert_eq!(
                product,
                if p == q {
                    -BigRational::one()
                } else {
                    BigRational::zero()
                }
            );
        }
    }
}
