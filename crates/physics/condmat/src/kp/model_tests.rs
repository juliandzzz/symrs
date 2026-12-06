use super::models::{
    SurfaceSymmetry, bhz_generators, bi2se3_generators, kane_mele_generators, luttinger_generators,
    surface_spin_orbit_generators,
};
use super::{GaussianRational as G, Hamiltonian, SymmetryConstraint, invariant_basis};

#[test]
fn surface_symmetry_distinguishes_rashba_and_dresselhaus() {
    let c4v = surface_spin_orbit_generators(SurfaceSymmetry::C4v).unwrap();
    let c2v = surface_spin_orbit_generators(SurfaceSymmetry::C2v).unwrap();
    check_ranks(2, 2, &c4v, [1, 1, 1]);
    check_ranks(2, 2, &c2v, [1, 2, 2]);

    let [sx, sy, _] = pauli();
    let rashba = h(2, [([1, 0], scale(-1, &sy)), ([0, 1], sx.clone())]);
    let dresselhaus = h(2, [([1, 0], sx), ([0, 1], scale(-1, &sy))]);
    let transverse_mass = h(2, [([1, 1], identity(2))]);
    assert!(covariant(&rashba, &c4v));
    assert!(covariant(&rashba, &c2v));
    assert!(covariant(&dresselhaus, &c2v));
    assert!(!covariant(&dresselhaus, &c4v));
    assert!(covariant(&transverse_mass, &c2v));
    assert!(!covariant(&transverse_mass, &c4v));
}

#[test]
fn bhz_contains_the_mass_and_one_dirac_velocity() {
    let generators = bhz_generators().unwrap();
    check_ranks(2, 4, &generators, [2, 1, 2]);
    let [x, y, z] = pauli();
    let dirac = h(
        4,
        [
            ([1, 0], tensor(&x, &z)),
            ([0, 1], tensor(&scale(-1, &y), &identity(2))),
        ],
    );
    assert!(covariant(&dirac, &generators));
    for even in [identity(4), tensor(&z, &identity(2))] {
        assert!(covariant(&h(4, [([0, 0], even.clone())]), &generators));
        assert!(covariant(
            &h(4, [([2, 0], even.clone()), ([0, 2], even)]),
            &generators
        ));
    }
    let second_velocity = h(
        4,
        [([0, 1], tensor(&x, &z)), ([1, 0], tensor(&y, &identity(2)))],
    );
    assert!(!covariant(&second_velocity, &generators));
}

#[test]
fn kane_mele_keeps_the_intrinsic_mass_and_trigonal_warping() {
    let generators = kane_mele_generators().unwrap();
    check_ranks(2, 8, &generators, [2, 1, 3]);
    let [sx, sy, sz] = pauli();
    let a = sum(&sum(&sx, &scale(-2, &sy)), &sz);
    let b = sum(&sx, &scale(-1, &sz));
    let n = sum(&sum(&sx, &sy), &sz);

    let dirac = h(
        8,
        [
            ([1, 0], time_reversed_valleys(-1, &a, &identity(2))),
            ([0, 1], time_reversed_valleys(-1, &b, &identity(2))),
        ],
    );
    let intrinsic = time_reversed_valleys(-1, &n, &n);
    let staggered = time_reversed_valleys(1, &n, &identity(2));
    assert!(covariant(&dirac, &generators));
    assert!(covariant(&h(8, [([0, 0], intrinsic.clone())]), &generators));
    assert!(!covariant(&h(8, [([0, 0], staggered)]), &generators));

    for even in [identity(8), intrinsic] {
        assert!(covariant(
            &h(8, [([2, 0], scale(3, &even)), ([0, 2], even)]),
            &generators
        ));
    }
    let quadratic_a = time_reversed_valleys(1, &a, &identity(2));
    let quadratic_b = time_reversed_valleys(1, &b, &identity(2));
    let warping = h(
        8,
        [
            ([2, 0], scale(3, &quadratic_a)),
            ([0, 2], scale(-1, &quadratic_a)),
            ([1, 1], scale(-6, &quadratic_b)),
        ],
    );
    assert!(covariant(&warping, &generators));
}

#[test]
fn bi2se3_has_independent_in_plane_and_axial_dirac_velocities() {
    let generators = bi2se3_generators().unwrap();
    check_ranks(3, 4, &generators, [2, 2, 4]);
    let [x, y, z] = pauli();
    let a = sum(&sum(&x, &scale(-2, &y)), &z);
    let b = sum(&x, &scale(-1, &z));
    let plane_dirac = h(
        4,
        [
            ([1, 0, 0], tensor(&x, &scale(3, &b))),
            ([0, 1, 0], tensor(&x, &scale(-1, &a))),
        ],
    );
    let axial_dirac = h(4, [([0, 0, 1], tensor(&y, &identity(2)))]);
    assert!(covariant(&plane_dirac, &generators));
    assert!(covariant(&axial_dirac, &generators));

    for even in [identity(4), tensor(&z, &identity(2))] {
        assert!(covariant(&h(4, [([0, 0, 0], even.clone())]), &generators));
        assert!(covariant(&h(4, [([0, 0, 2], even.clone())]), &generators));
        assert!(covariant(
            &h(4, [([2, 0, 0], scale(3, &even)), ([0, 2, 0], even.clone())]),
            &generators
        ));
        assert!(!covariant(
            &h(4, [([2, 0, 0], even.clone()), ([0, 2, 0], even)]),
            &generators
        ));
    }
}

#[test]
fn luttinger_has_scalar_diagonal_and_shear_quadratics() {
    let generators = luttinger_generators().unwrap();
    check_ranks(3, 4, &generators, [1, 0, 3]);
    let [jx, jy, jz] = six_times_spin_three_halves();
    let xx = product(&jx, &jx);
    let yy = product(&jy, &jy);
    let zz = product(&jz, &jz);
    assert_eq!(sum(&sum(&xx, &yy), &zz), scale(135, &identity(4)));
    let xy = product(&jx, &jy);
    let yx = product(&jy, &jx);
    assert_eq!(
        sum(&xy, &scale(-1, &yx)),
        jz.iter()
            .map(|row| row
                .iter()
                .map(|cell| g(0, 6) * cell.clone())
                .collect::<Vec<_>>())
            .collect::<Matrix>()
    );

    let scalar = h(
        4,
        [
            ([2, 0, 0], identity(4)),
            ([0, 2, 0], identity(4)),
            ([0, 0, 2], identity(4)),
        ],
    );
    let diagonal = h(4, [([2, 0, 0], xx), ([0, 2, 0], yy), ([0, 0, 2], zz)]);
    let shear = h(
        4,
        [
            ([1, 1, 0], sum(&xy, &yx)),
            ([1, 0, 1], sum(&product(&jx, &jz), &product(&jz, &jx))),
            ([0, 1, 1], sum(&product(&jy, &jz), &product(&jz, &jy))),
        ],
    );
    assert!(covariant(&h(4, [([0, 0, 0], identity(4))]), &generators));
    assert!(covariant(&scalar, &generators));
    assert!(covariant(&diagonal, &generators));
    assert!(covariant(&shear, &generators));
    let spin_orbit = h(4, [([1, 0, 0], jx), ([0, 1, 0], jy), ([0, 0, 1], jz)]);
    assert!(!covariant(&spin_orbit, &generators));
}

fn check_ranks(
    dimension: usize,
    bands: usize,
    generators: &[SymmetryConstraint],
    expected: [usize; 3],
) {
    let basis = invariant_basis(dimension, bands, 2, generators).unwrap();
    let mut ranks = [0; 3];
    for polynomial in basis {
        let mut degrees = polynomial
            .terms()
            .keys()
            .map(|powers| powers.iter().sum::<usize>());
        let degree = degrees
            .next()
            .expect("an invariant basis element is nonzero");
        assert!(degrees.all(|d| d == degree));
        assert!(covariant(&polynomial, generators));
        ranks[degree] += 1;
    }
    assert_eq!(ranks, expected);
}

fn covariant(h: &Hamiltonian, generators: &[SymmetryConstraint]) -> bool {
    generators
        .iter()
        .all(|generator| h.is_covariant_under(generator).unwrap())
}

fn h<const D: usize, const T: usize>(
    bands: usize,
    coefficients: [([usize; D], Matrix); T],
) -> Hamiltonian {
    Hamiltonian::new(
        D,
        bands,
        coefficients
            .into_iter()
            .map(|(powers, matrix)| (powers.into(), matrix))
            .collect(),
    )
    .unwrap()
}

fn pauli() -> [Matrix; 3] {
    [
        vec![vec![g(0, 0), g(1, 0)], vec![g(1, 0), g(0, 0)]],
        vec![vec![g(0, 0), g(0, -1)], vec![g(0, 1), g(0, 0)]],
        vec![vec![g(1, 0), g(0, 0)], vec![g(0, 0), g(-1, 0)]],
    ]
}

fn time_reversed_valleys(valley_sign: i64, orbital: &Matrix, spin: &Matrix) -> Matrix {
    let plus = tensor(orbital, spin);
    let minus_orbital = orbital
        .iter()
        .map(|row| row.iter().map(G::conjugate).collect())
        .collect();
    let minus = tensor(&scale(valley_sign, &minus_orbital), spin);
    let mut result = vec![vec![G::zero(); 8]; 8];
    for (row, (p, m)) in plus.into_iter().zip(minus).enumerate() {
        result[row][..4].clone_from_slice(&p);
        result[row + 4][4..].clone_from_slice(&m);
    }
    result
}

fn six_times_spin_three_halves() -> [Matrix; 3] {
    // Matrix elements of Σ σ_i / 2 on the three-spin symmetric subspace,
    // expressed in the model basis and scaled by six to clear denominators.
    [
        [
            [(0, 0), (3, 3), (3, 0), (0, 0)],
            [(3, -3), (-4, 0), (-2, -4), (-3, 0)],
            [(3, 0), (-2, 4), (4, 0), (3, 3)],
            [(0, 0), (-3, 0), (3, -3), (0, 0)],
        ],
        [
            [(0, 0), (3, -3), (0, -3), (0, 0)],
            [(3, 3), (4, 0), (-4, -2), (0, 3)],
            [(0, 3), (-4, 2), (-4, 0), (3, -3)],
            [(0, 0), (0, -3), (3, 3), (0, 0)],
        ],
        [
            [(9, 0), (0, 0), (0, 0), (0, 0)],
            [(0, 0), (1, 0), (2, -2), (0, 0)],
            [(0, 0), (2, 2), (-1, 0), (0, 0)],
            [(0, 0), (0, 0), (0, 0), (-9, 0)],
        ],
    ]
    .map(|m| {
        m.into_iter()
            .map(|row| row.into_iter().map(|(re, im)| g(re, im)).collect())
            .collect()
    })
}

fn g(real: i64, imaginary: i64) -> G {
    use num_rational::BigRational;
    G::new(
        BigRational::from_integer(real.into()),
        BigRational::from_integer(imaginary.into()),
    )
    .unwrap()
}

type Matrix = Vec<Vec<G>>;

fn identity(dimension: usize) -> Matrix {
    (0..dimension)
        .map(|row| {
            (0..dimension)
                .map(|column| if row == column { G::one() } else { G::zero() })
                .collect()
        })
        .collect()
}

fn scale(factor: i64, matrix: &Matrix) -> Matrix {
    matrix
        .iter()
        .map(|row| {
            row.iter()
                .map(|entry| G::from_integer(factor) * entry.clone())
                .collect()
        })
        .collect()
}

fn sum(a: &Matrix, b: &Matrix) -> Matrix {
    a.iter()
        .zip(b)
        .map(|(a, b)| {
            a.iter()
                .zip(b)
                .map(|(x, y)| x.clone() + y.clone())
                .collect()
        })
        .collect()
}

fn product(a: &Matrix, b: &Matrix) -> Matrix {
    a.iter()
        .map(|row| {
            (0..b[0].len())
                .map(|column| {
                    row.iter()
                        .zip(b)
                        .fold(G::zero(), |sum, (x, y)| sum + x.clone() * y[column].clone())
                })
                .collect()
        })
        .collect()
}

fn tensor(a: &Matrix, b: &Matrix) -> Matrix {
    let (a_rows, a_cols, b_rows, b_cols) = (a.len(), a[0].len(), b.len(), b[0].len());
    (0..a_rows * b_rows)
        .map(|row| {
            (0..a_cols * b_cols)
                .map(|column| {
                    a[row / b_rows][column / b_cols].clone()
                        * b[row % b_rows][column % b_cols].clone()
                })
                .collect()
        })
        .collect()
}
