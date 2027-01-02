//! Compare the sparse invariant path with dense Smith certificates and known spaces.

use num_bigint::BigInt;
use num_traits::{One, Zero};
use symrs_algebra::linear::normal_forms::{
    NormalFormError, NormalFormLimits, SparseIntegerMatrix, integer_smith_form,
};

use crate::TopologyError;
use crate::complex::{CellularChains, SimplicialComplex};
use crate::field::RationalField;
use crate::homology::{
    cyclic_homology, field_homology, integer_cohomology, integer_cohomology_with_limits,
    integer_homology, integer_homology_with_limits, modular_homology,
};

#[test]
fn sparse_homology_matches_dense_smith_on_small_complexes() {
    let triangles = [
        [0, 1, 2],
        [0, 2, 3],
        [0, 1, 3],
        [1, 2, 3],
        [0, 2, 4],
        [2, 3, 4],
    ];
    for mask in 0..1 << triangles.len() {
        let facets = triangles
            .iter()
            .enumerate()
            .filter(|(i, _)| mask & (1 << i) != 0)
            .map(|(_, facet)| facet.to_vec());
        let complex = SimplicialComplex::new(facets).unwrap();
        compare_dense(&complex.cellular_chains().unwrap());
    }
    for complex in [
        SimplicialComplex::real_projective_plane().unwrap(),
        SimplicialComplex::klein_bottle().unwrap(),
    ] {
        compare_dense(&complex.cellular_chains().unwrap());
        let edge = SimplicialComplex::new([complex.simplices(1)[0].clone()]).unwrap();
        compare_dense(&complex.relative_chains(&edge).unwrap());
    }
    for grid in [&[2, 3][..], &[1, 2, 1], &[1, 1, 1, 1]] {
        compare_dense(&CellularChains::cubical_grid(grid).unwrap());
    }
    compare_dense(&degree_disk(5, 3, true));
}

fn compare_dense(chains: &CellularChains) {
    let mut factors = vec![Vec::<BigInt>::new()];
    for degree in 1..chains.cell_counts().len() {
        let matrix = chains.try_boundary(degree).unwrap().unwrap();
        let (diagonal, left, right) = integer_smith_form(matrix).unwrap();
        assert_eq!(
            left.multiply(matrix).unwrap().multiply(&right).unwrap(),
            diagonal
        );
        let image: Vec<_> = (0..matrix.rows().min(matrix.cols()))
            .map(|i| diagonal[(i, i)].clone())
            .filter(|x| !x.is_zero())
            .collect();
        assert_eq!(
            chains
                .sparse_boundary(degree)
                .unwrap()
                .smith_factors()
                .unwrap(),
            image
        );
        factors.push(image);
    }
    factors.push(Vec::new());
    for (degree, &count) in chains.cell_counts().iter().enumerate() {
        let (outgoing, incoming) = (&factors[degree], &factors[degree + 1]);
        let betti = count - outgoing.len() - incoming.len();
        let homology = integer_homology(chains, degree).unwrap();
        let cohomology = integer_cohomology(chains, degree).unwrap();
        assert_eq!(homology.betti(), betti);
        assert_eq!(cohomology.betti(), betti);
        assert_eq!(
            homology.torsion(),
            &incoming[incoming.partition_point(One::is_one)..]
        );
        assert_eq!(
            cohomology.torsion(),
            &outgoing[outgoing.partition_point(One::is_one)..]
        );
        assert_eq!(
            field_homology(chains, degree, RationalField).unwrap(),
            betti
        );
        for prime in [2u64, 3, 5] {
            let extra = incoming
                .iter()
                .chain(outgoing)
                .filter(|x| (*x % prime).is_zero())
                .count();
            assert_eq!(
                modular_homology(chains, degree, prime).unwrap(),
                betti + extra
            );
        }
    }
}

#[test]
fn cubical_grids_scale_beyond_dense_entry_budgets() {
    for lengths in [&[8, 8][..], &[24, 24], &[56, 56], &[8, 8, 8]] {
        let chains = CellularChains::cubical_grid(lengths).unwrap();
        let total: usize = lengths.iter().map(|n| 2 * n + 1).product();
        assert_eq!(chains.cell_counts().iter().sum::<usize>(), total);
        for (degree, &count) in chains.cell_counts().iter().enumerate() {
            if let Some(boundary) = chains.sparse_boundary(degree) {
                assert_eq!(boundary.triplets().count(), 2 * degree * count);
            }
            let group = integer_homology(&chains, degree).unwrap();
            assert_eq!(group.betti(), usize::from(degree == 0));
            assert!(group.torsion().is_empty());
        }
        assert_eq!(modular_homology(&chains, 1, 2).unwrap(), 0);
    }
}

#[test]
fn subdivisions_preserve_surface_torsion_at_thousands_of_cells() {
    for (mut surface, rank) in [
        (SimplicialComplex::real_projective_plane().unwrap(), 0),
        (SimplicialComplex::klein_bottle().unwrap(), 1),
    ] {
        let initial = surface.simplices(2).len();
        for level in 1..=3 {
            surface = surface.barycentric_subdivision().unwrap();
            let chains = surface.cellular_chains().unwrap();
            let faces = initial * 6usize.pow(level);
            assert_eq!(chains.cell_counts()[2], faces);
            assert_eq!(
                chains.sparse_boundary(2).unwrap().triplets().count(),
                3 * faces
            );
            let h1 = integer_homology(&chains, 1).unwrap();
            assert_eq!(h1.betti(), rank);
            assert_eq!(h1.torsion(), &[BigInt::from(2)]);
        }
    }
}

#[test]
fn lens_and_moore_chains_retain_composite_torsion_after_subdivision() {
    for (order, lens) in [(9, true), (12, false)] {
        let chains = degree_disk(128, order, lens);
        assert!(chains.cell_counts().iter().sum::<usize>() > 2000);
        let h1 = integer_homology(&chains, 1).unwrap();
        assert_eq!(h1.betti(), 0);
        assert_eq!(h1.torsion(), &[BigInt::from(order)]);
        assert_eq!(integer_cohomology(&chains, 2).unwrap(), h1);
        assert_eq!(
            integer_homology(&chains, 3).unwrap().betti(),
            usize::from(lens)
        );
        assert_eq!(modular_homology(&chains, 2, 3).unwrap(), 1);
        assert_eq!(modular_homology(&chains, 2, 5).unwrap(), 0);
    }
}

// Fan-triangulate the disk attached by the degree-p map to a subdivided circle.
// This is M(Z/p,1), also the 2-skeleton of L(p,1); its top cell has zero boundary.
fn degree_disk(n: usize, p: usize, lens: bool) -> CellularChains {
    let triangles = n * p;
    let edges = n + triangles;
    let rim = (0..n).flat_map(|i| [(i, i, -1), ((i + 1) % n, i, 1)]);
    let radii = (0..triangles).flat_map(|i| [(n, n + i, -1), (i % n, n + i, 1)]);
    let faces = (0..triangles).flat_map(|i| {
        [
            (n + i, i, 1),
            (i % n, i, 1),
            (n + (i + 1) % triangles, i, -1),
        ]
    });
    let integral = |(row, col, sign): (usize, usize, i32)| (row, col, BigInt::from(sign));
    let mut counts = vec![n + 1, edges, triangles];
    let mut maps = vec![
        SparseIntegerMatrix::from_triplets(n + 1, edges, rim.chain(radii).map(integral)).unwrap(),
        SparseIntegerMatrix::from_triplets(edges, triangles, faces.map(integral)).unwrap(),
    ];
    if lens {
        counts.push(1);
        maps.push(SparseIntegerMatrix::from_triplets(triangles, 1, []).unwrap());
    }
    CellularChains::from_sparse(counts, maps).unwrap()
}

#[test]
fn sparse_chains_observe_reduction_limits_and_cancellation() {
    let complex = SimplicialComplex::real_projective_plane().unwrap();
    let chains = complex.cellular_chains().unwrap();
    let limits = NormalFormLimits::unbounded();
    assert_eq!(
        integer_homology_with_limits(&chains, 1, limits.with_max_matrix_entries(30)).unwrap(),
        integer_homology(&chains, 1).unwrap()
    );
    assert!(matches!(
        integer_homology_with_limits(&chains, 1, limits.with_max_matrix_entries(29)),
        Err(TopologyError::NormalForm(NormalFormError::MatrixEntries {
            limit: 29
        }))
    ));
    assert!(matches!(
        integer_cohomology_with_limits(&chains, 2, limits.with_max_coefficient_bits(0)),
        Err(TopologyError::NormalForm(
            NormalFormError::CoefficientBits { limit: 0 }
        ))
    ));
    assert!(matches!(
        integer_homology_with_limits(&chains, 1, limits.with_max_operations(0)),
        Err(TopologyError::NormalForm(NormalFormError::Operations {
            limit: 0
        }))
    ));
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    symrs_core::with_cancellation(&token, || {
        assert!(matches!(
            CellularChains::cubical_grid(&[2, 2]),
            Err(TopologyError::Cancelled(_))
        ));
        assert!(matches!(
            complex.cellular_chains(),
            Err(TopologyError::NormalForm(NormalFormError::Cancelled(_)))
        ));
        assert!(matches!(
            integer_homology(&chains, 1),
            Err(TopologyError::NormalForm(NormalFormError::Cancelled(_)))
        ));
        assert!(matches!(
            modular_homology(&chains, 1, 3),
            Err(TopologyError::Cancelled(_))
        ));
    });
}

#[test]
fn sparse_composites_check_the_last_column_even_when_dense_storage_overflows() {
    let last = usize::MAX - 1;
    let a = BigInt::from(1u8) << 256usize;
    let lower = SparseIntegerMatrix::from_triplets(1, 2, [(0, 0, a.clone()), (0, 1, -&a)]).unwrap();
    let upper = |delta: i32| {
        SparseIntegerMatrix::from_triplets(
            2,
            usize::MAX,
            [
                (0, last, a.clone()),
                (1, last, a.clone()),
                (1, last, delta.into()),
            ],
        )
        .unwrap()
    };
    let counts = vec![1, 2, usize::MAX];
    assert_eq!(
        CellularChains::from_sparse(counts.clone(), vec![lower.clone(), upper(1)]),
        Err(TopologyError::BoundarySquared { degree: 2 })
    );
    let chains = CellularChains::from_sparse(counts, vec![lower, upper(0)]).unwrap();
    assert_eq!(chains.sparse_boundary(2).unwrap().shape(), (2, usize::MAX));
    assert!(matches!(
        chains.try_boundary(2),
        Err(TopologyError::MatrixShape(_))
    ));
    assert_eq!(chains.try_boundary(0), Ok(None));
    assert!(chains.sparse_boundary(3).is_none());
    assert_eq!(integer_homology(&chains, 1).unwrap().torsion(), &[a]);
    assert_eq!(
        integer_homology(&chains, 2).unwrap().betti(),
        usize::MAX - 1
    );
    assert_eq!(modular_homology(&chains, 1, 2).unwrap(), 2);
    assert_eq!(
        cyclic_homology(&chains, 2, &2.into()),
        Err(TopologyError::SizeOverflow)
    );
}
