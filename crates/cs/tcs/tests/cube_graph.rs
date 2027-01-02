//! Independent identities spanning the Boolean, graph, and algebraic engines.
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_tcs::{
    TcsError, TcsLimits,
    boolean::BooleanFunction,
    spectral_graph::{WeightedGraph, tutte_polynomial},
};

#[test]
fn cube_dirichlet_energy_and_kirchhoff_agree_with_spectral_formulas() -> Result<(), TcsError> {
    let limits = TcsLimits::default();
    for n in 1..=3u32 {
        let size = 1usize << n;
        let edges = (0..size)
            .flat_map(|x| {
                (0..n).filter_map(move |i| {
                    let y = x ^ (1 << i);
                    (x < y).then_some((x, y, BigRational::one()))
                })
            })
            .collect();
        let graph = WeightedGraph::new(size, edges)?;
        let laplacian = graph.laplacian(limits)?;
        let values = (0..size)
            .map(|x| BigRational::new((x * x + 2).into(), (x + 1).into()))
            .collect::<Vec<_>>();
        let cube = BooleanFunction::from_rational_values(values.clone(), &limits)?;
        let energy: BigRational = laplacian
            .iter()
            .zip(&values)
            .map(|(row, fx)| {
                fx * row
                    .iter()
                    .zip(&values)
                    .map(|(l, fy)| l * fy)
                    .sum::<BigRational>()
            })
            .sum();
        assert_eq!(
            energy,
            BigRational::from_integer((2 * size).into()) * cube.fourier(&limits)?.total_influence()
        );

        // Nonconstant Walsh characters diagonalize L, with eigenvalue 2|S|.
        let kirchhoff = (1..size).fold(BigRational::one(), |p, mask| {
            p * BigRational::from_integer((2 * mask.count_ones()).into())
        }) / BigRational::from_integer(size.into());
        assert_eq!(graph.spanning_tree_weight(limits)?, kirchhoff);
        let tutte = tutte_polynomial(&graph, limits)?;
        assert_eq!(
            tutte.terms().fold(BigRational::zero(), |a, (_, c)| a + c),
            kirchhoff
        );
    }
    Ok(())
}
