//! Exact equilibria for published mass-action networks and explicitly labeled adaptations.
//! Rates are chosen for rational certificates unless a source parameter set is stated.
//! The oracle constructs the vanishing ideal of the independently derived torus roots.
//! Saturation discards components on coordinate hyperplanes, not negative roots or
//! boundary points in the closure of positive-dimensional components.

use std::collections::HashMap;

use num_rational::BigRational;
use num_traits::{Signed, Zero};
use symrs::math::SymbolicMatrixLimits;
use symrs::real_geometry::CadLimits;
use symrs::real_geometry::formula::{RealFormula, RelationOp};
use symrs::{Expr, Polynomial, RealAlgebraic, Symbol};
use symrs_algebra::ideal::commutative::{eliminate_variables, ideal_saturation};
use symrs_algebra::ideal::ideals::{ModuleIdealLimits, PolynomialIdeal};
use symrs_crnt::deficiency::{DeficiencyAnalysis, DeficiencyTheorem, classify_deficiency_theorems};
use symrs_crnt::dynamics::{HurwitzAnalysis, SteadyStateSystem, reduced_jacobian};
use symrs_crnt::network::{Reaction, ReactionNetwork};

#[test]
fn schlogl_has_three_positive_roots_but_fails_the_deficiency_sum_hypothesis() {
    // Schlögl (1972), second model, DOI:10.1007/BF01379769; reservoirs chemostatted.
    // 24 - 26x + 9x² - x³ = -(x-2)(x-3)(x-4). Its outer roots attract.
    let net = network([
        ("0 -> X", 24),
        ("X -> 0", 26),
        ("2X -> 3X", 9),
        ("3X -> 2X", 1),
    ]);
    assert_structure(
        &net,
        1,
        1,
        true,
        &[(0, 1), (0, 1)],
        DeficiencyTheorem::Inconclusive,
    );
    assert_eq!(
        assert_class(&net, ["X"], [1], &[(1, [2]), (1, [3]), (1, [4])], &[]),
        3
    );
    let system = SteadyStateSystem::new(&net, SymbolicMatrixLimits::default()).unwrap();
    assert_eq!(
        system
            .count_positive_steady_states(CadLimits::default())
            .unwrap(),
        3
    );
    assert!(
        system
            .decide_multistationarity(CadLimits::default())
            .unwrap()
            .is_true()
    );
    for (x, negative_slope) in [(2, 2), (3, -1), (4, 2)] {
        assert_characteristic(&net, ["X"], (1, [x]), &[(negative_slope, 1)]);
    }
}

#[test]
fn edelstein_has_two_attractors_in_one_conserved_class() {
    // Edelstein (1970), DOI:10.1016/0022-5193(70)90118-9; topology reproduced
    // in DOI:10.1371/journal.pone.0010823. With b+c=252, c=(a+1)b/2,
    // so b=504/(a+3). Then (a+3)a' = -(a-3)(a-4)(a-21).
    let net = network([
        ("A -> 2A", 31),
        ("2A -> A", 1),
        ("A+B -> C", 1),
        ("C -> A+B", 1),
        ("C -> B", 1),
        ("B -> C", 1),
    ]);
    assert_structure(
        &net,
        2,
        1,
        true,
        &[(0, 1), (0, 1)],
        DeficiencyTheorem::Inconclusive,
    );
    let roots = [(1, [3, 84, 168]), (1, [4, 72, 180]), (1, [21, 21, 231])];
    assert_eq!(
        assert_class(&net, ["A", "B", "C"], [1, 1, 251], &roots, &[]),
        3
    );
    // In coordinates (a,b), the trace is 28-3a-b. The determinant at a root
    // is the derivative of (a-3)(a-4)(a-21), hence signs +, -, +.
    for (point, (negative_trace, det)) in roots.into_iter().zip([(65, 18), (56, -17), (56, 306)]) {
        assert_characteristic(
            &net,
            ["A", "B", "C"],
            point,
            &[(negative_trace, 1), (det, 1)],
        );
    }
}

#[test]
fn cyclic_isomerization_satisfies_the_weakly_reversible_deficiency_zero_theorem() {
    // The cyclic first-order motif as a deficiency-zero control (Feinberg 1987,
    // DOI:10.1016/0009-2509(87)80099-4): a=2b=3c and a+b+c=11.
    let net = network([("A -> B", 1), ("B -> C", 2), ("C -> A", 3)]);
    assert_structure(
        &net,
        2,
        0,
        true,
        &[(0, 1)],
        DeficiencyTheorem::DeficiencyZeroComplexBalanced,
    );
    assert_eq!(
        assert_class(&net, ["A", "B", "C"], [9, 1, 1], &[(1, [6, 3, 2])], &[]),
        1
    );
}

#[test]
fn irreversible_michaelis_menten_has_no_positive_equilibrium() {
    // Michaelis–Menten single-enzyme motif, with the Briggs–Haldane elementary
    // steps (1925), DOI:10.1042/bj0190338. P'=c forces c=0, then e*s=0.
    // The class e+c=2, s+c+p=3 forces e=2, s=0 and p=3.
    let net = network([("E+S -> C", 2), ("C -> E+S", 1), ("C -> E+P", 1)]);
    assert_structure(
        &net,
        2,
        0,
        false,
        &[(0, 1)],
        DeficiencyTheorem::DeficiencyZeroNoPositiveSteadyState,
    );
    assert_eq!(
        assert_class(
            &net,
            ["C", "E", "P", "S"],
            [1, 1, 1, 1],
            &[],
            &[(1, [0, 2, 3, 0])]
        ),
        0
    );
}

#[test]
fn reversible_deficiency_one_chain_has_one_positive_root_not_two() {
    // Control constructed from Feinberg's deficiency-one hypotheses (1987,
    // DOI:10.1016/0009-2509(87)80099-4), not a quoted parameter example.
    // A single terminal strong linkage class has δ₁=δ=1. The residual
    // 3+2x-x²=-(x-3)(x+1) retains both roots after saturation.
    let net = network([("0 -> X", 3), ("X -> 0", 1), ("X -> 2X", 3), ("2X -> X", 1)]);
    assert_structure(
        &net,
        1,
        1,
        true,
        &[(1, 1)],
        DeficiencyTheorem::DeficiencyOneUnique,
    );
    assert_eq!(
        assert_class(&net, ["X"], [1], &[(1, [3]), (1, [-1])], &[]),
        1
    );
    let system = SteadyStateSystem::new(&net, SymbolicMatrixLimits::default()).unwrap();
    assert_eq!(
        system
            .count_positive_steady_states(CadLimits::default())
            .unwrap(),
        1
    );
    assert!(
        !system
            .decide_multistationarity(CadLimits::default())
            .unwrap()
            .is_true()
    );
}

#[test]
fn nonweak_deficiency_one_does_not_guarantee_existence() {
    // Constructed companion to the reversible control. The only terminal class
    // is {2X}; δ₁=δ=1 still holds, but x'=3+x has only the negative root -3.
    let net = network([("0 -> X", 1), ("X -> 2X", 1), ("0 -> 2X", 1)]);
    assert_structure(
        &net,
        1,
        1,
        false,
        &[(1, 1)],
        DeficiencyTheorem::DeficiencyOneConditional,
    );
    assert_eq!(assert_class(&net, ["X"], [1], &[(1, [-3])], &[]), 0);
    let system = SteadyStateSystem::new(&net, SymbolicMatrixLimits::default()).unwrap();
    assert_eq!(
        system
            .count_positive_steady_states(CadLimits::default())
            .unwrap(),
        0
    );
}

#[test]
fn shinar_feinberg_acr_motif_preserves_a_only_when_positive_states_exist() {
    // Shinar & Feinberg (2010), Eq. (1), DOI:10.1126/science.1183372: the toy
    // model motivating the EnvZ–OmpR application, not the full molecular system.
    // b'=2b(a-3); for a+b=T the nonboundary root is (3,T-3).
    let net = network([("A+B -> 2B", 2), ("B -> A", 6)]);
    assert_structure(
        &net,
        1,
        1,
        false,
        &[(0, 1), (0, 1)],
        DeficiencyTheorem::Inconclusive,
    );
    for total in [2, 5, 8] {
        let roots = [(1, [3, total - 3])];
        assert_eq!(
            assert_class(&net, ["A", "B"], [1, total - 1], &roots, &[(1, [total, 0])]),
            usize::from(total > 3),
        );
    }
    // At T=3 both branches meet on b=0; the double boundary root is removed.
    assert_eq!(
        assert_class(&net, ["A", "B"], [1, 2], &[], &[(1, [3, 0])]),
        0
    );
}

#[test]
fn shinar_feinberg_conversion_control_changes_both_concentrations() {
    // The published non-ACR comparison, Eq. (4), DOI:10.1126/science.1183372.
    // Balance and the total give a=2T/3 and b=T/3.
    let net = network([("A -> B", 1), ("B -> A", 2)]);
    for total in [6, 9] {
        assert_eq!(
            assert_class(
                &net,
                ["A", "B"],
                [1, total - 1],
                &[(1, [2 * total / 3, total / 3])],
                &[]
            ),
            1
        );
    }
}

#[test]
fn goldbeter_koshland_futile_cycle_has_one_positive_state() {
    // Goldbeter & Koshland (1981), DOI:10.1073/pnas.78.11.6840, elementary
    // binding, release, and conversion. Complexes c=e*x and d=f*y;
    // equal flux c=d and equal enzyme totals e+c=f+d=2 imply e=f.
    // Off the coordinate hyperplanes x=y; substrate total 4 yields
    // 2x + 4x/(1+x)=4, or 2(x-1)(x+2)=0. Neither root has 1+x=0.
    let net = network([
        ("E+X -> C", 2),
        ("C -> E+X", 1),
        ("C -> E+Y", 1),
        ("F+Y -> D", 2),
        ("D -> F+Y", 1),
        ("D -> F+X", 1),
    ]);
    assert_eq!(
        assert_class(
            &net,
            ["C", "D", "E", "F", "X", "Y"],
            [1; 6],
            &[(1, [1; 6]), (1, [4, 4, -2, -2, -2, -2])],
            &[]
        ),
        1
    );
}

#[test]
fn distributive_dual_mapk_keeps_enzyme_sequestration_in_the_totals() {
    // Markevich et al. (2004), Fig. 1 / Scheme 1, DOI:10.1083/jcb.200308060:
    // strictly ordered cycle, common single-site intermediate. Symmetric rate
    // adaptation with binding 2, unbinding 1, catalysis 1 in each of four steps.
    // At steady state C=E*X, D=E*Y, G=F*Y, H=F*Z and C=G, D=H.
    // Equal enzyme totals 3 then imply E=F, so X=Y=Z=s on the torus.
    // Substrate total is 3s+12s/(1+2s)=7: (s-1)(6s+7)=0.
    let net = network([
        ("E+X -> C", 2),
        ("C -> E+X", 1),
        ("C -> E+Y", 1),
        ("E+Y -> D", 2),
        ("D -> E+Y", 1),
        ("D -> E+Z", 1),
        ("F+Y -> G", 2),
        ("G -> F+Y", 1),
        ("G -> F+X", 1),
        ("F+Z -> H", 2),
        ("H -> F+Z", 1),
        ("H -> F+Y", 1),
    ]);
    assert_eq!(
        assert_class(
            &net,
            ["C", "D", "E", "F", "G", "H", "X", "Y", "Z"],
            [1; 9],
            &[(1, [1; 9]), (24, [63, 63, -54, -54, 63, 63, -28, -28, -28])],
            &[]
        ),
        1
    );
}

#[test]
fn craciun_feinberg_reversible_reactor_has_three_positive_equilibria() {
    // Craciun & Feinberg (2005), Table 1.1(vii), DOI:10.1137/S0036139904440278:
    // 2A+B ⇌ 3A with explicit reversible inflow/outflow for both species.
    // a'+b'=264-22(a+b), so b=12-a. Then a'=12-22a+12a²-2a³
    // = -2(a-1)(a-2)(a-3), with b>0 at all three equilibria.
    let net = network([
        ("0 -> A", 12),
        ("A -> 0", 22),
        ("0 -> B", 252),
        ("B -> 0", 22),
        ("2A+B -> 3A", 1),
        ("3A -> 2A+B", 1),
    ]);
    assert_structure(
        &net,
        2,
        1,
        true,
        &[(0, 1), (0, 1)],
        DeficiencyTheorem::Inconclusive,
    );
    assert_eq!(
        assert_class(
            &net,
            ["A", "B"],
            [1, 1],
            &[(1, [1, 11]), (1, [2, 10]), (1, [3, 9])],
            &[]
        ),
        3
    );
}

#[test]
fn wilhelm_bistability_includes_the_stable_boundary_origin() {
    // Wilhelm (2009), Eq. (2), DOI:10.1186/1752-0509-3-90. Multiply the
    // published (8,1,1,3/2) rates by two; the phase portrait is unchanged.
    // y=x²/8 at steady state, so x'=-x(x-2)(x-6)/4; the off state
    // (0,0) and high state (6,9/2) attract, the low positive state is a saddle.
    let net = network([
        ("Y -> 2X", 16),
        ("2X -> X+Y", 2),
        ("X+Y -> Y", 2),
        ("X -> 0", 3),
    ]);
    let roots = [(2, [4, 1]), (2, [12, 9])];
    assert_eq!(
        assert_class(&net, ["X", "Y"], [1, 1], &roots, &[(1, [0, 0])]),
        2
    );
    // J=[[-4x-2y-3,32-2x],[4x,-16]] in the (x,y) coordinates.
    for (point, negative_trace, det) in [
        ((1, [0, 0]), 19, 48),
        (roots[0], 28, -32),
        (roots[1], 52, 96),
    ] {
        assert_characteristic(&net, ["X", "Y"], point, &[(negative_trace, 1), (det, 1)]);
    }
}

#[test]
fn lotka_volterra_autocatalysis_has_one_positive_equilibrium_and_origin() {
    // Lotka (1920), DOI:10.1073/pnas.6.7.410; dynamical species only.
    // x'=x(2-y), y'=y(x-3): the positive equilibrium is (3,2),
    // with trace zero and det 6 (not evidence of a Hopf bifurcation).
    let net = network([("X -> 2X", 2), ("X+Y -> 2Y", 1), ("Y -> 0", 3)]);
    assert_eq!(
        assert_class(&net, ["X", "Y"], [1, 1], &[(1, [3, 2])], &[(1, [0, 0])]),
        1
    );
    assert_characteristic(&net, ["X", "Y"], (1, [3, 2]), &[(0, 1), (6, 1)]);
}

#[test]
fn brusselator_has_one_positive_equilibrium_at_the_spectral_threshold() {
    // Prigogine & Lefever (1968), DOI:10.1063/1.1668896, chemostatted.
    // x'+y'=2-x; y'=x(5-xy), so x=2,y=5/2. Then tr J=0, det J=4.
    let net = network([
        ("0 -> X", 2),
        ("X -> Y", 5),
        ("2X+Y -> 3X", 1),
        ("X -> 0", 1),
    ]);
    assert_eq!(
        assert_class(&net, ["X", "Y"], [1, 1], &[(2, [4, 5])], &[]),
        1
    );
    assert_characteristic(&net, ["X", "Y"], (2, [4, 5]), &[(0, 1), (4, 1)]);
}

#[test]
fn selkov_glycolytic_oscillator_has_one_positive_equilibrium_at_the_spectral_threshold() {
    // Sel'kov (1968), DOI:10.1111/j.1432-1033.1968.tb00175.x; basal term in
    // the two-variable adaptation by Das & Acharyya, DOI:10.1016/j.physa.2020.125684.
    // Scale time so x' + y' = 21 − 49x and y' = 21 − y(5 + 49x²).
    // At (3/7, 3/2) the Jacobian is [[14, 14], [-63, -14]]:
    // tr J = 0 and det J = 686, the exact spectral threshold.
    let net = network([
        ("0 -> Y", 21),
        ("Y -> X", 5),
        ("2X+Y -> 3X", 49),
        ("X -> 0", 49),
    ]);
    assert_eq!(
        assert_class(&net, ["X", "Y"], [1, 1], &[(14, [6, 21])], &[]),
        1
    );
    assert_characteristic(&net, ["X", "Y"], (14, [6, 21]), &[(0, 1), (686, 1)]);
}

#[test]
fn boundary_trap_is_not_a_second_positive_equilibrium() {
    // Synthetic edge case: b'=b(a-b), a+b=2. The b=0 face is invariant
    // and contains the second nonnegative root (2,0), not a positive one.
    let net = network([("A+B -> 2B", 1), ("2B -> A+B", 1)]);
    assert_structure(
        &net,
        1,
        0,
        true,
        &[(0, 1)],
        DeficiencyTheorem::DeficiencyZeroComplexBalanced,
    );
    assert_eq!(
        assert_class(&net, ["A", "B"], [1, 1], &[(1, [1, 1])], &[(1, [2, 0])]),
        1
    );

    // The raw eliminant retains both roots; saturating by A*B before
    // eliminating A removes only the B=0 contribution.
    let limits = ModuleIdealLimits::default();
    let system = SteadyStateSystem::new(&net, SymbolicMatrixLimits::default()).unwrap();
    let totals = [Expr::integer(2)];
    let eliminate_a = [Symbol::new("A")];
    let b = Expr::symbol("B");
    let b_minus_one = Expr::add([b.clone(), Expr::integer(-1)]);
    let raw = system.eliminate(&totals, &eliminate_a, limits).unwrap();
    let raw_oracle = PolynomialIdeal::new(
        [poly(&Expr::mul([b.clone(), b_minus_one.clone()]))],
        [Symbol::new("B")],
    )
    .unwrap();
    assert_same_ideal(&raw, &raw_oracle);

    let unsaturated = system.ideal(&totals, limits).unwrap();
    let saturated =
        ideal_saturation(&unsaturated, &poly(&Expr::mul([Expr::symbol("A"), b]))).unwrap();
    let projected = eliminate_variables(&saturated, &eliminate_a).unwrap();
    let positive_oracle = PolynomialIdeal::new([poly(&b_minus_one)], [Symbol::new("B")]).unwrap();
    assert_same_ideal(&projected, &positive_oracle);
}

fn network<const R: usize>(rules: [(&str, i32); R]) -> ReactionNetwork {
    ReactionNetwork::new(rules.map(|(rule, k)| Reaction::parse(rule, Expr::integer(k)).unwrap()))
        .unwrap()
}

fn assert_structure(
    network: &ReactionNetwork,
    rank: usize,
    deficiency: usize,
    weakly_reversible: bool,
    linkage_deficiency_and_terminal_count: &[(usize, usize)],
    theorem: DeficiencyTheorem,
) {
    let analysis = DeficiencyAnalysis::new(network, SymbolicMatrixLimits::default()).unwrap();
    assert_eq!(analysis.stoichiometric_rank(), rank);
    assert_eq!(analysis.deficiency(), deficiency);
    assert_eq!(analysis.is_weakly_reversible(), weakly_reversible);
    let mut linkages: Vec<_> = analysis
        .linkage_classes()
        .map(|class| (class.deficiency(), class.terminal_classes().len()))
        .collect();
    linkages.sort_unstable();
    assert_eq!(linkages, linkage_deficiency_and_terminal_count);
    assert_eq!(classify_deficiency_theorems(&analysis), theorem);
}

/// Coordinates of a rational point as (common denominator, numerators).
type Point<const N: usize> = (i32, [i32; N]);

fn assert_class<const N: usize>(
    network: &ReactionNetwork,
    names: [&str; N],
    representative: [i32; N],
    torus_roots: &[Point<N>],
    boundary_witnesses: &[Point<N>],
) -> usize {
    let variables = names.map(Symbol::new);
    assert!(network.species().map(|s| s.symbol()).eq(&variables));
    let system = SteadyStateSystem::new(network, SymbolicMatrixLimits::default()).unwrap();
    let values: HashMap<_, _> = variables
        .iter()
        .cloned()
        .zip(representative.map(Into::into))
        .collect();
    let totals: Vec<_> = system
        .conservation_forms()
        .map(|form| Expr::from_normalized_rational(poly(&form).evaluate(&values).unwrap()))
        .collect();
    let unsaturated = system.ideal(&totals, ModuleIdealLimits::default()).unwrap();
    let factor = poly(&Expr::mul(names.map(Expr::symbol)));
    let saturated = ideal_saturation(&unsaturated, &factor).unwrap();
    let points: Vec<_> = torus_roots
        .iter()
        .copied()
        .map(rational_coordinates)
        .collect();
    assert!(points.iter().flatten().all(|v| !v.is_zero()));
    assert_same_ideal(&saturated, &point_ideal(&variables, &points));

    let positive = system.positive_locus(&totals).unwrap();
    let mut count = 0;
    for point in points {
        let strictly_positive = point.iter().all(Signed::is_positive);
        let included = positive
            .evaluate(&sample(&variables, point), CadLimits::default())
            .unwrap();
        assert_eq!(included, strictly_positive);
        count += usize::from(included);
    }
    for &witness in boundary_witnesses {
        let point = rational_coordinates(witness);
        assert!(point.iter().all(|v| !v.is_negative()) && point.iter().any(Zero::is_zero));
        let sample = sample(&variables, point);
        assert!(
            RealFormula::And(
                unsaturated
                    .generators()
                    .into_iter()
                    .map(|equation| RealFormula::atom(equation, RelationOp::Eq))
                    .collect()
            )
            .evaluate(&sample, CadLimits::default())
            .unwrap()
        );
        assert!(!positive.evaluate(&sample, CadLimits::default()).unwrap());
    }
    count
}

fn assert_same_ideal(actual: &PolynomialIdeal, expected: &PolynomialIdeal) {
    actual.require_same_ring(expected).unwrap();
    for (source, target) in [(actual, expected), (expected, actual)] {
        for generator in source.generators() {
            assert!(
                target.contains(&generator).unwrap(),
                "unmatched ideal generator: {}",
                generator.to_expr()
            );
        }
    }
}

// A separating coordinate t gives the point ideal by the product of (t-t_i)
// and linear equations for every other coordinate using Lagrange interpolation.
// This certificate excludes additional real/complex roots without using CRNT
// equations or calling any real root solver.
fn point_ideal<const N: usize>(
    variables: &[Symbol; N],
    points: &[[BigRational; N]],
) -> PolynomialIdeal {
    if points.is_empty() {
        return PolynomialIdeal::new([poly(&Expr::integer(1))], variables.iter().cloned()).unwrap();
    }
    let pivot = (0..N)
        .find(|&coord| {
            points.iter().enumerate().all(|(i, point)| {
                points[i + 1..]
                    .iter()
                    .all(|other| other[coord] != point[coord])
            })
        })
        .expect("fixture roots need a separating coordinate");
    let var = Expr::symbol(variables[pivot].name());
    let factors: Vec<_> = points
        .iter()
        .map(|point| Expr::add([var.clone(), Expr::from_normalized_rational(-&point[pivot])]))
        .collect();
    let cardinal: Vec<_> = points
        .iter()
        .enumerate()
        .map(|(i, point)| {
            let denominator: BigRational = points
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, other)| &point[pivot] - &other[pivot])
                .product();
            Expr::mul(
                std::iter::once(Expr::from_normalized_rational(denominator.recip())).chain(
                    factors
                        .iter()
                        .enumerate()
                        .filter(|(j, _)| *j != i)
                        .map(|(_, factor)| factor.clone()),
                ),
            )
        })
        .collect();
    let mut generators = vec![poly(&Expr::mul(factors))];
    for (coord, variable) in variables
        .iter()
        .enumerate()
        .filter(|(coord, _)| *coord != pivot)
    {
        let values = points.iter().zip(&cardinal).map(|(point, basis)| {
            Expr::mul([
                Expr::from_normalized_rational(-&point[coord]),
                basis.clone(),
            ])
        });
        generators.push(poly(&Expr::add(
            std::iter::once(Expr::symbol(variable.name())).chain(values),
        )));
    }
    PolynomialIdeal::new(generators, variables.iter().cloned()).unwrap()
}

fn assert_characteristic<const N: usize>(
    network: &ReactionNetwork,
    names: [&str; N],
    point: Point<N>,
    nonleading: &[(i32, i32)],
) {
    let limits = SymbolicMatrixLimits::default();
    let restricted = reduced_jacobian(network, limits).unwrap();
    let analysis =
        HurwitzAnalysis::from_jacobian(&restricted, &Symbol::new("lambda"), limits).unwrap();
    let coefficients = analysis.coefficients();
    assert_eq!(coefficients.len(), nonleading.len() + 1);
    let sample = sample(&names.map(Symbol::new), rational_coordinates(point));
    for (coefficient, &(numerator, denominator)) in
        coefficients.zip(std::iter::once(&(1, 1)).chain(nonleading))
    {
        let difference = Expr::add([
            coefficient.to_expr(),
            Expr::from_normalized_rational(BigRational::new(
                (-numerator).into(),
                denominator.into(),
            )),
        ]);
        assert!(
            RealFormula::atom(poly(&difference), RelationOp::Eq)
                .evaluate(&sample, CadLimits::default())
                .unwrap(),
            "incorrect characteristic coefficient: {difference}"
        );
    }
}

fn rational_coordinates<const N: usize>((denominator, numerators): Point<N>) -> [BigRational; N] {
    numerators.map(|n| BigRational::new(n.into(), denominator.into()))
}

fn sample<const N: usize>(
    variables: &[Symbol; N],
    coordinates: [BigRational; N],
) -> [(Symbol, RealAlgebraic); N] {
    std::array::from_fn(|i| {
        (
            variables[i].clone(),
            RealAlgebraic::from_rational(coordinates[i].clone()).unwrap(),
        )
    })
}

fn poly(expr: &Expr) -> Polynomial {
    Polynomial::from_expr(expr).unwrap()
}
