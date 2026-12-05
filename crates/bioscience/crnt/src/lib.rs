//! Exact chemical reaction network theory for finite mass-action systems.

use symrs::real_geometry::formula::{RealFormula, RelationOp};
use symrs::{Expr, Polynomial, Symbol};

pub mod deficiency;
pub mod dynamics;
mod error;
pub mod network;
mod siphons;
mod stoichiometry;

pub use error::{CrntError, NetworkResource};

fn positive_exists(formula: RealFormula) -> Result<RealFormula, CrntError> {
    let variables = formula.free_variables();
    Ok(exists(require_positive(vec![formula], &variables)?))
}

fn exists(formula: RealFormula) -> RealFormula {
    formula
        .free_variables()
        .into_iter()
        .rev()
        .fold(formula, |body, variable| {
            RealFormula::Exists(variable, Box::new(body))
        })
}

fn require_positive<'a>(
    mut clauses: Vec<RealFormula>,
    variables: impl IntoIterator<Item = &'a Symbol>,
) -> Result<RealFormula, CrntError> {
    for variable in variables {
        clauses.push(RealFormula::atom(
            Polynomial::from_expr(&Expr::symbol(variable.name()))?,
            RelationOp::Gt,
        ));
    }
    Ok(RealFormula::And(clauses))
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap};

    use num_rational::BigRational;
    use num_traits::Signed;
    use symrs::RealAlgebraic;
    use symrs::real_geometry::CadLimits;
    use symrs::real_geometry::formula::RealFormula;
    use symrs::real_geometry::qe::decide_real_sentence;
    use symrs::{
        Expr, Polynomial, Symbol, SymbolicExprMatrix, SymbolicMatrixError, SymbolicMatrixLimits,
        differentiate,
    };
    use symrs_algebra::ideal::commutative::ideal_saturation;
    use symrs_algebra::ideal::ideals::{ModuleIdealLimits, PolynomialIdeal};
    use symrs_core::substitute;

    use super::CrntError;
    use super::deficiency::{DeficiencyAnalysis, DeficiencyTheorem, classify_deficiency_theorems};
    use super::dynamics::{
        DeterminantSign, HurwitzAnalysis, SteadyStateSystem, complex_balance_binomials,
        complex_balance_residuals, is_complex_balanced, jacobian, kinetic_laplacian,
        reduced_determinant_sign, reduced_jacobian,
    };
    use super::network::{Complex, NetworkLimits, Reaction, ReactionNetwork, Species};

    #[test]
    fn network_methods_compute_structure_and_decide_equilibria() {
        let network =
            ReactionNetwork::new([Reaction::parse("A -> B", Expr::integer(1)).unwrap()]).unwrap();
        let a = Species::new("A").unwrap();
        let b = Species::new("B").unwrap();
        assert_eq!(network.deficiency().unwrap(), 0);
        assert_eq!(
            network.conservation_laws().unwrap()[0].linear_form(),
            Expr::add([Expr::symbol("A"), Expr::symbol("B")])
        );
        assert_eq!(network.steady_state_system().unwrap().equations().len(), 2);
        assert_eq!(
            network.jacobian().unwrap().entry(1, 0).unwrap(),
            Expr::integer(1)
        );
        assert_eq!(network.minimal_siphons().unwrap(), [vec![a.clone()]]);
        assert!(matches!(
            network.minimal_siphons_with_limit(1),
            Err(CrntError::SiphonSearchLimit { .. })
        ));
        assert!(
            network
                .decide_boundary_equilibria(&[Expr::integer(1)], std::slice::from_ref(&a))
                .unwrap()
        );
        assert!(!network.decide_multistationarity().unwrap().is_true());
        let point = BTreeMap::from([
            (a.symbol().clone(), BigRational::from_integer(1.into())),
            (b.symbol().clone(), BigRational::from_integer(1.into())),
        ]);
        assert!(!network.is_complex_balanced(&point).unwrap());
        assert!(matches!(
            network.is_complex_balanced_with_limits(&point, 0),
            Err(CrntError::PointValueLimit { .. })
        ));
    }

    #[test]
    fn parsing_reduces_complexes_and_rejects_bad_rates_and_limits() {
        assert_eq!(
            "A + A + B".parse::<Complex>().unwrap(),
            "B + 2A".parse().unwrap()
        );
        assert!(matches!(
            "4294967295 A + A".parse::<Complex>(),
            Err(CrntError::StoichiometryOverflow)
        ));
        assert!("".parse::<Complex>().is_err());
        assert!(Reaction::parse("A <-> B", Expr::integer(1)).is_err());
        assert!(Reaction::parse("A -> B", Expr::integer(0)).is_err());
        assert!(Species::new("2A").is_err());
        assert!(matches!(
            ReactionNetwork::new([reaction("A -> B", Expr::symbol("A"))]),
            Err(CrntError::SpeciesParameterConflict(_))
        ));
        assert!(matches!(
            ReactionNetwork::new_with_limits(
                [reaction("A -> B", Expr::integer(1))],
                NetworkLimits::new(2, 1, 2, 0, 4)
            ),
            Err(CrntError::NetworkLimit { .. })
        ));
    }

    #[test]
    fn matrices_factor_stoichiometry_and_preserve_kinetic_orders() {
        let limits = SymbolicMatrixLimits::default();
        let network = network([
            ("2A + B -> 3B", Expr::symbol("k")),
            ("A -> A", Expr::integer(2)),
        ]);
        let n = network.stoichiometric_matrix(limits).unwrap();
        let ia = network.incidence_matrix(limits).unwrap();
        let y = network.composition_matrix(limits).unwrap();
        assert_eq!(n, y.mul(&ia).unwrap());
        let kinetic = network.kinetic_order_matrix(limits).unwrap();
        assert_eq!(kinetic.entry(0, 0).unwrap(), Expr::integer(2));
        assert_eq!(kinetic.entry(1, 0).unwrap(), Expr::integer(1));
        assert_eq!(n.entry(0, 1).unwrap(), Expr::integer(0));
        assert_eq!(
            network.rates().unwrap()[0],
            Expr::mul([Expr::symbol("k"), power("A", 2), Expr::symbol("B")])
        );
    }

    #[test]
    fn michaelis_menten_has_two_conserved_moieties_but_no_positive_steady_state() {
        let limits = SymbolicMatrixLimits::default();
        let network = network([
            ("E+S -> ES", Expr::symbol("k_f")),
            ("ES -> E+S", Expr::symbol("k_b")),
            ("ES -> E+P", Expr::symbol("k_cat")),
        ]);
        let structural = DeficiencyAnalysis::new(&network, limits).unwrap();
        assert_eq!(structural.deficiency(), 0);
        assert_eq!(structural.stoichiometric_rank(), 2);
        assert_eq!(structural.conservation_laws().len(), 2);
        assert!(
            structural
                .has_positive_conservation_law(CadLimits::default())
                .unwrap()
        );
        assert_eq!(
            classify_deficiency_theorems(&structural),
            DeficiencyTheorem::DeficiencyZeroNoPositiveSteadyState
        );
        assert!(matches!(
            complex_balance_binomials(&network, limits),
            Err(CrntError::NotWeaklyReversible)
        ));
        let forms: Vec<_> = structural
            .conservation_laws()
            .iter()
            .map(|law| law.linear_form())
            .collect();
        assert_same_polynomial(
            &forms[0],
            &Expr::add([Expr::symbol("E"), Expr::symbol("ES")]),
        );
        assert_same_polynomial(
            &Expr::add(forms),
            &Expr::add([Expr::symbol("S"), Expr::symbol("ES"), Expr::symbol("P")]),
        );
        let odes = network.mass_action_odes().unwrap();
        assert!(polynomial(Expr::add([odes[0].clone(), odes[1].clone()])).is_zero());
        assert!(polynomial(Expr::add(odes[1..].iter().cloned())).is_zero());
        let reduced = reduced_jacobian(&network, limits).unwrap();
        assert_eq!(reduced.shape(), (2, 2));
        let lambda = Symbol::new("lambda");
        let full = jacobian(&network, limits)
            .unwrap()
            .characteristic_polynomial(&lambda)
            .unwrap();
        let restricted = reduced.characteristic_polynomial(&lambda).unwrap();
        assert_same_polynomial(&full, &Expr::mul([power("lambda", 2), restricted]));
        assert_eq!(
            reduced_determinant_sign(&network, limits, CadLimits::default()).unwrap(),
            DeterminantSign::StrictlyPositive
        );
    }

    #[test]
    fn directed_triangle_is_complex_balanced_with_kirchhoff_binomials() {
        let network = network([
            ("A -> B", Expr::integer(2)),
            ("B -> C", Expr::integer(3)),
            ("C -> A", Expr::integer(4)),
        ]);
        let limits = SymbolicMatrixLimits::default();
        let structural = DeficiencyAnalysis::new(&network, limits).unwrap();
        assert!(structural.is_weakly_reversible());
        assert_eq!(
            structural
                .linkage_classes()
                .next()
                .unwrap()
                .terminal_classes()
                .len(),
            1
        );
        assert_eq!(
            classify_deficiency_theorems(&structural),
            DeficiencyTheorem::DeficiencyZeroComplexBalanced
        );
        let point = BTreeMap::from([
            (Symbol::new("A"), ratio(6, 1)),
            (Symbol::new("B"), ratio(4, 1)),
            (Symbol::new("C"), ratio(3, 1)),
        ]);
        assert!(is_complex_balanced(&network, &point, 4).unwrap());
        assert!(matches!(
            is_complex_balanced(&network, &point, 2),
            Err(CrntError::PointValueLimit { .. })
        ));
        assert!(matches!(
            is_complex_balanced(&network, &BTreeMap::new(), 4),
            Err(CrntError::MissingValue(_))
        ));
        let different_point = BTreeMap::from([
            (Symbol::new("A"), ratio(1, 1)),
            (Symbol::new("B"), ratio(1, 1)),
            (Symbol::new("C"), ratio(1, 1)),
        ]);
        assert!(!is_complex_balanced(&network, &different_point, 4).unwrap());
        let binomials = complex_balance_binomials(&network, limits).unwrap();
        assert_eq!(binomials.len(), 2);
        assert_same_polynomial(
            &binomials[0].to_expr(),
            &Expr::add([scaled(12, Expr::symbol("B")), scaled(-8, Expr::symbol("A"))]),
        );
        assert_same_polynomial(
            &binomials[1].to_expr(),
            &Expr::add([scaled(12, Expr::symbol("C")), scaled(-6, Expr::symbol("A"))]),
        );
        let a = kinetic_laplacian(&network, limits).unwrap();
        let psi = SymbolicExprMatrix::from_rows(
            ["A", "B", "C"]
                .into_iter()
                .map(|name| vec![Expr::symbol(name)])
                .collect(),
        )
        .unwrap();
        let residual = a.mul(&psi).unwrap();
        for (row, equation) in complex_balance_residuals(&network)
            .unwrap()
            .into_iter()
            .enumerate()
        {
            assert_same_polynomial(&equation.to_expr(), &residual.entry(row, 0).unwrap());
        }
    }

    #[test]
    fn graph_distinguishes_terminal_classes_from_weak_and_strong_components() {
        let network = network(
            ["A->B", "B->A", "B->C", "C->D", "D->C", "B->E", "F->F"]
                .map(|rule| (rule, Expr::integer(1))),
        );
        let data = DeficiencyAnalysis::new(&network, SymbolicMatrixLimits::default()).unwrap();
        let classes: Vec<_> = data.linkage_classes().collect();
        assert_eq!(data.terminal_class_count(), 3);
        assert_eq!(classes.len(), 2);
        assert!(!classes[0].is_strongly_connected());
        assert_eq!(
            classes[0].terminal_classes().collect::<Vec<_>>(),
            vec![&[2, 3][..], &[4][..]]
        );
        assert!(classes[1].is_strongly_connected());
        assert_eq!(
            classes[1].terminal_classes().collect::<Vec<_>>(),
            vec![&[5][..]]
        );
    }

    #[test]
    fn deficiency_one_checks_each_hypothesis_separately() {
        let classify = |rules: &[&str]| {
            let net = network(rules.iter().map(|&rule| (rule, Expr::integer(1))));
            classify_deficiency_theorems(
                &DeficiencyAnalysis::new(&net, SymbolicMatrixLimits::default()).unwrap(),
            )
        };
        assert_eq!(
            classify(&["0->X", "X->0", "X->2X", "2X->X"]),
            DeficiencyTheorem::DeficiencyOneUnique
        );
        assert_eq!(
            classify(&["0->X", "X->2X"]),
            DeficiencyTheorem::DeficiencyOneConditional
        );
        assert_eq!(
            classify(&["X->0", "X->2X"]),
            DeficiencyTheorem::Inconclusive
        );
        assert_eq!(
            classify(&["0->X", "X->0", "2X->3X", "3X->2X"]),
            DeficiencyTheorem::Inconclusive
        );
        assert_eq!(
            classify(&["0->X", "X->2X", "2X->3X"]),
            DeficiencyTheorem::Inconclusive
        );
    }

    #[test]
    fn positive_conservation_checks_the_cone_not_just_one_basis_vector() {
        let analyze = |rule| {
            DeficiencyAnalysis::new(
                &network([(rule, Expr::integer(1))]),
                SymbolicMatrixLimits::default(),
            )
            .unwrap()
        };
        let cad = CadLimits::default();
        assert!(
            analyze("C -> A+2B")
                .has_positive_conservation_law(cad)
                .unwrap()
        );
        assert!(
            !analyze("0 -> A+B+C")
                .has_positive_conservation_law(cad)
                .unwrap()
        );
    }

    #[test]
    fn conserved_total_can_be_eliminated_exactly_from_a_steady_state_ideal() {
        let network = network([("A -> B", Expr::integer(2)), ("B -> A", Expr::integer(3))]);
        let state = SteadyStateSystem::new(&network, SymbolicMatrixLimits::default()).unwrap();
        let limits = ModuleIdealLimits::default();
        let total = Expr::symbol("T");
        let projected = state
            .eliminate(std::slice::from_ref(&total), &[Symbol::new("B")], limits)
            .unwrap();
        let equation = polynomial(Expr::add([scaled(5, Expr::symbol("A")), scaled(-3, total)]));
        assert!(projected.contains(&equation).unwrap());
        assert!(matches!(
            state.ideal(&[], limits),
            Err(CrntError::TotalCount {
                expected: 1,
                actual: 0
            })
        ));
        assert_eq!(
            reduced_determinant_sign(
                &network,
                SymbolicMatrixLimits::default(),
                CadLimits::default()
            )
            .unwrap(),
            DeterminantSign::StrictlyPositive
        );
    }

    #[test]
    fn schlogl_has_three_positive_steady_states_with_two_attractors() {
        let network = schlogl([6, 1, 6, 11].map(Expr::integer));
        let limits = SymbolicMatrixLimits::default();
        let structural = DeficiencyAnalysis::new(&network, limits).unwrap();
        assert_eq!(structural.deficiency(), 1);
        assert!(structural.is_weakly_reversible());
        assert!(
            structural
                .linkage_classes()
                .all(|class| class.deficiency() == 0)
        );
        let state = SteadyStateSystem::new(&network, limits).unwrap();
        let cubic = state.equations().next().unwrap().to_expr();
        let factors = [1, 2, 3].map(|root| Expr::add([Expr::symbol("X"), Expr::integer(-root)]));
        assert_same_polynomial(&cubic, &scaled(-1, Expr::mul(factors)));
        let cad = CadLimits::default();
        assert_eq!(state.count_positive_steady_states(cad).unwrap(), 3);
        assert!(state.decide_multistationarity(cad).unwrap().is_true());
        assert_eq!(
            reduced_determinant_sign(&network, limits, cad).unwrap(),
            DeterminantSign::ChangesSign
        );
        let derivative = differentiate(&cubic, &Symbol::new("X")).unwrap();
        for (root, slope) in [(1, -2), (2, 1), (3, -2)] {
            assert_eq!(
                substitute(
                    &derivative,
                    &HashMap::from([(Expr::symbol("X"), Expr::integer(root))])
                )
                .unwrap(),
                Expr::integer(slope)
            );
        }
    }

    #[test]
    fn determinant_sign_handles_independent_and_fixed_rates_without_assuming_mixed_means_bistable()
    {
        let matrix_limits = SymbolicMatrixLimits::default();
        let parameterized = schlogl(["a", "b", "c", "d"].map(Expr::symbol));
        let no_cad = CadLimits::default().with_max_variables(0);
        assert_eq!(
            reduced_determinant_sign(&parameterized, matrix_limits, no_cad).unwrap(),
            DeterminantSign::ChangesSign
        );
        let fixed = schlogl([3, 1, 1, 3].map(Expr::integer));
        assert!(matches!(
            reduced_determinant_sign(&fixed, matrix_limits, no_cad),
            Err(CrntError::Geometry(_))
        ));
        let cad = CadLimits::default();
        assert_eq!(
            reduced_determinant_sign(&fixed, matrix_limits, cad).unwrap(),
            DeterminantSign::Nonnegative
        );
        let state = SteadyStateSystem::new(&fixed, matrix_limits).unwrap();
        assert_eq!(state.count_positive_steady_states(cad).unwrap(), 1);
        assert!(!state.decide_multistationarity(cad).unwrap().is_true());
        let on_boundary = network([("X->2X", Expr::integer(1)), ("2X->X", Expr::integer(1))]);
        let state = SteadyStateSystem::new(&on_boundary, matrix_limits).unwrap();
        assert_eq!(state.count_positive_steady_states(cad).unwrap(), 1);
    }

    #[test]
    fn brusselator_hopf_locus_has_exact_threshold_and_transversal_crossing() {
        // Chemostat A and B, and omit the external sink species D and E.
        let network = network([
            ("0 -> X", Expr::symbol("A")),
            ("X -> Y", Expr::symbol("B")),
            ("2X+Y -> 3X", Expr::integer(1)),
            ("X -> 0", Expr::integer(1)),
        ]);
        let limits = SymbolicMatrixLimits::default();
        let state = SteadyStateSystem::new(&network, limits).unwrap();
        let ideal = state.ideal(&[], ModuleIdealLimits::default()).unwrap();
        let saturated = ideal_saturation(&ideal, &polynomial(Expr::symbol("A"))).unwrap();
        let jacobian = reduced_jacobian(&network, limits).unwrap();
        let analysis =
            HurwitzAnalysis::from_jacobian(&jacobian, &Symbol::new("lambda"), limits).unwrap();
        let delta = analysis.determinants().next().unwrap().to_expr();
        let threshold = Expr::add([
            Expr::integer(1),
            power("A", 2),
            scaled(-1, Expr::symbol("B")),
        ]);
        let constant = analysis.coefficients().last().unwrap().to_expr();
        assert!(
            saturated
                .contains(&polynomial(Expr::add([
                    delta,
                    scaled(-1, threshold.clone())
                ])))
                .unwrap()
        );
        assert!(
            saturated
                .contains(&polynomial(Expr::add([
                    constant,
                    scaled(-1, power("A", 2))
                ])))
                .unwrap()
        );
        assert_eq!(
            differentiate(&threshold, &Symbol::new("B")).unwrap(),
            Expr::integer(-1)
        );
        let locus = RealFormula::And(vec![
            state.positive_locus(&[]).unwrap(),
            analysis.spectral_hopf_conditions().unwrap(),
        ]);
        for (b, satisfies) in [(5, true), (6, false)] {
            let sample = [
                ("A", ratio(2, 1)),
                ("B", ratio(b, 1)),
                ("X", ratio(2, 1)),
                ("Y", ratio(b, 2)),
            ]
            .map(|(name, value)| {
                (
                    Symbol::new(name),
                    RealAlgebraic::from_rational(value).unwrap(),
                )
            });
            assert_eq!(
                locus.evaluate(&sample, CadLimits::default()).unwrap(),
                satisfies
            );
        }
        check_brusselator_nondegeneracy(&network);
    }

    #[test]
    fn cubic_hurwitz_formula_detects_imaginary_pair_and_negative_real_root() {
        let matrix = SymbolicExprMatrix::from_rows(
            vec![vec![0, -2, 0], vec![1, 0, 0], vec![0, 0, -3]]
                .into_iter()
                .map(|row| row.into_iter().map(Expr::integer).collect())
                .collect(),
        )
        .unwrap();
        let lambda = Symbol::new("lambda");
        let limits = SymbolicMatrixLimits::default();
        let analysis = HurwitzAnalysis::from_jacobian(&matrix, &lambda, limits).unwrap();
        let determinants: Vec<_> = analysis.determinants().map(Polynomial::to_expr).collect();
        assert_eq!(determinants, [Expr::integer(3), Expr::integer(0)]);
        assert!(
            decide_real_sentence(
                &analysis.spectral_hopf_conditions().unwrap(),
                CadLimits::default()
            )
            .unwrap()
            .is_true()
        );
        assert!(matches!(
            HurwitzAnalysis::from_jacobian(
                &matrix,
                &lambda,
                SymbolicMatrixLimits {
                    max_determinant_dimension: 2,
                    ..limits
                }
            ),
            Err(CrntError::Matrix(SymbolicMatrixError::ResourceLimit { .. }))
        ));
    }

    fn check_brusselator_nondegeneracy(network: &ReactionNetwork) {
        // At B = 1+A², u = X-A and w = -A(X-A + Y-B/A) give
        // u' = -A w + F(u,w), w' = A u. Keep A F polynomial in the calculation.
        let [a, b, x, y, u, w] = ["A", "B", "X", "Y", "u", "w"].map(Expr::symbol);
        let ode = network.mass_action_odes().unwrap();
        let transform = PolynomialIdeal::new(
            [
                polynomial(Expr::add([
                    x.clone(),
                    scaled(-1, a.clone()),
                    scaled(-1, u.clone()),
                ])),
                polynomial(Expr::add([
                    Expr::mul([a.clone(), y]),
                    scaled(-1, b.clone()),
                    Expr::mul([a.clone(), u.clone()]),
                    w.clone(),
                ])),
                polynomial(Expr::add([b, Expr::integer(-1), scaled(-1, power("A", 2))])),
            ],
            ["A", "B", "X", "Y", "u", "w"].map(Symbol::new),
        )
        .unwrap();
        let scaled_f = Expr::add([
            Expr::mul([
                Expr::add([Expr::integer(1), scaled(-1, power("A", 2))]),
                power("u", 2),
            ]),
            scaled(-2, Expr::mul([a.clone(), u.clone(), w.clone()])),
            scaled(-1, Expr::mul([a.clone(), power("u", 3)])),
            scaled(-1, Expr::mul([power("u", 2), w.clone()])),
        ]);
        assert!(
            transform
                .contains(&polynomial(Expr::add([
                    Expr::mul([a.clone(), ode[0].clone()]),
                    Expr::mul([power("A", 2), w.clone()]),
                    scaled(-1, scaled_f.clone())
                ])))
                .unwrap()
        );
        assert!(
            transform
                .contains(&polynomial(Expr::add([
                    Expr::mul([a.clone(), Expr::add(ode)]),
                    Expr::mul([a, u.clone()])
                ])))
                .unwrap()
        );
        let f_uu = differentiate(
            &differentiate(&scaled_f, &Symbol::new("u")).unwrap(),
            &Symbol::new("u"),
        )
        .unwrap();
        let f_uuu = differentiate(&f_uu, &Symbol::new("u")).unwrap();
        let f_uw = differentiate(
            &differentiate(&scaled_f, &Symbol::new("u")).unwrap(),
            &Symbol::new("w"),
        )
        .unwrap();
        // The planar Lyapunov coefficient l1, multiplied by 16 A³, is strictly negative.
        let lyapunov = Expr::add([Expr::mul([power("A", 2), f_uuu]), Expr::mul([f_uw, f_uu])]);
        let lyapunov = substitute(
            &lyapunov,
            &HashMap::from([(u, Expr::integer(0)), (w, Expr::integer(0))]),
        )
        .unwrap();
        let lyapunov = polynomial(lyapunov);
        assert_same_polynomial(
            &lyapunov.to_expr(),
            &Expr::add([scaled(-2, power("A", 3)), scaled(-4, Expr::symbol("A"))]),
        );
        assert!(
            lyapunov
                .terms()
                .all(|(_, coefficient)| coefficient.is_negative())
        );
    }

    fn schlogl(rates: [Expr; 4]) -> ReactionNetwork {
        network(
            ["2X -> 3X", "3X -> 2X", "0 -> X", "X -> 0"]
                .into_iter()
                .zip(rates),
        )
    }

    fn network<'a>(rules: impl IntoIterator<Item = (&'a str, Expr)>) -> ReactionNetwork {
        ReactionNetwork::new(rules.into_iter().map(|(rule, rate)| reaction(rule, rate))).unwrap()
    }

    fn reaction(rule: &str, rate: Expr) -> Reaction {
        Reaction::parse(rule, rate).unwrap()
    }

    fn ratio(numerator: i32, denominator: i32) -> BigRational {
        BigRational::new(numerator.into(), denominator.into())
    }

    fn power(name: &str, exponent: u32) -> Expr {
        Expr::pow(Expr::symbol(name), exponent).unwrap()
    }

    fn scaled(factor: i32, expr: Expr) -> Expr {
        Expr::mul([Expr::integer(factor), expr])
    }

    fn polynomial(expr: Expr) -> Polynomial {
        Polynomial::from_expr(&expr).unwrap()
    }

    fn assert_same_polynomial(actual: &Expr, expected: &Expr) {
        assert!(
            polynomial(Expr::add([actual.clone(), scaled(-1, expected.clone())])).is_zero(),
            "{actual:?} != {expected:?}"
        );
    }
}
