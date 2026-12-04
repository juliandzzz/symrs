use super::*;

#[test]
fn exact_anisotropic_fresnel_determinant_has_no_degree_six_term() {
    let [[a, b, c], [d, e, f], [g, h, i]] =
        names([["a", "b", "c"], ["d", "e", "f"], ["g", "h", "i"]]);
    let eps = [[a, b, c], [d, e, f], [g, h, i]];
    let mu_inv = names([["p", "q", "r"], ["s", "t", "u"], ["v", "w", "y"]]);
    let n = ["n_x", "n_y", "n_z"].map(Expr::symbol);
    let det = fresnel_determinant(&eps, &mu_inv, &n).unwrap();
    let poly = symrs_algebra::Polynomial::from_expr(&det).unwrap();
    let degree = poly
        .terms()
        .map(|(powers, _)| {
            powers
                .iter()
                .zip(poly.variables())
                .filter(|(_, s)| s.name().starts_with("n_"))
                .map(|(power, _)| power)
                .sum::<u32>()
        })
        .max();
    assert_eq!(degree, Some(4));
}

#[test]
fn uniaxial_sheet_product_matches_exact_determinant() {
    let [e_o, e_a, mu] = ["epsilon_o", "epsilon_a", "mu"].map(Expr::symbol);
    let n = ["x", "y", "z"].map(Expr::symbol);
    let eps = diagonal([e_o.clone(), e_o.clone(), e_a.clone()]);
    let mu_inv = diagonal(std::array::from_fn(|_| Expr::pow(mu.clone(), -1).unwrap()));
    let sheets = uniaxial_sheets(&e_o, &e_a, &mu, &n).unwrap();
    let det = fresnel_determinant(&eps, &mu_inv, &n).unwrap();
    let difference = Expr::add([
        Expr::mul([square(&mu).unwrap(), det]),
        Expr::mul([
            Expr::integer(-1),
            sheets.ordinary().clone(),
            sheets.extraordinary().clone(),
        ]),
    ]);
    assert!(expand(&difference).unwrap().is_zero());

    let n_axis = [Expr::integer(0), Expr::integer(0), Expr::symbol("z")];
    let on_axis = uniaxial_sheets(&e_o, &e_a, &mu, &n_axis).unwrap();
    assert!(
        expand(&Expr::add([
            on_axis.extraordinary().clone(),
            Expr::mul([Expr::integer(-1), e_a, on_axis.ordinary().clone()]),
        ]))
        .unwrap()
        .is_zero()
    );
}

#[test]
fn anisotropic_permeability_changes_the_transverse_modes() {
    let eps = diagonal([2, 3, 5].map(Expr::integer));
    let mu_inv = diagonal([7, 11, 13].map(Expr::integer));
    let n = [Expr::integer(0), Expr::integer(0), Expr::symbol("n")];
    let n_sq = square(&n[2]).unwrap();
    let expected = Expr::mul([
        Expr::integer(5),
        Expr::add([
            Expr::integer(2),
            Expr::mul([Expr::integer(-11), n_sq.clone()]),
        ]),
        Expr::add([Expr::integer(3), Expr::mul([Expr::integer(-7), n_sq])]),
    ]);
    assert_eq!(
        fresnel_determinant(&eps, &mu_inv, &n).unwrap(),
        expand(&expected).unwrap()
    );
}

#[test]
fn tellegen_shifts_common_index_and_chirality_splits_helicities() {
    let [epsilon, mu, tau, kappa] = [5, 5, 3, 2].map(Expr::integer);
    let medium = BiIsotropic::new(epsilon.clone(), mu.clone(), tau.clone(), kappa);
    for (helicity, expected) in [(Helicity::Positive, 6), (Helicity::Negative, 2)] {
        let index = medium.refractive_index(helicity).unwrap();
        assert_eq!(index, Expr::integer(expected));
        assert!(medium.dispersion(&index, helicity).unwrap().is_zero());
    }
    let tellegen_only = BiIsotropic::new(epsilon, mu, tau, Expr::integer(0));
    assert_eq!(
        tellegen_only.refractive_index(Helicity::Positive),
        tellegen_only.refractive_index(Helicity::Negative)
    );
    let evanescent = BiIsotropic::new(
        Expr::integer(1),
        Expr::integer(1),
        Expr::integer(2),
        Expr::integer(0),
    );
    assert!(evanescent.refractive_index(Helicity::Positive).is_err());
}

#[test]
fn uniaxial_indices_match_axis_and_transverse_limits() {
    let angle = Expr::symbol("theta");
    let [ordinary, extraordinary] = uniaxial_indices(
        &Expr::integer(4),
        &Expr::integer(9),
        &Expr::integer(1),
        &angle,
    )
    .unwrap();
    assert_eq!(ordinary, Expr::integer(2));
    let program = symrs::compile(&extraordinary.without_conditions(), ["theta"]).unwrap();
    let along_axis = program.eval_point_f64(&[0.0]).unwrap();
    let across_axis = program
        .eval_point_f64(&[std::f64::consts::FRAC_PI_2])
        .unwrap();
    assert!((along_axis - 2.0).abs() < 1e-14);
    assert!((across_axis - 3.0).abs() < 1e-14);
}

fn diagonal(values: [Expr; 3]) -> Tensor3 {
    std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            if i == j {
                values[i].clone()
            } else {
                Expr::integer(0)
            }
        })
    })
}

fn names(rows: [[&str; 3]; 3]) -> Tensor3 {
    rows.map(|row| row.map(Expr::symbol))
}
