//! Sparse rational identities in coordinates that are not given to the solver.

use symrs::{Polynomial, parse_expr};
use symrs_verify::certificates::{
    CertificateAudit, PositivstellensatzSosCertificate, ProofCertificate, verify_certificate,
};
use symrs_verify::sos::{
    SosError, SosOptions, SosSparsity, decompose_sos, putinar_certificate, tssos_blocks,
};

fn polynomial(source: &str) -> Polynomial {
    Polynomial::from_expr(&parse_expr(source).unwrap_or_else(|e| panic!("{e:?}: {source}")))
        .unwrap()
}

fn shifted_cycle(
    n: usize,
    degree: u32,
    perturb: bool,
) -> (Polynomial, Polynomial, Vec<Polynomial>) {
    let mut u: Vec<_> = (0..n).map(|i| format!("x{i}")).collect();
    if perturb {
        u.reverse();
        for (i, t) in u.iter_mut().enumerate() {
            *t = format!("({t} + {}/3)", 2 * i + 1);
        }
    } else {
        u[0] = "(x0-1)".into();
        u[1] = "(x1+2)".into();
    }
    let (a, b, c) = (&u[0], &u[1], &u[2]);
    let k = degree / 2 - 1;
    let mut p = vec!["1".to_owned()];
    for (i, x) in u.iter().enumerate() {
        let y = &u[(i + 1) % n];
        let z = &u[(i + 2) % n];
        let weight = if perturb {
            format!("{}/11", i + 2)
        } else {
            "1/7".into()
        };
        p.push(format!("{x}^{degree} + {weight}*({x}^{k}*{y} - {z})^2"));
    }
    if degree == 6 {
        p.push(format!(
            "({a}^2*{b}-{b}*{c}^2)^2 + ({a}*{b}^2-{a}*{c}^2)^2 + {c}^6 + ({a}*{b}*{c})^2"
        ));
    } else {
        for x in &u[..3] {
            for y in &u[..3] {
                if x != y {
                    p.push(format!("1/2*({x}*({x}^2-{y}^2))^2"));
                }
            }
        }
        p.push(format!("3*({a}*{b}*{c})^2"));
    }
    let norm = u
        .iter()
        .map(|x| format!("{x}^2"))
        .collect::<Vec<_>>()
        .join(" + ");
    let guards = [
        format!("4 - ({norm}) - 1/2*({a}*{b}+{b}*{c})"),
        format!("3 - ({a}-{b})^2 - ({b}+{c})^2"),
        format!("2 + {a} - 2*{b} + {c}"),
    ];
    let global = polynomial(&p.join(" + "));
    let weight = if perturb { "13/3" } else { "5" };
    p.push(format!(
        "{weight}*({})*(1+{a}^{}+({b}^{k}-{c})^2)",
        guards[0],
        2 * k
    ));
    p.push(format!("({})*(1+({c}^{k}+{a})^2)", guards[1]));
    p.push(format!("({})*(2+({a}^{k}-{b})^2)", guards[2]));
    (
        global,
        polynomial(&p.join(" + ")),
        guards.iter().map(|s| polynomial(s)).collect(),
    )
}

fn check_module(target: &Polynomial, guards: &[Polynomial], degree: u32, options: SosOptions) {
    let proof = putinar_certificate(target, guards, &[], degree, options)
        .unwrap()
        .expect("quadratic module");
    assert!(proof.verify(target, guards, &[]).unwrap());
    assert_eq!(proof.degree_bound(), degree);
    let witness =
        PositivstellensatzSosCertificate::from_putinar(target, guards, &[], &proof).unwrap();
    assert_eq!(
        verify_certificate(&ProofCertificate::PositivstellensatzSos(witness)).unwrap(),
        CertificateAudit::PositivstellensatzSos {
            inequalities: guards.len(),
            equalities: 0
        }
    );
}

#[test]
fn translated_cycles_replay_globally_and_with_overlapping_guards() {
    for n in 4..=6 {
        for degree in [6, 8] {
            let (global, target, guards) = shifted_cycle(n, degree, false);
            let proof = decompose_sos(&global, SosOptions::default())
                .unwrap()
                .expect("global SOS");
            assert!(proof.verify(&global).unwrap());
            assert!(proof.weighted_squares().len() > 1);
            check_module(&target, &guards, degree, SosOptions::default());
        }
    }
}

#[test]
fn sparse_search_does_not_depend_on_guard_order_or_normalization() {
    let options = SosOptions::new(512, 1, 1).with_max_steps(2_000_000);
    let cases = (4..=6).flat_map(|n| [6, 8].map(|d| (n, d, false)));
    for (n, degree, perturb) in cases.chain([(6, 8, true)]) {
        let (global, target, mut guards) = shifted_cycle(n, degree, perturb);
        let proof = decompose_sos(&global, options)
            .unwrap()
            .expect("sparse global SOS");
        assert!(proof.verify(&global).unwrap());
        guards.reverse();
        check_module(&target, &guards, degree, options);
        guards.reverse();
        for (i, guard) in guards.iter_mut().enumerate() {
            *guard = guard
                .mul(&polynomial(&format!("{}/{}", i + 2, i + 5)))
                .unwrap();
        }
        check_module(&target, &guards, degree, options);
    }
}

#[test]
fn centered_cliques_recover_non_dominant_rank_one_forms() {
    // Every two-variable principal minor vanishes. No sum of binomial rows
    // can represent this rank-one three-term Gram; its clique needs six entries.
    for k in [3, 5, 7] {
        let target = polynomial(&format!("((x-2)^{k}+2*(y+1/3)^{k}-3*(z-7/4)^{k})^2"));
        let certificate = decompose_sos(&target, SosOptions::new(9, 1, 1))
            .unwrap()
            .expect("translated clique");
        assert_eq!(certificate.basis_size(), 3);
        assert_eq!(certificate.weighted_squares().len(), 1);
        assert!(certificate.verify(&target).unwrap());
    }
}

#[test]
fn unshifted_simplex_avoids_pointwise_hull_programs_and_full_grams() {
    // C(10,4) and C(11,4) monomials fit. Neither the full Gram nor a
    // term graph containing all even products fits this column budget.
    for (n, width) in [(6, 210), (7, 330)] {
        let mut terms = vec!["1".to_owned()];
        for i in 0..n {
            let j = (i + 1) % n;
            let k = (i + 2) % n;
            terms.push(format!("x{i}^8 + {}/5*(x{i}^3*x{j}+x{k})^2", i + 1));
        }
        let p = polynomial(&terms.join(" + "));
        let options = SosOptions::new(width, 1, 1).with_max_steps(50_000);
        let certificate = decompose_sos(&p, options)
            .unwrap()
            .expect("sparse Newton rays");
        assert!(certificate.verify(&p).unwrap());
        assert_eq!(certificate.basis_size(), width);
    }
}

#[test]
fn sparse_cage_survives_when_the_simplex_exceeds_the_workspace() {
    let lacunary = polynomial("1+x^1000000");
    let proof = decompose_sos(&lacunary, SosOptions::default())
        .unwrap()
        .unwrap();
    assert_eq!(proof.basis_size(), 2);
    assert!(proof.verify(&lacunary).unwrap());
    for n in [12, 18] {
        // Degree twelve would demand C(n+6,6) Newton monomials.
        let mut terms = vec!["1".to_owned()];
        for i in 0..n {
            let j = (i + 1) % n;
            let k = (i + 3) % n;
            terms.push(format!("x{i}^12 + 2/9*(x{i}^5*x{j}-x{k})^2"));
        }
        let p = polynomial(&terms.join(" + "));
        let options = SosOptions::new(8 * n, 1, 1).with_max_steps(200_000);
        let certificate = decompose_sos(&p, options)
            .unwrap()
            .expect("visible diagonal cage");
        assert!(certificate.verify(&p).unwrap());
        assert!(certificate.basis_size() <= 3 * n + 1);
    }
}

#[test]
fn explicit_budgets_are_honored_but_not_imposed_by_default() {
    let p = polynomial("1+x^360");
    let dense = |options: SosOptions| tssos_blocks(&p, options.with_sparsity(SosSparsity::Dense));
    assert!(matches!(
        dense(SosOptions::new(16_384, 1, 1)),
        Err(SosError::ColumnLimit(16_384))
    ));
    assert_eq!(dense(SosOptions::default()).unwrap()[0].len(), 181);
}
