//! Scalar and Hermitian SOS targets over real indeterminates.

use std::collections::{BTreeMap, BTreeSet};

use symrs::{Expr, Polynomial, PolynomialError, Symbol, SymbolicExprMatrix};

use super::{Result, SosCertificate, SosError, SosOptions};

/// Expand a rational polynomial in real variables and the exact constant `I`.
/// Reject a nonzero imaginary part or any domain restrictions.
pub fn real_polynomial(expression: &Expr) -> Result<Polynomial> {
    let (real, imaginary) = cartesian(expression)?;
    if !imaginary.is_zero() {
        return Err(SosError::Input(
            "expected a real polynomial, not a complex value",
        ));
    }
    Ok(real)
}

/// Search for a certificate of `v* H v >= 0` for all complex vectors `v`.
/// For real symmetric matrices it suffices to use real vectors.
pub fn decompose_matrix_sos(
    matrix: &SymbolicExprMatrix,
    options: SosOptions,
) -> Result<Option<SosCertificate>> {
    let (form, coords) = quadratic_form_with_coordinates(matrix, &[], &[])?;
    let n = matrix.rows();
    let hermitian_pairs = if coords.len() == 2 * n {
        let vars = form.variables();
        (0..n)
            .filter_map(|k| {
                let u = vars.binary_search(&coords[k]).ok()?;
                let v = vars.binary_search(&coords[n + k]).ok()?;
                Some((u, v))
            })
            .collect()
    } else {
        Vec::new()
    };
    super::decompose_sos_with_hermitian_pairs(&form, &hermitian_pairs, options)
}

/// Realify `H = A + I B` as `[[A, -B], [B, A]]` and construct its quadratic form.
/// The vector coordinates are fresh for the matrix and all ordered constraints,
/// and are named to sort after ordinary user variables in CAD/SMT default ordering.
/// Pass this target to scalar Putinar search and replay with the same constraints;
/// the scalar degree bound includes the two vector factors.
pub fn quadratic_form(
    matrix: &SymbolicExprMatrix,
    inequalities: &[Polynomial],
    equalities: &[Polynomial],
) -> Result<Polynomial> {
    Ok(quadratic_form_with_coordinates(matrix, inequalities, equalities)?.0)
}

/// Like [`quadratic_form`], also returning the ordered fresh vector coordinates.
pub fn quadratic_form_with_coordinates(
    matrix: &SymbolicExprMatrix,
    inequalities: &[Polynomial],
    equalities: &[Polynomial],
) -> Result<(Polynomial, Vec<Symbol>)> {
    let n = matrix.rows();
    if n == 0 || matrix.columns() != n {
        return Err(SosError::Input("expected a nonempty square matrix"));
    }
    if !matrix.domain_conditions().is_empty() {
        return Err(PolynomialError::DomainRestricted.into());
    }
    symrs_core::check_cancelled()?;
    let mut entries = BTreeMap::new();
    let mut complex = false;
    for (row, column, entry) in matrix.iter_stored() {
        let parts = cartesian(entry)?;
        complex |= !parts.1.is_zero();
        if !parts.0.is_zero() || !parts.1.is_zero() {
            entries.insert((row, column), parts);
        }
    }
    let dimension = n
        .checked_mul(if complex { 2 } else { 1 })
        .ok_or(SosError::AllocationLimit)?;
    super::check_workspace::<(Symbol, Expr)>(dimension, 1)?;
    let variables: BTreeSet<_> = matrix
        .iter_stored()
        .flat_map(|(_, _, entry)| entry.free_symbols_iter())
        .chain(
            inequalities
                .iter()
                .chain(equalities)
                .flat_map(Polynomial::variables),
        )
        .collect();
    // A suffix on the largest input symbol also orders non-ASCII and zz-prefixed names.
    let prefix = match variables.last() {
        Some(&last) if last >= &Symbol::new("zz_sos_v0") => format!("{}_sos_v", last.name()),
        _ => String::from("zz_sos_v"),
    };
    let coordinates: Vec<_> = (0..dimension)
        .map(|index| Symbol::new(format!("{prefix}{index}")))
        .collect();
    let vector: Vec<_> = coordinates
        .iter()
        .map(|symbol| Expr::symbol(symbol.name()))
        .collect();
    let (u, v) = vector.split_at(n);
    let mut terms = Vec::new();
    for (&(r, c), (a, b)) in &entries {
        symrs_core::check_cancelled()?;
        let Some((at, bt)) = entries.get(&(c, r)) else {
            return Err(SosError::Input("matrix must be symmetric or Hermitian"));
        };
        if !(a - at).is_zero() || !(b + bt).is_zero() {
            return Err(SosError::Input("matrix must be symmetric or Hermitian"));
        }
        if !a.is_zero() {
            let a = a.to_expr();
            terms.push(Expr::mul([a.clone(), u[r].clone(), u[c].clone()]));
            if complex {
                terms.push(Expr::mul([a, v[r].clone(), v[c].clone()]));
            }
        }
        if !b.is_zero() {
            // B is skew symmetric, hence v^T B u - u^T B v = 2 v^T B u.
            terms.push(Expr::mul([
                Expr::integer(2),
                b.to_expr(),
                v[r].clone(),
                u[c].clone(),
            ]));
        }
    }
    Ok((Polynomial::from_expr(&Expr::add(terms))?, coordinates))
}

fn cartesian(expression: &Expr) -> Result<(Polynomial, Polynomial)> {
    Ok(symrs::real_geometry::cartesian_polynomials(expression)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sos::{decompose_sos, putinar_certificate};
    use symrs::ExactConstant;

    fn i() -> Expr {
        Expr::exact_constant(ExactConstant::ImaginaryUnit)
    }

    fn square(x: Expr) -> Expr {
        Expr::pow(x, 2).unwrap()
    }

    #[test]
    fn conjugate_product_is_real_but_complex_and_partial_scalars_are_rejected() {
        let x = Expr::symbol("__sos_i0");
        let y = Expr::symbol("y");
        let iy = i() * y.clone();
        let z = x.clone() + iy.clone();
        let product = z.clone() * (x.clone() - iy);
        let polynomial = real_polynomial(&product).unwrap();
        let expected = Polynomial::from_expr(&(square(x.clone()) + square(y))).unwrap();
        assert_eq!(polynomial, expected);
        let options = SosOptions::default();
        let certificate = decompose_sos(&polynomial, options).unwrap().unwrap();
        assert!(certificate.verify(&expected).unwrap());
        let putinar = putinar_certificate(&polynomial, &[], &[], 2, options)
            .unwrap()
            .unwrap();
        assert!(putinar.verify(&expected, &[], &[]).unwrap());
        assert!(real_polynomial(&z).is_err());
        assert!(real_polynomial(&(i() * i() * x.clone() * Expr::pow(x, -1).unwrap())).is_err());
        assert_eq!(
            real_polynomial(&Expr::pow(i(), 6).unwrap()).unwrap(),
            Polynomial::from_expr(&Expr::integer(-1)).unwrap()
        );
    }

    #[test]
    fn sparse_matrix_uses_more_than_twelve_real_coordinates() {
        let mut rows = vec![vec![Expr::integer(0); 20]; 20];
        for (i, row) in rows.iter_mut().enumerate() {
            row[i] = Expr::integer(1);
        }
        let matrix = SymbolicExprMatrix::from_rows(rows).unwrap();
        let form = quadratic_form(&matrix, &[], &[]).unwrap();
        assert_eq!(form.variables().len(), 20);
        let certificate = decompose_matrix_sos(&matrix, SosOptions::default())
            .unwrap()
            .unwrap();
        assert!(certificate.verify(&form).unwrap());
    }

    #[test]
    fn real_rank_one_matrix_has_a_verified_square_and_fresh_coordinates() {
        let x = Expr::symbol("zz_sos_v0");
        let matrix = SymbolicExprMatrix::from_rows(vec![
            vec![square(x.clone()), x.clone()],
            vec![x.clone(), Expr::integer(1)],
        ])
        .unwrap();
        let options = SosOptions::default();
        let certificate = decompose_matrix_sos(&matrix, options).unwrap().unwrap();
        let form = quadratic_form(&matrix, &[], &[]).unwrap();
        assert!(certificate.verify(&form).unwrap());
        assert!(!certificate.verify(&Polynomial::one()).unwrap());
        let g = [Polynomial::from_expr(&Expr::symbol("zz_sos_v1")).unwrap()];
        let (shifted, coords) = quadratic_form_with_coordinates(&matrix, &g, &[]).unwrap();
        assert!(coords.iter().all(|c| *c > Symbol::new("zz_sos_v1")));
        let expected = square(x * Expr::symbol(coords[0].name()) + Expr::symbol(coords[1].name()));
        assert_eq!(shifted, Polynomial::from_expr(&expected).unwrap());
    }

    #[test]
    fn diagonal_matrix_requires_and_replays_both_domain_generators() {
        let [x, y] = ["x", "y"].map(Expr::symbol);
        let matrix = SymbolicExprMatrix::from_rows(vec![
            vec![x.clone(), Expr::integer(0)],
            vec![Expr::integer(0), y.clone()],
        ])
        .unwrap();
        let options = SosOptions::default();
        assert!(decompose_matrix_sos(&matrix, options).unwrap().is_none());
        let mut guards = [x, y].map(|entry| Polynomial::from_expr(&entry).unwrap());
        let form = quadratic_form(&matrix, &guards, &[]).unwrap();
        let certificate = putinar_certificate(&form, &guards, &[], 3, options)
            .unwrap()
            .unwrap();
        assert!(certificate.verify(&form, &guards, &[]).unwrap());
        guards.swap(0, 1);
        assert!(!certificate.verify(&form, &guards, &[]).unwrap());
    }

    #[test]
    fn matrix_preordering_recovers_exact_diagonal_and_hermitian_products() {
        use crate::certificates::{
            PositivstellensatzSosCertificate, ProofCertificate, verify_certificate,
        };
        use crate::sos::SosSparsity;

        let z = Expr::symbol("z");
        let [a, b] = [(6, 20), (42, 72)]
            .map(|(r, s)| (z.clone() - Expr::integer(r)) * (z.clone() - Expr::integer(s)));
        let p = a.clone() * b.clone();
        let ip = i() * p.clone();
        let generators = [a, b].map(|g| real_polynomial(&g).unwrap());
        for rows in [
            vec![
                vec![Expr::integer(1), Expr::integer(0)],
                vec![Expr::integer(0), p.clone()],
            ],
            vec![vec![p.clone(), ip.clone()], vec![-ip, p]],
        ] {
            let matrix = SymbolicExprMatrix::from_rows(rows).unwrap();
            let form = quadratic_form(&matrix, &generators, &[]).unwrap();
            for mode in [SosSparsity::Chordal, SosSparsity::Dense] {
                // Four dense 4-by-4 symmetric blocks fit in forty columns.
                let options = SosOptions::new(40, 1, 1)
                    .with_sparsity(mode)
                    .with_preordering(true);
                assert!(
                    putinar_certificate(&form, &generators, &[], 5, options)
                        .unwrap()
                        .is_none()
                );
                let cert = putinar_certificate(&form, &generators, &[], 6, options)
                    .unwrap()
                    .expect("exact matrix product certificate");
                assert_eq!(cert.degree_bound(), 6);
                assert_eq!(cert.product_multipliers()[0].0, [0, 1]);
                assert!(cert.verify(&form, &generators, &[]).unwrap());
                let proof =
                    PositivstellensatzSosCertificate::from_putinar(&form, &generators, &[], &cert)
                        .unwrap();
                verify_certificate(&ProofCertificate::PositivstellensatzSos(proof)).unwrap();
            }
        }
    }

    #[test]
    fn hermitian_realification_preserves_imaginary_cross_term_signs() {
        let (x, y) = (Expr::symbol("x"), Expr::symbol("y"));
        let iy = i() * y.clone();
        let matrix = SymbolicExprMatrix::from_rows(vec![
            vec![
                square(x.clone()) + square(y.clone()),
                x.clone() + iy.clone(),
            ],
            vec![x.clone() - iy, Expr::integer(1)],
        ])
        .unwrap();
        let [u, w, v, z] = std::array::from_fn(|k| Expr::symbol(format!("zz_sos_v{k}")));
        let expected =
            square(x.clone() * u.clone() + y.clone() * v.clone() + w) + square(x * v - y * u + z);
        let form = quadratic_form(&matrix, &[], &[]).unwrap();
        assert_eq!(form, Polynomial::from_expr(&expected).unwrap());
        let options = SosOptions::default();
        let certificate = decompose_matrix_sos(&matrix, options).unwrap().unwrap();
        assert!(certificate.verify(&form).unwrap());
        let certificate = putinar_certificate(&form, &[], &[], 4, options)
            .unwrap()
            .unwrap();
        assert!(certificate.verify(&form, &[], &[]).unwrap());
    }

    #[test]
    fn rejects_nonsquare_nonhermitian_and_domain_restricted_matrices() {
        let x = Expr::symbol("x");
        let partial = x.clone() * Expr::pow(x, -1).unwrap();
        for rows in [
            vec![vec![Expr::integer(1), Expr::integer(2)]],
            vec![vec![Expr::integer(1), i()], vec![i(), Expr::integer(1)]],
            vec![vec![i()]],
            vec![vec![partial]],
        ] {
            let matrix = SymbolicExprMatrix::from_rows(rows).unwrap();
            assert!(quadratic_form(&matrix, &[], &[]).is_err());
        }
    }

    #[test]
    fn hermitian_psd_matrices_succeed_under_all_tssos_modes_without_imaginary_residue() {
        use crate::sos::SosSparsity;
        let (a, b, c, d) = (
            Expr::symbol("a"),
            Expr::symbol("b"),
            Expr::symbol("c"),
            Expr::symbol("d"),
        );
        // Reproducer with unreduced I^2 in diagonal entry: a^2 - b^2 * I^2 == a^2 + b^2.
        let i2 = Expr::pow(i(), 2).unwrap();
        let h2 = SymbolicExprMatrix::from_rows(vec![
            vec![Expr::integer(1), a.clone() + i() * b.clone()],
            vec![
                a.clone() - i() * b.clone(),
                square(a.clone()) - square(b.clone()) * i2,
            ],
        ])
        .unwrap();
        // 3x3 rank-1 Hermitian PSD matrix: v v* for v = [1, a + I*b, c + I*d].
        let z1 = a.clone() + i() * b.clone();
        let z1c = a.clone() - i() * b.clone();
        let z2 = c.clone() + i() * d.clone();
        let z2c = c.clone() - i() * d.clone();
        let h3 = SymbolicExprMatrix::from_rows(vec![
            vec![Expr::integer(1), z1c.clone(), z2c.clone()],
            vec![
                z1.clone(),
                square(a.clone()) + square(b.clone()),
                z1.clone() * z2c,
            ],
            vec![z2.clone(), z2 * z1c, square(c) + square(d)],
        ])
        .unwrap();
        // Merged-component Hermitian PSD matrix: u and v share one connected component.
        let ap1 = Expr::integer(1) + a.clone();
        let bp1 = Expr::integer(1) + b.clone();
        let h_merged = SymbolicExprMatrix::from_rows(vec![
            vec![Expr::integer(1), ap1.clone() + i() * bp1.clone()],
            vec![ap1.clone() - i() * bp1.clone(), square(ap1) + square(bp1)],
        ])
        .unwrap();
        for matrix in [&h2, &h3, &h_merged] {
            let form = quadratic_form(matrix, &[], &[]).unwrap();
            for sparsity in [
                SosSparsity::Chordal,
                SosSparsity::Components,
                SosSparsity::Dense,
                SosSparsity::Auto,
            ] {
                let options = SosOptions::default().with_sparsity(sparsity);
                let cert = decompose_matrix_sos(matrix, options)
                    .unwrap()
                    .unwrap_or_else(|| panic!("expected SOS under {sparsity:?}"));
                assert!(cert.verify(&form).unwrap());
                for (_, sq) in cert.weighted_squares() {
                    let expr = sq.to_expr();
                    assert!(!expr.subexprs().any(|node| node == &i()));
                }
            }
        }
    }

    #[test]
    fn auxiliary_matrix_coordinates_sort_after_user_variables_for_cad() {
        use crate::smt::{Formula, RelationOp, SmtLimits, SmtResult, solve};
        use symrs::math::real_geometry::CadLimits;
        let r = Expr::symbol("r");
        let matrix = SymbolicExprMatrix::from_rows(vec![
            vec![Expr::integer(1), Expr::integer(-1) * r.clone()],
            vec![Expr::integer(-1) * r.clone(), square(r)],
        ])
        .unwrap();
        let (form, coords) = quadratic_form_with_coordinates(&matrix, &[], &[]).unwrap();
        assert_eq!(form.variables()[0], Symbol::new("r"));
        assert!(
            coords
                .iter()
                .all(|c| Symbol::new("r") < *c && Symbol::new("z") < *c)
        );
        // CAD decides form < 0 is UNSAT quickly when user variable r precedes aux coords.
        let formula = Formula::atom(form, RelationOp::Lt);
        let limits = SmtLimits::default().with_cad_limits(CadLimits::default().with_max_cells(500));
        assert!(matches!(solve(&formula, limits), SmtResult::Unsat));
    }
}
