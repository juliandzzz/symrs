use super::*;
use crate::{Expr, GroebnerLimits};

fn polynomial(terms: &[(i64, &str)]) -> Polynomial {
    Polynomial::from_expr(&Expr::add(terms.iter().map(|(coefficient, powers)| {
        Expr::mul(
            std::iter::once(Expr::integer(*coefficient))
                .chain(powers.chars().map(|v| Expr::symbol(v.to_string()))),
        )
    })))
    .unwrap()
}

// Match the actual monic rows, not just the generated ideals. Re-running
// completion on both sides would mask redundant rows and stale pivots.
fn replay(
    system: &[Polynomial],
    names: &[&str],
    parameters: &[&str],
    points: &[&[i64]],
) -> Result<usize, Error> {
    let variables = names.iter().map(Symbol::new).collect::<Vec<_>>();
    let parameters = parameters.iter().map(Symbol::new).collect::<Vec<_>>();
    let cells = comprehensive_groebner_system(system, &variables, &parameters)?;
    let mut seen = vec![false; cells.len()];
    for values in points {
        let point: HashMap<_, _> = parameters
            .iter()
            .cloned()
            .zip(values.iter().map(|&v| BigRational::from_integer(v.into())))
            .collect();
        let mut selected = None;
        for (index, cell) in cells.iter().enumerate() {
            if let Some(basis) = cell.specialize(&point)? {
                assert!(selected.replace(basis).is_none(), "overlap at {point:?}");
                seen[index] = true;
            }
        }
        let substitution = point
            .iter()
            .map(|(v, c)| (v.clone(), RationalFunction::from_rational(c.clone())))
            .collect();
        let inputs = system
            .iter()
            .map(|p| {
                RationalFunction::from_polynomial(p.clone())
                    .substitute(&substitution)?
                    .to_polynomial()
            })
            .collect::<Result<Vec<_>, _>>()?;
        let direct = ParametricIdeal::from_polynomials(
            inputs,
            &variables,
            &[],
            GroebnerLimits::unbounded(),
        )?;
        let expected = direct
            .generators()?
            .iter()
            .map(Polynomial::from_expr)
            .collect::<Result<Vec<_>, _>>()?;
        assert_eq!(selected.as_ref(), Some(&expected), "specializing {point:?}");
    }
    assert!(
        seen.iter().all(|&b| b),
        "unvisited cells: {seen:?}, {cells:?}"
    );
    Ok(cells.len())
}

#[test]
fn rank_drops_to_free_or_inconsistent_fibers() -> Result<(), Error> {
    let equation = polynomial(&[(1, "ax"), (-1, "b")]);
    assert_eq!(
        replay(
            &[equation],
            &["x"],
            &["b", "a"],
            &[&[0, 0], &[1, 0], &[-1, 2], &[0, -2]]
        )?,
        3
    );
    let equations = [
        polynomial(&[(1, "ax"), (1, "y"), (-1, "")]),
        polynomial(&[(1, "x"), (1, "ay"), (-1, "")]),
    ];
    assert_eq!(
        replay(&equations, &["y", "x"], &["a"], &[&[-1], &[0], &[1], &[2]])?,
        3
    );
    Ok(())
}

#[test]
fn nonlinear_parameter_products_and_eliminants_cover_every_cell() -> Result<(), Error> {
    let equations = [
        polynomial(&[(1, "ax"), (1, "y")]),
        polynomial(&[(1, "by"), (1, "x")]),
        polynomial(&[(1, "xy"), (-1, "")]),
    ];
    let grid: Vec<_> = (-2..=2)
        .flat_map(|a| (-2..=2).map(move |b| [a, b]))
        .collect();
    let points = grid.iter().map(|p| &p[..]).collect::<Vec<_>>();
    assert!(replay(&equations, &["x", "y"], &["a", "b"], &points)? > 1);
    let equations = [
        polynomial(&[(1, "axx"), (1, "by"), (-1, "x")]),
        polynomial(&[(1, "xy"), (-1, "y")]),
    ];
    assert!(replay(&equations, &["x", "y"], &["a", "b"], &points)? > 1);
    Ok(())
}

#[test]
fn circle_line_tangencies_and_missing_line() -> Result<(), Error> {
    let equations = [
        polynomial(&[(1, "xx"), (1, "yy"), (-1, "")]),
        polynomial(&[(1, "ax"), (-1, "b")]),
    ];
    assert!(
        replay(
            &equations,
            &["x", "y"],
            &["a", "b"],
            &[&[0, 0], &[0, 1], &[1, 1], &[1, -1], &[1, 0], &[1, 2]]
        )? >= 3
    );
    Ok(())
}

#[test]
fn pure_parameter_equations_and_nilpotents() -> Result<(), Error> {
    let system = [
        polynomial(&[(1, "aa")]),
        polynomial(&[(1, "ax")]),
        polynomial(&[(1, "b")]),
    ];
    assert_eq!(
        replay(
            &system,
            &["x"],
            &["a", "b"],
            &[&[0, 0], &[1, 0], &[0, 1], &[1, 1]]
        )?,
        3
    );
    assert_eq!(replay(&[], &["x"], &[], &[&[]])?, 1);
    assert_eq!(replay(&[Polynomial::one()], &["x"], &[], &[&[]])?, 1);
    assert!(comprehensive_groebner_system(&[], &[Symbol::new("x")], &[Symbol::new("x")]).is_err());
    Ok(())
}

#[test]
fn cancelled_partition_is_not_an_empty_system() {
    let token = symrs_core::CancellationToken::new();
    token.cancel();
    let result =
        symrs_core::with_cancellation(&token, || comprehensive_groebner_system(&[], &[], &[]));
    assert!(result.is_err());
}

#[test]
fn vanishing_pivot_does_not_disappear_after_monic_normalization() -> Result<(), Error> {
    for n in [2, 8, 24] {
        let vars = (0..n)
            .map(|i| Symbol::new(format!("x{i}")))
            .collect::<Vec<_>>();
        let generators = vars
            .iter()
            .map(|x| {
                Polynomial::from_expr(&Expr::mul([Expr::symbol("a"), Expr::symbol(x.name())]))
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let cells = comprehensive_groebner_system(&generators, &vars, &[Symbol::new("a")])?;
        assert_eq!(cells.len(), 2);
        for (value, count) in [(0, 0), (7, n)] {
            let point =
                HashMap::from([(Symbol::new("a"), BigRational::from_integer(value.into()))]);
            let rows = cells
                .iter()
                .map(|cell| cell.specialize(&point))
                .collect::<Result<Vec<_>, _>>()?
                .into_iter()
                .flatten()
                .collect::<Vec<_>>();
            assert_eq!(rows.len(), 1);
            assert_eq!(rows[0].len(), count);
        }
    }
    Ok(())
}

#[test]
fn conic_and_linear_incidence_split_on_products_of_parameters() -> Result<(), Error> {
    let system = [
        polynomial(&[(1, "axx"), (1, "byy"), (-1, "")]),
        polynomial(&[(1, "ax"), (1, "by"), (-1, "")]),
    ];
    let grid: Vec<_> = (-2..=2)
        .flat_map(|a| (-2..=2).map(move |b| [a, b]))
        .collect();
    let points = grid.iter().map(|p| &p[..]).collect::<Vec<_>>();
    assert!(replay(&system, &["x", "y"], &["a", "b"], &points)? > 3);
    Ok(())
}
