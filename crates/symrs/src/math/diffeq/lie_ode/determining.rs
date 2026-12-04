use std::collections::BTreeMap;

use crate::{ExprView, Polynomial, SparseMatrixLimits, SparseRationalFunctionMatrix};

use super::*;

const MAX_DEGREE: u8 = 3;
const MAX_INPUT_NODES: usize = 256;
const MAX_RATIONAL_DEGREE: u32 = 12;
const LIMITS: SparseMatrixLimits = SparseMatrixLimits {
    max_rows: 2_048,
    max_columns: 32,
    max_nonzeros: 8_192,
    max_input_entries: 8_192,
    max_field_operations: 200_000,
    max_dense_entries: 8_192,
};

pub(super) fn search(
    rhs: &Expr,
    x: &Symbol,
    y: &Symbol,
    p: Option<&Symbol>,
    ansatz: &LieAnsatz,
) -> Result<Vec<PointSymmetry>, LieOdeError> {
    let variables: Vec<_> = [x, y].into_iter().chain(p).collect();
    let (degree, denominator) = match ansatz {
        LieAnsatz::Polynomial { degree } => (*degree, Expr::integer(1)),
        LieAnsatz::Rational {
            degree,
            denominator,
        } => (*degree, denominator.clone()),
    };
    if degree > MAX_DEGREE
        || free_symbols(rhs)
            .union(&free_symbols(&denominator))
            .filter(|symbol| !variables.contains(symbol))
            .count()
            > 2
    {
        return Err(LieOdeError::ResourceLimit);
    }
    bound_rational_degree(rhs)?;
    if let LieAnsatz::Rational { denominator, .. } = ansatz {
        bound_rational_degree(denominator)?;
        let polynomial = Polynomial::from_expr(denominator).map_err(|error| match error {
            PolynomialError::UnsupportedExpression(_) | PolynomialError::DomainRestricted => {
                LieOdeError::InvalidAnsatzDenominator
            }
            error => error.into(),
        })?;
        if polynomial.is_zero() || p.is_some_and(|p| denominator.contains_symbol(p)) {
            return Err(LieOdeError::InvalidAnsatzDenominator);
        }
    }

    let rhs_denominator = RationalFunction::from_expr_algebraic(rhs)?
        .denominator()
        .to_expr();
    // Use one multiplier for every column. Clearing each column by its own
    // denominator would change the kernel, since columns may cancel each other.
    let multiplier = RationalFunction::from_expr_algebraic(&Expr::mul([
        Expr::pow(rhs_denominator, 2)?,
        Expr::pow(denominator.clone(), if p.is_some() { 3 } else { 2 })?,
    ]))?;
    let monomials = monomial_basis(x, y, degree, &denominator)?;
    let residual = |symmetry: &PointSymmetry| match p {
        Some(p) => second_residual(symmetry, rhs, x, y, p),
        None => first_residual(symmetry, rhs, x, y),
    };
    let matrix = determining_matrix(&monomials, &variables, &multiplier, &residual)?;
    let basis = recover_generators(&matrix.nullspace_basis_with_limits(LIMITS)?, &monomials)?;
    for symmetry in &basis {
        if !RationalFunction::from_expr_algebraic(&residual(symmetry)?)?.is_zero() {
            return Err(LieOdeError::VerificationFailed(
                "determining-equation nullspace",
            ));
        }
    }
    Ok(basis)
}

pub(super) fn first_residual(
    symmetry: &PointSymmetry,
    omega: &Expr,
    x: &Symbol,
    y: &Symbol,
) -> Result<Expr, LieOdeError> {
    let total = |value| derivative(value, [(Expr::integer(1), x), (omega.clone(), y)]);
    let prolonged = difference(
        total(&symmetry.eta)?,
        Expr::mul([omega.clone(), total(&symmetry.xi)?]),
    );
    Ok(difference(
        prolonged,
        point_derivative(symmetry, omega, x, y)?,
    ))
}

pub(super) fn second_residual(
    symmetry: &PointSymmetry,
    rhs: &Expr,
    x: &Symbol,
    y: &Symbol,
    p: &Symbol,
) -> Result<Expr, LieOdeError> {
    let slope = sym(p);
    let dx_xi = derivative(&symmetry.xi, [(Expr::integer(1), x), (slope.clone(), y)])?;
    let dx_eta = derivative(&symmetry.eta, [(Expr::integer(1), x), (slope.clone(), y)])?;
    let eta1 = difference(dx_eta, Expr::mul([slope.clone(), dx_xi.clone()]));
    let eta2 = difference(
        derivative(&eta1, [(Expr::integer(1), x), (slope, y), (rhs.clone(), p)])?,
        Expr::mul([rhs.clone(), dx_xi]),
    );
    let prolonged_rhs = Expr::add([
        point_derivative(symmetry, rhs, x, y)?,
        Expr::mul([eta1, differentiate(rhs, p)?]),
    ]);
    Ok(difference(eta2, prolonged_rhs))
}

pub(super) fn point_derivative(
    generator: &PointSymmetry,
    value: &Expr,
    x: &Symbol,
    y: &Symbol,
) -> Result<Expr, DifferentiationError> {
    derivative(
        value,
        [(generator.xi.clone(), x), (generator.eta.clone(), y)],
    )
}

fn determining_matrix(
    monomials: &[Expr],
    variables: &[&Symbol],
    multiplier: &RationalFunction,
    residual: &impl Fn(&PointSymmetry) -> Result<Expr, LieOdeError>,
) -> Result<SparseRationalFunctionMatrix, LieOdeError> {
    let mut row_indices = BTreeMap::new();
    let mut entries: BTreeMap<(usize, usize), Vec<Expr>> = BTreeMap::new();
    let mut total_terms = 0;
    for (column, monomial) in monomials
        .iter()
        .cycle()
        .take(2 * monomials.len())
        .enumerate()
    {
        let generator = if column < monomials.len() {
            PointSymmetry {
                xi: monomial.clone(),
                eta: Expr::integer(0),
            }
        } else {
            PointSymmetry {
                xi: Expr::integer(0),
                eta: monomial.clone(),
            }
        };
        let polynomial = RationalFunction::from_expr_algebraic(&residual(&generator)?)?
            .mul(multiplier)?
            .to_polynomial()?;
        total_terms += polynomial.term_count();
        if total_terms > LIMITS.max_input_entries {
            return Err(LieOdeError::ResourceLimit);
        }
        let positions: Vec<_> = polynomial
            .variables()
            .iter()
            .map(|symbol| variables.iter().position(|variable| *variable == symbol))
            .collect();
        for (powers, coefficient) in polynomial.terms() {
            let mut jet_powers = [0; 3];
            let mut factors = vec![Expr::from_normalized_rational(coefficient.clone())];
            for ((symbol, &power), &position) in
                polynomial.variables().iter().zip(powers).zip(&positions)
            {
                if let Some(position) = position {
                    jet_powers[position] = power;
                } else if power != 0 {
                    factors.push(Expr::pow(sym(symbol), power)?);
                }
            }
            let next_row = row_indices.len();
            let row = *row_indices.entry(jet_powers).or_insert(next_row);
            entries
                .entry((row, column))
                .or_default()
                .push(Expr::mul(factors));
        }
    }
    let entries = entries
        .into_iter()
        .map(|((row, column), terms)| {
            Ok((
                row,
                column,
                RationalFunction::from_expr_algebraic(&Expr::add(terms))?,
            ))
        })
        .collect::<Result<Vec<_>, RationalFunctionError>>()?;
    Ok(SparseRationalFunctionMatrix::from_triplets_with_limits(
        row_indices.len(),
        2 * monomials.len(),
        entries,
        LIMITS,
    )?)
}

fn recover_generators(
    basis: &SparseRationalFunctionMatrix,
    monomials: &[Expr],
) -> Result<Vec<PointSymmetry>, LieOdeError> {
    (0..basis.columns())
        .map(|column| {
            let mut terms: [Vec<Expr>; 2] = std::array::from_fn(|_| Vec::new());
            for (component, terms) in terms.iter_mut().enumerate() {
                for (row, monomial) in monomials.iter().enumerate() {
                    if let Some(coefficient) = basis.get(component * monomials.len() + row, column)
                    {
                        terms.push(Expr::mul([coefficient.to_expr()?, monomial.clone()]));
                    }
                }
            }
            let [xi, eta] = terms.map(Expr::add);
            Ok(PointSymmetry { xi, eta })
        })
        .collect()
}

fn monomial_basis(
    x: &Symbol,
    y: &Symbol,
    degree: u8,
    denominator: &Expr,
) -> Result<Vec<Expr>, ExprError> {
    let mut monomials = Vec::new();
    let reciprocal = Expr::pow(denominator.clone(), -1)?;
    for total in 0..=degree {
        for y_power in 0..=total {
            let mut factors = vec![reciprocal.clone()];
            for (variable, power) in [(x, total - y_power), (y, y_power)] {
                if power != 0 {
                    factors.push(Expr::pow(sym(variable), power)?);
                }
            }
            monomials.push(Expr::mul(factors));
        }
    }
    Ok(monomials)
}

fn bound_rational_degree(expr: &Expr) -> Result<(), LieOdeError> {
    if expr.node_count() > MAX_INPUT_NODES {
        return Err(LieOdeError::ResourceLimit);
    }
    rational_degree(expr, &mut HashMap::new())?;
    Ok(())
}

// Bound degree before expanding or performing a multivariate polynomial GCD.
fn rational_degree(
    expr: &Expr,
    cache: &mut HashMap<Expr, (u32, u32)>,
) -> Result<(u32, u32), LieOdeError> {
    if let Some(degree) = cache.get(expr) {
        return Ok(*degree);
    }
    let degree = match expr.view() {
        ExprView::Rational(_) => (0, 0),
        ExprView::Symbol(_) => (1, 0),
        ExprView::Add(terms) | ExprView::Mul(terms) => {
            let is_add = matches!(expr.view(), ExprView::Add(_));
            terms.iter().try_fold((0, 0), |(n, d), term| {
                let (a, b) = rational_degree(term, cache)?;
                bound_degree(if is_add {
                    ((n + b).max(a + d), d + b)
                } else {
                    (n + a, d + b)
                })
            })?
        }
        ExprView::Pow { base, exponent } => {
            use num_traits::{Signed, ToPrimitive};
            let magnitude = exponent
                .abs()
                .to_u32()
                .filter(|n| *n <= MAX_RATIONAL_DEGREE)
                .ok_or(LieOdeError::ResourceLimit)?;
            let (n, d) = rational_degree(base, cache)?;
            if exponent.is_negative() {
                (d * magnitude, n * magnitude)
            } else {
                (n * magnitude, d * magnitude)
            }
        }
        _ => return Err(RationalFunctionError::UnsupportedExpression(expr.to_string()).into()),
    };
    let degree = bound_degree(degree)?;
    cache.insert(expr.clone(), degree);
    Ok(degree)
}

fn bound_degree((n, d): (u32, u32)) -> Result<(u32, u32), LieOdeError> {
    if n.max(d) > MAX_RATIONAL_DEGREE {
        return Err(LieOdeError::ResourceLimit);
    }
    Ok((n, d))
}
