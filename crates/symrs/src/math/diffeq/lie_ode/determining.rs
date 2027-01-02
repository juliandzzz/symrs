use crate::Polynomial;
use crate::math::SparseMatrixLimits;

use super::super::coefficients::symmetry_basis;
use super::*;

pub(super) fn search(
    rhs: &Expr,
    x: &Symbol,
    y: &Symbol,
    p: Option<&Symbol>,
    ansatz: &LieAnsatz,
) -> Result<Vec<PointSymmetry>, LieOdeError> {
    let variables: Vec<_> = [x, y].into_iter().chain(p).cloned().collect();
    let (degree, denominator) = match ansatz {
        LieAnsatz::Polynomial { degree } => (*degree, Expr::integer(1)),
        LieAnsatz::Rational {
            degree,
            denominator,
        } => (*degree, denominator.clone()),
    };
    symrs_core::check_cancelled()?;
    if let LieAnsatz::Rational { denominator, .. } = ansatz {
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
    let basis = symmetry_basis(
        &monomials,
        &variables,
        SparseMatrixLimits::unbounded(),
        LieOdeError::ResourceLimit,
        |[xi, eta]: [Expr; 2]| PointSymmetry { xi, eta },
        |generator| {
            let column = RationalFunction::from_expr_algebraic(&residual(generator)?)?;
            Ok(column.mul(&multiplier)?.to_polynomial()?)
        },
    )?;
    for symmetry in &basis {
        symrs_core::check_cancelled()?;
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

fn monomial_basis(
    x: &Symbol,
    y: &Symbol,
    degree: u8,
    denominator: &Expr,
) -> Result<Vec<Expr>, LieOdeError> {
    let mut monomials = Vec::new();
    let reciprocal = Expr::pow(denominator.clone(), -1)?;
    for total in 0..=degree {
        symrs_core::check_cancelled()?;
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
