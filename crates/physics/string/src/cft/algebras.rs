//! Standard free-field and conformal vertex superalgebras.

use num_rational::BigRational;
use num_traits::One;
use symrs_core::{Expr, int, rat};

use super::scalar::normalize;
use super::{CftError, Field, Generator, OpeAlgebra, Parity};

/// Installs a weight-one Heisenberg current with `J(z)J(w) ~ (z-w)^-2`.
pub fn install_free_boson(
    algebra: &mut OpeAlgebra,
    name: impl Into<String>,
) -> Result<Generator, CftError> {
    let current = Generator::new(name, Parity::Bosonic, BigRational::one());
    algebra.register(&current, &current, [(2, Field::one())])?;
    Ok(current)
}

/// Returns the Heisenberg stress tensor `1/2 :JJ:` (central charge 1).
pub fn free_boson_stress(algebra: &OpeAlgebra, current: &Generator) -> Field {
    let current = current.field();
    algebra.normal(&current, &current).scale(rational(1, 2))
}

/// Installs a weight-1/2 Majorana fermion with `psi(z)psi(w) ~ (z-w)^-1`.
pub fn install_free_fermion(
    algebra: &mut OpeAlgebra,
    name: impl Into<String>,
) -> Result<Generator, CftError> {
    let fermion = Generator::new(
        name,
        Parity::Fermionic,
        BigRational::new(1.into(), 2.into()),
    );
    algebra.register(&fermion, &fermion, [(1, Field::one())])?;
    Ok(fermion)
}

/// Returns the Majorana stress tensor `1/2 :(d psi) psi:` (central charge 1/2).
pub fn free_fermion_stress(algebra: &OpeAlgebra, fermion: &Generator) -> Field {
    let fermion = fermion.field();
    algebra
        .normal(&algebra.derivative(&fermion, 1), &fermion)
        .scale(rational(1, 2))
}

/// Installs a fermionic pair `(b, c)` of weights `(lambda, 1-lambda)`.
/// Both ordered cross OPEs have a unit simple pole.
pub fn install_bc(
    algebra: &mut OpeAlgebra,
    b_name: impl Into<String>,
    c_name: impl Into<String>,
    b_weight: BigRational,
) -> Result<(Generator, Generator), CftError> {
    install_first_order(algebra, b_name, c_name, b_weight, Parity::Fermionic)
}

/// Returns `-lambda :b (d c): + (1-lambda) :(d b) c:` for an installed `bc` pair.
/// Its central charge is `-2(6 lambda^2 - 6 lambda + 1)`.
pub fn bc_stress(algebra: &OpeAlgebra, b: &Generator, c: &Generator) -> Field {
    first_order_stress_with_weight(
        algebra,
        b,
        c,
        Expr::from_normalized_rational(b.weight().clone()),
    )
}

/// Installs a bosonic pair `(beta, gamma)` of weights `(lambda, 1-lambda)`.
/// The `beta(z)gamma(w)` simple pole is +1; the reverse simple pole is -1.
pub fn install_beta_gamma(
    algebra: &mut OpeAlgebra,
    beta_name: impl Into<String>,
    gamma_name: impl Into<String>,
    beta_weight: BigRational,
) -> Result<(Generator, Generator), CftError> {
    install_first_order(algebra, beta_name, gamma_name, beta_weight, Parity::Bosonic)
}

/// Returns `lambda :beta (d gamma): + (lambda-1) :(d beta) gamma:` for an
/// installed `beta-gamma` pair.
/// Its central charge is `2(6 lambda^2 - 6 lambda + 1)`.
pub fn beta_gamma_stress(algebra: &OpeAlgebra, beta: &Generator, gamma: &Generator) -> Field {
    first_order_stress_with_weight(
        algebra,
        beta,
        gamma,
        Expr::from_normalized_rational(beta.weight().clone()),
    )
}

/// Returns the stress family of an installed `bc` or `beta-gamma` pair.
/// The first generator has weight `first_weight` under this stress tensor;
/// the second has weight `1 - first_weight`. The installed rational grading
/// metadata is unchanged. The coefficient may be a formal scalar expression.
pub fn first_order_stress_with_weight(
    algebra: &OpeAlgebra,
    first: &Generator,
    second: &Generator,
    first_weight: Expr,
) -> Field {
    let sign = match first.parity() {
        Parity::Fermionic => -1,
        Parity::Bosonic => 1,
    };
    let first_coefficient = Expr::mul([int(sign), first_weight]);
    let second_coefficient = Expr::add([first_coefficient.clone(), int(-sign)]);
    let first = first.field();
    let second = second.field();
    algebra
        .normal(&first, &algebra.derivative(&second, 1))
        .scale(first_coefficient)
        .plus(
            &algebra
                .normal(&algebra.derivative(&first, 1), &second)
                .scale(second_coefficient),
        )
}

/// Installs a Virasoro generator of the given exact central charge.
pub fn install_virasoro(
    algebra: &mut OpeAlgebra,
    name: impl Into<String>,
    central_charge: Expr,
) -> Result<Generator, CftError> {
    let t = Generator::new(name, Parity::Bosonic, BigRational::from_integer(2.into()));
    let central = Field::scalar(Expr::mul([rational(1, 2), central_charge]));
    algebra.register(
        &t,
        &t,
        primary_poles(algebra, &t).into_iter().chain([(4, central)]),
    )?;
    Ok(t)
}

/// Installs the N=1 super-Virasoro pair `(T, G)` with
/// `G(z)G(w) ~ (2c/3)(z-w)^-3 + 2T(w)(z-w)^-1`.
/// Registration is atomic.
pub fn install_super_virasoro(
    algebra: &mut OpeAlgebra,
    t_name: impl Into<String>,
    g_name: impl Into<String>,
    central_charge: Expr,
) -> Result<(Generator, Generator), CftError> {
    let (t_name, g_name) = distinct_names(t_name, g_name)?;
    let mut staged = algebra.clone();
    let t = install_virasoro(&mut staged, t_name, central_charge.clone())?;
    let g = Generator::new(
        g_name,
        Parity::Fermionic,
        BigRational::new(3.into(), 2.into()),
    );
    staged.register(&t, &g, primary_poles(&staged, &g))?;
    staged.register(
        &g,
        &g,
        [
            (
                3,
                Field::scalar(Expr::mul([rational(2, 3), central_charge])),
            ),
            (1, t.field().scale(int(2))),
        ],
    )?;
    *algebra = staged;
    Ok((t, g))
}

/// Installs the Zamolodchikov W3 generators `(T, W)`, with `W` of weight 3
/// and `W(z)W(w) ~ (c/3)(z-w)^-6 + ...`.
///
/// The coefficient of `Lambda = :TT: - (3/10) d^2 T` in the double pole is
/// `32/(22 + 5c)`. Registration is atomic and returns
/// [`CftError::SingularCentralCharge`] at `c = -22/5`.
pub fn install_w3(
    algebra: &mut OpeAlgebra,
    t_name: impl Into<String>,
    w_name: impl Into<String>,
    central_charge: Expr,
) -> Result<(Generator, Generator), CftError> {
    let denominator = normalize(Expr::add([
        int(22),
        Expr::mul([int(5), central_charge.clone()]),
    ]));
    if denominator.is_zero() {
        return Err(CftError::SingularCentralCharge);
    }
    let nonlinear = Expr::mul([int(32), Expr::pow(denominator, -1)?]);

    let (t_name, w_name) = distinct_names(t_name, w_name)?;
    let mut staged = algebra.clone();
    let t = install_virasoro(&mut staged, t_name, central_charge.clone())?;
    let w = Generator::new(w_name, Parity::Bosonic, BigRational::from_integer(3.into()));
    staged.register(&t, &w, primary_poles(&staged, &w))?;
    staged.register(
        &w,
        &w,
        w3_self_poles(&staged, &t, central_charge, nonlinear),
    )?;
    *algebra = staged;
    Ok((t, w))
}

fn install_first_order(
    algebra: &mut OpeAlgebra,
    first_name: impl Into<String>,
    second_name: impl Into<String>,
    weight: BigRational,
    parity: Parity,
) -> Result<(Generator, Generator), CftError> {
    let (first_name, second_name) = distinct_names(first_name, second_name)?;
    let complement = BigRational::one() - &weight;
    let first = Generator::new(first_name, parity, weight);
    let second = Generator::new(second_name, parity, complement);
    algebra.register(&first, &second, [(1, Field::one())])?;
    Ok((first, second))
}

fn primary_poles(algebra: &OpeAlgebra, generator: &Generator) -> [(usize, Field); 2] {
    let field = generator.field();
    [
        (
            2,
            field.scale(Expr::from_normalized_rational(generator.weight().clone())),
        ),
        (1, algebra.derivative(&field, 1)),
    ]
}

fn w3_self_poles(
    algebra: &OpeAlgebra,
    t: &Generator,
    central_charge: Expr,
    nonlinear: Expr,
) -> [(usize, Field); 5] {
    let t = t.field();
    let d2t = algebra.derivative(&t, 2);
    let descendant = d2t.scale(rational(3, 10));
    let lambda = algebra.normal(&t, &t).minus(&descendant);
    let quadratic = lambda.scale(nonlinear);
    let d3t = algebra.derivative(&d2t, 1);
    [
        (
            6,
            Field::scalar(Expr::mul([rational(1, 3), central_charge])),
        ),
        (4, t.scale(int(2))),
        (3, algebra.derivative(&t, 1)),
        (2, quadratic.plus(&descendant)),
        (
            1,
            algebra
                .derivative(&quadratic, 1)
                .scale(rational(1, 2))
                .plus(&d3t.scale(rational(1, 15))),
        ),
    ]
}

fn distinct_names(
    first: impl Into<String>,
    second: impl Into<String>,
) -> Result<(String, String), CftError> {
    let first = first.into();
    let second = second.into();
    if first == second {
        return Err(CftError::DuplicateGeneratorName(first));
    }
    Ok((first, second))
}

fn rational(numerator: i64, denominator: i64) -> Expr {
    rat(numerator, denominator).expect("fixed nonzero denominator")
}

#[cfg(test)]
mod tests;
