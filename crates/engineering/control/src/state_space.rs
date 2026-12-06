//! Exact continuous-time state-space realization and feedback.

use std::collections::HashMap;

use num_rational::BigRational;
use symrs::{DomainCondition, ExactConstant, Expr, Symbol, SymbolicExprMatrix, substitute};

use super::ControlError;
use super::exact::{
    characteristic, check_order, closed_loop, field, fresh_symbol, matrix_symbols,
    matrix_with_domain, polynomial_coefficients, scaled_matrix,
};
use super::riccati::{LqrSolution, solve_lqr, solve_lyapunov};
use super::routh::RouthTable;

/// Realization of `x′ = Ax + Bu`, `y = Cx + Du`.
#[derive(Clone, Debug)]
pub struct StateSpace {
    a: SymbolicExprMatrix,
    b: SymbolicExprMatrix,
    c: SymbolicExprMatrix,
    d: SymbolicExprMatrix,
}

impl StateSpace {
    /// Validates a realization with at least one state, input, and output.
    pub fn new(
        a: SymbolicExprMatrix,
        b: SymbolicExprMatrix,
        c: SymbolicExprMatrix,
        d: SymbolicExprMatrix,
    ) -> Result<Self, ControlError> {
        let n = a.rows();
        let m = b.columns();
        let p = c.rows();
        if n == 0 || a.columns() != n {
            return Err(ControlError::Shape("A"));
        }
        if m == 0 || b.rows() != n {
            return Err(ControlError::Shape("B"));
        }
        if p == 0 || c.columns() != n {
            return Err(ControlError::Shape("C"));
        }
        if d.shape() != (p, m) {
            return Err(ControlError::Shape("D"));
        }
        check_order(n)?;
        Ok(Self { a, b, c, d })
    }

    /// Number of states, inputs, and outputs, respectively.
    pub fn dimensions(&self) -> (usize, usize, usize) {
        (self.a.rows(), self.b.columns(), self.c.rows())
    }

    /// The four matrices of the realization, in A, B, C, D order.
    pub fn matrices(&self) -> [&SymbolicExprMatrix; 4] {
        [&self.a, &self.b, &self.c, &self.d]
    }

    /// Computes `C(sI − A)⁻¹ B + D` on the resolvent domain.
    /// Algebraic cancellation in an entry does not remove a state eigenvalue
    /// from this domain. Use [`Self::characteristic_polynomial`] for internal
    /// stability; transfer poles need not include uncontrollable or unobservable modes.
    pub fn transfer_matrix(&self, variable: &Symbol) -> Result<SymbolicExprMatrix, ControlError> {
        reject_spectral_collision(variable, [&self.a, &self.b, &self.c, &self.d])?;
        let s = Expr::symbol(variable.name());
        let n = self.a.rows();
        let diagonal = (0..n).map(|i| (i, i, s.clone()));
        let pencil = SymbolicExprMatrix::from_triplets(n, n, diagonal)?
            .add(&scaled_matrix(&self.a, &Expr::integer(-1))?)?;
        let transfer = self.c.mul(&pencil.solve(&self.b)?)?.add(&self.d)?;
        let entries = transfer
            .iter_stored()
            .map(|(i, j, value)| Ok((i, j, field(value)?.to_expr()?)))
            .collect::<Result<Vec<_>, ControlError>>()?;
        matrix_with_domain(
            transfer.rows(),
            transfer.columns(),
            entries,
            transfer.domain_conditions().iter().cloned(),
        )
    }

    /// Exact real Bode magnitude `|H(iω)|` of every transfer entry.
    /// `ω` is a real scalar; its declared domain guards and every
    /// transfer-function guard translated to `iω` are retained.
    pub fn magnitude_response(
        &self,
        variable: &Symbol,
        omega: &Expr,
    ) -> Result<SymbolicExprMatrix, ControlError> {
        let Some(omega_symbol) = omega.as_symbol() else {
            return Err(ControlError::UnsupportedScalar);
        };
        reject_spectral_collision(variable, [&self.a, &self.b, &self.c, &self.d])?;
        if variable == omega_symbol {
            return Err(ControlError::SpectralVariableConflict(
                omega_symbol.name().to_owned(),
            ));
        }
        reject_spectral_collision(omega_symbol, [&self.a, &self.b, &self.c, &self.d])?;
        let transfer = self.transfer_matrix(variable)?;
        let guards = frequency_guards(transfer.domain_conditions(), variable, omega)?;
        let degree = self.a.rows();
        let half = BigRational::new(1.into(), 2.into());
        let entries = transfer
            .iter_stored()
            .map(|(i, j, entry)| {
                let entry_field = field(entry)?;
                let numerator = polynomial_coefficients(entry_field.numerator(), variable, degree)?;
                let denominator =
                    polynomial_coefficients(entry_field.denominator(), variable, degree)?;
                let (numerator_real, numerator_imaginary) =
                    evaluate_on_imaginary_axis(&numerator, degree, omega_symbol)?;
                let (denominator_real, denominator_imaginary) =
                    evaluate_on_imaginary_axis(&denominator, degree, omega_symbol)?;
                let magnitude = Expr::mul([
                    Expr::pow_rational(
                        norm_squared(&numerator_real, &numerator_imaginary),
                        half.clone(),
                    )?,
                    Expr::pow_rational(
                        norm_squared(&denominator_real, &denominator_imaginary),
                        -half.clone(),
                    )?,
                ])
                .with_conditions(guards.iter().cloned());
                Ok((i, j, magnitude))
            })
            .collect::<Result<Vec<_>, ControlError>>()?;
        matrix_with_domain(transfer.rows(), transfer.columns(), entries, guards)
    }

    /// Computes the exact monic characteristic polynomial `det(sI − A)`.
    /// Includes every state mode, irrespective of transfer-matrix cancellations.
    pub fn characteristic_polynomial(&self, variable: &Symbol) -> Result<Expr, ControlError> {
        reject_spectral_collision(variable, [&self.a])?;
        characteristic(&self.a, variable)
    }

    /// Builds the Routh table of the full internal characteristic polynomial.
    pub fn routh(&self) -> Result<RouthTable, ControlError> {
        let variable = fresh_symbol("__routh_s_", &matrix_symbols(&self.a));
        let characteristic = self.characteristic_polynomial(&variable)?;
        let numerator = field(&characteristic)?;
        let mut coefficients =
            polynomial_coefficients(numerator.numerator(), &variable, self.a.rows())?;
        coefficients[0] =
            coefficients[0].with_conditions(characteristic.domain_conditions().iter().cloned());
        RouthTable::new(&coefficients)
    }

    /// Solves `AᵀP + PA + Q = 0` with the exact Lyapunov solver.
    pub fn solve_lyapunov(
        &self,
        q: &SymbolicExprMatrix,
    ) -> Result<SymbolicExprMatrix, ControlError> {
        solve_lyapunov(&self.a, q)
    }

    /// Solves continuous-time LQR for the realization under the exact solver’s order limit.
    pub fn solve_lqr(
        &self,
        q: &SymbolicExprMatrix,
        r: &SymbolicExprMatrix,
    ) -> Result<LqrSolution, ControlError> {
        solve_lqr(&self.a, &self.b, q, r)
    }

    /// Forms `[B, AB, …, Aⁿ⁻¹B]` without changing the state or input ordering.
    pub fn controllability_matrix(&self) -> Result<SymbolicExprMatrix, ControlError> {
        kalman_columns(&self.a, &self.b)
    }

    /// Vertically stacks `C, CA, …, CAⁿ⁻¹` in that order.
    pub fn observability_matrix(&self) -> Result<SymbolicExprMatrix, ControlError> {
        Ok(kalman_columns(&self.a.transpose()?, &self.c.transpose()?)?.transpose()?)
    }

    /// Generic rational-function rank; exceptional parameter values can drop rank.
    pub fn controllability_rank(&self) -> Result<usize, ControlError> {
        Ok(self.controllability_matrix()?.rank()?)
    }

    /// Generic rational-function rank; exceptional parameter values can drop rank.
    pub fn observability_rank(&self) -> Result<usize, ControlError> {
        Ok(self.observability_matrix()?.rank()?)
    }

    /// Tests full controllability over the rational-function field.
    pub fn is_controllable(&self) -> Result<bool, ControlError> {
        Ok(self.controllability_rank()? == self.a.rows())
    }

    /// Tests full observability over the rational-function field.
    pub fn is_observable(&self) -> Result<bool, ControlError> {
        Ok(self.observability_rank()? == self.a.rows())
    }

    /// Forms the state matrix for the feedback convention `u = −Kx`.
    pub fn closed_loop_matrix(
        &self,
        gain: &SymbolicExprMatrix,
    ) -> Result<SymbolicExprMatrix, ControlError> {
        closed_loop(&self.a, &self.b, gain)
    }

    /// Ackermann gain for a controllable single-input realization. Supplies
    /// the monic target coefficients in descending order, including the leading one.
    /// The gain retains the nonsingularity conditions of the Kalman matrix.
    pub fn ackermann_gain(&self, desired: &[Expr]) -> Result<SymbolicExprMatrix, ControlError> {
        let n = self.a.rows();
        if self.b.columns() != 1 {
            return Err(ControlError::AckermannUncontrollable);
        }
        if desired.len() != n + 1 || !field(&desired[0])?.is_one() {
            return Err(ControlError::InvalidPolynomial(
                "pole placement target (monic, of state order)",
            ));
        }
        let controllability = self.controllability_matrix()?;
        if controllability.rank()? != n {
            return Err(ControlError::AckermannUncontrollable);
        }
        let last = SymbolicExprMatrix::from_triplets(n, 1, [(n - 1, 0, Expr::integer(1))])?;
        let left = controllability.transpose()?.solve(&last)?.transpose()?;
        let gain = left.mul(&matrix_polynomial(&self.a, desired)?)?;
        certify_poles(&self.closed_loop_matrix(&gain)?, desired)?;
        Ok(gain)
    }
}

fn reject_spectral_collision<const N: usize>(
    variable: &Symbol,
    matrices: [&SymbolicExprMatrix; N],
) -> Result<(), ControlError> {
    if matrices
        .into_iter()
        .any(|matrix| matrix_symbols(matrix).contains(variable))
    {
        return Err(ControlError::SpectralVariableConflict(
            variable.name().to_owned(),
        ));
    }
    Ok(())
}

#[allow(clippy::mutable_key_type)] // Expr keys only cache their derived hash.
/// Rewrites transfer guards to the frequency variable and adds the
/// frequency's own declared domain guards.
fn frequency_guards(
    conditions: &[DomainCondition],
    variable: &Symbol,
    omega: &Expr,
) -> Result<Vec<DomainCondition>, ControlError> {
    let replacement = HashMap::from([(
        Expr::symbol(variable.name()),
        Expr::mul([
            Expr::exact_constant(ExactConstant::ImaginaryUnit),
            omega.clone(),
        ]),
    )]);
    let source = Expr::integer(0).with_conditions(conditions.iter().cloned());
    let translated = substitute(&source, &replacement)?;
    let mut guards = translated.domain_conditions().to_vec();
    guards.extend(omega.domain_conditions().iter().cloned());
    guards.sort_unstable();
    guards.dedup();
    Ok(guards)
}

/// Evaluates `N(iω)` for coefficients in descending spectral degree.
fn evaluate_on_imaginary_axis(
    coefficients: &[Expr],
    degree: usize,
    omega: &Symbol,
) -> Result<(Expr, Expr), ControlError> {
    let omega = Expr::symbol(omega.name());
    let mut real = Vec::new();
    let mut imaginary = Vec::new();
    for (index, coefficient) in coefficients.iter().enumerate() {
        let exponent = degree - index;
        let term = if exponent == 0 {
            coefficient.clone()
        } else {
            Expr::mul([
                coefficient.clone(),
                Expr::pow(omega.clone(), exponent as i32)?,
            ])
        };
        match exponent % 4 {
            0 => real.push(term),
            1 => imaginary.push(term),
            2 => real.push(Expr::mul([Expr::integer(-1), term])),
            _ => imaginary.push(Expr::mul([Expr::integer(-1), term])),
        }
    }
    Ok((Expr::add(real), Expr::add(imaginary)))
}

fn norm_squared(real: &Expr, imaginary: &Expr) -> Expr {
    Expr::add([
        Expr::pow(real.clone(), 2).expect("squares are defined"),
        Expr::pow(imaginary.clone(), 2).expect("squares are defined"),
    ])
}

fn kalman_columns(
    a: &SymbolicExprMatrix,
    b: &SymbolicExprMatrix,
) -> Result<SymbolicExprMatrix, ControlError> {
    let n = a.rows();
    let width = b.columns();
    let mut block = b.clone();
    let mut entries = Vec::new();
    for power in 0..n {
        entries.extend(
            block
                .iter_stored()
                .map(|(i, j, value)| (i, power * width + j, value.clone())),
        );
        if power + 1 < n {
            block = a.mul(&block)?;
        }
    }
    matrix_with_domain(
        n,
        n * width,
        entries,
        block.domain_conditions().iter().cloned(),
    )
}

fn matrix_polynomial(
    matrix: &SymbolicExprMatrix,
    coefficients: &[Expr],
) -> Result<SymbolicExprMatrix, ControlError> {
    let identity = SymbolicExprMatrix::identity(matrix.rows())?;
    let mut value = scaled_matrix(&identity, &coefficients[0])?;
    for coefficient in &coefficients[1..] {
        value = value
            .mul(matrix)?
            .add(&scaled_matrix(&identity, coefficient)?)?;
    }
    Ok(value)
}

fn certify_poles(closed: &SymbolicExprMatrix, desired: &[Expr]) -> Result<(), ControlError> {
    let mut symbols = matrix_symbols(closed);
    symbols.extend(desired.iter().flat_map(Expr::free_symbols_iter).cloned());
    let variable = fresh_symbol("__control_s_", &symbols);
    let s = Expr::symbol(variable.name());
    let mut target = desired[0].clone();
    for coefficient in &desired[1..] {
        target = Expr::add([Expr::mul([target, s.clone()]), coefficient.clone()]);
    }
    let actual = characteristic(closed, &variable)?;
    if !field(&actual)?.sub(&field(&target)?)?.is_zero() {
        return Err(ControlError::PolePlacementCertificate);
    }
    Ok(())
}
