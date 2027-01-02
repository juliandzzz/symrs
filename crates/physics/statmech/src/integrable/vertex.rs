//! Exact rational XXX and trigonometric XXZ spin-½ six-vertex operators.
//!
//! Basis words are ordered `↑ = 0`, `↓ = 1`, with site 0 the most significant
//! bit. Matrices act on column vectors. The homogeneous periodic transfer is
//! `t(u) = tr_a R_{a,L−1}(u) … R_{a,0}(u)`, so at regularity it is a scalar
//! times the shift taking the last spin to site 0. For two sites the periodic
//! sum contains both bonds.
//!
//! XXX uses `R(u) = u I + η P` with the formal parameter `eta`. XXZ uses the
//! symmetric six-vertex weights `a = sinh(u + η)`, `b = sinh(u)`, `c = sinh(η)`.
//! Its matrices are exact rational functions in `x = exp(u)` and `q = exp(η)`
//! (`x, q ≠ 0`). The regular logarithmic derivative requires `η ≠ 0` for XXX
//! and `q² ≠ 1` for XXZ. The rational XXX family is not obtained by setting `q = 1`.

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_algebra::{
    Polynomial, PolynomialError, RationalFunction, RationalFunctionError, RationalFunctionMatrix,
    RationalFunctionMatrixError,
};
use symrs_core::{Expr, Symbol};
use thiserror::Error;

/// Maximum chain length for the explicit `2^L × 2^L` representation.
pub const MAX_CHAIN_LENGTH: usize = 8;

/// Homogeneous six-vertex families with formal coupling parameters.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VertexModel {
    /// Rational, isotropic spin-½ chain with permutation weight `eta`.
    Xxx,
    /// Anisotropic spin-½ chain with `Δ = (q + q⁻¹)/2`.
    Xxz,
}

/// Errors in constructing or comparing exact vertex operators.
#[derive(Debug, Error)]
pub enum VertexError {
    /// The dense periodic-chain API requires at least two sites and is bounded in size.
    #[error("chain length {sites} is outside 2..={MAX_CHAIN_LENGTH}")]
    ChainLength { sites: usize },
    #[error(transparent)]
    Polynomial(#[from] PolynomialError),
    #[error(transparent)]
    RationalFunction(#[from] RationalFunctionError),
    #[error(transparent)]
    Matrix(#[from] RationalFunctionMatrixError),
}

impl VertexModel {
    /// Constructs the unscaled two-spin vertex `R(u)` in the documented basis.
    ///
    /// # Errors
    /// Propagates exact algebra or matrix construction errors.
    pub fn r_matrix(self) -> Result<RationalFunctionMatrix, VertexError> {
        let spectral = self.spectral_symbol();
        let weights = self.homogeneous_weights(&Expr::symbol(spectral.name()))?;
        let entries = contract(4, 1, &[(0b11, &weights)])?;
        matrix_from_polynomials(4, entries, &self.transfer_divisor(&spectral, 1)?)
    }

    /// Checks the difference-form Yang–Baxter equation on all three spins.
    ///
    /// Compares `R₁₂(u−v) R₁₃(u) R₂₃(v)` with its reverse coefficient by
    /// coefficient. For XXZ, `x = exp(u)`, `y = exp(v)`, and `q = exp(η)`
    /// are independent formal variables. Both products have the same scalar
    /// denominator, so the comparison uses their polynomial numerators.
    ///
    /// # Errors
    /// Propagates exact polynomial arithmetic errors.
    pub fn verify_yang_baxter(self) -> Result<bool, VertexError> {
        let first = Expr::symbol(self.spectral_symbol().name());
        let second = Expr::symbol(self.second_spectral_name());
        let uv = self.weights(&first, &second)?;
        let u = self.homogeneous_weights(&first)?;
        let v = self.homogeneous_weights(&second)?;
        let mut factors = [(0b011, &v), (0b101, &u), (0b110, &uv)];
        let left = contract(8, 1, &factors)?;
        factors.reverse();
        let right = contract(8, 1, &factors)?;
        Ok(left.into_iter().zip(right).all(|(l, r)| {
            RationalFunction::from_polynomial(l) == RationalFunction::from_polynomial(r)
        }))
    }

    /// Builds the periodic transfer matrix `t(u)` by tracing the auxiliary spin.
    ///
    /// # Errors
    /// Returns [`VertexError::ChainLength`] for lengths outside
    /// `2..=MAX_CHAIN_LENGTH`, or propagates exact algebra errors.
    pub fn transfer_matrix(self, sites: usize) -> Result<RationalFunctionMatrix, VertexError> {
        let dimension = chain_dimension(sites)?;
        let spectral = self.spectral_symbol();
        let entries = self.transfer_numerators(dimension, &Expr::symbol(spectral.name()))?;
        matrix_from_polynomials(
            dimension,
            entries,
            &self.transfer_divisor(&spectral, sites)?,
        )
    }

    /// Checks `[t(u), t(v)] = 0` as a full matrix identity in independent
    /// spectral variables (and formal `q` for XXZ), not by sampling points.
    ///
    /// # Errors
    /// Returns [`VertexError::ChainLength`] for lengths outside
    /// `2..=MAX_CHAIN_LENGTH`, or propagates exact algebra errors.
    pub fn verify_transfer_commutation(self, sites: usize) -> Result<bool, VertexError> {
        let dimension = chain_dimension(sites)?;
        let first = Expr::symbol(self.spectral_symbol().name());
        let second = Expr::symbol(self.second_spectral_name());
        let left = matrix_from_polynomials(
            dimension,
            self.transfer_numerators(dimension, &first)?,
            &Polynomial::one(),
        )?;
        let right = matrix_from_polynomials(
            dimension,
            self.transfer_numerators(dimension, &second)?,
            &Polynomial::one(),
        )?;
        Ok(left.mul(&right)? == right.mul(&left)?)
    }

    /// Computes `D = t(0)⁻¹ t′(0)` by differentiating the assembled transfer.
    ///
    /// The derivative is with respect to the additive spectral parameter `u`
    /// (so for XXZ it is `x ∂/∂x` at `x = 1`). The regular transfer is
    /// invertible for `eta ≠ 0` in XXX and `q² ≠ 1` in XXZ.
    ///
    /// # Errors
    /// Returns [`VertexError::ChainLength`] for lengths outside
    /// `2..=MAX_CHAIN_LENGTH`, or propagates exact algebra errors.
    pub fn logarithmic_derivative(
        self,
        sites: usize,
    ) -> Result<RationalFunctionMatrix, VertexError> {
        let dimension = chain_dimension(sites)?;
        let spectral = self.spectral_symbol();
        let entries = self.transfer_numerators(dimension, &Expr::symbol(spectral.name()))?;
        let xxz = self == Self::Xxz;
        let regular = self.homogeneous_weights(&Expr::integer(u8::from(xxz)))?;
        let regular_scalar =
            RationalFunction::from_polynomial(regular.exchange).pow(sites as u32)?;
        let length = integer(sites);
        let mut derivative = Vec::with_capacity(entries.len());
        for row in 0..dimension {
            // t̃(0) = c̃(0)^L S, so left multiplication by S⁻¹ selects row S(row).
            let shifted_row = (row >> 1) | ((row & 1) * (dimension >> 1));
            for column in 0..dimension {
                let entry = &entries[shifted_row * dimension + column];
                let mut value = regular_slope(entry, &spectral, xxz)?.div(&regular_scalar)?;
                // t̃ = (2 q x)^L t in XXZ; its logarithmic derivative adds L I.
                if xxz && row == column {
                    value = value.sub(&length)?;
                }
                derivative.push(value);
            }
        }
        Ok(RationalFunctionMatrix::new(
            dimension, dimension, derivative,
        )?)
    }

    /// Returns the periodic Hamiltonian in the zero-vacuum Bethe normalization.
    ///
    /// This is `η D − L I` for XXX or `sinh(η) D − L Δ I` for XXZ. The bond
    /// swaps unlike neighboring spins with coefficient `+1` and contributes
    /// `−Δ` to their diagonal (`Δ = 1` for XXX), and annihilates equal spins.
    /// Unlike `D`, the normalized Hamiltonian extends to `eta = 0` for XXX
    /// and `q = ±1` for XXZ.
    ///
    /// # Errors
    /// Returns [`VertexError::ChainLength`] for lengths outside
    /// `2..=MAX_CHAIN_LENGTH`, or propagates exact algebra errors.
    pub fn hamiltonian(self, sites: usize) -> Result<RationalFunctionMatrix, VertexError> {
        let derivative = self.logarithmic_derivative(sites)?;
        let (scale, anisotropy) = match self {
            Self::Xxx => (
                RationalFunction::variable(Symbol::new("eta")),
                RationalFunction::one(),
            ),
            Self::Xxz => {
                let q = RationalFunction::variable(Symbol::new("q"));
                let inverse_q = q.reciprocal()?;
                (
                    q.sub(&inverse_q)?.div(&integer(2))?,
                    q.add(&inverse_q)?.div(&integer(2))?,
                )
            }
        };
        let vacuum_energy = anisotropy.mul(&integer(sites))?;
        let dimension = derivative.rows();
        let entries = derivative
            .entries()
            .iter()
            .enumerate()
            .map(|(index, entry)| {
                let scaled = entry.mul(&scale)?;
                if index / dimension == index % dimension {
                    scaled.sub(&vacuum_energy)
                } else {
                    Ok(scaled)
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(RationalFunctionMatrix::new(dimension, dimension, entries)?)
    }

    fn spectral_symbol(self) -> Symbol {
        Symbol::new(match self {
            Self::Xxx => "u",
            Self::Xxz => "x",
        })
    }

    fn second_spectral_name(self) -> &'static str {
        match self {
            Self::Xxx => "v",
            Self::Xxz => "y",
        }
    }

    fn homogeneous_weights(self, spectral: &Expr) -> Result<SixVertex, PolynomialError> {
        let origin = Expr::integer(u8::from(self == Self::Xxz));
        self.weights(spectral, &origin)
    }

    fn weights(self, first: &Expr, second: &Expr) -> Result<SixVertex, PolynomialError> {
        let (parallel, antiparallel, exchange) = match self {
            Self::Xxx => {
                let difference = first - second;
                let eta = Expr::symbol("eta");
                (&difference + &eta, difference, eta)
            }
            Self::Xxz => {
                // Clear the common 2qxy from R(u−v), where x/y = exp(u−v).
                let q = Expr::symbol("q");
                let x_squared = first * first;
                let y_squared = second * second;
                let q_squared = &q * &q;
                (
                    &q_squared * &x_squared - &y_squared,
                    q * (x_squared - y_squared),
                    first * second * (q_squared - 1),
                )
            }
        };
        Ok(SixVertex {
            parallel: Polynomial::from_expr(&parallel)?,
            antiparallel: Polynomial::from_expr(&antiparallel)?,
            exchange: Polynomial::from_expr(&exchange)?,
        })
    }

    fn transfer_numerators(
        self,
        dimension: usize,
        spectral: &Expr,
    ) -> Result<Vec<Polynomial>, PolynomialError> {
        let weights = self.homogeneous_weights(spectral)?;
        let factors: Vec<_> = (0..dimension.ilog2())
            .rev()
            .map(|site_bit| (dimension | (1 << site_bit), &weights))
            .collect();
        contract(dimension, 2, &factors)
    }

    fn transfer_divisor(
        self,
        spectral: &Symbol,
        factors: usize,
    ) -> Result<Polynomial, PolynomialError> {
        if self == Self::Xxx {
            return Ok(Polynomial::one());
        }
        let scale =
            Polynomial::from_expr(&(2 * Expr::symbol("q") * Expr::symbol(spectral.name())))?;
        (0..factors).try_fold(Polynomial::one(), |product, _| product.mul(&scale))
    }
}

struct SixVertex {
    parallel: Polynomial,
    antiparallel: Polynomial,
    exchange: Polynomial,
}

fn chain_dimension(sites: usize) -> Result<usize, VertexError> {
    if !(2..=MAX_CHAIN_LENGTH).contains(&sites) {
        return Err(VertexError::ChainLength { sites });
    }
    Ok(1 << sites)
}

fn matrix_from_polynomials(
    dimension: usize,
    entries: Vec<Polynomial>,
    divisor: &Polynomial,
) -> Result<RationalFunctionMatrix, VertexError> {
    let entries = if divisor == &Polynomial::one() {
        entries
            .into_iter()
            .map(RationalFunction::from_polynomial)
            .collect()
    } else {
        entries
            .into_iter()
            .map(|entry| RationalFunction::new(entry, divisor.clone()))
            .collect::<Result<Vec<_>, _>>()?
    };
    Ok(RationalFunctionMatrix::new(dimension, dimension, entries)?)
}

fn contract(
    dimension: usize,
    auxiliary_dimension: usize,
    factors: &[(usize, &SixVertex)],
) -> Result<Vec<Polynomial>, PolynomialError> {
    let mut entries = vec![Polynomial::zero(); dimension * dimension];
    for column in 0..dimension {
        for auxiliary in 0..auxiliary_dimension {
            let input = auxiliary * dimension + column;
            for (output, amplitude) in vertex_paths(input, factors)? {
                if output / dimension == auxiliary {
                    let index = (output % dimension) * dimension + column;
                    entries[index] = entries[index].add(&amplitude);
                }
            }
        }
    }
    Ok(entries)
}

fn vertex_paths(
    input: usize,
    factors: &[(usize, &SixVertex)],
) -> Result<Vec<(usize, Polynomial)>, PolynomialError> {
    let mut paths = vec![(input, Polynomial::one())];
    for &(pair_mask, weights) in factors {
        let mut next = Vec::with_capacity(2 * paths.len());
        for (word, amplitude) in paths {
            let pair = word & pair_mask;
            if pair == 0 || pair == pair_mask {
                next.push((word, amplitude.mul(&weights.parallel)?));
            } else {
                next.push((word, amplitude.mul(&weights.antiparallel)?));
                next.push((word ^ pair_mask, amplitude.mul(&weights.exchange)?));
            }
        }
        paths = next;
    }
    Ok(paths)
}

fn regular_slope(
    polynomial: &Polynomial,
    spectral: &Symbol,
    at_one: bool,
) -> Result<RationalFunction, RationalFunctionError> {
    let variables = polynomial.variables();
    let Some(spectral_index) = variables.iter().position(|variable| variable == spectral) else {
        return Ok(RationalFunction::zero());
    };
    let mut slope = RationalFunction::zero();
    for (powers, coefficient) in polynomial.terms() {
        let power = powers[spectral_index];
        if power == 0 || (!at_one && power != 1) {
            continue;
        }
        let mut term = RationalFunction::from_rational(coefficient * BigInt::from(power));
        for (index, (variable, &power)) in variables.iter().zip(powers).enumerate() {
            if index != spectral_index && power != 0 {
                term = term.mul(&RationalFunction::variable(variable.clone()).pow(power)?)?;
            }
        }
        slope = slope.add(&term)?;
    }
    Ok(slope)
}

fn integer(value: usize) -> RationalFunction {
    RationalFunction::from_rational(BigRational::from_integer(BigInt::from(value)))
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    const MODELS: [VertexModel; 2] = [VertexModel::Xxx, VertexModel::Xxz];

    #[test]
    fn yang_baxter_is_a_symbolic_three_site_identity() {
        for model in MODELS {
            assert!(model.verify_yang_baxter().unwrap(), "{model:?}");
        }
    }

    #[test]
    fn finite_transfers_commute_at_independent_formal_parameters() {
        for model in MODELS {
            for sites in 2..=4 {
                assert!(
                    model.verify_transfer_commutation(sites).unwrap(),
                    "{model:?}, L={sites}"
                );
            }
        }
    }

    #[test]
    fn physical_r_matrices_match_their_six_nonzero_weights() {
        // For XXZ at x=3 and q=2: sinh(u+η)=35/12, sinh(u)=4/3, sinh(η)=3/4.
        let cases = [
            (
                VertexModel::Xxx,
                [("u", rational(2, 1)), ("eta", rational(3, 1))],
                [rational(5, 1), rational(2, 1), rational(3, 1)],
            ),
            (
                VertexModel::Xxz,
                [("x", rational(3, 1)), ("q", rational(2, 1))],
                [rational(35, 12), rational(4, 3), rational(3, 4)],
            ),
        ];
        for (model, point, [a, b, c]) in cases {
            let z = rational(0, 1);
            let expected = [
                a.clone(),
                z.clone(),
                z.clone(),
                z.clone(),
                z.clone(),
                b.clone(),
                c.clone(),
                z.clone(),
                z.clone(),
                c,
                b,
                z.clone(),
                z.clone(),
                z.clone(),
                z,
                a,
            ];
            assert_eq!(
                evaluate(&model.r_matrix().unwrap(), point),
                expected,
                "{model:?}"
            );
        }
    }

    #[test]
    fn regular_transfer_is_the_oriented_shift_with_physical_scalar() {
        for model in MODELS {
            let (point, scalar) = match model {
                VertexModel::Xxx => (
                    [("u", rational(0, 1)), ("eta", rational(3, 1))],
                    rational(3, 1),
                ),
                VertexModel::Xxz => (
                    [("x", rational(1, 1)), ("q", rational(2, 1))],
                    rational(3, 4),
                ),
            };
            for sites in 2..=4 {
                let matrix = model.transfer_matrix(sites).unwrap();
                let entries = evaluate(&matrix, point.clone());
                let dimension = 1 << sites;
                let scalings = scalar.pow(sites as i32);
                for column in 0..dimension {
                    let spin_word = format!("{column:0sites$b}");
                    let (prefix, last) = spin_word.split_at(sites - 1);
                    let output = usize::from_str_radix(&format!("{last}{prefix}"), 2).unwrap();
                    for row in 0..dimension {
                        let expected = if row == output {
                            scalings.clone()
                        } else {
                            rational(0, 1)
                        };
                        assert_eq!(
                            entries[row * dimension + column],
                            expected,
                            "{model:?}, L={sites}, ({row}, {column})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn two_site_transfer_is_not_just_the_shift_or_an_identity() {
        // Independent contraction for two sites gives a²+b² on the vacuum,
        // 2ab on the mixed-state diagonal, and c² for the mixed-state exchange.
        let cases = [
            (
                VertexModel::Xxx,
                [("u", rational(2, 1)), ("eta", rational(3, 1))],
                [rational(29, 1), rational(20, 1), rational(9, 1)],
            ),
            (
                VertexModel::Xxz,
                [("x", rational(3, 1)), ("q", rational(2, 1))],
                [rational(1481, 144), rational(70, 9), rational(9, 16)],
            ),
        ];
        for (model, point, expected) in cases {
            let entries = evaluate(&model.transfer_matrix(2).unwrap(), point);
            assert_eq!(
                [entries[0].clone(), entries[5].clone(), entries[6].clone()],
                expected,
                "{model:?}"
            );
        }
    }

    #[test]
    fn logarithmic_derivative_matches_an_independent_local_hamiltonian() {
        let eta = RationalFunction::variable(Symbol::new("eta"));
        let q = RationalFunction::variable(Symbol::new("q"));
        let q_squared = q.pow(2).unwrap();
        let twice_q = integer(2).mul(&q).unwrap();
        let one = RationalFunction::one();
        let cases = [
            (VertexModel::Xxx, one.clone(), eta),
            (
                VertexModel::Xxz,
                q_squared.add(&one).unwrap().div(&twice_q).unwrap(),
                q_squared.sub(&one).unwrap().div(&twice_q).unwrap(),
            ),
        ];
        for (model, delta, scale) in cases {
            for sites in 2..=4 {
                let h = model.hamiltonian(sites).unwrap();
                let d = model.logarithmic_derivative(sites).unwrap();
                let reference = local_hamiltonian(sites, &delta);
                let dimension = 1 << sites;
                let diagonal_shift = delta.mul(&integer(sites)).unwrap();
                assert_eq!(h.entries(), reference, "{model:?}, L={sites}");
                for (index, d_entry) in d.entries().iter().enumerate() {
                    let expected = if index / dimension == index % dimension {
                        reference[index].add(&diagonal_shift).unwrap()
                    } else {
                        reference[index].clone()
                    };
                    assert_eq!(
                        d_entry.mul(&scale).unwrap(),
                        expected,
                        "{model:?}, L={sites}, index={index}"
                    );
                }
            }
        }
    }

    #[test]
    fn hamiltonians_extend_to_singular_transfer_parameters() {
        let sites = 3;
        let points = [
            (VertexModel::Xxx, "eta", 0, 1),
            (VertexModel::Xxz, "q", -1, -1),
            (VertexModel::Xxz, "q", 1, 1),
        ];
        for (model, symbol, parameter, delta) in points {
            let h = model.hamiltonian(sites).unwrap();
            let raw = model.logarithmic_derivative(sites).unwrap();
            let point = [(symbol, rational(parameter, 1))];
            let delta = RationalFunction::from_rational(rational(delta, 1));
            let expected: Vec<_> = local_hamiltonian(sites, &delta)
                .iter()
                .map(|entry| entry.as_rational().unwrap())
                .collect();
            assert_eq!(
                evaluate(&h, point),
                expected,
                "{model:?} at {symbol}={parameter}"
            );
            let singular = raw.get(0, 0).unwrap().evaluate(&HashMap::from([(
                Symbol::new(symbol),
                rational(parameter, 1),
            )]));
            assert!(matches!(
                singular,
                Err(RationalFunctionError::UndefinedAtPoint)
            ));
        }
    }

    #[test]
    fn invalid_lengths_are_rejected_before_allocating() {
        for sites in [0, 1, MAX_CHAIN_LENGTH + 1, usize::MAX] {
            let result = VertexModel::Xxx.transfer_matrix(sites);
            assert!(
                matches!(result, Err(VertexError::ChainLength { sites: given }) if given == sites)
            );
        }
    }

    fn local_hamiltonian(sites: usize, delta: &RationalFunction) -> Vec<RationalFunction> {
        let dimension = 1 << sites;
        let mut h = vec![RationalFunction::zero(); dimension * dimension];
        for column in 0..dimension {
            let mut spins = format!("{column:0sites$b}").into_bytes();
            for site in 0..sites {
                let neighbor = (site + 1) % sites;
                if spins[site] != spins[neighbor] {
                    spins.swap(site, neighbor);
                    let output =
                        usize::from_str_radix(std::str::from_utf8(&spins).unwrap(), 2).unwrap();
                    spins.swap(site, neighbor);
                    let off_diagonal = output * dimension + column;
                    let diagonal = column * dimension + column;
                    h[off_diagonal] = h[off_diagonal].add(&RationalFunction::one()).unwrap();
                    h[diagonal] = h[diagonal].sub(delta).unwrap();
                }
            }
        }
        h
    }

    fn evaluate<const N: usize>(
        matrix: &RationalFunctionMatrix,
        point: [(&str, BigRational); N],
    ) -> Vec<BigRational> {
        let point: HashMap<_, _> = point
            .into_iter()
            .map(|(name, value)| (Symbol::new(name), value))
            .collect();
        matrix
            .entries()
            .iter()
            .map(|entry| entry.evaluate(&point).unwrap())
            .collect()
    }

    fn rational(numerator: i64, denominator: i64) -> BigRational {
        BigRational::new(BigInt::from(numerator), BigInt::from(denominator))
    }
}
