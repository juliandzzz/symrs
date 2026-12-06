use symrs_algebra::{AlgExtElem, AlgebraicExtension};
use symrs_core::Expr;

use super::{FusionError, ModularData};

/// Finite-dimensional commutative Frobenius algebra over an exact number field.
/// The coproduct is adjoint to multiplication for the pairing epsilon(ab).
#[derive(Clone, Debug)]
pub struct FrobeniusAlgebra2D {
    field: AlgebraicExtension,
    multiplication: Vec<Vec<Vec<AlgExtElem>>>,
    unit: Vec<AlgExtElem>,
    counit: Vec<AlgExtElem>,
    dual_basis: Vec<Vec<AlgExtElem>>,
}

impl FrobeniusAlgebra2D {
    /// `multiplication[a][b][c]` is the coefficient of basis vector c in a*b.
    pub fn new(
        field: AlgebraicExtension,
        multiplication: Vec<Vec<Vec<Expr>>>,
        unit: Vec<Expr>,
        counit: Vec<Expr>,
    ) -> Result<Self, FusionError> {
        let n = unit.len();
        if n == 0
            || counit.len() != n
            || multiplication.len() != n
            || multiplication
                .iter()
                .any(|row| row.len() != n || row.iter().any(|entry| entry.len() != n))
        {
            return Err(FusionError::Invalid("incompatible Frobenius dimensions"));
        }
        let convert = |vector: Vec<Expr>| {
            vector
                .iter()
                .map(|x| field.from_expr(x))
                .collect::<Result<Vec<_>, _>>()
        };
        let multiplication = multiplication
            .into_iter()
            .map(|row| row.into_iter().map(convert).collect())
            .collect::<Result<_, _>>()?;
        let unit = convert(unit)?;
        let counit = convert(counit)?;
        Self::from_exact(field, multiplication, unit, counit)
    }

    /// The semisimple Verlinde algebra in its orthogonal idempotent basis.
    pub fn from_modular_data(data: &ModularData) -> Result<Self, FusionError> {
        let vacuum = data.vacuum_row();
        let field = vacuum[0].field().clone();
        let n = vacuum.len();
        let mut multiplication = vec![vec![vec![field.zero(); n]; n]; n];
        for (i, row) in multiplication.iter_mut().enumerate() {
            row[i][i] = field.one();
        }
        let counit = vacuum
            .iter()
            .map(|x| x.mul(x))
            .collect::<Result<Vec<_>, _>>()?;
        Self::from_exact(field.clone(), multiplication, vec![field.one(); n], counit)
    }

    pub fn multiplication(&self, a: usize, b: usize) -> Option<Vec<Expr>> {
        Some(Self::expressions(self.multiplication.get(a)?.get(b)?))
    }

    pub fn unit(&self) -> Vec<Expr> {
        Self::expressions(&self.unit)
    }

    pub fn counit(&self) -> Vec<Expr> {
        Self::expressions(&self.counit)
    }

    /// Matrix of coefficients for Delta(basis), indexed by the two output factors.
    pub fn comultiplication(&self, basis: usize) -> Result<Vec<Vec<Expr>>, FusionError> {
        self.coproduct(basis)?
            .iter()
            .map(|row| Ok(Self::expressions(row)))
            .collect()
    }

    /// Images of the basis under the handle operator H = m Delta.
    pub fn handle_operator(&self) -> Result<Vec<Vec<Expr>>, FusionError> {
        Ok(self
            .handle()?
            .iter()
            .map(|image| Self::expressions(image))
            .collect())
    }

    /// Evaluates epsilon H^g eta, valid even for nonsemisimple Frobenius algebras.
    pub fn partition_function(&self, genus: u32) -> Result<Expr, FusionError> {
        Ok(self.amplitude(genus)?.to_expr())
    }

    /// For g >= 1, verifies epsilon H^g eta = Tr(H^(g-1)).
    pub fn verify_trace_formula(&self, genus: u32) -> Result<bool, FusionError> {
        let exponent = genus.checked_sub(1).ok_or(FusionError::Invalid(
            "trace formula requires positive genus",
        ))?;
        let matrix = self.handle()?;
        let power = self.operator_power(matrix, exponent)?;
        let trace = power
            .iter()
            .enumerate()
            .try_fold(self.field.zero(), |acc, (i, row)| acc.add(&row[i]))?;
        Ok(trace == self.amplitude(genus)?)
    }

    pub fn verify_verlinde_formula(
        &self,
        data: &ModularData,
        genus: u32,
    ) -> Result<bool, FusionError> {
        let exponent = 2 - 2 * i64::from(genus);
        let sum = data
            .vacuum_row()
            .iter()
            .try_fold(self.field.zero(), |acc, x| acc.add(&x.pow(exponent)?))?;
        Ok(sum == self.amplitude(genus)?)
    }

    fn from_exact(
        field: AlgebraicExtension,
        multiplication: Vec<Vec<Vec<AlgExtElem>>>,
        unit: Vec<AlgExtElem>,
        counit: Vec<AlgExtElem>,
    ) -> Result<Self, FusionError> {
        let mut data = Self {
            field,
            multiplication,
            unit,
            counit,
            dual_basis: Vec::new(),
        };
        data.verify_product()?;
        let pairing = data
            .multiplication
            .iter()
            .map(|row| row.iter().map(|x| data.evaluate(x)).collect())
            .collect::<Result<Vec<_>, _>>()?;
        data.dual_basis = data.invert_pairing(pairing)?;
        Ok(data)
    }

    fn verify_product(&self) -> Result<(), FusionError> {
        let n = self.unit.len();
        for a in 0..n {
            let identity_action = self.action(&self.multiplication[a], &self.unit)?;
            if identity_action != self.basis(a) {
                return Err(FusionError::Invalid("invalid Frobenius unit"));
            }
            for b in 0..n {
                if self.multiplication[a][b] != self.multiplication[b][a] {
                    return Err(FusionError::Invalid("Frobenius product must commute"));
                }
                for c in 0..n {
                    let left = self.action(&self.multiplication[c], &self.multiplication[a][b])?;
                    let right = self.action(&self.multiplication[a], &self.multiplication[b][c])?;
                    if left != right {
                        return Err(FusionError::Invalid("Frobenius product must associate"));
                    }
                }
            }
        }
        Ok(())
    }

    fn invert_pairing(
        &self,
        mut pairing: Vec<Vec<AlgExtElem>>,
    ) -> Result<Vec<Vec<AlgExtElem>>, FusionError> {
        let n = self.unit.len();
        let mut inverse: Vec<_> = (0..n).map(|i| self.basis(i)).collect();
        for k in 0..n {
            let i = (k..n)
                .find(|&i| !pairing[i][k].is_zero())
                .ok_or(FusionError::Invalid("degenerate Frobenius pairing"))?;
            pairing.swap(k, i);
            inverse.swap(k, i);
            let pivot = pairing[k][k].inverse()?;
            for j in 0..n {
                pairing[k][j] = pairing[k][j].mul(&pivot)?;
                inverse[k][j] = inverse[k][j].mul(&pivot)?;
            }
            for i in (0..n).filter(|&i| i != k) {
                let scale = pairing[i][k].clone();
                for j in 0..n {
                    pairing[i][j] = pairing[i][j].sub(&scale.mul(&pairing[k][j])?)?;
                    inverse[i][j] = inverse[i][j].sub(&scale.mul(&inverse[k][j])?)?;
                }
            }
        }
        Ok(inverse)
    }

    fn coproduct(&self, i: usize) -> Result<Vec<Vec<AlgExtElem>>, FusionError> {
        let multiplication = self
            .multiplication
            .get(i)
            .ok_or(FusionError::Invalid("Frobenius index out of bounds"))?;
        self.dual_basis
            .iter()
            .map(|dual| self.action(multiplication, dual))
            .collect()
    }

    fn handle(&self) -> Result<Vec<Vec<AlgExtElem>>, FusionError> {
        (0..self.unit.len())
            .map(|i| {
                self.coproduct(i)?
                    .iter()
                    .zip(&self.multiplication)
                    .try_fold(
                        vec![self.field.zero(); self.unit.len()],
                        |mut acc, (row, product)| {
                            for (value, term) in acc.iter_mut().zip(self.action(product, row)?) {
                                *value = value.add(&term)?;
                            }
                            Ok(acc)
                        },
                    )
            })
            .collect()
    }

    fn amplitude(&self, genus: u32) -> Result<AlgExtElem, FusionError> {
        let matrix = self.operator_power(self.handle()?, genus)?;
        self.evaluate(&self.action(&matrix, &self.unit)?)
    }

    fn operator_power(
        &self,
        mut base: Vec<Vec<AlgExtElem>>,
        mut exponent: u32,
    ) -> Result<Vec<Vec<AlgExtElem>>, FusionError> {
        let mut result: Vec<_> = (0..self.unit.len()).map(|i| self.basis(i)).collect();
        while exponent != 0 {
            if exponent & 1 == 1 {
                result = result
                    .iter()
                    .map(|x| self.action(&base, x))
                    .collect::<Result<_, _>>()?;
            }
            exponent >>= 1;
            if exponent != 0 {
                base = base
                    .iter()
                    .map(|x| self.action(&base, x))
                    .collect::<Result<_, _>>()?;
            }
        }
        Ok(result)
    }

    fn action(
        &self,
        images: &[Vec<AlgExtElem>],
        vector: &[AlgExtElem],
    ) -> Result<Vec<AlgExtElem>, FusionError> {
        (0..self.unit.len())
            .map(|j| {
                vector
                    .iter()
                    .zip(images)
                    .try_fold(
                        self.field.zero(),
                        |acc, (x, y)| Ok(acc.add(&x.mul(&y[j])?)?),
                    )
            })
            .collect()
    }

    fn evaluate(&self, vector: &[AlgExtElem]) -> Result<AlgExtElem, FusionError> {
        Ok(vector
            .iter()
            .zip(&self.counit)
            .try_fold(self.field.zero(), |acc, (x, y)| acc.add(&x.mul(y)?))?)
    }

    fn basis(&self, i: usize) -> Vec<AlgExtElem> {
        let mut basis = vec![self.field.zero(); self.unit.len()];
        basis[i] = self.field.one();
        basis
    }

    fn expressions(entries: &[AlgExtElem]) -> Vec<Expr> {
        entries.iter().map(AlgExtElem::to_expr).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semisimple_surface_amplitudes_match_verlinde_and_trace() {
        let data = ModularData::ising().unwrap();
        let algebra = FrobeniusAlgebra2D::from_modular_data(&data).unwrap();
        for (g, expected) in [(0, 1), (1, 3), (2, 10), (3, 36)] {
            assert_eq!(
                algebra.partition_function(g).unwrap(),
                Expr::integer(expected)
            );
            assert!(algebra.verify_verlinde_formula(&data, g).unwrap());
            if g > 0 {
                assert!(algebra.verify_trace_formula(g).unwrap());
            }
        }
    }

    #[test]
    fn dual_numbers_have_nilpotent_handle() {
        let field = super::super::cyclotomic::field(1).unwrap();
        let e = Expr::integer;
        let algebra = FrobeniusAlgebra2D::new(
            field,
            vec![
                vec![vec![e(1), e(0)], vec![e(0), e(1)]],
                vec![vec![e(0), e(1)], vec![e(0), e(0)]],
            ],
            vec![e(1), e(0)],
            vec![e(0), e(1)],
        )
        .unwrap();
        assert_eq!(algebra.partition_function(0).unwrap(), e(0));
        assert_eq!(algebra.partition_function(1).unwrap(), e(2));
        assert_eq!(algebra.partition_function(2).unwrap(), e(0));
        assert!(algebra.verify_trace_formula(2).unwrap());
    }
}
