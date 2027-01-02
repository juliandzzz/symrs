use num_rational::BigRational;
use symrs_algebra::{AlgExtElem, AlgebraicExtension};
use symrs_core::Expr;

use super::{FusionError, FusionRing, cyclotomic};

/// Normalized modular S and diagonal twist T (the vacuum twist is one).
#[derive(Clone, Debug)]
pub struct ModularData {
    ring: FusionRing,
    conductor: usize,
    s: Vec<Vec<AlgExtElem>>,
    twists: Vec<AlgExtElem>,
}

impl ModularData {
    /// Entries must belong to Q(exp(2 pi i/conductor)); use the exact generator
    /// returned by [`Self::primitive_root`] to build symbolic entries.
    pub fn new(
        ring: FusionRing,
        conductor: usize,
        s: Vec<Vec<Expr>>,
        twists: Vec<Expr>,
    ) -> Result<Self, FusionError> {
        let field = cyclotomic::field(conductor)?;
        let s = s
            .iter()
            .map(|row| row.iter().map(|x| field.from_expr(x)).collect())
            .collect::<Result<Vec<_>, _>>()?;
        let twists = twists
            .iter()
            .map(|x| field.from_expr(x))
            .collect::<Result<Vec<_>, _>>()?;
        Self::from_exact(ring, conductor, s, twists)
    }

    pub fn primitive_root(conductor: usize) -> Result<Expr, FusionError> {
        Ok(cyclotomic::field(conductor)?.generator_expr().clone())
    }

    pub fn s(&self) -> Vec<Vec<Expr>> {
        self.s
            .iter()
            .map(|row| row.iter().map(AlgExtElem::to_expr).collect())
            .collect()
    }

    pub fn t(&self) -> Vec<Vec<Expr>> {
        self.ring
            .simples()
            .map(|i| {
                self.ring
                    .simples()
                    .map(|j| {
                        if i == j {
                            self.twists[i].to_expr()
                        } else {
                            Expr::integer(0)
                        }
                    })
                    .collect()
            })
            .collect()
    }

    pub fn verify_unitarity(&self) -> Result<bool, FusionError> {
        for (i, j) in self.pairs() {
            let inner = self
                .ring
                .simples()
                .try_fold(self.field().zero(), |acc, k| {
                    Ok::<_, FusionError>(
                        acc.add(&self.s[i][k].mul(&cyclotomic::conjugate(&self.s[j][k])?)?)?,
                    )
                })?;
            if !self.delta(&inner, i == j) {
                return Ok(false);
            }
        }
        for twist in &self.twists {
            if !twist.mul(&cyclotomic::conjugate(twist)?)?.is_one() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Checks S² = C and (ST)³ = (p_+/D) C for normalized S and unshifted T.
    pub fn verify_modular_relations(&self) -> Result<bool, FusionError> {
        let st: Vec<Vec<_>> = self
            .s
            .iter()
            .map(|row| {
                row.iter()
                    .zip(&self.twists)
                    .map(|(entry, theta)| entry.mul(theta))
                    .collect()
            })
            .collect::<Result<_, _>>()?;
        let squared = matrix_product(&self.s, &self.s)?;
        let cube = matrix_product(&matrix_product(&st, &st)?, &st)?;
        let phase = self.phase()?;
        for (i, j) in self.pairs() {
            let charge_conjugate = self.ring.dual(i) == Some(j);
            if !self.delta(&squared[i][j], charge_conjugate)
                || if charge_conjugate {
                    cube[i][j] != phase
                } else {
                    !cube[i][j].is_zero()
                }
            {
                return Ok(false);
            }
        }
        Ok(true)
    }

    pub fn verlinde_coefficient(&self, a: usize, b: usize, c: usize) -> Result<Expr, FusionError> {
        if a.max(b).max(c) >= self.ring.rank() {
            return Err(FusionError::Invalid("simple index out of bounds"));
        }
        Ok(self.verlinde(a, b, c)?.to_expr())
    }

    pub fn verify_verlinde(&self) -> Result<bool, FusionError> {
        for (a, b, c) in self.ring.triples() {
            let expected = BigRational::from_integer(self.ring.n(a, b, c).clone().into());
            if self.verlinde(a, b, c)?.as_rational() != Some(expected) {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Returns the unnormalized Gauss sums (p_+, p_-).
    pub fn gauss_sums(&self) -> Result<(Expr, Expr), FusionError> {
        let plus = self.phase()?.div(&self.s[0][0])?;
        let weight = self.s[0][0].pow(2)?;
        let minus = self.s[0]
            .iter()
            .zip(&self.twists)
            .try_fold(self.field().zero(), |acc, (s, t)| {
                acc.add(&s.mul(s)?.div(t)?)
            })?
            .div(&weight)?;
        Ok((plus.to_expr(), minus.to_expr()))
    }

    /// Returns the rational representative of c mod 8, when the phase is a root of unity.
    pub fn central_charge_mod_eight(&self) -> Result<Option<BigRational>, FusionError> {
        let order = if self.conductor.is_multiple_of(2) {
            self.conductor
        } else {
            self.conductor
                .checked_mul(2)
                .ok_or(FusionError::Invalid("central-charge order overflow"))?
        };
        let root = self.field().generator();
        // For odd conductor n, -zeta_n^((n+1)/2) is zeta_(2n).
        let step = if order == self.conductor {
            root
        } else {
            root.pow((self.conductor / 2 + 1) as i64)?.neg()
        };
        let phase = self.phase()?;
        let mut power = self.field().one();
        for m in 0..order {
            if phase == power {
                return Ok(Some(BigRational::new(
                    num_bigint::BigInt::from(m) * 8,
                    order.into(),
                )));
            }
            power = power.mul(&step)?;
        }
        Ok(None)
    }

    pub fn fibonacci() -> Result<Self, FusionError> {
        let f = cyclotomic::field(20)?;
        let z = f.generator();
        let phi = z.pow(2)?.add(&z.pow(-2)?)?;
        let inverse_d = z.add(&z.inverse()?)?.inverse()?;
        let off = phi.mul(&inverse_d)?;
        Self::from_exact(
            FusionRing::fibonacci(),
            20,
            vec![
                vec![inverse_d.clone(), off.clone()],
                vec![off, inverse_d.neg()],
            ],
            vec![f.one(), z.pow(8)?],
        )
    }

    pub fn ising() -> Result<Self, FusionError> {
        let f = cyclotomic::field(16)?;
        let z = f.generator();
        let h = f.from_rational(BigRational::new(1.into(), 2.into()));
        let x = z.pow(2)?.add(&z.pow(-2)?)?.mul(&h)?;
        Self::from_exact(
            FusionRing::ising(),
            16,
            vec![
                vec![h.clone(), x.clone(), h.clone()],
                vec![x.clone(), f.zero(), x.neg()],
                vec![h.clone(), x.neg(), h],
            ],
            vec![f.one(), z, f.one().neg()],
        )
    }

    pub fn semion() -> Result<Self, FusionError> {
        let f = cyclotomic::field(8)?;
        let z = f.generator();
        let h = z.add(&z.inverse()?)?.inverse()?;
        Self::from_exact(
            FusionRing::cyclic(2)?,
            8,
            vec![vec![h.clone(), h.clone()], vec![h.clone(), h.neg()]],
            vec![f.one(), z.pow(2)?],
        )
    }

    /// Pointed modular data for odd cyclic order and twist exp(2 pi i a²/n).
    /// The S convention uses the inverse bicharacter, so S² is charge conjugation.
    pub fn cyclic_odd(order: usize) -> Result<Self, FusionError> {
        if order.is_multiple_of(2) {
            return Err(FusionError::Invalid(
                "cyclic modular order must be positive and odd",
            ));
        }
        let conductor = order
            .checked_mul(4)
            .ok_or(FusionError::Invalid("cyclic modular conductor overflow"))?;
        let field = cyclotomic::field(conductor)?;
        let primitive = field.generator();
        let z = primitive.pow(4)?;
        let twist_power = |a: usize, b: usize| ((a as u128 * b as u128) % order as u128) as i64;
        let twists = (0..order)
            .map(|a| z.pow(twist_power(a, a)))
            .collect::<Result<Vec<_>, _>>()?;
        // The quadratic Gauss sum is sqrt(n) times i when n = 3 mod 4.
        let gauss = twists
            .iter()
            .try_fold(field.zero(), |sum, theta| sum.add(theta))?;
        let inverse_d = if order % 4 == 1 {
            gauss.inverse()?
        } else {
            primitive.pow(order as i64)?.div(&gauss)?
        };
        let s = (0..order)
            .map(|a| {
                (0..order)
                    .map(|b| inverse_d.mul(&z.pow(-2 * twist_power(a, b))?))
                    .collect()
            })
            .collect::<Result<_, _>>()?;
        Self::from_exact(FusionRing::cyclic(order)?, conductor, s, twists)
    }

    pub(super) fn vacuum_row(&self) -> &[AlgExtElem] {
        &self.s[0]
    }

    fn from_exact(
        ring: FusionRing,
        conductor: usize,
        s: Vec<Vec<AlgExtElem>>,
        twists: Vec<AlgExtElem>,
    ) -> Result<Self, FusionError> {
        let n = ring.rank();
        if s.len() != n
            || s.iter().any(|row| row.len() != n)
            || twists.len() != n
            || !twists[0].is_one()
            || twists.iter().any(AlgExtElem::is_zero)
            || !ring.verify_commutativity()
            || s[0].iter().any(AlgExtElem::is_zero)
        {
            return Err(FusionError::Invalid(
                "incompatible modular data dimensions, vacuum row or vacuum twist",
            ));
        }
        if (0..n).any(|i| (0..n).any(|j| s[i][j] != s[j][i])) {
            return Err(FusionError::Invalid("S is not symmetric"));
        }
        Ok(Self {
            ring,
            conductor,
            s,
            twists,
        })
    }

    fn field(&self) -> &AlgebraicExtension {
        self.s[0][0].field()
    }

    fn pairs(&self) -> impl Iterator<Item = (usize, usize)> + '_ {
        self.ring
            .simples()
            .flat_map(|i| self.ring.simples().map(move |j| (i, j)))
    }

    fn delta(&self, value: &AlgExtElem, diagonal: bool) -> bool {
        if diagonal {
            value.is_one()
        } else {
            value.is_zero()
        }
    }

    fn phase(&self) -> Result<AlgExtElem, FusionError> {
        let sum = self.s[0]
            .iter()
            .zip(&self.twists)
            .try_fold(self.field().zero(), |acc, (s, t)| {
                acc.add(&s.mul(s)?.mul(t)?)
            })?;
        Ok(sum.div(&self.s[0][0])?)
    }

    fn verlinde(&self, a: usize, b: usize, c: usize) -> Result<AlgExtElem, FusionError> {
        self.ring.simples().try_fold(self.field().zero(), |acc, x| {
            let term = self.s[a][x]
                .mul(&self.s[b][x])?
                .mul(&cyclotomic::conjugate(&self.s[c][x])?)?
                .div(&self.s[0][x])?;
            Ok(acc.add(&term)?)
        })
    }
}

fn matrix_product(
    left: &[Vec<AlgExtElem>],
    right: &[Vec<AlgExtElem>],
) -> Result<Vec<Vec<AlgExtElem>>, FusionError> {
    let zero = left[0][0].field().zero();
    left.iter()
        .map(|row| {
            (0..right.len())
                .map(|j| {
                    row.iter()
                        .zip(right)
                        .try_fold(zero.clone(), |acc, (x, y)| Ok(acc.add(&x.mul(&y[j])?)?))
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canonical_modular_data_recovers_fusion_and_anomalies() {
        for (data, n, d) in [
            (ModularData::fibonacci(), 14, 5),
            (ModularData::ising(), 1, 2),
            (ModularData::semion(), 1, 1),
        ] {
            let data = data.unwrap();
            assert!(data.verify_unitarity().unwrap());
            assert!(data.verify_modular_relations().unwrap());
            assert!(data.verify_verlinde().unwrap());
            assert_eq!(
                data.central_charge_mod_eight().unwrap(),
                Some(BigRational::new(n.into(), d.into()))
            );
        }
    }

    #[test]
    fn pointed_modular_data_checks_nontrivial_charge_conjugation_and_public_expr_input() {
        let data = ModularData::cyclic_odd(3).unwrap();
        let t = data.t();
        let data = ModularData::new(
            FusionRing::cyclic(3).unwrap(),
            12,
            data.s(),
            t.into_iter()
                .enumerate()
                .map(|(i, row)| row[i].clone())
                .collect(),
        )
        .unwrap();
        assert!(data.verify_modular_relations().unwrap());
        assert!(data.verify_unitarity().unwrap());
        assert!(data.verify_verlinde().unwrap());
        assert_eq!(
            data.central_charge_mod_eight().unwrap(),
            Some(BigRational::from_integer(2.into()))
        );
    }
}
