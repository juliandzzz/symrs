use num_bigint::{BigInt, BigUint};
use num_rational::BigRational;
use num_traits::{One, Zero};
use symrs_core::{ExactConstant, Expr};

use super::{FusionError, perron};

/// A based ring with simple labels `0..rank`, vacuum `0`, and duality.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FusionRing {
    duals: Vec<usize>,
    coefficients: Vec<BigUint>,
}

impl FusionRing {
    /// Coefficients are flattened in `(a, b, c)` order, with `c` varying fastest.
    pub fn new(duals: Vec<usize>, coefficients: Vec<BigUint>) -> Result<Self, FusionError> {
        let rank = duals.len();
        if rank == 0 || rank.checked_pow(3) != Some(coefficients.len()) {
            return Err(FusionError::Invalid(
                "coefficient tensor must have shape rank cubed",
            ));
        }
        let ring = Self {
            duals,
            coefficients,
        };
        if !ring.verify_rigidity() || !ring.verify_associativity() {
            return Err(FusionError::Invalid(
                "unit, duality, or associativity failed",
            ));
        }
        Ok(ring)
    }

    pub fn rank(&self) -> usize {
        self.duals.len()
    }

    pub fn dual(&self, a: usize) -> Option<usize> {
        self.duals.get(a).copied()
    }

    pub fn coefficient(&self, a: usize, b: usize, c: usize) -> Option<&BigUint> {
        (a.max(b).max(c) < self.rank()).then(|| self.n(a, b, c))
    }

    /// Rows are output simples and columns are input simples.
    pub fn fusion_matrix(&self, a: usize) -> Option<Vec<Vec<BigUint>>> {
        (a < self.rank()).then(|| {
            self.simples()
                .map(|c| self.simples().map(|b| self.n(a, b, c).clone()).collect())
                .collect()
        })
    }

    pub fn verify_commutativity(&self) -> bool {
        self.triples()
            .all(|(a, b, c)| self.n(a, b, c) == self.n(b, a, c))
    }

    pub fn verify_rigidity(&self) -> bool {
        self.duals[0] == 0
            && self.simples().all(|a| self.dual(self.duals[a]) == Some(a))
            && self.triples().all(|(a, b, c)| {
                self.n(a, b, c) == self.n(self.duals[a], c, b)
                    && self.n(a, b, c) == self.n(c, self.duals[b], a)
                    && (a != 0 || *self.n(a, b, c) == BigUint::from(u8::from(b == c)))
                    && (c != 0 || *self.n(a, b, c) == BigUint::from(u8::from(b == self.duals[a])))
            })
    }

    pub fn verify_associativity(&self) -> bool {
        self.triples().all(|(a, b, c)| {
            self.simples().all(|d| {
                let left: BigUint = self
                    .simples()
                    .filter(|&x| !self.n(a, b, x).is_zero())
                    .map(|x| self.n(a, b, x) * self.n(x, c, d))
                    .sum();
                let right: BigUint = self
                    .simples()
                    .filter(|&x| !self.n(b, c, x).is_zero())
                    .map(|x| self.n(b, c, x) * self.n(a, x, d))
                    .sum();
                left == right
            })
        })
    }

    /// Computes the unique positive fusion character with vacuum dimension one.
    pub fn quantum_dimensions(&self) -> Result<Vec<Expr>, FusionError> {
        Ok(self
            .perron_dimensions()?
            .iter()
            .map(symrs_algebra::AlgExtElem::to_expr)
            .collect())
    }

    pub fn total_quantum_dimension(&self) -> Result<Expr, FusionError> {
        let dimensions = self.perron_dimensions()?;
        let mut squared = dimensions[0].field().zero();
        for d in dimensions {
            squared = squared.add(&d.mul(&d)?)?;
        }
        Ok(Expr::pow_rational(
            squared.to_expr(),
            BigRational::new(1.into(), 2.into()),
        )?)
    }

    pub fn fibonacci() -> Self {
        Self::from_rule(
            vec![0, 1],
            |a, b, c| {
                if a == 0 || b == 0 { c == a + b } else { true }
            },
        )
    }

    /// Labels are vacuum, spin object sigma, and fermion psi.
    pub fn ising() -> Self {
        Self::su2(2).expect("fixed level fits in memory")
    }

    pub fn cyclic(order: usize) -> Result<Self, FusionError> {
        Self::check_rank(order)?;
        Ok(Self::from_rule(
            (0..order).map(|a| (order - a) % order).collect(),
            |a, b, c| c == (a + b) % order,
        ))
    }

    /// Tambara–Yamagami rules for a finite abelian group given by its product table.
    /// The non-invertible simple is labeled by the order of the group.
    pub fn tambara_yamagami(product: &[Vec<usize>]) -> Result<Self, FusionError> {
        let n = product.len();
        Self::check_rank(
            n.checked_add(1)
                .ok_or(FusionError::Invalid("rank overflow"))?,
        )?;
        if n == 0
            || product
                .iter()
                .any(|row| row.len() != n || row.iter().any(|&a| a >= n))
        {
            return Err(FusionError::Invalid("invalid group product table"));
        }
        let mut duals = product
            .iter()
            .map(|row| row.iter().position(|&a| a == 0))
            .collect::<Option<Vec<_>>>()
            .ok_or(FusionError::Invalid("group inverse does not exist"))?;
        duals.push(n);
        let coefficients = rule_tensor(n + 1, |a, b, c| match (a == n, b == n) {
            (true, true) => c < n,
            (true, false) | (false, true) => c == n,
            (false, false) => c == product[a][b],
        });
        Self::new(duals, coefficients)
    }

    /// The simple labels are twice the spins, from zero through `level`.
    pub fn su2(level: usize) -> Result<Self, FusionError> {
        let rank = level
            .checked_add(1)
            .ok_or(FusionError::Invalid("rank overflow"))?;
        Self::check_rank(rank)?;
        Ok(Self::from_rule((0..rank).collect(), |a, b, c| {
            (a + b + c).is_multiple_of(2)
                && c >= a.abs_diff(b)
                && c <= (a + b).min(2 * level - a - b)
        }))
    }

    /// Closed form for the PF dimensions at `SU(2)_k`, without factoring a matrix.
    pub fn su2_dimensions(level: usize) -> Vec<Expr> {
        let theta = Expr::mul([
            Expr::exact_constant(ExactConstant::Pi),
            Expr::rational(1, BigInt::from(level) + 2).expect("positive denominator"),
        ]);
        let sine = Expr::apply("Sin", [theta.clone()]);
        std::iter::once(Expr::integer(1))
            .chain((1..=level).map(|a| {
                Expr::mul([
                    Expr::apply(
                        "Sin",
                        [Expr::mul([
                            Expr::integer(BigInt::from(a) + 1),
                            theta.clone(),
                        ])],
                    ),
                    Expr::pow(sine.clone(), -1).expect("sine is positive"),
                ])
            }))
            .collect()
    }

    pub(super) fn perron_dimensions(&self) -> Result<Vec<symrs_algebra::AlgExtElem>, FusionError> {
        let matrix = self
            .simples()
            .map(|c| {
                self.simples()
                    .map(|b| {
                        BigRational::from_integer(
                            self.simples()
                                .map(|a| self.n(a, b, c))
                                .sum::<num_bigint::BigUint>()
                                .into(),
                        )
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        perron::dimensions(&matrix)
    }

    pub(super) fn n(&self, a: usize, b: usize, c: usize) -> &BigUint {
        &self.coefficients[(a * self.rank() + b) * self.rank() + c]
    }

    pub(super) fn simples(&self) -> std::ops::Range<usize> {
        0..self.rank()
    }

    pub(super) fn triples(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        self.simples().flat_map(move |a| {
            self.simples()
                .flat_map(move |b| self.simples().map(move |c| (a, b, c)))
        })
    }

    pub(super) fn admits(&self, a: usize, b: usize, c: usize) -> bool {
        !self.n(a, b, c).is_zero()
    }

    pub(super) fn multiplicity_free(&self) -> bool {
        self.coefficients.iter().all(|n| n.is_zero() || n.is_one())
    }

    fn from_rule(duals: Vec<usize>, rule: impl Fn(usize, usize, usize) -> bool) -> Self {
        Self {
            coefficients: rule_tensor(duals.len(), rule),
            duals,
        }
    }

    fn check_rank(rank: usize) -> Result<(), FusionError> {
        if rank == 0
            || rank
                .checked_pow(3)
                .and_then(|n| n.checked_mul(size_of::<BigUint>()))
                .is_none_or(|bytes| bytes > isize::MAX as usize)
        {
            return Err(FusionError::Invalid("fusion tensor rank out of range"));
        }
        Ok(())
    }
}

fn rule_tensor(n: usize, rule: impl Fn(usize, usize, usize) -> bool) -> Vec<BigUint> {
    let rule = &rule;
    (0..n)
        .flat_map(|a| {
            (0..n).flat_map(move |b| (0..n).map(move |c| BigUint::from(u8::from(rule(a, b, c)))))
        })
        .collect()
}
