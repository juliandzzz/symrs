//! Singular products indexed by physical pole order (one-based).

use std::collections::{BTreeMap, btree_map::Entry};

use num_bigint::BigInt;
use num_rational::BigRational;
use symrs_core::{Expr, ExprError, int};
use thiserror::Error;

use super::field::{Field, Generator, Jet, Parity};
use super::nop::{NormalOrdering, divided, interchange, odd};

pub type Poles = BTreeMap<usize, Field>;

#[derive(Debug, Error)]
pub enum CftError {
    #[error("generator name {0} specified twice")]
    DuplicateGeneratorName(String),
    #[error("singular pole orders must be positive")]
    RegularPole,
    #[error("pole order {0} specified twice")]
    DuplicatePole(usize),
    #[error("an OPE is already registered for {0} and {1}")]
    DuplicatePair(String, String),
    #[error("coefficient of pole {0} has the wrong parity or conformal weight")]
    Grading(usize),
    #[error("the W3 presentation is singular at c = -22/5")]
    SingularCentralCharge,
    #[error(transparent)]
    Expr(#[from] ExprError),
}

/// Generator data of a filtered, freely generated vertex superalgebra.
#[derive(Clone, Debug, Default)]
pub struct OpeAlgebra {
    products: BTreeMap<(Generator, Generator), Poles>,
    generators: BTreeMap<String, Generator>,
}

impl OpeAlgebra {
    /// Registered generating fields in name order.
    pub fn generators(&self) -> impl ExactSizeIterator<Item = &Generator> {
        self.generators.values()
    }

    /// Installs a homogeneous OPE in the specified direction. The opposite
    /// direction follows from translation and graded skew symmetry.
    pub fn register(
        &mut self,
        a: &Generator,
        b: &Generator,
        poles: impl IntoIterator<Item = (usize, Field)>,
    ) -> Result<(), CftError> {
        let pair = (a.clone(), b.clone());
        if self.products.contains_key(&pair) || self.products.contains_key(&(b.clone(), a.clone()))
        {
            return Err(CftError::DuplicatePair(a.name().into(), b.name().into()));
        }
        let mut declarations = BTreeMap::new();
        self.check_declaration(&mut declarations, a)?;
        self.check_declaration(&mut declarations, b)?;
        let mut data = BTreeMap::new();
        for (q, coefficient) in poles {
            if q == 0 {
                return Err(CftError::RegularPole);
            }
            let weight = a.weight() + b.weight() - BigInt::from(q);
            let parity = a.parity() != b.parity();
            for (word, _) in coefficient.terms() {
                for jet in word {
                    self.check_declaration(&mut declarations, &jet.generator)?;
                }
                let degree: BigRational = word
                    .iter()
                    .map(|j| j.generator.weight() + BigInt::from(j.order))
                    .sum();
                if degree != weight || odd(word) != parity {
                    return Err(CftError::Grading(q));
                }
            }
            if data.insert(q, coefficient).is_some() {
                return Err(CftError::DuplicatePole(q));
            }
        }
        data.retain(|_, v| !v.is_zero());
        self.generators.append(&mut declarations);
        self.products.insert(pair, data);
        Ok(())
    }

    /// Straighten right-nested words into generator/derivative order,
    /// eliminating repeated odd jets with their self-contractions.
    pub fn canonical(&self, field: &Field) -> Field {
        self.ordering().canonical(field)
    }

    /// The (-1)-product, linear in each argument. This is generally neither
    /// graded commutative nor associative.
    pub fn normal(&self, left: &Field, right: &Field) -> Field {
        self.ordering().normal(left, right)
    }

    /// Translation acts by Leibniz on a word before PBW straightening.
    pub fn derivative(&self, field: &Field, order: usize) -> Field {
        self.ordering().derivative(field, order)
    }

    /// Quasi-associativity correction `:(:ab:)c: - :a(:bc:):`,
    /// computed from the singular OPEs, not by subtracting the two products.
    pub fn associator(&self, a: &Field, b: &Field, c: &Field) -> Field {
        self.ordering().associator(a, b, c)
    }

    /// All singular coefficients, omitting zero poles.
    pub fn ope(&self, a: &Field, b: &Field) -> Poles {
        let mut result = BTreeMap::new();
        for (x, alpha) in a.terms() {
            for (y, beta) in b.terms() {
                let scalar = alpha * beta;
                for (q, field) in self.word_ope(x, y) {
                    collect(&mut result, q, field.scale(scalar.clone()));
                }
            }
        }
        result
    }

    /// Residual of graded skew symmetry, including all Taylor descendants.
    /// Checking this separately matters for self-OPE input: for example, an
    /// antisymmetry-violating central pole can pass every Jacobi check.
    pub fn skew_residual(&self, a: &Field, b: &Field) -> Poles {
        let mut result = self.ope(a, b);
        for (x, alpha) in a.terms() {
            for (y, beta) in b.terms() {
                let sign = interchange(odd(x), odd(y));
                let factor = -(alpha * beta);
                for (q, coefficient) in self.skew(self.word_ope(y, x), sign) {
                    collect(&mut result, q, coefficient.scale(factor.clone()));
                }
            }
        }
        result
    }

    /// Graded mode-commutator residual at **all** positive pole pairs. An
    /// empty map means Jacobi holds; no weight or pole cutoff is used.
    pub fn jacobi(&self, a: &Field, b: &Field, c: &Field) -> BTreeMap<(usize, usize), Field> {
        let mut residual = BTreeMap::new();
        for (x, alpha) in a.terms() {
            for (y, beta) in b.terms() {
                let scalar = alpha * beta;
                let x_field = Field::word(x.to_vec());
                let y_field = Field::word(y.to_vec());
                for (q, bc) in self.ope(&y_field, c) {
                    for (p, value) in self.ope(&x_field, &bc) {
                        collect(&mut residual, (p, q), value.scale(scalar.clone()));
                    }
                }
                let reversed = -interchange(odd(x), odd(y)) * &scalar;
                for (p, ac) in self.ope(&x_field, c) {
                    for (q, value) in self.ope(&y_field, &ac) {
                        collect(&mut residual, (p, q), value.scale(reversed.clone()));
                    }
                }
                for (j, ab) in self.word_ope(x, y) {
                    for (r, value) in self.ope(&ab, c) {
                        for i in 0..r {
                            let scale = -&scalar * choose(j - 1 + i, i);
                            collect(&mut residual, (j + i, r - i), value.scale(scale));
                        }
                    }
                }
            }
        }
        residual
    }

    fn ordering(&self) -> NormalOrdering<impl Fn(&Field, &Field) -> Poles + '_> {
        NormalOrdering(move |a: &Field, b: &Field| self.ope(a, b))
    }

    fn word_ope(&self, left: &[Jet], right: &[Jet]) -> Poles {
        match (left, right) {
            ([], _) | (_, []) => BTreeMap::new(),
            ([a], [b]) => self.jet_ope(a, b),
            (_, [b, tail @ ..]) if !tail.is_empty() => self.right_wick(left, b, tail),
            _ => self.skew(
                self.word_ope(right, left),
                interchange(odd(left), odd(right)),
            ),
        }
    }

    fn check_declaration(
        &self,
        declarations: &mut BTreeMap<String, Generator>,
        g: &Generator,
    ) -> Result<(), CftError> {
        if let Some(prior) = declarations
            .get(g.name())
            .or_else(|| self.generators.get(g.name()))
        {
            if prior != g {
                return Err(CftError::DuplicateGeneratorName(g.name().into()));
            }
        } else {
            declarations.insert(g.name().into(), g.clone());
        }
        Ok(())
    }

    fn jet_ope(&self, a: &Jet, b: &Jet) -> Poles {
        let pair = (a.generator.clone(), b.generator.clone());
        let mut poles = if let Some(data) = self.products.get(&pair) {
            self.canonical_poles(data)
        } else if let Some(data) = self.products.get(&(pair.1, pair.0)) {
            let sign = interchange(
                a.generator.parity() == Parity::Fermionic,
                b.generator.parity() == Parity::Fermionic,
            );
            self.skew(self.canonical_poles(data), sign)
        } else {
            return BTreeMap::new();
        };
        for _ in 0..a.order {
            poles = poles
                .into_iter()
                .map(|(q, v)| (q + 1, v.scale(-Expr::integer(q))))
                .collect();
        }
        for _ in 0..b.order {
            let mut next = BTreeMap::new();
            for (q, v) in poles {
                collect(&mut next, q, self.derivative(&v, 1));
                collect(&mut next, q + 1, v.scale(Expr::integer(q)));
            }
            poles = next;
        }
        poles
    }

    fn canonical_poles(&self, poles: &Poles) -> Poles {
        poles
            .iter()
            .filter_map(|(&q, v)| {
                let canonical = self.canonical(v);
                (!canonical.is_zero()).then_some((q, canonical))
            })
            .collect()
    }

    fn skew(&self, reversed: Poles, sign: i64) -> Poles {
        let mut result = BTreeMap::new();
        for (r, field) in reversed {
            let phase = int(if r % 2 == 0 { sign } else { -sign });
            let mut translated = field;
            for j in 0..r {
                collect(
                    &mut result,
                    r - j,
                    translated.scale(phase.clone() * divided(j)),
                );
                if j + 1 < r {
                    translated = self.derivative(&translated, 1);
                }
                if translated.is_zero() {
                    break;
                }
            }
        }
        result
    }

    // Noncommutative Wick formula. The third term is the integral of the
    // double lambda-bracket; divided powers give the binomial coefficient.
    fn right_wick(&self, a: &[Jet], b: &Jet, tail: &[Jet]) -> Poles {
        let head = Field::word(vec![b.clone()]);
        let c = Field::word(tail.to_vec());
        let mut result = BTreeMap::new();
        for (p, ab) in self.word_ope(a, std::slice::from_ref(b)) {
            collect(&mut result, p, self.normal(&ab, &c));
            for (r, nested) in self.ope(&ab, &c) {
                collect(&mut result, p + r, nested.scale(choose(p + r - 1, p - 1)));
            }
        }
        let sign = int(interchange(
            odd(a),
            b.generator.parity() == Parity::Fermionic,
        ));
        for (q, ac) in self.word_ope(a, tail) {
            collect(&mut result, q, self.normal(&head, &ac).scale(sign.clone()));
        }
        result
    }
}

fn choose(n: usize, k: usize) -> Expr {
    let k = k.min(n - k);
    Expr::integer((1..=k).fold(BigInt::from(1u8), |c, i| c * (n - k + i) / i))
}

fn collect<K: Ord>(target: &mut BTreeMap<K, Field>, key: K, value: Field) {
    if value.is_zero() {
        return;
    }
    match target.entry(key) {
        Entry::Vacant(slot) => {
            slot.insert(value);
        }
        Entry::Occupied(mut slot) => {
            let sum = slot.get().plus(&value);
            if sum.is_zero() {
                drop(slot.remove());
            } else {
                drop(slot.insert(sum));
            }
        }
    }
}
