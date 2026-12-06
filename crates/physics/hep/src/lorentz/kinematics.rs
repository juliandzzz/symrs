//! Four-momenta and exact Mandelstam substitutions for scattering kinematics.

use std::collections::{BTreeSet, HashMap};

use symrs_algebra::{RationalFunction, RationalFunctionMatrix, RationalFunctionMatrixError};
use symrs_core::{DomainCondition, Expr, ExprError, ExprView, Symbol, free_symbols, substitute};
use thiserror::Error;

/// A named four-momentum.
#[derive(Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Momentum {
    name: Symbol,
}

impl Momentum {
    /// Creates a momentum with a symbolic name such as `p1`.
    pub fn new(name: impl AsRef<str>) -> Self {
        Self {
            name: Symbol::new(name),
        }
    }

    /// Returns the momentum name.
    pub fn name(&self) -> &str {
        self.name.name()
    }

    /// Returns the momentum as a scalar expression.
    pub fn to_expr(&self) -> Expr {
        Expr::symbol(self.name())
    }

    /// Returns the Minkowski inner product `self . other` as an expression.
    pub fn dot(&self, other: &Self) -> Expr {
        dot(self, other)
    }
}

impl std::fmt::Display for Momentum {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{}", self.name.name())
    }
}

/// Returns the canonical Minkowski inner product `left . right`.
pub fn dot(left: &Momentum, right: &Momentum) -> Expr {
    let (first, second) = if left <= right {
        (left, right)
    } else {
        (right, left)
    };
    Expr::apply("dot", [first.to_expr(), second.to_expr()])
}

/// Errors raised by the Mandelstam substitution helper.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum KinematicsError {
    /// A momentum is not one of the four external legs.
    #[error("momentum `{0}` is not one of the four external legs")]
    UnknownMomentum(String),
    /// A scalar expression could not be rebuilt after substitution.
    #[error(transparent)]
    Expression(#[from] ExprError),
}

/// Mandelstam substitution for `p1 + p2 -> p3 + p4`.
///
/// The convention is `s = (p1 + p2)^2`, `t = (p1 - p3)^2`, `u = (p1 - p4)^2`
/// with on-shell masses `p_i^2 = m_i^2`. The helper rewrites `dot(p_i, p_j)`
/// into exact expressions in `s`, `t`, `u`, and the masses.
#[derive(Clone, Debug)]
pub struct Kinematics {
    momenta: [Momentum; 4],
    masses: [Expr; 4],
}

impl Kinematics {
    /// Creates kinematics with default momentum names `p1`, `p2`, `p3`, `p4`.
    pub fn new(masses: [Expr; 4]) -> Self {
        Self {
            momenta: [
                Momentum::new("p1"),
                Momentum::new("p2"),
                Momentum::new("p3"),
                Momentum::new("p4"),
            ],
            masses,
        }
    }

    /// Creates massless kinematics.
    pub fn massless() -> Self {
        Self::new([
            Expr::integer(0),
            Expr::integer(0),
            Expr::integer(0),
            Expr::integer(0),
        ])
    }

    /// Creates kinematics with explicit momentum names.
    pub fn with_momenta(momenta: [Momentum; 4], masses: [Expr; 4]) -> Self {
        Self { momenta, masses }
    }

    /// Returns the four external momenta.
    pub fn momenta(&self) -> &[Momentum; 4] {
        &self.momenta
    }

    /// Returns the four on-shell masses.
    pub fn masses(&self) -> &[Expr; 4] {
        &self.masses
    }

    /// Returns `s`.
    pub fn s(&self) -> Expr {
        Expr::symbol("s")
    }

    /// Returns `t`.
    pub fn t(&self) -> Expr {
        Expr::symbol("t")
    }

    /// Returns `u`.
    pub fn u(&self) -> Expr {
        Expr::symbol("u")
    }

    /// Returns the index of a momentum when it is one of the four external legs.
    pub fn leg(&self, momentum: &Momentum) -> Option<usize> {
        self.momenta.iter().position(|leg| leg == momentum)
    }

    /// Returns the invariant `p_i . p_j` in terms of `s`, `t`, `u`, and the masses.
    pub fn dot_indexed(&self, left: usize, right: usize) -> Result<Expr, KinematicsError> {
        if left >= 4 || right >= 4 {
            return Err(KinematicsError::UnknownMomentum(format!(
                "p{left} or p{right}"
            )));
        }
        if left == right {
            return Ok(self.square_mass(left));
        }
        let (first, second) = (left.min(right), left.max(right));
        let expression = match (first, second) {
            (0, 1) | (2, 3) => self.half_s(self.s(), first, second),
            (0, 2) | (1, 3) => self.half_other(self.t(), first, second),
            (0, 3) | (1, 2) => self.half_other(self.u(), first, second),
            _ => {
                return Err(KinematicsError::UnknownMomentum(format!(
                    "p{left} or p{right}"
                )));
            }
        };
        Ok(expression)
    }

    /// Rewrites every `dot(p_i, p_j)` in an expression.
    pub fn reduce(&self, expression: &Expr) -> Result<Expr, KinematicsError> {
        let mut dots = BTreeSet::new();
        expression.visit_unique(|node| {
            if let ExprView::Function { function, args } = node.view()
                && function.name() == "dot"
                && args.len() == 2
            {
                dots.insert(node.clone());
            }
        });
        let mut replacements: HashMap<Expr, Expr> = HashMap::new();
        for term in dots {
            let ExprView::Function { args, .. } = term.view() else {
                continue;
            };
            let (Some(left), Some(right)) = (args[0].as_symbol(), args[1].as_symbol()) else {
                continue;
            };
            let left = Momentum::new(left.name());
            let right = Momentum::new(right.name());
            replacements.insert(term.clone(), self.dot(&left, &right)?);
        }
        Ok(substitute(expression, &replacements)?)
    }

    /// Returns the invariant `left . right` in terms of Mandelstam variables.
    pub fn dot(&self, left: &Momentum, right: &Momentum) -> Result<Expr, KinematicsError> {
        let left_index = self
            .leg(left)
            .ok_or_else(|| KinematicsError::UnknownMomentum(left.name().to_owned()))?;
        let right_index = self
            .leg(right)
            .ok_or_else(|| KinematicsError::UnknownMomentum(right.name().to_owned()))?;
        self.dot_indexed(left_index, right_index)
    }

    /// Returns the algebraic identity `s + t + u = sum_i m_i^2`.
    /// Invariant two-body flux `4 sqrt((p0·p1)^2 - p0^2 p1^2)`.
    pub fn flux(&self, p0: &Momentum, p1: &Momentum) -> Result<Expr, KinematicsError> {
        let m0_squared = self.dot(p0, p0)?;
        let m1_squared = self.dot(p1, p1)?;
        let pair_invariant = Expr::add([
            m0_squared.clone(),
            m1_squared.clone(),
            Expr::mul([Expr::integer(2), self.dot(p0, p1)?]),
        ]);
        two_body_flux(&pair_invariant, &m0_squared, &m1_squared)
    }

    pub fn mandelstam_relation(&self) -> Expr {
        let mut terms = vec![self.s(), self.t(), self.u()];
        for index in 0..4 {
            terms.push(Expr::mul([Expr::integer(-1), self.square_mass(index)]));
        }
        Expr::add(terms)
    }

    fn square_mass(&self, index: usize) -> Expr {
        Expr::mul([self.masses[index].clone(), self.masses[index].clone()])
    }

    fn half_s(&self, invariant: Expr, first: usize, second: usize) -> Expr {
        let masses = Expr::add([self.square_mass(first), self.square_mass(second)]);
        self.half(Expr::add([
            invariant,
            Expr::mul([Expr::integer(-1), masses]),
        ]))
    }

    fn half_other(&self, invariant: Expr, first: usize, second: usize) -> Expr {
        let masses = Expr::add([self.square_mass(first), self.square_mass(second)]);
        self.half(Expr::add([
            Expr::mul([Expr::integer(-1), invariant]),
            masses,
        ]))
    }

    fn half(&self, numerator: Expr) -> Expr {
        Expr::mul([
            Expr::rational(1, 2).expect("one half is a valid rational"),
            numerator,
        ])
    }
}

/// Kaellen (triangle) function lambda(s, m1^2, m2^2) for two-body scattering.
pub fn mandelstam_lambda(s: &Expr, first_mass_squared: &Expr, second_mass_squared: &Expr) -> Expr {
    Expr::add([
        Expr::mul([s.clone(), s.clone()]),
        Expr::mul([
            Expr::integer(-2),
            s.clone(),
            Expr::add([first_mass_squared.clone(), second_mass_squared.clone()]),
        ]),
        Expr::pow(
            Expr::add([
                first_mass_squared.clone(),
                Expr::mul([Expr::integer(-1), second_mass_squared.clone()]),
            ]),
            2,
        )
        .expect("a squared difference is a valid expression"),
    ])
}

/// Squared two-body flux `16 [(p0.p1)^2 - m0^2 m1^2] = 4 lambda`.
pub fn two_body_flux_squared(
    s: &Expr,
    first_mass_squared: &Expr,
    second_mass_squared: &Expr,
) -> Expr {
    Expr::mul([
        Expr::integer(4),
        mandelstam_lambda(s, first_mass_squared, second_mass_squared),
    ])
}

/// Two-body flux factor 2 sqrt(lambda(s, m1^2, m2^2)).
pub fn two_body_flux(
    s: &Expr,
    first_mass_squared: &Expr,
    second_mass_squared: &Expr,
) -> Result<Expr, KinematicsError> {
    let lambda = mandelstam_lambda(s, first_mass_squared, second_mass_squared);
    Ok(Expr::mul([
        Expr::integer(2),
        Expr::pow_rational(lambda, num_rational::BigRational::new(1.into(), 2.into()))?,
    ]))
}

/// Errors in a multipoint kinematic configuration or calculation.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
#[non_exhaustive]
pub enum MultiPointKinematicsError {
    /// The external leg count is below three.
    #[error("multipoint kinematics requires at least three legs, got {0}")]
    TooFewLegs(usize),
    /// The momentum, squared-mass and sign lists disagree on the leg count.
    #[error("kinematics has {momenta} momenta, {mass_squares} squared masses and {signs} signs")]
    LengthMismatch {
        /// Number of momentum names.
        momenta: usize,
        /// Number of squared masses.
        mass_squares: usize,
        /// Number of signs.
        signs: usize,
    },
    /// A leg sign is not +1 or -1.
    #[error("leg {leg} has invalid sign {sign}; expected +1 or -1")]
    InvalidSign {
        /// Zero-based leg index.
        leg: usize,
        /// Sign supplied by the caller.
        sign: i8,
    },
    /// A momentum name identifies more than one leg.
    #[error("duplicate momentum `{0}`")]
    DuplicateMomentum(Momentum),
    /// A supplied squared mass uses a symbol reserved by the invariant basis.
    #[error("squared-mass expression uses invariant basis symbol `{0}`")]
    InvariantSymbolCollision(String),
    /// A named momentum is not an external leg.
    #[error("momentum `{0}` is not an external leg")]
    UnknownMomentum(Momentum),
    /// A zero-based index does not identify an external leg.
    #[error("leg index {index} is out of range for {count} legs")]
    LegOutOfRange {
        /// Index supplied by the caller.
        index: usize,
        /// Number of external legs.
        count: usize,
    },
    /// A pair invariant requires two distinct legs.
    #[error("a pair invariant requires distinct legs, got leg {0} twice")]
    RepeatedInvariantLeg(usize),
    /// A specialization key is not an unguarded scalar symbol.
    #[error("expected a scalar symbol as a specialization key, got `{0}`")]
    NonSymbolSubstitution(Expr),
    /// A scalar expression could not be rebuilt during substitution.
    #[error(transparent)]
    Expression(#[from] ExprError),
    /// Exact matrix arithmetic failed.
    #[error(transparent)]
    Gram(#[from] RationalFunctionMatrixError),
}

/// Status of the four-dimensional Gram rank condition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gram4dStatus {
    /// Momentum conservation or the exact specialization gives rank at most four.
    Satisfied,
    /// The exact specialization has rank greater than four.
    Violated,
    /// The specialization does not yield an exact rational Gram matrix.
    Unresolved,
}

/// On-shell Mandelstam kinematics for three or more external momenta.
///
/// For momenta `p_i` and signs `ε_i`, let `q_i = ε_i p_i`. This helper imposes
/// `Σ q_i = 0` and `p_i² = m_i²`, with squared masses `m_i²` supplied
/// directly. The pair invariants are `s_ij = (q_i + q_j)²`. Dot products and
/// Gram matrices instead refer to the raw `p_i`.
/// The basis accounts for linear relations only, not dimension-dependent
/// Gram constraints or the physical signature of an exact specialization.
#[derive(Clone, Debug)]
pub struct MultiPointKinematics {
    momenta: Vec<Momentum>,
    mass_squares: Vec<Expr>,
    signs: Vec<i8>,
    basis: Vec<((usize, usize), Expr)>,
    gram: Vec<Vec<Expr>>,
}

impl MultiPointKinematics {
    /// Creates kinematics with default momentum names `p1`, `p2`, and so on.
    ///
    /// # Errors
    /// Returns an error for fewer than three legs, a mismatched sign count,
    /// invalid signs, or a squared mass using a reserved basis symbol.
    pub fn new(mass_squares: Vec<Expr>, signs: Vec<i8>) -> Result<Self, MultiPointKinematicsError> {
        let momenta = (1..=mass_squares.len())
            .map(|leg| Momentum::new(format!("p{leg}")))
            .collect();
        Self::with_momenta(momenta, mass_squares, signs)
    }

    /// Creates kinematics with explicit momentum names, squared masses and signs (`+1` or `-1`).
    ///
    /// # Errors
    /// Returns an error for mismatched list lengths, fewer than three legs,
    /// duplicate momentum names, invalid signs, or a squared mass using a basis symbol.
    pub fn with_momenta(
        momenta: Vec<Momentum>,
        mass_squares: Vec<Expr>,
        signs: Vec<i8>,
    ) -> Result<Self, MultiPointKinematicsError> {
        let count = momenta.len();
        if count != mass_squares.len() || count != signs.len() {
            return Err(MultiPointKinematicsError::LengthMismatch {
                momenta: count,
                mass_squares: mass_squares.len(),
                signs: signs.len(),
            });
        }
        if count < 3 {
            return Err(MultiPointKinematicsError::TooFewLegs(count));
        }
        let mut names = BTreeSet::new();
        for (leg, (momentum, &sign)) in momenta.iter().zip(&signs).enumerate() {
            if !names.insert(momentum) {
                return Err(MultiPointKinematicsError::DuplicateMomentum(
                    momentum.clone(),
                ));
            }
            if !matches!(sign, -1 | 1) {
                return Err(MultiPointKinematicsError::InvalidSign { leg, sign });
            }
        }

        let cycle: &[usize] = match count {
            4 => &[0, 2, 3],
            5 => &[0, 2, 4, 1, 3],
            _ => &[0, 1, count - 1],
        };
        let leaves: Vec<_> = (0..count).filter(|leg| !cycle.contains(leg)).collect();
        let basis = invariant_basis(count, cycle, &leaves);
        let mass_symbols: BTreeSet<_> = mass_squares.iter().flat_map(free_symbols).collect();
        for (_, invariant) in &basis {
            let symbol = invariant.as_symbol().expect("basis entries are symbols");
            if mass_symbols.contains(symbol) {
                return Err(MultiPointKinematicsError::InvariantSymbolCollision(
                    symbol.name().to_owned(),
                ));
            }
        }
        let gram = raw_gram(&mass_squares, &signs, &basis, cycle, &leaves);
        Ok(Self {
            momenta,
            mass_squares,
            signs,
            basis,
            gram,
        })
    }

    /// Returns the raw external momenta in leg order.
    pub fn momenta(&self) -> &[Momentum] {
        &self.momenta
    }

    /// Returns the on-shell squared masses in leg order.
    pub fn mass_squares(&self) -> &[Expr] {
        &self.mass_squares
    }

    /// Returns the signs taking the raw momenta to the all-outgoing convention.
    pub fn signs(&self) -> &[i8] {
        &self.signs
    }

    /// Returns the zero-based index of a named external momentum.
    pub fn leg(&self, momentum: &Momentum) -> Option<usize> {
        self.momenta.iter().position(|leg| leg == momentum)
    }

    /// Returns the `n(n−3)/2` independent pair invariants and their zero-based leg pairs.
    ///
    /// These are `s12, s23` for four legs and `s12, s23, s34, s45, s51` for
    /// five. For other leg counts the pairs are in lexicographic order. In
    /// names, indices are one-based and separated by `_` when either has
    /// more than one digit (for example `s1_10`).
    pub fn basis(&self) -> &[((usize, usize), Expr)] {
        &self.basis
    }

    /// Returns `(ε_left p_left + ε_right p_right)²` for a pair of distinct legs.
    ///
    /// # Errors
    /// Returns an error if either zero-based leg index is out of range or
    /// the two indices are equal.
    pub fn invariant(&self, left: usize, right: usize) -> Result<Expr, MultiPointKinematicsError> {
        let dot = self.dot_indexed(left, right)?;
        if left == right {
            return Err(MultiPointKinematicsError::RepeatedInvariantLeg(left));
        }
        let coefficient = Expr::integer(2 * self.signs[left] * self.signs[right]);
        Ok(Expr::add([
            self.gram[left][left].clone(),
            self.gram[right][right].clone(),
            scale_sum(&dot, &coefficient),
        ]))
    }

    /// Returns the raw scalar product `p_left · p_right`.
    ///
    /// # Errors
    /// Returns an error if either zero-based leg index is out of range.
    pub fn dot_indexed(
        &self,
        left: usize,
        right: usize,
    ) -> Result<Expr, MultiPointKinematicsError> {
        self.validate_leg(left)?;
        self.validate_leg(right)?;
        Ok(self.gram[left][right].clone())
    }

    /// Returns the raw scalar product of two named external momenta.
    ///
    /// # Errors
    /// Returns an error if either momentum is not an external leg.
    pub fn dot(
        &self,
        left: &Momentum,
        right: &Momentum,
    ) -> Result<Expr, MultiPointKinematicsError> {
        let left = self
            .leg(left)
            .ok_or_else(|| MultiPointKinematicsError::UnknownMomentum(left.clone()))?;
        let right = self
            .leg(right)
            .ok_or_else(|| MultiPointKinematicsError::UnknownMomentum(right.clone()))?;
        Ok(self.gram[left][right].clone())
    }

    /// Rewrites binary scalar products of named momenta to raw dot products.
    /// Dot calls with non-symbol arguments or other arities are not replaced directly.
    ///
    /// # Errors
    /// Returns an error if a binary dot of symbols uses an unknown momentum
    /// or substitution cannot rebuild the expression.
    pub fn reduce(&self, expression: &Expr) -> Result<Expr, MultiPointKinematicsError> {
        let mut named_dots = Vec::new();
        expression.visit_unique(|node| {
            if let ExprView::Function { function, args } = node.view()
                && function.name() == "dot"
                && let [left, right] = args
                && let (Some(left), Some(right)) = (left.as_symbol(), right.as_symbol())
            {
                named_dots.push((
                    node.clone(),
                    Momentum { name: left.clone() },
                    Momentum {
                        name: right.clone(),
                    },
                ));
            }
        });
        let replacements = named_dots
            .into_iter()
            .map(|(node, left, right)| Ok((node, self.dot(&left, &right)?)))
            .collect::<Result<HashMap<_, _>, MultiPointKinematicsError>>()?;
        Ok(substitute(expression, &replacements)?)
    }

    /// Returns a raw-momentum Gram matrix for zero-based legs in the given order.
    /// Repeated legs produce repeated rows and columns; no legs yield an empty matrix.
    ///
    /// # Errors
    /// Returns an error for any out-of-range index.
    pub fn gram_matrix(&self, legs: &[usize]) -> Result<Vec<Vec<Expr>>, MultiPointKinematicsError> {
        for &leg in legs {
            self.validate_leg(leg)?;
        }
        Ok(legs
            .iter()
            .map(|&left| {
                legs.iter()
                    .map(|&right| self.gram[left][right].clone())
                    .collect()
            })
            .collect())
    }

    /// Returns the exact determinant of the selected raw Gram matrix.
    ///
    /// The empty determinant is one. On five distinct legs, this expression
    /// must vanish in four dimensions, but it need not be identically zero
    /// in the basis for six or more external legs.
    ///
    /// # Errors
    /// Returns an error for any out-of-range index.
    pub fn gram_determinant(&self, legs: &[usize]) -> Result<Expr, MultiPointKinematicsError> {
        let matrix = self.gram_matrix(legs)?;
        if legs.len() == self.momenta.len()
            || legs.iter().copied().collect::<BTreeSet<_>>().len() != legs.len()
        {
            return Ok(Expr::integer(0).with_conditions(
                matrix
                    .iter()
                    .flatten()
                    .flat_map(|entry| entry.domain_conditions().iter().cloned()),
            ));
        }
        Ok(exact_gram_determinant(&matrix))
    }

    /// Checks the Gram rank ≤ 4 condition after simultaneous scalar substitutions.
    ///
    /// For up to five legs the bound follows from momentum conservation. For
    /// larger configurations, exact rational entries give a definitive rank
    /// check; symbolic entries or unresolved domain guards give `Unresolved`.
    /// Rank alone does not test whether a real Minkowski configuration exists.
    ///
    /// # Errors
    /// Returns an error for a non-symbol substitution key, invalid expression
    /// substitution, or failure of exact matrix arithmetic.
    pub fn check_gram_4d(
        &self,
        substitutions: &HashMap<Expr, Expr>,
    ) -> Result<Gram4dStatus, MultiPointKinematicsError> {
        if let Some(key) = substitutions
            .keys()
            .filter(|key| key.as_symbol().is_none() || !key.domain_conditions().is_empty())
            .min()
        {
            return Err(MultiPointKinematicsError::NonSymbolSubstitution(
                key.clone(),
            ));
        }
        let independent = self.momenta.len() - 1;
        if independent <= 4 {
            return Ok(Gram4dStatus::Satisfied);
        }

        // The last signed momentum is a linear combination of the others,
        // so deleting its row and column leaves the rank unchanged.
        let mut rows = Vec::with_capacity(independent);
        for row in &self.gram[..independent] {
            let mut entries = Vec::with_capacity(independent);
            for entry in &row[..independent] {
                let value = substitute(entry, substitutions)?;
                let Some(rational) = value.as_rational().filter(|_| {
                    value.domain_conditions().iter().all(|guard| {
                        matches!(guard, DomainCondition::NonZero(expr)
                            if expr.as_rational().is_some() && !expr.is_zero())
                    })
                }) else {
                    return Ok(Gram4dStatus::Unresolved);
                };
                entries.push(RationalFunction::from_rational(rational.clone()));
            }
            rows.push(entries);
        }
        let rank = RationalFunctionMatrix::from_rows(rows)?.rank()?;
        Ok(if rank <= 4 {
            Gram4dStatus::Satisfied
        } else {
            Gram4dStatus::Violated
        })
    }

    fn validate_leg(&self, index: usize) -> Result<(), MultiPointKinematicsError> {
        let count = self.momenta.len();
        if index >= count {
            return Err(MultiPointKinematicsError::LegOutOfRange { index, count });
        }
        Ok(())
    }
}

fn invariant_basis(count: usize, cycle: &[usize], leaves: &[usize]) -> Vec<((usize, usize), Expr)> {
    let pairs: Vec<_> = if count == 5 {
        (0..count).map(|leg| (leg, (leg + 1) % count)).collect()
    } else {
        let anchor = cycle[cycle.len() - 1];
        let dependent: BTreeSet<_> = cycle_edges(cycle)
            .map(|(left, right)| (left.min(right), left.max(right)))
            .chain(leaves.iter().map(|&leaf| (leaf, anchor)))
            .collect();
        (0..count)
            .flat_map(|left| (left + 1..count).map(move |right| (left, right)))
            .filter(|pair| !dependent.contains(pair))
            .collect()
    };
    pairs
        .into_iter()
        .map(|(left, right)| {
            let (i, j) = (left + 1, right + 1);
            let name = if i < 10 && j < 10 {
                format!("s{i}{j}")
            } else {
                format!("s{i}_{j}")
            };
            ((left, right), Expr::symbol(name))
        })
        .collect()
}

fn raw_gram(
    mass_squares: &[Expr],
    signs: &[i8],
    basis: &[((usize, usize), Expr)],
    cycle: &[usize],
    leaves: &[usize],
) -> Vec<Vec<Expr>> {
    let mut gram = vec![vec![Expr::integer(0); mass_squares.len()]; mass_squares.len()];
    let half = Expr::rational(1, 2).expect("one half is a valid rational");
    let minus_one = Expr::integer(-1);
    for (leg, squared) in mass_squares.iter().enumerate() {
        gram[leg][leg] = squared.clone();
    }
    for ((left, right), invariant) in basis {
        let twice_dot = Expr::add([
            invariant.clone(),
            scale_sum(&mass_squares[*left], &minus_one),
            scale_sum(&mass_squares[*right], &minus_one),
        ]);
        set_symmetric(&mut gram, *left, *right, scale_sum(&twice_dot, &half));
    }
    let mut residuals: Vec<_> = gram
        .iter()
        .map(|row| scale_sum(&Expr::add(row.iter().cloned()), &minus_one))
        .collect();

    // The omitted edges form an odd cycle with leaves at one anchor. Each
    // leaf fixes its edge; alternating the remaining row equations on the
    // odd cycle isolates twice each cycle edge.
    let anchor = cycle[cycle.len() - 1];
    for &leaf in leaves {
        let value = residuals[leaf].clone();
        residuals[anchor] = Expr::add([residuals[anchor].clone(), scale_sum(&value, &minus_one)]);
        set_symmetric(&mut gram, leaf, anchor, value);
    }
    for (edge, (left, right)) in cycle_edges(cycle).enumerate() {
        let twice_dot = Expr::add((0..cycle.len()).map(|offset| {
            let leg = cycle[(edge + 1 + offset) % cycle.len()];
            if offset % 2 == 0 {
                residuals[leg].clone()
            } else {
                scale_sum(&residuals[leg], &minus_one)
            }
        }));
        set_symmetric(&mut gram, left, right, scale_sum(&twice_dot, &half));
    }
    for (left, &left_sign) in signs.iter().enumerate() {
        for (right, &right_sign) in signs.iter().enumerate().skip(left + 1) {
            if left_sign != right_sign {
                let value = scale_sum(&gram[left][right], &minus_one);
                set_symmetric(&mut gram, left, right, value);
            }
        }
    }
    gram
}

fn cycle_edges(cycle: &[usize]) -> impl Iterator<Item = (usize, usize)> + '_ {
    cycle
        .iter()
        .copied()
        .zip(cycle.iter().copied().cycle().skip(1))
}

fn set_symmetric(gram: &mut [Vec<Expr>], left: usize, right: usize, value: Expr) {
    gram[left][right] = value.clone();
    gram[right][left] = value;
}

// Keep the row equations in additive normal form without expanding the masses.
fn scale_sum(value: &Expr, coefficient: &Expr) -> Expr {
    if let ExprView::Add(terms) = value.view() {
        return Expr::add(
            terms
                .iter()
                .map(|term| Expr::mul([coefficient.clone(), term.clone()])),
        )
        .with_conditions(value.domain_conditions().iter().cloned());
    }
    Expr::mul([coefficient.clone(), value.clone()])
}

fn exact_gram_determinant(matrix: &[Vec<Expr>]) -> Expr {
    let size = matrix.len();
    if size == 0 {
        return Expr::integer(1);
    }

    // Faddeev–LeVerrier uses only integer divisors, so it remains exact
    // with arbitrary mass expressions and never assumes a pivot is nonzero.
    let trace_coefficient = |rows: &[Vec<Expr>], degree: usize, sign: i8| {
        Expr::mul([
            Expr::rational(sign, degree).expect("the degree is positive"),
            Expr::add(rows.iter().enumerate().map(|(i, row)| row[i].clone())),
        ])
    };
    let mut product = matrix.to_vec();
    for degree in 1..size {
        let coefficient = trace_coefficient(&product, degree, -1);
        for (i, row) in product.iter_mut().enumerate() {
            row[i] = Expr::add([row[i].clone(), coefficient.clone()]);
        }
        product =
            matrix
                .iter()
                .map(|row| {
                    (0..size)
                        .map(|column| {
                            Expr::add(row.iter().zip(&product).map(|(left, right)| {
                                Expr::mul([left.clone(), right[column].clone()])
                            }))
                        })
                        .collect()
                })
                .collect();
    }
    trace_coefficient(&product, size, if size.is_multiple_of(2) { -1 } else { 1 })
}
