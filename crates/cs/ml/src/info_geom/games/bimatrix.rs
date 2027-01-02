//! Exact Nash support witnesses and welfare-maximizing correlated equilibria.

use num_rational::BigRational;
use num_traits::Signed;
use symrs::math::{
    LinearProgramError, LinearProgramLimits, LinearProgramOutcome, LinearProgramResource,
    OptimalityCertificate, StandardFormLinearProgram,
};

use super::domain::{GameError, is_distribution, matrix_shape};

/// Finite two-player normal-form game with matched rational payoff matrices.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BimatrixGame {
    row_payoffs: Vec<Vec<BigRational>>,
    column_payoffs: Vec<Vec<BigRational>>,
}

/// One exact Nash witness, with each strategy in its original action order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct NashEquilibrium {
    row: Vec<BigRational>,
    column: Vec<BigRational>,
}

impl NashEquilibrium {
    /// Returns the row and column players’ mixed strategies, respectively.
    pub fn strategies(&self) -> (&[BigRational], &[BigRational]) {
        (&self.row, &self.column)
    }
}

impl BimatrixGame {
    /// Builds a game; entry `[i][j]` of either matrix corresponds to row action
    /// `i` and column action `j`.
    ///
    /// # Errors
    /// Rejects empty, ragged, or differently shaped matrices and invalid ratios.
    pub fn new(
        row_payoffs: Vec<Vec<BigRational>>,
        column_payoffs: Vec<Vec<BigRational>>,
    ) -> Result<Self, GameError> {
        if matrix_shape(&row_payoffs)? != matrix_shape(&column_payoffs)? {
            return Err(GameError::BimatrixShapeMismatch);
        }
        Ok(Self {
            row_payoffs,
            column_payoffs,
        })
    }

    /// Returns exactly one Nash witness for each feasible nonempty support pair.
    ///
    /// For fixed supports, the conditions on the two players’ mixing vectors
    /// separate. Each LP makes the other player indifferent on its support,
    /// rules out better off-support deviations, and maximizes a common lower
    /// bound on the positive mixing probabilities. Zero margin does not witness
    /// that support. This includes unequal-size and degenerate supports, but
    /// does not enumerate every equilibrium within a continuum.
    ///
    /// # Errors
    /// Fails before searching if the total number of nonempty support pairs
    /// exceeds `max_support_pairs`. Each pair uses at most two LP solves, each
    /// with the supplied `lp_limits`; LP errors abort the search without partial results.
    pub fn nash_support_witnesses(
        &self,
        max_support_pairs: usize,
        lp_limits: LinearProgramLimits,
    ) -> Result<Vec<NashEquilibrium>, GameError> {
        let [row, column] = self.players();
        let (row_count, column_count) =
            support_counts(row.actions(), column.actions(), max_support_pairs).ok_or(
                GameError::SupportPairLimit {
                    max_pairs: max_support_pairs,
                },
            )?;
        let mut equilibria = Vec::new();
        for row_mask in 1..=row_count {
            let row_support = support_indices(row_mask, row.actions());
            for column_mask in 1..=column_count {
                symrs::check_cancelled()?;
                let column_support = support_indices(column_mask, column.actions());
                if let Some(y) = row.mixing_witness(&row_support, &column_support, lp_limits)?
                    && let Some(x) =
                        column.mixing_witness(&column_support, &row_support, lp_limits)?
                {
                    equilibria.push(NashEquilibrium { row: x, column: y });
                }
            }
        }
        Ok(equilibria)
    }

    /// Checks exact normalization, nonnegativity, and both best-response
    /// conditions; malformed candidate strategies return `false`.
    pub fn verify_nash(&self, x: &[BigRational], y: &[BigRational]) -> bool {
        let [row, column] = self.players();
        is_distribution(x, row.actions())
            && is_distribution(y, column.actions())
            && row.is_best_response(x, y)
            && column.is_best_response(y, x)
    }

    /// Maximizes total expected payoff over exact correlated equilibria.
    /// The result is a flat joint distribution in row-major action order.
    ///
    /// # Errors
    /// Returns errors from LP construction or solving, including resource exhaustion.
    pub fn welfare_maximizing_correlated_equilibrium(
        &self,
        lp_limits: LinearProgramLimits,
    ) -> Result<Vec<BigRational>, GameError> {
        let players = self.players();
        let probabilities = players[0]
            .actions()
            .checked_mul(players[1].actions())
            .ok_or_else(|| lp_limit(LinearProgramResource::Variables, lp_limits.max_variables))?;
        let constraints = players
            .iter()
            .map(|player| player.actions())
            .try_fold(1_usize, |total, n| total.checked_add(n.checked_mul(n - 1)?))
            .ok_or_else(|| {
                lp_limit(
                    LinearProgramResource::Constraints,
                    lp_limits.max_constraints,
                )
            })?;
        let mut model =
            SimplexModel::new(probabilities, 0, constraints, constraints - 1, lp_limits)?;
        let welfare = self
            .row_payoffs
            .iter()
            .flatten()
            .zip(self.column_payoffs.iter().flatten());
        model.maximize(welfare.map(|(a, b)| a + b).enumerate());
        for coefficients in players.into_iter().flat_map(Payoffs::obedience_rows) {
            symrs::check_cancelled()?;
            model.require_nonnegative(coefficients);
        }
        let mut certificate = model
            .solve()?
            .expect("every finite game has a correlated equilibrium");
        certificate.primal.truncate(probabilities);
        Ok(certificate.primal)
    }

    /// Checks exact normalization, nonnegativity, and recommendation-specific
    /// obedience for a row-major joint distribution. Does not check welfare
    /// optimality; malformed candidates return `false`.
    pub fn verify_correlated_equilibrium(&self, joint: &[BigRational]) -> bool {
        let players = self.players();
        let Some(probabilities) = players[0].actions().checked_mul(players[1].actions()) else {
            return false;
        };
        is_distribution(joint, probabilities)
            && players
                .into_iter()
                .flat_map(Payoffs::obedience_rows)
                .all(|coefficients| {
                    !coefficients
                        .map(|(index, gain)| gain * &joint[index])
                        .sum::<BigRational>()
                        .is_negative()
                })
    }

    fn players(&self) -> [Payoffs<'_>; 2] {
        [
            Payoffs::Row(&self.row_payoffs),
            Payoffs::Column(&self.column_payoffs),
        ]
    }
}

fn support_counts(rows: usize, columns: usize, max_pairs: usize) -> Option<(usize, usize)> {
    let count = |actions| (0..actions).try_fold(0_usize, |n, _| n.checked_mul(2)?.checked_add(1));
    let (a, b) = (count(rows)?, count(columns)?);
    (a.checked_mul(b)? <= max_pairs).then_some((a, b))
}

fn support_indices(mask: usize, actions: usize) -> Vec<usize> {
    (0..actions).filter(|i| (mask >> i) & 1 == 1).collect()
}

#[derive(Clone, Copy)]
enum Payoffs<'a> {
    Row(&'a [Vec<BigRational>]),
    Column(&'a [Vec<BigRational>]),
}

impl<'a> Payoffs<'a> {
    fn mixing_witness(
        self,
        response_support: &[usize],
        mixing_support: &[usize],
        limits: LinearProgramLimits,
    ) -> Result<Option<Vec<BigRational>>, GameError> {
        let mixing_size = mixing_support.len();
        let margin = mixing_size;
        let mut model = SimplexModel::new(
            mixing_size,
            1,
            self.actions() + mixing_size,
            self.actions() - response_support.len() + mixing_size,
            limits,
        )?;
        model.maximize([(margin, BigRational::ONE)]);
        let anchor = response_support[0];
        for action in (0..self.actions()).filter(|&a| a != anchor) {
            let differences = mixing_support
                .iter()
                .enumerate()
                .map(|(i, &opponent)| (i, self.at(anchor, opponent) - self.at(action, opponent)));
            if response_support.binary_search(&action).is_ok() {
                model.require_zero(differences);
            } else {
                model.require_nonnegative(differences);
            }
        }
        for i in 0..mixing_size {
            model.require_nonnegative([(i, BigRational::ONE), (margin, -BigRational::ONE)]);
        }
        Ok(model
            .solve()?
            .filter(|result| result.objective_value.is_positive())
            .map(|result| {
                let mut witness = vec![BigRational::ZERO; self.opponents()];
                for (&action, p) in mixing_support.iter().zip(result.primal) {
                    witness[action] = p;
                }
                witness
            }))
    }

    fn is_best_response(self, strategy: &[BigRational], opponent: &[BigRational]) -> bool {
        let pure_payoffs: Vec<BigRational> = (0..self.actions())
            .map(|action| {
                opponent
                    .iter()
                    .enumerate()
                    .map(|(j, p)| self.at(action, j) * p)
                    .sum()
            })
            .collect();
        let expected = strategy
            .iter()
            .zip(&pure_payoffs)
            .map(|(p, payoff)| p * payoff)
            .sum();
        pure_payoffs.into_iter().all(|payoff| payoff <= expected)
    }

    fn obedience_rows(
        self,
    ) -> impl Iterator<Item = impl Iterator<Item = (usize, BigRational)> + 'a> + 'a {
        (0..self.actions()).flat_map(move |action| {
            (0..self.actions())
                .filter(move |&deviation| deviation != action)
                .map(move |deviation| {
                    (0..self.opponents()).map(move |opponent| {
                        (
                            self.joint_index(action, opponent),
                            self.at(action, opponent) - self.at(deviation, opponent),
                        )
                    })
                })
        })
    }

    fn at(self, action: usize, opponent: usize) -> &'a BigRational {
        match self {
            Self::Row(matrix) => &matrix[action][opponent],
            Self::Column(matrix) => &matrix[opponent][action],
        }
    }

    fn joint_index(self, action: usize, opponent: usize) -> usize {
        match self {
            Self::Row(_) => action * self.opponents() + opponent,
            Self::Column(_) => opponent * self.actions() + action,
        }
    }

    fn actions(self) -> usize {
        match self {
            Self::Row(matrix) => matrix.len(),
            Self::Column(matrix) => matrix[0].len(),
        }
    }

    fn opponents(self) -> usize {
        match self {
            Self::Row(matrix) => matrix[0].len(),
            Self::Column(matrix) => matrix.len(),
        }
    }
}

struct SimplexModel {
    matrix: Vec<Vec<BigRational>>,
    objective: Vec<BigRational>,
    next_slack: usize,
    limits: LinearProgramLimits,
}

impl SimplexModel {
    fn new(
        probabilities: usize,
        extra_variables: usize,
        constraints: usize,
        inequalities: usize,
        limits: LinearProgramLimits,
    ) -> Result<Self, LinearProgramError> {
        let variable_limit = || lp_limit(LinearProgramResource::Variables, limits.max_variables);
        let next_slack = probabilities
            .checked_add(extra_variables)
            .ok_or_else(variable_limit)?;
        let variables = next_slack
            .checked_add(inequalities)
            .filter(|&n| n <= limits.max_variables)
            .ok_or_else(variable_limit)?;
        if constraints > limits.max_constraints {
            return Err(lp_limit(
                LinearProgramResource::Constraints,
                limits.max_constraints,
            ));
        }
        // Preflight the dense allocation, including the solver’s artificial columns and RHS.
        variables
            .checked_add(constraints)
            .and_then(|n| n.checked_add(1))
            .and_then(|n| n.checked_mul(constraints))
            .filter(|&n| n <= limits.max_tableau_cells)
            .ok_or_else(|| {
                lp_limit(
                    LinearProgramResource::TableauCells,
                    limits.max_tableau_cells,
                )
            })?;
        let mut normalization = vec![BigRational::ZERO; variables];
        normalization[..probabilities].fill(BigRational::ONE);
        let mut matrix = Vec::with_capacity(constraints);
        matrix.push(normalization);
        Ok(Self {
            matrix,
            objective: vec![BigRational::ZERO; variables],
            next_slack,
            limits,
        })
    }

    fn maximize(&mut self, coefficients: impl IntoIterator<Item = (usize, BigRational)>) {
        for (index, value) in coefficients {
            self.objective[index] = value;
        }
    }

    fn require_zero(&mut self, coefficients: impl IntoIterator<Item = (usize, BigRational)>) {
        let mut row = vec![BigRational::ZERO; self.objective.len()];
        for (index, value) in coefficients {
            row[index] = value;
        }
        self.matrix.push(row);
    }

    fn require_nonnegative(
        &mut self,
        coefficients: impl IntoIterator<Item = (usize, BigRational)>,
    ) {
        let slack = (self.next_slack, -BigRational::ONE);
        self.require_zero(coefficients.into_iter().chain([slack]));
        self.next_slack += 1;
    }

    fn solve(self) -> Result<Option<OptimalityCertificate>, LinearProgramError> {
        let mut rhs = vec![BigRational::ZERO; self.matrix.len()];
        rhs[0] = BigRational::ONE;
        let program = StandardFormLinearProgram::new(self.matrix, rhs, self.objective)?;
        match program.solve_with_limits(self.limits)? {
            LinearProgramOutcome::Optimal(certificate) => Ok(Some(certificate)),
            LinearProgramOutcome::Infeasible(_) => Ok(None),
            LinearProgramOutcome::Unbounded(_) => {
                unreachable!("both game LP objectives are bounded on the simplex")
            }
        }
    }
}

fn lp_limit(resource: LinearProgramResource, limit: usize) -> LinearProgramError {
    LinearProgramError::ResourceLimit {
        resource,
        limit: u64::try_from(limit).unwrap_or(u64::MAX),
    }
}
