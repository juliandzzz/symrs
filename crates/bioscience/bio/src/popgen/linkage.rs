//! Ohta–Kimura neutral two-locus moment closure under the multinomial diffusion.

use symrs::{Expr, SymbolicExprMatrix};

use super::{Domain, FrequencyDiffusion, PopulationError, RequireDomain, neg, quotient, sub};

/// Neutral two-locus diffusion with recombination and symmetric mutation at each locus.
/// If the marginal frequencies are `p,q` and linkage disequilibrium is `D`, write
/// `A=p(1-p)` and `B=q(1-q)`. The closed basis, in order, is
/// `(A, B, AB, (1-2p)(1-2q)D, D²)`.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OhtaKimuraMoments {
    clock: Expr,
    recombination: Expr,
    mutation_a: Expr,
    mutation_b: Expr,
}

impl OhtaKimuraMoments {
    /// Uses the given diffusion clock `c` for the multinomial haplotype covariance.
    /// Recombination gives drift `-r*D` before Itô correction, and `u_A,u_B`
    /// are nonnegative mutation rates *per direction* in that clock’s time unit.
    pub fn new(
        clock: &FrequencyDiffusion,
        recombination: &Expr,
        mutation_a: &Expr,
        mutation_b: &Expr,
    ) -> Result<Self, PopulationError> {
        Ok(Self {
            clock: clock.variance_rate().clone(),
            recombination: Domain::Nonnegative
                .require(recombination, "recombination must be nonnegative")?,
            mutation_a: Domain::Nonnegative
                .require(mutation_a, "locus A mutation must be nonnegative")?,
            mutation_b: Domain::Nonnegative
                .require(mutation_b, "locus B mutation must be nonnegative")?,
        })
    }

    /// Returns `(M,b)` for the exact closed equation `d E[f]/dt = M E[f] + b`.
    pub fn system(&self) -> Result<(SymbolicExprMatrix, [Expr; 5]), PopulationError> {
        let [a, b, joint, mixed, square] = self.decay();
        let c = self.clock.clone();
        let ua = self.mutation_a.clone();
        let ub = self.mutation_b.clone();
        let zero = Expr::integer(0);
        let z = || zero.clone();
        let matrix = SymbolicExprMatrix::from_rows(vec![
            vec![neg(a), z(), z(), z(), z()],
            vec![z(), neg(b), z(), z(), z()],
            vec![ub.clone(), ua.clone(), neg(joint), c.clone(), z()],
            vec![z(), z(), z(), neg(mixed), scale(4, &c)],
            vec![z(), z(), c.clone(), c, neg(square)],
        ])?;
        Ok((matrix, [ua, ub, z(), z(), z()]))
    }

    /// The stationary expectations, ordered like the transient basis.
    pub fn equilibrium(&self) -> Result<[Expr; 5], PopulationError> {
        let [a, b, joint, mixed, square] = self.decay();
        let (mixed_ratio, square_ratio) = self.linkage_ratios(mixed, square)?;
        let avg_a = quotient(self.mutation_a.clone(), a)?;
        let avg_b = quotient(self.mutation_b.clone(), b)?;
        let avg_joint = quotient(
            Expr::add([
                Expr::mul([self.mutation_b.clone(), avg_a.clone()]),
                Expr::mul([self.mutation_a.clone(), avg_b.clone()]),
            ]),
            sub(joint, Expr::mul([self.clock.clone(), mixed_ratio.clone()])),
        )?;
        Ok([
            avg_a,
            avg_b,
            avg_joint.clone(),
            Expr::mul([avg_joint.clone(), mixed_ratio]),
            Expr::mul([avg_joint, square_ratio]),
        ])
    }

    /// `σ_d² = E[D²]/E[AB]` at equilibrium. With zero mutation at either locus
    /// the quotient is undefined; the algebraic small-mutation limit is not substituted.
    pub fn stationary_ld_ratio(&self) -> Result<Expr, PopulationError> {
        let a = Domain::Positive.require(
            &self.mutation_a,
            "LD ratio requires positive locus A mutation",
        )?;
        let b = Domain::Positive.require(
            &self.mutation_b,
            "LD ratio requires positive locus B mutation",
        )?;
        let [_, _, _, mixed, square] = self.decay();
        let (_, ratio) = self.linkage_ratios(mixed, square)?;
        Ok(ratio.with_conditions(
            a.domain_conditions()
                .iter()
                .chain(b.domain_conditions())
                .cloned(),
        ))
    }

    fn decay(&self) -> [Expr; 5] {
        let c = &self.clock;
        let ua = scale(4, &self.mutation_a);
        let ub = scale(4, &self.mutation_b);
        let mutation = Expr::add([ua.clone(), ub.clone()]);
        [
            Expr::add([c.clone(), ua]),
            Expr::add([c.clone(), ub]),
            Expr::add([scale(2, c), mutation.clone()]),
            Expr::add([self.recombination.clone(), scale(5, c), mutation.clone()]),
            Expr::add([scale(2, &self.recombination), scale(3, c), mutation]),
        ]
    }

    fn linkage_ratios(&self, mixed: Expr, square: Expr) -> Result<(Expr, Expr), PopulationError> {
        let c = &self.clock;
        let four_c_squared = Expr::mul([Expr::integer(4), c.clone(), c.clone()]);
        let determinant = sub(Expr::mul([mixed.clone(), square]), four_c_squared.clone());
        let mixed_ratio = quotient(four_c_squared, determinant.clone())?;
        let square_ratio = quotient(Expr::mul([c.clone(), mixed]), determinant)?;
        Ok((mixed_ratio, square_ratio))
    }
}

fn scale(multiplier: u8, value: &Expr) -> Expr {
    Expr::mul([Expr::integer(multiplier), value.clone()])
}
