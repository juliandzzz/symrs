//! Exact polynomial syzygies and Schreyer resolutions over Q.

mod budget;
mod graded;
mod module;

pub use budget::SyzygyLimits;
pub use graded::GradedBettiTable;

use crate::{
    Polynomial, Symbol,
    ideal::ideals::{ModuleIdealError, PolynomialIdeal},
};

use super::{error::CommutativeAlgebraError, ring};
use budget::Work;
use module::{SchreyerBasis, Vector};

/// A polynomial matrix for a differential, stored in column order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResolutionDifferential {
    rows: usize,
    columns: Vec<Vec<Polynomial>>,
}

impl ResolutionDifferential {
    /// Number of rows (rank of the target free module).
    pub fn row_count(&self) -> usize {
        self.rows
    }

    /// Number of columns (rank of the source free module).
    pub fn column_count(&self) -> usize {
        self.columns.len()
    }

    /// Polynomial columns, each ordered by target basis element.
    pub fn columns(&self) -> &[Vec<Polynomial>] {
        &self.columns
    }

    /// Matrix entry at the given zero-based row and column.
    pub fn entry(&self, row: usize, column: usize) -> Option<&Polynomial> {
        self.columns.get(column)?.get(row)
    }
}

/// A possibly nonminimal free resolution of the quotient by the input ideal.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct SchreyerResolution {
    variables: Vec<Symbol>,
    differentials: Vec<ResolutionDifferential>,
    shifts: Option<Vec<Vec<u64>>>,
    betti: Option<GradedBettiTable>,
}

impl SchreyerResolution {
    /// Polynomial ring variables in canonical order.
    pub fn variables(&self) -> &[Symbol] {
        &self.variables
    }

    /// Matrices of d₁, d₂, …, in that order. The first is a Gröbner presentation.
    pub fn differentials(&self) -> &[ResolutionDifferential] {
        &self.differentials
    }

    /// Degrees of the chosen free generators in F₀, F₁, …, for homogeneous input.
    pub fn shifts(&self) -> Option<&[Vec<u64>]> {
        self.shifts.as_deref()
    }

    /// Minimal graded Betti numbers for homogeneous input; not the ranks of the stored matrices.
    pub fn betti_table(&self) -> Option<&GradedBettiTable> {
        self.betti.as_ref()
    }
}

impl PolynomialIdeal {
    /// Generates the relations among the canonical generators returned by
    /// [`PolynomialIdeal::generators`], in the same generator order.
    pub fn syzygies(&self) -> Result<Vec<Vec<Polynomial>>, CommutativeAlgebraError> {
        multivariate_syzygy_generators(&self.generators(), self.variables())
    }

    /// Generates the relations among the canonical generators with explicit limits.
    pub fn syzygies_with_limits(
        &self,
        limits: SyzygyLimits,
    ) -> Result<Vec<Vec<Polynomial>>, CommutativeAlgebraError> {
        multivariate_syzygy_generators_with_limits(&self.generators(), self.variables(), limits)
    }

    /// Computes a free Schreyer resolution of the quotient ring.
    pub fn schreyer_resolution(&self) -> Result<SchreyerResolution, CommutativeAlgebraError> {
        schreyer_resolution(&self.generators(), self.variables())
    }

    /// Computes a free Schreyer resolution with explicit limits.
    pub fn schreyer_resolution_with_limits(
        &self,
        limits: SyzygyLimits,
    ) -> Result<SchreyerResolution, CommutativeAlgebraError> {
        schreyer_resolution_with_limits(&self.generators(), self.variables(), limits)
    }

    /// Computes the minimal standard-graded Betti table of a homogeneous quotient.
    pub fn betti_table(&self) -> Result<GradedBettiTable, CommutativeAlgebraError> {
        graded_betti_table(&self.generators(), self.variables())
    }

    /// Computes a minimal graded Betti table with explicit limits.
    pub fn betti_table_with_limits(
        &self,
        limits: SyzygyLimits,
    ) -> Result<GradedBettiTable, CommutativeAlgebraError> {
        graded_betti_table_with_limits(&self.generators(), self.variables(), limits)
    }
}

/// Generates the entire kernel of the row of original polynomials.
/// Every returned vector has one entry for each input, including zero and redundant inputs.
pub fn multivariate_syzygy_generators(
    generators: &[Polynomial],
    variables: &[Symbol],
) -> Result<Vec<Vec<Polynomial>>, CommutativeAlgebraError> {
    multivariate_syzygy_generators_with_limits(generators, variables, SyzygyLimits::default())
}

/// Generates multivariate syzygies with explicit work limits.
pub fn multivariate_syzygy_generators_with_limits(
    generators: &[Polynomial],
    variables: &[Symbol],
    limits: SyzygyLimits,
) -> Result<Vec<Vec<Polynomial>>, CommutativeAlgebraError> {
    let mut work = Work::new(limits);
    let (variables, input) = prepare(generators, variables, &mut work)?;
    module::input_syzygies(&input, variables.len(), &mut work)?
        .into_iter()
        .map(|column| column.polynomials(input.len(), &variables, &mut work))
        .collect()
}

/// Computes a finite Schreyer resolution of R/I, with minimal graded Betti numbers
/// when all supplied generators are homogeneous in the standard grading.
pub fn schreyer_resolution(
    generators: &[Polynomial],
    variables: &[Symbol],
) -> Result<SchreyerResolution, CommutativeAlgebraError> {
    schreyer_resolution_with_limits(generators, variables, SyzygyLimits::default())
}

/// Computes a Schreyer resolution with explicit work limits.
pub fn schreyer_resolution_with_limits(
    generators: &[Polynomial],
    variables: &[Symbol],
    limits: SyzygyLimits,
) -> Result<SchreyerResolution, CommutativeAlgebraError> {
    resolve(generators, variables, limits, false)
}

/// Computes the minimal standard-graded Betti numbers of R/I for homogeneous input.
pub fn graded_betti_table(
    generators: &[Polynomial],
    variables: &[Symbol],
) -> Result<GradedBettiTable, CommutativeAlgebraError> {
    graded_betti_table_with_limits(generators, variables, SyzygyLimits::default())
}

/// Computes a minimal graded Betti table with explicit work limits.
pub fn graded_betti_table_with_limits(
    generators: &[Polynomial],
    variables: &[Symbol],
    limits: SyzygyLimits,
) -> Result<GradedBettiTable, CommutativeAlgebraError> {
    resolve(generators, variables, limits, true)?
        .betti
        .ok_or(CommutativeAlgebraError::Invariant(
            "graded resolution has no graded Betti table",
        ))
}

fn resolve(
    generators: &[Polynomial],
    variables: &[Symbol],
    limits: SyzygyLimits,
    require_graded: bool,
) -> Result<SchreyerResolution, CommutativeAlgebraError> {
    let mut work = Work::new(limits);
    let (variables, input) = prepare(generators, variables, &mut work)?;
    let mut shifts = Some(vec![vec![0]]);
    for value in &input {
        match value.homogeneous_shift(&[0]) {
            Err(CommutativeAlgebraError::NonHomogeneous) if !require_graded => {
                shifts = None;
                break;
            }
            result => {
                result?;
            }
        }
    }

    let mut basis = SchreyerBasis::initial(&input, variables.len(), &mut work)?;
    let mut differentials = Vec::new();
    let mut rows = 1;
    while basis.len() != 0 {
        work.depth(differentials.len() + 1)?;
        if let Some(shifts) = &mut shifts {
            let target = &shifts[differentials.len()];
            let source = basis
                .vectors()
                .map(|column| match column.homogeneous_shift(target) {
                    Ok(Some(shift)) => Ok(shift),
                    Ok(None) | Err(CommutativeAlgebraError::NonHomogeneous) => {
                        Err(CommutativeAlgebraError::Invariant(
                            "nonhomogeneous Schreyer differential column",
                        ))
                    }
                    Err(error) => Err(error),
                })
                .collect::<Result<Vec<_>, _>>()?;
            shifts.push(source);
        }
        let columns = basis
            .vectors()
            .map(|column| column.polynomials(rows, &variables, &mut work))
            .collect::<Result<Vec<_>, _>>()?;
        differentials.push(ResolutionDifferential { rows, columns });
        rows = basis.len();
        basis = basis.next(&mut work)?;
    }
    let betti = shifts
        .as_ref()
        .map(|shifts| {
            GradedBettiTable::build(shifts, differentials.iter().map(|d| d.columns()), &mut work)
        })
        .transpose()?;
    Ok(SchreyerResolution {
        variables,
        differentials,
        shifts,
        betti,
    })
}

fn prepare(
    input: &[Polynomial],
    variables: &[Symbol],
    work: &mut Work,
) -> Result<(Vec<Symbol>, Vec<Vector>), CommutativeAlgebraError> {
    work.charge(input.len().saturating_add(variables.len()))?;
    let mut variables = variables.to_vec();
    variables.sort_unstable();
    if let Some(pair) = variables.windows(2).find(|pair| pair[0] == pair[1]) {
        return Err(ModuleIdealError::DuplicateRingVariable(pair[0].name().to_owned()).into());
    }
    let vectors = input
        .iter()
        .map(|polynomial| {
            ring::check_ring(polynomial, &variables)?;
            work.charge(
                polynomial
                    .term_count()
                    .saturating_mul(variables.len().max(1)),
            )?;
            Ok(Vector::polynomial(polynomial, &variables))
        })
        .collect::<Result<_, CommutativeAlgebraError>>()?;
    Ok((variables, vectors))
}

#[cfg(test)]
mod tests {
    use symrs_core::Expr;

    use super::*;

    #[test]
    fn original_syzygies_include_zero_and_redundant_generators() {
        let x = Expr::symbol("x");
        let y = Expr::symbol("y");
        let f = Expr::add([power(&x, 2), y.clone()]);
        let g = Expr::add([Expr::mul([x.clone(), y.clone()]), Expr::integer(1)]);
        // The S-polynomial y f − x g = y² − x has no reducible leading term.
        let redundant = Expr::add([f.clone(), Expr::mul([x.clone(), g.clone()])]);
        let vars = symbols(&["x", "y"]);
        let inputs = [
            poly(f.clone()),
            poly(g.clone()),
            Polynomial::zero(),
            poly(redundant),
        ];
        let relations = multivariate_syzygy_generators(&inputs, &vars).unwrap();
        for relation in &relations {
            assert_eq!(relation.len(), inputs.len());
            assert!(dot(relation, inputs.iter()).is_zero());
        }
        assert!(relations.iter().any(|r| {
            r[0].is_zero() && r[1].is_zero() && r[2] == Polynomial::one() && r[3].is_zero()
        }));
        assert!(relations.iter().any(|r| {
            r[0].to_expr() == Expr::integer(-1)
                && r[1].to_expr() == neg(x.clone())
                && r[2].is_zero()
                && r[3] == Polynomial::one()
        }));
        let [f, g, minus_f, minus_g] =
            [f.clone(), g.clone(), neg(f), neg(g)].map(|e| poly(e).to_expr());
        let x = poly(x);
        // Eliminate the redundant coordinate using the preceding unit relation.
        assert!(relations.iter().any(|r| {
            let a = (&r[0] + &r[3]).to_expr();
            let b = (&r[1] + x.mul(&r[3]).unwrap()).to_expr();
            (a == g && b == minus_f) || (a == minus_g && b == f)
        }));
    }

    #[test]
    fn koszul_resolution_has_exact_differentials_and_shifts() {
        let vars = symbols(&["x", "y", "z"]);
        let inputs = vars
            .iter()
            .map(|symbol| poly(Expr::symbol(symbol.name())))
            .collect::<Vec<_>>();
        let resolution = schreyer_resolution(&inputs, &vars).unwrap();
        check_complex(&resolution);
        assert_eq!(
            resolution.shifts().unwrap(),
            [vec![0], vec![1; 3], vec![2; 3], vec![3]]
        );
        let table = resolution.betti_table().unwrap();
        for (degree, rank) in [1, 3, 3, 1].into_iter().enumerate() {
            assert_eq!(table.get(degree, degree as u64), rank);
            assert_eq!(table.column(degree).unwrap().len(), 1);
        }
        assert_eq!(table.projective_dimension(), Some(3));
    }

    #[test]
    fn twisted_cubic_and_monomial_ideals_have_hilbert_burch_betti_numbers() {
        let [a, b, c, d] = ["a", "b", "c", "d"].map(Expr::symbol);
        let twisted_cubic = [
            binomial(Expr::mul([a.clone(), c.clone()]), power(&b, 2)),
            binomial(Expr::mul([a, d.clone()]), Expr::mul([b.clone(), c.clone()])),
            binomial(Expr::mul([b, d]), power(&c, 2)),
        ];
        let [x, y] = ["x", "y"].map(Expr::symbol);
        let monomials = [
            poly(power(&x, 2)),
            poly(Expr::mul([x, y.clone()])),
            poly(power(&y, 2)),
        ];
        for (generators, vars) in [
            (&twisted_cubic, symbols(&["a", "b", "c", "d"])),
            (&monomials, symbols(&["x", "y"])),
        ] {
            let resolution = schreyer_resolution(generators, &vars).unwrap();
            check_complex(&resolution);
            let table = resolution.betti_table().unwrap();
            assert_eq!(
                [table.get(0, 0), table.get(1, 2), table.get(2, 3)],
                [1, 3, 2]
            );
            assert_eq!(table.projective_dimension(), Some(2));
            assert!((0..=2).all(|i| table.column(i).unwrap().len() == 1));
        }
    }

    #[test]
    fn constant_differentials_cancel_extra_schreyer_summands_in_betti_table() {
        let [x, y] = ["x", "y"].map(Expr::symbol);
        let vars = symbols(&["x", "y"]);
        let inputs = [
            poly(Expr::add([power(&x, 2), power(&y, 2)])),
            poly(Expr::mul([x, y])),
        ];
        let resolution = schreyer_resolution(&inputs, &vars).unwrap();
        check_complex(&resolution);
        assert_eq!(resolution.differentials()[0].column_count(), 3);
        assert_eq!(resolution.shifts().unwrap()[1], [2, 2, 3]);
        assert_eq!(resolution.shifts().unwrap()[2], [3, 4]);
        let table = resolution.betti_table().unwrap();
        assert_eq!(
            [table.get(0, 0), table.get(1, 2), table.get(2, 4)],
            [1, 2, 1]
        );
        assert_eq!([table.get(1, 3), table.get(2, 3)], [0, 0]);
        assert_eq!(table.projective_dimension(), Some(2));
    }

    #[test]
    fn zero_and_unit_quotients_and_ungraded_resolution_have_distinct_contracts() {
        let vars = symbols(&["x"]);
        let zeros = [Polynomial::zero(), Polynomial::zero()];
        assert_eq!(
            multivariate_syzygy_generators(&zeros, &vars).unwrap(),
            [
                vec![Polynomial::one(), Polynomial::zero()],
                vec![Polynomial::zero(), Polynomial::one()],
            ]
        );
        assert!(
            multivariate_syzygy_generators(&[], &vars)
                .unwrap()
                .is_empty()
        );
        let free = schreyer_resolution(&zeros, &vars).unwrap();
        assert!(free.differentials().is_empty());
        assert_eq!(free.betti_table().unwrap().get(0, 0), 1);
        let unit = schreyer_resolution(&[Polynomial::one()], &[]).unwrap();
        assert_eq!(
            unit.differentials()[0].entry(0, 0),
            Some(&Polynomial::one())
        );
        assert_eq!(unit.betti_table().unwrap().projective_dimension(), None);
        let nonhomogeneous = [poly(Expr::add([Expr::symbol("x"), Expr::integer(1)]))];
        let ungraded = schreyer_resolution(&nonhomogeneous, &vars).unwrap();
        assert_eq!(ungraded.differentials().len(), 1);
        assert!(ungraded.shifts().is_none());
        assert!(ungraded.betti_table().is_none());
        assert_eq!(
            graded_betti_table(&nonhomogeneous, &vars),
            Err(CommutativeAlgebraError::NonHomogeneous)
        );
    }

    #[test]
    fn exhausted_limits_and_invalid_rings_are_errors() {
        let vars = symbols(&["x", "y"]);
        let input = [poly(Expr::symbol("x")), poly(Expr::symbol("y"))];
        assert!(matches!(
            multivariate_syzygy_generators_with_limits(
                &input,
                &vars,
                SyzygyLimits::new(0, 1000, 8)
            ),
            Err(CommutativeAlgebraError::Limit {
                resource: "syzygy S-pairs",
                limit: 0
            })
        ));
        assert!(matches!(
            multivariate_syzygy_generators_with_limits(
                &input,
                &vars,
                SyzygyLimits::new(1000, 0, 8)
            ),
            Err(CommutativeAlgebraError::Limit {
                resource: "syzygy work",
                limit: 0
            })
        ));
        assert!(matches!(
            schreyer_resolution_with_limits(&input, &vars, SyzygyLimits::new(1000, 1000, 1)),
            Err(CommutativeAlgebraError::Limit {
                resource: "Schreyer differential count",
                limit: 1
            })
        ));
        assert!(matches!(
            multivariate_syzygy_generators(&input, &vars[..1]),
            Err(CommutativeAlgebraError::Ideal(
                ModuleIdealError::UndeclaredVariable(_)
            ))
        ));
        assert!(matches!(
            multivariate_syzygy_generators(&input, &symbols(&["x", "x"])),
            Err(CommutativeAlgebraError::Ideal(
                ModuleIdealError::DuplicateRingVariable(_)
            ))
        ));
    }

    fn check_complex(resolution: &SchreyerResolution) {
        for adjacent in resolution.differentials().windows(2) {
            let [before, after] = adjacent else {
                unreachable!()
            };
            assert_eq!(before.column_count(), after.row_count());
            for column in after.columns() {
                for row in 0..before.row_count() {
                    assert!(dot(column, before.columns().iter().map(|c| &c[row])).is_zero());
                }
            }
        }
    }

    fn dot<'a>(left: &[Polynomial], right: impl Iterator<Item = &'a Polynomial>) -> Polynomial {
        left.iter().zip(right).map(|(a, b)| a.mul(b).unwrap()).sum()
    }

    fn symbols(names: &[&str]) -> Vec<Symbol> {
        names.iter().map(|name| Symbol::new(*name)).collect()
    }

    fn power(base: &Expr, exponent: u32) -> Expr {
        Expr::pow(base.clone(), exponent).unwrap()
    }

    fn poly(expr: Expr) -> Polynomial {
        Polynomial::from_expr(&expr).unwrap()
    }

    fn neg(expr: Expr) -> Expr {
        Expr::mul([Expr::integer(-1), expr])
    }

    fn binomial(left: Expr, right: Expr) -> Polynomial {
        poly(Expr::add([left, neg(right)]))
    }
}
