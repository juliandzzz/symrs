use std::collections::BTreeSet;

use super::expr::BoolExpr;

/// Variable limit for exact two-level Boolean minimization.
pub const MAX_EXACT_LOGIC_VARIABLES: usize = 8;

/// Minimizes an expression to SOP or POS, favoring fewer terms, then fewer literals.
/// Returns the expression unchanged above [`MAX_EXACT_LOGIC_VARIABLES`].
pub fn simplify_logic(expr: &BoolExpr) -> BoolExpr {
    let vars: Vec<_> = expr.free_vars().into_iter().collect();
    if vars.len() > MAX_EXACT_LOGIC_VARIABLES {
        return expr.clone();
    }

    let (on, off): (Vec<_>, Vec<_>) = (0..1 << vars.len()).partition(|row| {
        let model = vars
            .iter()
            .enumerate()
            .map(|(i, name)| (name.clone(), row & variable_bit(vars.len(), i) != 0))
            .collect();
        expr.eval(&model).expect("total truth-table assignment")
    });
    let sop = minimize(&on, &[], bit_mask(vars.len()));
    let pos = minimize(&off, &[], bit_mask(vars.len()));
    if cover_cost(&sop) <= cover_cost(&pos) {
        Form::Sop.expression(&vars, &sop)
    } else {
        Form::Pos.expression(&vars, &pos)
    }
}

/// Builds a sum of products for a truth table whose true rows are `minterms`.
/// Row indices are binary assignments with `vars[0]` as the most significant bit.
/// Don't-care rows may be assigned either truth value. Above the exact minimization
/// cap, returns the canonical SOP of the specified true rows.
/// Returns `None` for duplicate variable names, out-of-range or conflicting rows,
/// or more than `usize::BITS` variables.
pub fn sop_form(
    vars: &[impl AsRef<str>],
    minterms: &[usize],
    dont_cares: &[usize],
) -> Option<BoolExpr> {
    Form::Sop.minimize_table(vars, minterms, dont_cares)
}

/// Builds a product of sums for the same truth-table convention as [`sop_form`].
/// Above the exact minimization cap, builds clauses from the implicit complement
/// of the specified true rows without enumerating the full truth table.
pub fn pos_form(
    vars: &[impl AsRef<str>],
    minterms: &[usize],
    dont_cares: &[usize],
) -> Option<BoolExpr> {
    Form::Pos.minimize_table(vars, minterms, dont_cares)
}

#[derive(Clone, Copy)]
enum Form {
    Sop,
    Pos,
}

impl Form {
    fn minimize_table(
        self,
        vars: &[impl AsRef<str>],
        minterms: &[usize],
        dont_cares: &[usize],
    ) -> Option<BoolExpr> {
        let mask = bit_mask(vars.len());
        let on: BTreeSet<_> = minterms.iter().copied().collect();
        let dc: BTreeSet<_> = dont_cares.iter().copied().collect();
        if vars.len() > usize::BITS as usize
            || vars
                .iter()
                .map(AsRef::as_ref)
                .collect::<BTreeSet<_>>()
                .len()
                != vars.len()
            || on.last().is_some_and(|&row| row > mask)
            || dc.last().is_some_and(|&row| row > mask)
            || !on.is_disjoint(&dc)
        {
            return None;
        }

        let cubes = if vars.len() <= MAX_EXACT_LOGIC_VARIABLES {
            let rows = match self {
                Self::Sop => on.into_iter().collect::<Vec<_>>(),
                Self::Pos => (0..=mask)
                    .filter(|row| !on.contains(row) && !dc.contains(row))
                    .collect(),
            };
            minimize(&rows, dont_cares, mask)
        } else {
            match self {
                Self::Sop => on
                    .into_iter()
                    .map(|bits| Cube { bits, care: mask })
                    .collect(),
                Self::Pos => {
                    let mut cubes = Vec::new();
                    let rows: Vec<_> = on.into_iter().collect();
                    complement_cubes(&rows, vars.len(), Cube { bits: 0, care: 0 }, &mut cubes);
                    cubes
                }
            }
        };
        Some(self.expression(vars, &cubes))
    }

    fn expression(self, vars: &[impl AsRef<str>], cubes: &[Cube]) -> BoolExpr {
        let sum = matches!(self, Self::Sop);
        let terms = cubes.iter().map(|cube| {
            let literals = vars.iter().enumerate().filter_map(|(i, var)| {
                let bit = variable_bit(vars.len(), i);
                if cube.care & bit == 0 {
                    return None;
                }
                let variable = BoolExpr::var(var.as_ref());
                Some(if (cube.bits & bit != 0) == sum {
                    variable
                } else {
                    !variable
                })
            });
            BoolExpr::junction(literals, !sum)
        });
        BoolExpr::junction(terms, sum)
    }
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
struct Cube {
    bits: usize,
    care: usize,
}

impl Cube {
    fn covers(self, row: usize) -> bool {
        row & self.care == self.bits
    }
}

fn minimize(rows: &[usize], dont_cares: &[usize], mask: usize) -> Vec<Cube> {
    if rows.is_empty() {
        return Vec::new();
    }
    let primes = prime_implicants(rows.iter().chain(dont_cares).copied(), mask);
    let chart = PrimeChart::new(rows, &primes);
    let mut excluded = vec![false; primes.len()];
    let mut best = Vec::new();
    chart.minimal_product(&mut Vec::new(), &mut excluded, &mut best);
    best.into_iter().map(|i| primes[i]).collect()
}

fn prime_implicants(rows: impl Iterator<Item = usize>, mask: usize) -> Vec<Cube> {
    let mut level: BTreeSet<_> = rows.map(|bits| Cube { bits, care: mask }).collect();
    let mut primes = BTreeSet::new();
    while !level.is_empty() {
        let mut used = BTreeSet::new();
        let mut next = BTreeSet::new();
        for &cube in &level {
            let mut candidates = cube.care & !cube.bits;
            while candidates != 0 {
                let bit = 1 << candidates.trailing_zeros();
                candidates ^= bit;
                let sibling = Cube {
                    bits: cube.bits | bit,
                    care: cube.care,
                };
                if level.contains(&sibling) {
                    used.extend([cube, sibling]);
                    next.insert(Cube {
                        bits: cube.bits,
                        care: cube.care ^ bit,
                    });
                }
            }
        }
        primes.extend(level.difference(&used).copied());
        level = next;
    }
    primes.into_iter().collect()
}

struct PrimeChart {
    factors: Vec<Vec<usize>>,
    widths: Vec<u32>,
}

impl PrimeChart {
    fn new(rows: &[usize], primes: &[Cube]) -> Self {
        let factors = rows
            .iter()
            .map(|row| {
                primes
                    .iter()
                    .enumerate()
                    .filter_map(|(i, cube)| cube.covers(*row).then_some(i))
                    .collect()
            })
            .collect();
        let widths = primes.iter().map(|cube| cube.care.count_ones()).collect();
        Self { factors, widths }
    }

    // Petrick's product of sums, explored without materializing its expanded polynomial.
    fn minimal_product(
        &self,
        chosen: &mut Vec<usize>,
        excluded: &mut [bool],
        best: &mut Vec<usize>,
    ) {
        let unsatisfied = self
            .factors
            .iter()
            .filter(|choices| !choices.iter().any(|i| chosen.contains(i)))
            .min_by_key(|choices| choices.iter().filter(|&&i| !excluded[i]).count());
        if let Some(choices) = unsatisfied {
            if !best.is_empty() && chosen.len() >= best.len() {
                return;
            }
            let choices: Vec<_> = choices.iter().copied().filter(|&i| !excluded[i]).collect();
            for &i in &choices {
                chosen.push(i);
                self.minimal_product(chosen, excluded, best);
                chosen.pop();
                excluded[i] = true;
            }
            for i in choices {
                excluded[i] = false;
            }
        } else if best.is_empty() || self.cost(chosen) < self.cost(best) {
            best.clone_from(chosen);
        }
    }

    fn cost(&self, cover: &[usize]) -> (usize, u32) {
        (cover.len(), cover.iter().map(|&i| self.widths[i]).sum())
    }
}

fn complement_cubes(on: &[usize], width: usize, prefix: Cube, cubes: &mut Vec<Cube>) {
    if on.is_empty() {
        cubes.push(prefix);
    } else if width != 0 {
        let bit = 1 << (width - 1);
        let cut = on.partition_point(|row| row & bit == 0);
        let care = prefix.care | bit;
        let zero = Cube { care, ..prefix };
        let one = Cube {
            bits: prefix.bits | bit,
            care,
        };
        complement_cubes(&on[..cut], width - 1, zero, cubes);
        complement_cubes(&on[cut..], width - 1, one, cubes);
    }
}

fn cover_cost(cubes: &[Cube]) -> (usize, u32) {
    let literals = cubes.iter().map(|cube| cube.care.count_ones()).sum();
    (if literals == 0 { 0 } else { cubes.len() }, literals)
}

fn variable_bit(width: usize, index: usize) -> usize {
    1 << (width - 1 - index)
}

fn bit_mask(width: usize) -> usize {
    if width >= usize::BITS as usize {
        usize::MAX
    } else {
        (1 << width) - 1
    }
}
