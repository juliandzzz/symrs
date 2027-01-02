//! Exact automorphisms of a family under loop rerouting with fixed external momenta.

use std::collections::{BTreeSet, HashMap};

use symrs_algebra::linear::exact_field::FieldError;
use symrs_algebra::linear::online_basis::{OnlineBasis, PivotDirection};
use symrs_algebra::{
    RationalFunction, RationalFunctionError, RationalFunctionField, RationalFunctionMatrix,
};

use super::error::IntegralFamilyError;
use super::orbit::SymmetryMap;
use super::propagator::{Line, LineDefinition, ScalarProduct};

pub(super) fn discover(
    lines: &[Line],
    loop_count: usize,
    external_products: &[Vec<RationalFunction>],
    scalar_products: &[ScalarProduct],
) -> Result<Vec<SymmetryMap>, IntegralFamilyError> {
    let problem = RoutingProblem {
        lines,
        loop_count,
        external_products,
        scalar_products,
    };
    let classes = SlotClasses::new(&problem)?;
    let mut generators = BTreeSet::new();
    let identity: Vec<_> = (0..lines.len()).collect();
    for members in &classes.members {
        for &slot in &members[1..] {
            let mut permutation = identity.clone();
            permutation.swap(members[0], slot);
            generators.insert(permutation);
        }
    }
    if let Some(search) = RoutingSearch::new(problem, &classes)? {
        search.generate(&identity, &mut generators)?;
    }
    Ok(generators.into_iter().map(SymmetryMap::new).collect())
}

struct RoutingProblem<'a> {
    lines: &'a [Line],
    loop_count: usize,
    external_products: &'a [Vec<RationalFunction>],
    scalar_products: &'a [ScalarProduct],
}

#[derive(PartialEq, Eq, Hash)]
struct SlotPolynomial {
    scalar_product: bool,
    quadratic: Vec<RationalFunction>,
    constant: RationalFunction,
}

struct SlotClasses {
    members: Vec<Vec<usize>>,
    lookup: HashMap<SlotPolynomial, usize>,
}

impl SlotClasses {
    fn new(problem: &RoutingProblem<'_>) -> Result<Self, RationalFunctionError> {
        let mut members = Vec::<Vec<usize>>::new();
        let mut lookup = HashMap::new();
        for (index, line) in problem.lines.iter().enumerate() {
            let polynomial = SlotPolynomial {
                scalar_product: line.scalar_product,
                quadratic: problem
                    .scalar_products
                    .iter()
                    .map(|&product| line.quadratic_coefficient(product))
                    .collect::<Result<_, _>>()?,
                constant: line.constant.sub(&line.mass_squared)?,
            };
            let class = *lookup.entry(polynomial).or_insert_with(|| {
                members.push(Vec::new());
                members.len() - 1
            });
            members[class].push(index);
        }
        Ok(Self { members, lookup })
    }
}

// Momentum coefficients are in loop order followed by external order.
type Momentum = Vec<RationalFunction>;
type RoutingBasis = OnlineBasis<RationalFunction, RationalFunctionField, usize, false>;

struct LineForm {
    factors: [Momentum; 2],
    mass_squared: RationalFunction,
    scalar_product: bool,
}

impl LineForm {
    fn new(line: &Line, loops: usize, externals: usize) -> Self {
        let unit = |index| {
            let mut coefficients = vec![RationalFunction::zero(); loops + externals];
            coefficients[index] = RationalFunction::one();
            coefficients
        };
        let factors = match &line.definition {
            LineDefinition::Square { loops, externals } => {
                let momentum: Momentum = loops.iter().chain(externals).cloned().collect();
                [momentum.clone(), momentum]
            }
            LineDefinition::ScalarProduct(ScalarProduct::LoopLoop { first, second }) => {
                [unit(*first), unit(*second)]
            }
            LineDefinition::ScalarProduct(ScalarProduct::LoopExternal {
                loop_index,
                external_index,
            }) => [unit(*loop_index), unit(loops + external_index)],
        };
        Self {
            factors,
            mass_squared: line.mass_squared.clone(),
            scalar_product: line.scalar_product,
        }
    }

    fn square_route(&self, loops: usize) -> Option<&[RationalFunction]> {
        let [first, second] = &self.factors;
        (first == second && first[..loops].iter().any(|entry| !entry.is_zero())).then_some(first)
    }

    fn express_in_basis(
        &mut self,
        original_loops: &[Momentum],
    ) -> Result<usize, RationalFunctionError> {
        let loops = original_loops.len();
        for factor in &mut self.factors {
            *factor = substitute(factor, original_loops, loops)?;
        }
        Ok((0..loops)
            .rfind(|&index| self.factors.iter().any(|factor| !factor[index].is_zero()))
            .map_or(0, |index| index + 1))
    }

    fn image(
        &self,
        problem: &RoutingProblem<'_>,
        routes: &[&[RationalFunction]],
    ) -> Result<SlotPolynomial, RationalFunctionError> {
        let loops = problem.loop_count;
        let first = substitute(&self.factors[0], routes, loops)?;
        let second = substitute(&self.factors[1], routes, loops)?;
        let coefficient = |a, b| multiply(&first[a], &second[b]);
        let quadratic = problem
            .scalar_products
            .iter()
            .map(|product| match *product {
                ScalarProduct::LoopLoop { first, second } if first == second => {
                    coefficient(first, second)
                }
                ScalarProduct::LoopLoop { first, second } => {
                    coefficient(first, second)?.add(&coefficient(second, first)?)
                }
                ScalarProduct::LoopExternal {
                    loop_index,
                    external_index,
                } => {
                    let external = loops + external_index;
                    coefficient(loop_index, external)?.add(&coefficient(external, loop_index)?)
                }
            })
            .collect::<Result<_, _>>()?;
        let mut constant = self.mass_squared.neg();
        for (p, left) in first[loops..]
            .iter()
            .enumerate()
            .filter(|(_, c)| !c.is_zero())
        {
            for (q, right) in second[loops..]
                .iter()
                .enumerate()
                .filter(|(_, c)| !c.is_zero())
            {
                let gram = &problem.external_products[p][q];
                if !gram.is_zero() {
                    constant = constant.add(&multiply(gram, &multiply(left, right)?)?)?;
                }
            }
        }
        Ok(SlotPolynomial {
            scalar_product: self.scalar_product,
            quadratic,
            constant,
        })
    }
}

struct RoutingSearch<'a> {
    problem: RoutingProblem<'a>,
    classes: &'a SlotClasses,
    choices: Vec<Vec<Momentum>>,
    checks: Vec<Vec<(usize, LineForm)>>,
    source_determinant: RationalFunction,
}

impl<'a> RoutingSearch<'a> {
    fn new(
        problem: RoutingProblem<'a>,
        classes: &'a SlotClasses,
    ) -> Result<Option<Self>, IntegralFamilyError> {
        let loops = problem.loop_count;
        if loops == 0 {
            return Ok(None);
        }
        let forms: Vec<_> = classes
            .members
            .iter()
            .map(|class| {
                LineForm::new(
                    &problem.lines[class[0]],
                    loops,
                    problem.external_products.len(),
                )
            })
            .collect();
        let mut anchor_choices = Vec::new();
        for (source, form) in forms.iter().enumerate() {
            if let Some(route) = form.square_route(loops) {
                let mut choices = vec![
                    route.to_vec(),
                    route.iter().map(RationalFunction::neg).collect(),
                ];
                for (target, image) in forms.iter().enumerate() {
                    if source != target
                        && form.scalar_product == image.scalar_product
                        && form.mass_squared == image.mass_squared
                        && classes.members[source].len() == classes.members[target].len()
                        && let Some(route) = image.square_route(loops)
                    {
                        choices.push(route.to_vec());
                        choices.push(route.iter().map(RationalFunction::neg).collect());
                    }
                }
                anchor_choices.push(choices);
            }
        }
        anchor_choices.sort_by_key(Vec::len);
        let mut pivots = OnlineBasis::rank_only(RationalFunctionField, PivotDirection::Ascending);
        let mut choices = Vec::new();
        for candidates in anchor_choices {
            let row = candidates[0][..loops].iter().cloned().enumerate().collect();
            if pivots.insert(row)?.is_some() {
                choices.push(candidates);
                if choices.len() == loops {
                    break;
                }
            }
        }
        if choices.len() != loops {
            return Ok(None);
        }
        let original_loops = invert_routing(&choices, loops)?;
        let mut checks: Vec<Vec<_>> = (0..=loops).map(|_| Vec::new()).collect();
        for (class, mut form) in forms.into_iter().enumerate() {
            let required = form.express_in_basis(&original_loops)?;
            checks[required].push((class, form));
        }
        Ok(Some(Self {
            problem,
            classes,
            choices,
            checks,
            source_determinant: pivot_product(&pivots)?,
        }))
    }

    fn generate(
        &self,
        identity: &[usize],
        generators: &mut BTreeSet<Vec<usize>>,
    ) -> Result<(), IntegralFamilyError> {
        let mut state = SearchState {
            routes: Vec::new(),
            pivots: OnlineBasis::rank_only(RationalFunctionField, PivotDirection::Ascending),
            class_images: vec![0; self.classes.members.len()],
        };
        let mut used = self
            .match_lines(&mut state, 0)?
            .expect("fixed external slots match themselves");
        // One witness per reachable signed image of the next anchor is a
        // transversal of its stabilizer in the group fixing the earlier anchors.
        for choices in &self.choices {
            for image in &choices[1..] {
                if let Some(permutation) = self.witness(&mut state, used, image)?
                    && permutation != identity
                {
                    generators.insert(permutation);
                }
            }
            state
                .push(&choices[0], self.problem.loop_count)?
                .expect("independent anchor basis");
            used = self
                .match_lines(&mut state, used)?
                .expect("identity preserves every slot");
        }
        Ok(())
    }

    fn witness<'search>(
        &'search self,
        state: &mut SearchState<'search>,
        used: u64,
        image: &'search [RationalFunction],
    ) -> Result<Option<Vec<usize>>, IntegralFamilyError> {
        if state.push(image, self.problem.loop_count)?.is_none() {
            return Ok(None);
        }
        let result = if let Some(used) = self.match_lines(state, used)? {
            if let Some(choices) = self.choices.get(state.routes.len()) {
                choices
                    .iter()
                    .find_map(|next| self.witness(state, used, next).transpose())
                    .transpose()?
            } else {
                let determinant = pivot_product(&state.pivots)?;
                (determinant == self.source_determinant
                    || determinant.neg() == self.source_determinant)
                    .then(|| self.permutation(&state.class_images))
            }
        } else {
            None
        };
        state.pivots.rollback();
        state.routes.pop();
        Ok(result)
    }

    fn match_lines(
        &self,
        state: &mut SearchState<'_>,
        mut used: u64,
    ) -> Result<Option<u64>, RationalFunctionError> {
        for (class, form) in &self.checks[state.routes.len()] {
            let image = form.image(&self.problem, &state.routes)?;
            let Some(&target) = self.classes.lookup.get(&image) else {
                return Ok(None);
            };
            if self.classes.members[*class].len() != self.classes.members[target].len()
                || used & (1 << target) != 0
            {
                return Ok(None);
            }
            used |= 1 << target;
            state.class_images[*class] = target;
        }
        Ok(Some(used))
    }

    fn permutation(&self, class_images: &[usize]) -> Vec<usize> {
        let mut permutation = vec![0; self.problem.lines.len()];
        for (sources, &target) in self.classes.members.iter().zip(class_images) {
            for (&source, &image) in sources.iter().zip(&self.classes.members[target]) {
                permutation[source] = image;
            }
        }
        permutation
    }
}

struct SearchState<'a> {
    routes: Vec<&'a [RationalFunction]>,
    pivots: RoutingBasis,
    class_images: Vec<usize>,
}

impl<'a> SearchState<'a> {
    fn push(
        &mut self,
        route: &'a [RationalFunction],
        loops: usize,
    ) -> Result<Option<()>, IntegralFamilyError> {
        let row = route[..loops].iter().cloned().enumerate().collect();
        if self.pivots.insert(row)?.is_none() {
            return Ok(None);
        }
        self.routes.push(route);
        Ok(Some(()))
    }
}

// The unimodularity test compares determinants up to sign, so pivot order is immaterial.
fn pivot_product(pivots: &RoutingBasis) -> Result<RationalFunction, IntegralFamilyError> {
    Ok(pivots
        .pivot_factors()
        .try_fold(RationalFunction::one(), |product, (_, pivot)| {
            product.mul(pivot)
        })
        .map_err(FieldError::Arithmetic)?)
}

fn invert_routing(
    choices: &[Vec<Momentum>],
    loops: usize,
) -> Result<Vec<Momentum>, IntegralFamilyError> {
    // For anchors A l + B p, solve A X = [I | -B] for all loop and external coefficients.
    let mut matrix = Vec::with_capacity(loops);
    let mut rhs = Vec::with_capacity(loops);
    for (index, routes) in choices.iter().enumerate() {
        let (coefficients, external) = routes[0].split_at(loops);
        matrix.push(coefficients.to_vec());
        let mut row = vec![RationalFunction::zero(); loops];
        row[index] = RationalFunction::one();
        row.extend(external.iter().map(RationalFunction::neg));
        rhs.push(row);
    }
    let solution = RationalFunctionMatrix::from_rows(matrix)?
        .solve(&RationalFunctionMatrix::from_rows(rhs)?)?;
    Ok(solution.iter_rows().map(<[_]>::to_vec).collect())
}

fn substitute(
    form: &[RationalFunction],
    routes: &[impl AsRef<[RationalFunction]>],
    loops: usize,
) -> Result<Momentum, RationalFunctionError> {
    let mut transformed = vec![RationalFunction::zero(); loops];
    transformed.extend_from_slice(&form[loops..]);
    for (factor, route) in form[..loops]
        .iter()
        .zip(routes)
        .filter(|(factor, _)| !factor.is_zero())
    {
        for (entry, coefficient) in transformed.iter_mut().zip(route.as_ref()) {
            if !coefficient.is_zero() {
                *entry = entry.add(&multiply(factor, coefficient)?)?;
            }
        }
    }
    Ok(transformed)
}

fn multiply(
    a: &RationalFunction,
    b: &RationalFunction,
) -> Result<RationalFunction, RationalFunctionError> {
    if a.is_zero() || b.is_zero() {
        Ok(RationalFunction::zero())
    } else if a.is_one() {
        Ok(b.clone())
    } else if b.is_one() {
        Ok(a.clone())
    } else {
        a.mul(b)
    }
}
