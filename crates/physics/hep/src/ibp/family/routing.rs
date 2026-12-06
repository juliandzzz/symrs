//! Exact automorphisms of a family under loop rerouting with fixed external momenta.

use std::collections::{BTreeSet, HashMap};

use symrs_algebra::RationalFunction;

use super::orbit::SymmetryMap;
use super::propagator::ScalarProduct;
use super::propagator::{Line, LineDefinition};
use crate::ibp::linear;

pub(super) fn discover(
    lines: &[Line],
    loop_count: usize,
    external_products: &[Vec<RationalFunction>],
    scalar_products: &[ScalarProduct],
) -> Vec<SymmetryMap> {
    let problem = RoutingProblem {
        lines,
        loop_count,
        external_products,
        scalar_products,
    };
    let classes = SlotClasses::new(&problem);
    let mut generators = BTreeSet::new();
    let identity: Vec<_> = (0..lines.len()).collect();
    for members in &classes.members {
        for &slot in &members[1..] {
            let mut permutation = identity.clone();
            permutation.swap(members[0], slot);
            generators.insert(permutation);
        }
    }
    if let Some(search) = RoutingSearch::new(problem, &classes) {
        search.generate(&identity, &mut generators);
    }
    generators.into_iter().map(SymmetryMap::new).collect()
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
    fn new(problem: &RoutingProblem<'_>) -> Self {
        let mut members = Vec::<Vec<usize>>::new();
        let mut lookup = HashMap::new();
        for (index, line) in problem.lines.iter().enumerate() {
            let polynomial = SlotPolynomial {
                scalar_product: line.scalar_product,
                quadratic: problem
                    .scalar_products
                    .iter()
                    .map(|&product| line.quadratic_coefficient(product))
                    .collect(),
                constant: linear::sub(&line.constant, &line.mass_squared),
            };
            let class = *lookup.entry(polynomial).or_insert_with(|| {
                members.push(Vec::new());
                members.len() - 1
            });
            members[class].push(index);
        }
        Self { members, lookup }
    }
}

// Momentum coefficients are in loop order followed by external order.
type Momentum = Vec<RationalFunction>;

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

    fn express_in_basis(&mut self, original_loops: &[Momentum]) -> usize {
        let loops = original_loops.len();
        for factor in &mut self.factors {
            *factor = substitute(factor, original_loops, loops);
        }
        (0..loops)
            .rfind(|&index| self.factors.iter().any(|factor| !factor[index].is_zero()))
            .map_or(0, |index| index + 1)
    }

    fn image(
        &self,
        problem: &RoutingProblem<'_>,
        routes: &[&[RationalFunction]],
    ) -> SlotPolynomial {
        let loops = problem.loop_count;
        let [first, second] = self
            .factors
            .each_ref()
            .map(|factor| substitute(factor, routes, loops));
        let coefficient = |a, b| multiply(&first[a], &second[b]);
        let quadratic = problem
            .scalar_products
            .iter()
            .map(|product| match *product {
                ScalarProduct::LoopLoop { first, second } if first == second => {
                    coefficient(first, second)
                }
                ScalarProduct::LoopLoop { first, second } => {
                    linear::add(&coefficient(first, second), &coefficient(second, first))
                }
                ScalarProduct::LoopExternal {
                    loop_index,
                    external_index,
                } => {
                    let external = loops + external_index;
                    linear::add(
                        &coefficient(loop_index, external),
                        &coefficient(external, loop_index),
                    )
                }
            })
            .collect();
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
                    constant = linear::add(&constant, &multiply(gram, &multiply(left, right)));
                }
            }
        }
        SlotPolynomial {
            scalar_product: self.scalar_product,
            quadratic,
            constant,
        }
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
    fn new(problem: RoutingProblem<'a>, classes: &'a SlotClasses) -> Option<Self> {
        let loops = problem.loop_count;
        if loops == 0 {
            return None;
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
        let mut pivots = Vec::new();
        let mut choices = Vec::new();
        for candidates in anchor_choices {
            if let Some(pivot) = Pivot::reduce(&candidates[0][..loops], &pivots) {
                pivots.push(pivot);
                choices.push(candidates);
                if choices.len() == loops {
                    break;
                }
            }
        }
        if choices.len() != loops {
            return None;
        }
        let original_loops = invert_routing(&choices, loops);
        let mut checks: Vec<Vec<_>> = (0..=loops).map(|_| Vec::new()).collect();
        for (class, mut form) in forms.into_iter().enumerate() {
            let required = form.express_in_basis(&original_loops);
            checks[required].push((class, form));
        }
        Some(Self {
            problem,
            classes,
            choices,
            checks,
            source_determinant: pivot_product(&pivots),
        })
    }

    fn generate(&self, identity: &[usize], generators: &mut BTreeSet<Vec<usize>>) {
        let mut state = SearchState {
            routes: Vec::new(),
            pivots: Vec::new(),
            class_images: vec![0; self.classes.members.len()],
        };
        let mut used = self
            .match_lines(&mut state, 0)
            .expect("fixed external slots match themselves");
        // One witness per reachable signed image of the next anchor is a
        // transversal of its stabilizer in the group fixing the earlier anchors.
        for choices in &self.choices {
            for image in &choices[1..] {
                if let Some(permutation) = self.witness(&mut state, used, image)
                    && permutation != identity
                {
                    generators.insert(permutation);
                }
            }
            state
                .push(&choices[0], self.problem.loop_count)
                .expect("independent anchor basis");
            used = self
                .match_lines(&mut state, used)
                .expect("identity preserves every slot");
        }
    }

    fn witness<'search>(
        &'search self,
        state: &mut SearchState<'search>,
        used: u64,
        image: &'search [RationalFunction],
    ) -> Option<Vec<usize>> {
        state.push(image, self.problem.loop_count)?;
        let result = self.match_lines(state, used).and_then(|used| {
            if let Some(choices) = self.choices.get(state.routes.len()) {
                return choices
                    .iter()
                    .find_map(|next| self.witness(state, used, next));
            }
            let determinant = pivot_product(&state.pivots);
            (determinant == self.source_determinant || determinant.neg() == self.source_determinant)
                .then(|| self.permutation(&state.class_images))
        });
        state.pivots.pop();
        state.routes.pop();
        result
    }

    fn match_lines(&self, state: &mut SearchState<'_>, mut used: u64) -> Option<u64> {
        for (class, form) in &self.checks[state.routes.len()] {
            let image = form.image(&self.problem, &state.routes);
            let &target = self.classes.lookup.get(&image)?;
            if self.classes.members[*class].len() != self.classes.members[target].len()
                || used & (1 << target) != 0
            {
                return None;
            }
            used |= 1 << target;
            state.class_images[*class] = target;
        }
        Some(used)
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
    pivots: Vec<Pivot>,
    class_images: Vec<usize>,
}

impl<'a> SearchState<'a> {
    fn push(&mut self, route: &'a [RationalFunction], loops: usize) -> Option<()> {
        self.pivots
            .push(Pivot::reduce(&route[..loops], &self.pivots)?);
        self.routes.push(route);
        Some(())
    }
}

struct Pivot {
    column: usize,
    row: Momentum,
}

impl Pivot {
    fn reduce(candidate: &[RationalFunction], pivots: &[Self]) -> Option<Self> {
        let mut row = candidate.to_vec();
        for pivot in pivots {
            if row[pivot.column].is_zero() {
                continue;
            }
            let scale = linear::div(&row[pivot.column], &pivot.row[pivot.column]);
            for (value, coefficient) in row.iter_mut().zip(&pivot.row) {
                if !coefficient.is_zero() {
                    *value = linear::sub(value, &multiply(&scale, coefficient));
                }
            }
        }
        let column = row.iter().position(|coefficient| !coefficient.is_zero())?;
        Some(Self { column, row })
    }
}

fn pivot_product(pivots: &[Pivot]) -> RationalFunction {
    pivots
        .iter()
        .fold(RationalFunction::one(), |product, pivot| {
            multiply(&product, &pivot.row[pivot.column])
        })
}

fn invert_routing(choices: &[Vec<Momentum>], loops: usize) -> Vec<Momentum> {
    let sources: Vec<_> = choices.iter().map(|routes| &routes[0]).collect();
    let matrix: Vec<_> = sources
        .iter()
        .map(|route| route[..loops].to_vec())
        .collect();
    let mut inverse = linear::invert(&matrix).expect("independent anchor basis");
    let length = sources[0].len();
    for row in &mut inverse {
        row.resize(length, RationalFunction::zero());
        for external in loops..length {
            row[external] = row[..loops]
                .iter()
                .zip(&sources)
                .fold(RationalFunction::zero(), |sum, (factor, source)| {
                    linear::sub(&sum, &multiply(factor, &source[external]))
                });
        }
    }
    inverse
}

fn substitute(
    form: &[RationalFunction],
    routes: &[impl AsRef<[RationalFunction]>],
    loops: usize,
) -> Momentum {
    let mut transformed = vec![RationalFunction::zero(); loops];
    transformed.extend_from_slice(&form[loops..]);
    for (factor, route) in form[..loops]
        .iter()
        .zip(routes)
        .filter(|(factor, _)| !factor.is_zero())
    {
        for (entry, coefficient) in transformed.iter_mut().zip(route.as_ref()) {
            if !coefficient.is_zero() {
                *entry = linear::add(entry, &multiply(factor, coefficient));
            }
        }
    }
    transformed
}

fn multiply(a: &RationalFunction, b: &RationalFunction) -> RationalFunction {
    if a.is_zero() || b.is_zero() {
        RationalFunction::zero()
    } else if a.is_one() {
        b.clone()
    } else if b.is_one() {
        a.clone()
    } else {
        linear::mul(a, b)
    }
}
