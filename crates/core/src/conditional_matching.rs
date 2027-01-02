//! Bounded conditional and associative-commutative pattern matching.

use crate::Expr;
use crate::pattern::{
    AttributeMap, Bindings, ExprHead, MatchError, MatchLimits, MatchResult, Pattern,
    arguments_for_head, head_matches, mandatory_ac_slots, search_with_attributes,
};

/// Outcome of one condition-aware search, including the first structural match.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ConditionalMatchOutcome {
    /// Bindings from the first complete structural match, if any.
    pub first_bindings: Option<Bindings>,
    /// Matcher state count when the first complete structural match was visited.
    pub first_match_states: Option<usize>,
    /// Bindings from the first predicate-approved match, if any.
    pub accepted_bindings: Option<Bindings>,
    /// Total states used while searching, including rejected alternatives.
    pub states: usize,
}

/// Enumerate distinct assignments in deterministic AC subset order.
pub fn match_assignments(
    pattern: &Pattern,
    expression: &Expr,
    attributes: &AttributeMap,
    limits: MatchLimits,
) -> Result<Vec<Bindings>, MatchError> {
    if pattern.requires_search(attributes) {
        let mut assignments = Vec::new();
        search_with_attributes(
            pattern,
            expression,
            attributes,
            limits,
            &Bindings::new(),
            None,
            &mut |bindings, _| {
                assignments.push(bindings);
                false
            },
        )?;
        return Ok(assignments);
    }
    let mut m = Matcher::new(attributes, limits, None);
    m.enumerate(pattern, expression, &Bindings::new(), 0)
}

/// Return the first assignment accepted by predicate, with search states counted.
pub fn match_conditional(
    pattern: &Pattern,
    expression: &Expr,
    attributes: &AttributeMap,
    limits: MatchLimits,
    predicate: &dyn Fn(&Bindings) -> bool,
) -> Result<Option<MatchResult>, MatchError> {
    let outcome = match_conditional_detailed(pattern, expression, attributes, limits, predicate)?;
    Ok(outcome.accepted_bindings.map(|bindings| MatchResult {
        matched: true,
        bindings,
        states: outcome.states,
    }))
}

/// Return first structural and first predicate-accepted assignments in one pass.
pub fn match_conditional_detailed(
    pattern: &Pattern,
    expression: &Expr,
    attributes: &AttributeMap,
    limits: MatchLimits,
    predicate: &dyn Fn(&Bindings) -> bool,
) -> Result<ConditionalMatchOutcome, MatchError> {
    if pattern.requires_search(attributes) {
        let mut first_bindings = None;
        let mut first_match_states = None;
        let mut accepted_bindings = None;
        let states = search_with_attributes(
            pattern,
            expression,
            attributes,
            limits,
            &Bindings::new(),
            None,
            &mut |bindings, states| {
                if first_bindings.is_none() {
                    first_bindings = Some(bindings.clone());
                    first_match_states = Some(states);
                }
                if predicate(&bindings) {
                    accepted_bindings = Some(bindings);
                    true
                } else {
                    false
                }
            },
        )?;
        return Ok(ConditionalMatchOutcome {
            first_bindings,
            first_match_states,
            accepted_bindings,
            states,
        });
    }
    let mut m = Matcher::new(attributes, limits, None);
    let mut first_bindings = None;
    let mut first_match_states = None;
    let mut accepted = None;
    let mut visitor = |matcher: &mut Matcher<'_>, bindings: &Bindings| {
        if first_bindings.is_none() {
            first_bindings = Some(bindings.clone());
            first_match_states = Some(matcher.states);
        }
        if predicate(bindings) {
            accepted = Some(bindings.clone());
            Ok(true)
        } else {
            Ok(false)
        }
    };
    m.find(pattern, expression, &Bindings::new(), 0, &mut visitor)?;
    Ok(ConditionalMatchOutcome {
        first_bindings,
        first_match_states,
        accepted_bindings: accepted,
        states: m.states,
    })
}

/// Matches literals and repeated captures using the supplied equivalence relation.
pub fn match_modulo(
    pattern: &Pattern,
    expression: &Expr,
    attributes: &AttributeMap,
    limits: MatchLimits,
    equivalent: &dyn Fn(&Expr, &Expr) -> bool,
) -> Result<Option<MatchResult>, MatchError> {
    if pattern.requires_search(attributes) {
        let mut matched = None;
        let states = search_with_attributes(
            pattern,
            expression,
            attributes,
            limits,
            &Bindings::new(),
            Some(equivalent),
            &mut |bindings, _| {
                matched = Some(bindings);
                true
            },
        )?;
        return Ok(matched.map(|bindings| MatchResult {
            matched: true,
            bindings,
            states,
        }));
    }
    let always = |_bindings: &Bindings| true;
    let mut m = Matcher::new(attributes, limits, Some(&always));
    m.run_modulo(pattern, expression, equivalent)
}

type EquivalenceCallback<'a> = &'a dyn Fn(&Expr, &Expr) -> bool;

struct Matcher<'a> {
    attributes: &'a AttributeMap,
    limits: MatchLimits,
    states: usize,
    equivalent: Option<EquivalenceCallback<'a>>,
    predicate: Option<&'a dyn Fn(&Bindings) -> bool>,
    assignments: Vec<Bindings>,
    first: Option<Bindings>,
    stopped: bool,
}
impl<'a> Matcher<'a> {
    fn new(
        attributes: &'a AttributeMap,
        limits: MatchLimits,
        predicate: Option<&'a dyn Fn(&Bindings) -> bool>,
    ) -> Self {
        Self {
            attributes,
            limits,
            states: 0,
            equivalent: None,
            predicate,
            assignments: Vec::new(),
            first: None,
            stopped: false,
        }
    }

    fn enumerate(
        &mut self,
        pattern: &Pattern,
        expression: &Expr,
        bindings: &Bindings,
        depth: usize,
    ) -> Result<Vec<Bindings>, MatchError> {
        self.tick(depth)?;
        match pattern {
            Pattern::Literal(value) => Ok(if self.eq(value, expression) {
                vec![bindings.clone()]
            } else {
                Vec::new()
            }),
            Pattern::Blank { head } => Ok(
                if head
                    .as_ref()
                    .is_none_or(|head| head_matches(expression, head))
                {
                    vec![bindings.clone()]
                } else {
                    Vec::new()
                },
            ),
            Pattern::Capture { name, pattern } => {
                let mut results = Vec::new();
                for mut branch in self.enumerate(pattern, expression, bindings, depth + 1)? {
                    if let Some(previous) = branch.get(name) {
                        if self.eq(previous, expression) {
                            results.push(branch);
                        }
                    } else {
                        branch.insert(name.clone(), expression.clone());
                        results.push(branch);
                    }
                }
                Ok(results)
            }
            Pattern::Optional { pattern, .. } => {
                self.enumerate(pattern, expression, bindings, depth + 1)
            }
            Pattern::Unsupported(construct) => {
                Err(MatchError::UnsupportedPattern(construct.clone()))
            }
            Pattern::SeqOne(_) | Pattern::SeqZero(_) | Pattern::Alt(_) => {
                unreachable!("extended patterns use the sequence matcher")
            }
            Pattern::Node { head, args } => {
                let attributes = self.attributes.get(head).cloned().unwrap_or_default();
                let Some(subjects) = arguments_for_head(expression, head, &attributes) else {
                    return Ok(Vec::new());
                };
                if attributes.associative && attributes.commutative {
                    self.enumerate_ac(
                        args,
                        &subjects,
                        head,
                        0,
                        &mut vec![false; subjects.len()],
                        bindings,
                        depth + 1,
                    )
                } else {
                    self.enumerate_ordered(args, &subjects, 0, 0, bindings, depth + 1)
                }
            }
        }
    }

    fn enumerate_ordered(
        &mut self,
        patterns: &[Pattern],
        expressions: &[Expr],
        pattern_index: usize,
        expression_index: usize,
        bindings: &Bindings,
        depth: usize,
    ) -> Result<Vec<Bindings>, MatchError> {
        self.tick(depth)?;
        if pattern_index == patterns.len() {
            return Ok(if expression_index == expressions.len() {
                vec![bindings.clone()]
            } else {
                Vec::new()
            });
        }
        let (pattern, default) = optional(&patterns[pattern_index]);
        let mut results = Vec::new();
        if expression_index < expressions.len() {
            let branches =
                self.enumerate(pattern, &expressions[expression_index], bindings, depth + 1)?;
            for branch in branches {
                results.extend(self.enumerate_ordered(
                    patterns,
                    expressions,
                    pattern_index + 1,
                    expression_index + 1,
                    &branch,
                    depth + 1,
                )?);
            }
        }
        if let Some(default) = default {
            let branches = self.enumerate(pattern, default, bindings, depth + 1)?;
            for branch in branches {
                results.extend(self.enumerate_ordered(
                    patterns,
                    expressions,
                    pattern_index + 1,
                    expression_index,
                    &branch,
                    depth + 1,
                )?);
            }
        }
        Ok(results)
    }
    #[allow(clippy::too_many_arguments)]
    fn enumerate_ac(
        &mut self,
        patterns: &[Pattern],
        expressions: &[Expr],
        head: &ExprHead,
        pattern_index: usize,
        used: &mut [bool],
        bindings: &Bindings,
        depth: usize,
    ) -> Result<Vec<Bindings>, MatchError> {
        self.tick(depth)?;
        if pattern_index == patterns.len() {
            return Ok(if used.iter().all(|used| *used) {
                vec![bindings.clone()]
            } else {
                Vec::new()
            });
        }
        let (pattern, default) = optional(&patterns[pattern_index]);
        let available: Vec<usize> = used
            .iter()
            .enumerate()
            .filter_map(|(index, used)| (!used).then_some(index))
            .collect();
        let required_after = mandatory_ac_slots(&patterns[pattern_index + 1..]);
        if available.len() < required_after + usize::from(default.is_none()) {
            return Ok(Vec::new());
        }
        let maximum_group_size = available.len() - required_after;
        let mut results = Vec::new();
        for size in 1..=maximum_group_size {
            // Equal anonymous slots describe unordered partitions, not swaps.
            if pattern_index == 0
                && patterns.len() == 2
                && patterns[0] == patterns[1]
                && size > available.len() - size
            {
                continue;
            }
            let mut chosen: Vec<usize> = (0..size).collect();
            loop {
                self.tick(depth + 1)?;
                let group: Vec<Expr> = chosen
                    .iter()
                    .map(|index| expressions[available[*index]].clone())
                    .collect();
                if let Some(value) = combine(head, group) {
                    let branches = self.enumerate(pattern, &value, bindings, depth + 1)?;
                    for branch in branches {
                        for index in &chosen {
                            used[available[*index]] = true;
                        }
                        results.extend(self.enumerate_ac(
                            patterns,
                            expressions,
                            head,
                            pattern_index + 1,
                            used,
                            &branch,
                            depth + 1,
                        )?);
                        for index in &chosen {
                            used[available[*index]] = false;
                        }
                    }
                }
                let mut cursor = size;
                while cursor > 0 {
                    let index = cursor - 1;
                    if chosen[index] < available.len() - size + index {
                        break;
                    }
                    cursor -= 1;
                }
                if cursor == 0 {
                    break;
                }
                chosen[cursor - 1] += 1;
                for index in cursor..size {
                    chosen[index] = chosen[index - 1] + 1;
                }
            }
        }
        if let Some(default) = default {
            let branches = self.enumerate(pattern, default, bindings, depth + 1)?;
            for branch in branches {
                results.extend(self.enumerate_ac(
                    patterns,
                    expressions,
                    head,
                    pattern_index + 1,
                    used,
                    &branch,
                    depth + 1,
                )?);
            }
        }
        Ok(results)
    }

    /// Visit complete matches in deterministic AC order and stop when the
    /// visitor accepts one. This avoids materializing remaining assignments.
    fn find(
        &mut self,
        pattern: &Pattern,
        expression: &Expr,
        bindings: &Bindings,
        depth: usize,
        visitor: &mut dyn FnMut(&mut Matcher<'a>, &Bindings) -> Result<bool, MatchError>,
    ) -> Result<bool, MatchError> {
        self.tick(depth)?;
        match pattern {
            Pattern::Literal(value) => {
                if self.eq(value, expression) {
                    visitor(self, bindings)
                } else {
                    Ok(false)
                }
            }
            Pattern::Blank { head } => {
                if head
                    .as_ref()
                    .is_none_or(|head| head_matches(expression, head))
                {
                    visitor(self, bindings)
                } else {
                    Ok(false)
                }
            }
            Pattern::Capture { name, pattern } => {
                let mut branch = bindings.clone();
                if let Some(previous) = branch.get(name) {
                    if !self.eq(previous, expression) {
                        return Ok(false);
                    }
                } else {
                    branch.insert(name.clone(), expression.clone());
                }
                self.find(pattern, expression, &branch, depth + 1, visitor)
            }
            Pattern::Optional { pattern, .. } => {
                self.find(pattern, expression, bindings, depth + 1, visitor)
            }
            Pattern::Unsupported(construct) => {
                Err(MatchError::UnsupportedPattern(construct.clone()))
            }
            Pattern::SeqOne(_) | Pattern::SeqZero(_) | Pattern::Alt(_) => {
                unreachable!("extended patterns use the sequence matcher")
            }
            Pattern::Node { head, args } => {
                let attributes = self.attributes.get(head).cloned().unwrap_or_default();
                let Some(subjects) = arguments_for_head(expression, head, &attributes) else {
                    return Ok(false);
                };
                if attributes.associative && attributes.commutative {
                    self.find_ac(
                        args,
                        &subjects,
                        head,
                        0,
                        &mut vec![false; subjects.len()],
                        bindings,
                        depth + 1,
                        visitor,
                    )
                } else {
                    self.find_ordered(args, &subjects, bindings, depth + 1, visitor)
                }
            }
        }
    }
    fn find_ordered(
        &mut self,
        patterns: &[Pattern],
        expressions: &[Expr],
        bindings: &Bindings,
        depth: usize,
        visitor: &mut dyn FnMut(&mut Matcher<'a>, &Bindings) -> Result<bool, MatchError>,
    ) -> Result<bool, MatchError> {
        self.tick(depth)?;
        let Some((first_pattern, rest_patterns)) = patterns.split_first() else {
            return if expressions.is_empty() {
                visitor(self, bindings)
            } else {
                Ok(false)
            };
        };
        let (pattern, default) = optional(first_pattern);
        if let Some((first_expr, rest_exprs)) = expressions.split_first() {
            let found = {
                let mut continue_with_rest = |matcher: &mut Matcher<'a>, branch: &Bindings| {
                    matcher.find_ordered(rest_patterns, rest_exprs, branch, depth + 1, visitor)
                };
                self.find(
                    pattern,
                    first_expr,
                    bindings,
                    depth + 1,
                    &mut continue_with_rest,
                )?
            };
            if found {
                return Ok(true);
            }
        }
        if let Some(default) = default {
            let mut continue_with_rest = |matcher: &mut Matcher<'a>, branch: &Bindings| {
                matcher.find_ordered(rest_patterns, expressions, branch, depth + 1, visitor)
            };
            if self.find(
                pattern,
                default,
                bindings,
                depth + 1,
                &mut continue_with_rest,
            )? {
                return Ok(true);
            }
        }
        Ok(false)
    }
    #[allow(clippy::too_many_arguments)]
    fn find_ac(
        &mut self,
        patterns: &[Pattern],
        expressions: &[Expr],
        head: &ExprHead,
        pattern_index: usize,
        used: &mut [bool],
        bindings: &Bindings,
        depth: usize,
        visitor: &mut dyn FnMut(&mut Matcher<'a>, &Bindings) -> Result<bool, MatchError>,
    ) -> Result<bool, MatchError> {
        self.tick(depth)?;
        if pattern_index == patterns.len() {
            return if used.iter().all(|used| *used) {
                visitor(self, bindings)
            } else {
                Ok(false)
            };
        }
        let (pattern, default) = optional(&patterns[pattern_index]);
        let available: Vec<usize> = used
            .iter()
            .enumerate()
            .filter_map(|(index, used)| (!used).then_some(index))
            .collect();
        let required_after = mandatory_ac_slots(&patterns[pattern_index + 1..]);
        if available.len() < required_after + usize::from(default.is_none()) {
            return Ok(false);
        }
        let maximum_group_size = available.len() - required_after;
        for size in 1..=maximum_group_size {
            // Equal anonymous slots describe unordered partitions, not swaps.
            if pattern_index == 0
                && patterns.len() == 2
                && patterns[0] == patterns[1]
                && size > available.len() - size
            {
                continue;
            }
            let mut chosen: Vec<usize> = (0..size).collect();
            loop {
                self.tick(depth + 1)?;
                let group: Vec<Expr> = chosen
                    .iter()
                    .map(|index| expressions[available[*index]].clone())
                    .collect();
                if let Some(value) = combine(head, group) {
                    let found = {
                        let mut continue_with_rest =
                            |matcher: &mut Matcher<'a>, branch: &Bindings| {
                                for index in &chosen {
                                    used[available[*index]] = true;
                                }
                                let found = matcher.find_ac(
                                    patterns,
                                    expressions,
                                    head,
                                    pattern_index + 1,
                                    used,
                                    branch,
                                    depth + 1,
                                    visitor,
                                );
                                for index in &chosen {
                                    used[available[*index]] = false;
                                }
                                found
                            };
                        self.find(
                            pattern,
                            &value,
                            bindings,
                            depth + 1,
                            &mut continue_with_rest,
                        )?
                    };
                    if found {
                        return Ok(true);
                    }
                }
                let mut cursor = size;
                while cursor > 0 {
                    let index = cursor - 1;
                    if chosen[index] < available.len() - size + index {
                        break;
                    }
                    cursor -= 1;
                }
                if cursor == 0 {
                    break;
                }
                chosen[cursor - 1] += 1;
                for index in cursor..size {
                    chosen[index] = chosen[index - 1] + 1;
                }
            }
        }
        if let Some(default) = default {
            let mut continue_with_rest = |matcher: &mut Matcher<'a>, branch: &Bindings| {
                matcher.find_ac(
                    patterns,
                    expressions,
                    head,
                    pattern_index + 1,
                    used,
                    branch,
                    depth + 1,
                    visitor,
                )
            };
            if self.find(
                pattern,
                default,
                bindings,
                depth + 1,
                &mut continue_with_rest,
            )? {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn run_modulo(
        &mut self,
        pattern: &Pattern,
        expression: &Expr,
        equivalent: EquivalenceCallback<'a>,
    ) -> Result<Option<MatchResult>, MatchError> {
        self.equivalent = Some(equivalent);
        let mut bindings = Bindings::new();
        let matched = self.match_one(pattern, expression, &mut bindings, 0)?;
        if matched && self.first.is_none() {
            self.record(&bindings);
        }
        Ok(self.first.take().map(|bindings| MatchResult {
            matched: true,
            bindings,
            states: self.states,
        }))
    }

    fn match_one(
        &mut self,
        p: &Pattern,
        e: &Expr,
        b: &mut Bindings,
        d: usize,
    ) -> Result<bool, MatchError> {
        self.one(p, e, b, d)
    }

    fn one(
        &mut self,
        p: &Pattern,
        e: &Expr,
        b: &mut Bindings,
        d: usize,
    ) -> Result<bool, MatchError> {
        self.tick(d)?;
        match p {
            Pattern::Literal(value) => Ok(self.eq(value, e)),
            Pattern::Blank { head } => Ok(head.as_ref().is_none_or(|h| head_matches(e, h))),
            Pattern::Capture { name, pattern } => {
                if !self.one(pattern, e, b, d + 1)? {
                    return Ok(false);
                }
                if let Some(old) = b.get(name) {
                    Ok(self.eq(old, e))
                } else {
                    b.insert(name.clone(), e.clone());
                    Ok(true)
                }
            }
            Pattern::Optional { pattern, .. } => self.one(pattern, e, b, d + 1),
            Pattern::Unsupported(s) => Err(MatchError::UnsupportedPattern(s.clone())),
            Pattern::SeqOne(_) | Pattern::SeqZero(_) | Pattern::Alt(_) => {
                unreachable!("extended patterns use the sequence matcher")
            }
            Pattern::Node { head, args } => {
                let a = self.attributes.get(head).cloned().unwrap_or_default();
                let Some(subjects) = arguments_for_head(e, head, &a) else {
                    return Ok(false);
                };
                if a.associative && a.commutative {
                    self.ac(
                        args,
                        &subjects,
                        head,
                        0,
                        &mut vec![false; subjects.len()],
                        b,
                        d + 1,
                    )
                } else {
                    self.ordered(args, &subjects, 0, 0, b, d + 1)
                }
            }
        }
    }

    fn ordered(
        &mut self,
        ps: &[Pattern],
        es: &[Expr],
        pi: usize,
        si: usize,
        b: &mut Bindings,
        d: usize,
    ) -> Result<bool, MatchError> {
        self.tick(d)?;
        if pi == ps.len() {
            return Ok(si == es.len());
        }
        let (p, default) = optional(&ps[pi]);
        if si < es.len() {
            let mut branch = b.clone();
            if self.one(p, &es[si], &mut branch, d + 1)?
                && self.ordered(ps, es, pi + 1, si + 1, &mut branch, d + 1)?
            {
                *b = branch;
                return Ok(true);
            }
        }
        if let Some(default) = default {
            let mut branch = b.clone();
            if self.one(p, default, &mut branch, d + 1)?
                && self.ordered(ps, es, pi + 1, si, &mut branch, d + 1)?
            {
                *b = branch;
                return Ok(true);
            }
        }
        Ok(false)
    }
    #[allow(clippy::too_many_arguments)]
    fn ac(
        &mut self,
        ps: &[Pattern],
        es: &[Expr],
        head: &ExprHead,
        pi: usize,
        used: &mut [bool],
        b: &mut Bindings,
        d: usize,
    ) -> Result<bool, MatchError> {
        self.tick(d)?;
        if self.stopped {
            return Ok(false);
        }
        if pi == ps.len() {
            let ok = used.iter().all(|x| *x);
            if ok {
                self.record(b);
            }
            return Ok(ok);
        }
        let (p, default) = optional(&ps[pi]);
        let available: Vec<usize> = used
            .iter()
            .enumerate()
            .filter_map(|(i, x)| (!x).then_some(i))
            .collect();
        let required_after = mandatory_ac_slots(&ps[pi + 1..]);
        if available.len() < required_after + usize::from(default.is_none()) {
            return Ok(false);
        }
        let maximum_group_size = available.len() - required_after;
        for size in 1..=maximum_group_size {
            // Equal anonymous slots describe unordered partitions, not swaps.
            if pi == 0 && ps.len() == 2 && ps[0] == ps[1] && size > available.len() - size {
                continue;
            }
            let mut chosen: Vec<usize> = (0..size).collect();
            loop {
                self.tick(d + 1)?;
                let group: Vec<Expr> = chosen.iter().map(|i| es[available[*i]].clone()).collect();
                if let Some(value) = combine(head, group) {
                    let mut branch = b.clone();
                    if self.one(p, &value, &mut branch, d + 1)? {
                        for i in &chosen {
                            used[available[*i]] = true;
                        }
                        self.ac(ps, es, head, pi + 1, used, &mut branch, d + 1)?;
                        for i in &chosen {
                            used[available[*i]] = false;
                        }
                        if self.stopped {
                            return Ok(true);
                        }
                    }
                }
                let mut c = size;
                while c > 0 {
                    let i = c - 1;
                    if chosen[i] < available.len() - size + i {
                        break;
                    }
                    c -= 1;
                }
                if c == 0 {
                    break;
                }
                chosen[c - 1] += 1;
                for i in c..size {
                    chosen[i] = chosen[i - 1] + 1;
                }
            }
        }
        if let Some(default) = default {
            let mut branch = b.clone();
            if self.one(p, default, &mut branch, d + 1)? {
                self.ac(ps, es, head, pi + 1, used, &mut branch, d + 1)?;
                if self.stopped {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    fn record(&mut self, bindings: &Bindings) {
        if let Some(p) = self.predicate {
            if p(bindings) {
                self.first = Some(bindings.clone());
                self.stopped = true;
            }
        } else {
            self.assignments.push(bindings.clone());
        }
    }

    fn tick(&mut self, depth: usize) -> Result<(), MatchError> {
        if depth > self.limits.max_depth {
            return Err(MatchError::ResourceLimit {
                resource: "depth",
                limit: self.limits.max_depth,
            });
        }
        self.states = self.states.saturating_add(1);
        if self.states > self.limits.max_states {
            return Err(MatchError::ResourceLimit {
                resource: "states",
                limit: self.limits.max_states,
            });
        }
        Ok(())
    }
    fn eq(&self, a: &Expr, b: &Expr) -> bool {
        self.equivalent.map_or(a == b, |f| f(a, b))
    }
}
fn optional(p: &Pattern) -> (&Pattern, Option<&Expr>) {
    match p {
        Pattern::Optional { pattern, default } => (pattern, Some(default)),
        _ => (p, None),
    }
}
fn combine(h: &ExprHead, args: Vec<Expr>) -> Option<Expr> {
    match h {
        ExprHead::Add => Some(Expr::add(args)),
        ExprHead::Mul => Some(Expr::mul(args)),
        ExprHead::Function(n) => Some(Expr::apply(n, args)),
        _ => None,
    }
}
