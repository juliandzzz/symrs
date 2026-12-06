mod algebraic;
mod basics;
mod binomial;
mod exponential;
mod hyperbolic;
mod inverse;
mod logarithmic;
mod radical;
mod rubi;
mod scalar;
mod shape;
mod special_antideriv;
mod trig;

use crate::CompiledRule;

const CORE_RULES: &[&[CompiledRule]] = &[
    basics::RULES,
    algebraic::RULES,
    binomial::RULES,
    radical::RULES,
    exponential::RULES,
    trig::RULES,
    special_antideriv::RULES,
    hyperbolic::RULES,
    inverse::RULES,
    logarithmic::RULES,
];
const GROUP_COUNT: usize = CORE_RULES.len() + rubi::generated::GROUPS.len() + rubi::CURATED.len();
pub(super) const GROUPS: [&[CompiledRule]; GROUP_COUNT] = {
    let lists = [CORE_RULES, rubi::generated::GROUPS, rubi::CURATED];
    let mut groups = [&[] as &[CompiledRule]; GROUP_COUNT];
    let mut i = 0;
    let mut offset = 0;
    while i < lists.len() {
        let mut j = 0;
        while j < lists[i].len() {
            groups[offset] = lists[i][j];
            offset += 1;
            j += 1;
        }
        i += 1;
    }
    groups
};
