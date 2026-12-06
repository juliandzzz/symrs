use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
};

use super::SymbolAttributes;

/// A namespace-aware registry of symbol attributes, aliases, and tags.
///
/// A canonical name is either a plain name (`x`) or a qualified name
/// (`physics::x`). Namespace qualification uses `::` and may nest
/// (`physics::qft::x`). An unqualified name resolves, in order, as:
///
/// 1. an exact canonical name or alias;
/// 2. a canonical name in one of the configured default namespaces;
/// 3. the unique canonical identity among matching entries and aliases.
///
/// Aliases resolve to their terminal canonical name even when that name has no
/// metadata entry; attribute and tag queries then report no metadata. Unknown
/// names resolve to themselves, so attribute-free usage is unchanged.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct SymbolRegistry {
    entries: BTreeMap<String, SymbolEntry>,
    aliases: BTreeMap<String, String>,
    default_namespaces: Vec<String>,
}

impl SymbolRegistry {
    /// Creates an empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the number of canonical symbol entries.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns true when no canonical entries or aliases are registered.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty() && self.aliases.is_empty()
    }

    /// Registers or updates a canonical symbol and its attributes.
    ///
    /// An unqualified name is placed in the first default namespace when one
    /// is configured. Re-registering a name replaces its attributes while
    /// retaining its tags.
    pub fn register(
        &mut self,
        name: impl Into<String>,
        attributes: impl Into<SymbolAttributes>,
    ) -> &mut Self {
        let name = name.into();
        let canonical = self.qualify(&name);
        self.entries.entry(canonical).or_default().attributes = attributes.into();
        self
    }

    /// Adds an alternate name for a canonical symbol.
    ///
    /// An unqualified alias is placed in the canonical symbol's namespace. A
    /// known alias target is resolved immediately, including through existing
    /// alias chains; an unknown target is recorded in the default namespace.
    pub fn alias(
        &mut self,
        alias: impl Into<String>,
        canonical_name: impl Into<String>,
    ) -> &mut Self {
        let alias = alias.into();
        let canonical_name = canonical_name.into();
        let canonical = self.entry_key(&canonical_name);
        let alias = self.qualify_alias(&alias, &canonical);
        if alias != canonical {
            self.aliases.insert(alias, canonical);
        }
        self
    }

    /// Adds one exact tag to a symbol, auto-registering an unknown name.
    pub fn add_tag(&mut self, name: impl Into<String>, tag: impl Into<String>) -> &mut Self {
        self.add_tags(name, [tag])
    }

    /// Adds exact tags to a symbol, auto-registering an unknown name.
    pub fn add_tags<I, S>(&mut self, name: impl Into<String>, tags: I) -> &mut Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        let name = name.into();
        let canonical = self.entry_key(&name);
        let entry = self.entries.entry(canonical).or_default();
        for tag in tags {
            entry.tags.insert(tag.into());
        }
        self
    }

    /// Replaces the ordered list of default namespaces with one namespace.
    ///
    /// An empty namespace clears the list.
    pub fn set_default_namespace(&mut self, namespace: impl Into<String>) -> &mut Self {
        let namespace = namespace.into();
        self.default_namespaces.clear();
        if !namespace.is_empty() {
            self.default_namespaces.push(namespace);
        }
        self
    }

    /// Appends a default namespace when it is not already present.
    pub fn add_default_namespace(&mut self, namespace: impl Into<String>) -> &mut Self {
        let namespace = namespace.into();
        if !namespace.is_empty() && !self.default_namespaces.contains(&namespace) {
            self.default_namespaces.push(namespace);
        }
        self
    }

    /// Clears the ordered default namespace list.
    pub fn clear_default_namespace(&mut self) -> &mut Self {
        self.default_namespaces.clear();
        self
    }

    /// Returns the preferred default namespace.
    pub fn default_namespace(&self) -> Option<&str> {
        self.default_namespaces.first().map(String::as_str)
    }

    /// Returns all default namespaces in resolution order.
    pub fn default_namespaces(&self) -> &[String] {
        &self.default_namespaces
    }

    /// Resolves a possibly unqualified name to its canonical full name.
    ///
    /// Unknown names are returned unchanged as a borrowed string.
    pub fn canonical_name<'a>(&'a self, name: &'a str) -> Cow<'a, str> {
        match self.resolve_name(name) {
            Some(canonical) => Cow::Borrowed(canonical),
            None => Cow::Borrowed(name),
        }
    }

    /// Returns the attributes registered for a possibly unqualified name.
    ///
    /// Unknown names have no attributes.
    pub fn attributes(&self, name: &str) -> SymbolAttributes {
        let canonical = self.canonical_name(name);
        self.entries
            .get(canonical.as_ref())
            .map_or_else(SymbolAttributes::default, |entry| entry.attributes)
    }

    /// Returns true when the resolved symbol carries the exact tag.
    pub fn has_tag(&self, name: &str, tag: &str) -> bool {
        let canonical = self.canonical_name(name);
        self.entries
            .get(canonical.as_ref())
            .is_some_and(|entry| entry.tags.contains(tag))
    }

    fn resolve_name<'a>(&'a self, name: &str) -> Option<&'a str> {
        if let Some(found) = self.exact(name) {
            return Some(found);
        }
        if name.contains("::") {
            return None;
        }
        for namespace in &self.default_namespaces {
            let qualified = format!("{namespace}::{name}");
            if let Some(found) = self.exact(&qualified) {
                return Some(found);
            }
        }

        let mut candidate: Option<&str> = None;
        let mut ambiguous = false;
        for canonical in self.entries.keys() {
            if local_name(canonical) == name {
                note_candidate(canonical, &mut candidate, &mut ambiguous);
            }
        }
        for (alias, target) in &self.aliases {
            if local_name(alias) != name {
                continue;
            }
            let identity = self.exact(target).unwrap_or(target.as_str());
            note_candidate(identity, &mut candidate, &mut ambiguous);
        }
        if ambiguous {
            return None;
        }
        candidate
    }

    fn exact<'a>(&'a self, name: &str) -> Option<&'a str> {
        if let Some((canonical, _)) = self.entries.get_key_value(name) {
            return Some(canonical.as_str());
        }
        let mut current = self.aliases.get(name)?.as_str();
        for _ in 0..self.aliases.len() {
            if let Some((canonical, _)) = self.entries.get_key_value(current) {
                return Some(canonical.as_str());
            }
            match self.aliases.get(current) {
                Some(target) => current = target.as_str(),
                None => return Some(current),
            }
        }
        None
    }

    fn entry_key(&self, name: &str) -> String {
        match self.resolve_name(name) {
            Some(canonical) => canonical.to_owned(),
            None => self.qualify(name),
        }
    }

    fn qualify(&self, name: &str) -> String {
        if name.contains("::") {
            return name.to_owned();
        }
        match self.default_namespaces.first() {
            Some(namespace) => format!("{namespace}::{name}"),
            None => name.to_owned(),
        }
    }

    fn qualify_alias(&self, alias: &str, canonical: &str) -> String {
        if alias.contains("::") {
            return alias.to_owned();
        }
        match canonical.rsplit_once("::") {
            Some((namespace, _)) => format!("{namespace}::{alias}"),
            None => alias.to_owned(),
        }
    }
}

#[derive(Clone, Debug, Default, Eq, PartialEq)]
struct SymbolEntry {
    attributes: SymbolAttributes,
    tags: BTreeSet<String>,
}

fn local_name(name: &str) -> &str {
    name.rsplit("::").next().unwrap_or(name)
}

fn note_candidate<'a>(identity: &'a str, candidate: &mut Option<&'a str>, ambiguous: &mut bool) {
    match *candidate {
        Some(existing) if existing != identity => *ambiguous = true,
        None => *candidate = Some(identity),
        Some(_) => {}
    }
}

#[cfg(test)]
mod tests {
    use super::super::SymbolAttribute;
    use super::*;

    fn registry() -> SymbolRegistry {
        let mut registry = SymbolRegistry::default();
        registry.set_default_namespace("physics");
        registry
    }

    #[test]
    fn default_namespace_qualifies_new_names_and_resolves_both_spellings() {
        let mut registry = registry();
        registry.register("dot", [SymbolAttribute::Symmetric, SymbolAttribute::Linear]);

        assert_eq!(registry.canonical_name("dot"), "physics::dot");
        assert_eq!(registry.canonical_name("physics::dot"), "physics::dot");
        assert!(
            registry
                .attributes("dot")
                .contains_all(SymbolAttributes::from([
                    SymbolAttribute::Symmetric,
                    SymbolAttribute::Linear,
                ]))
        );
        assert_eq!(registry.attributes("unknown"), SymbolAttributes::default());
        assert_eq!(registry.canonical_name("unknown"), "unknown");
    }

    #[test]
    fn aliases_resolve_through_chains_and_live_in_the_canonical_namespace() {
        let mut registry = registry();
        registry
            .register("field_strength", [SymbolAttribute::Symmetric])
            .alias("F", "field_strength");
        assert_eq!(registry.canonical_name("F"), "physics::field_strength");
        assert_eq!(
            registry.canonical_name("physics::F"),
            "physics::field_strength"
        );

        registry.alias("G", "F");
        assert_eq!(registry.canonical_name("G"), "physics::field_strength");
        assert_eq!(
            registry.attributes("G"),
            SymbolAttributes::from(SymbolAttribute::Symmetric)
        );
    }

    #[test]
    fn aliases_resolve_to_metadata_free_terminals_and_forward_chains() {
        let mut registry = SymbolRegistry::default();
        registry.alias("old", "new");
        assert_eq!(registry.canonical_name("old"), "new");
        assert_eq!(registry.attributes("old"), SymbolAttributes::default());
        assert!(!registry.has_tag("old", "tag"));

        registry.register("new", SymbolAttribute::Real);
        assert_eq!(
            registry.attributes("old"),
            SymbolAttributes::from(SymbolAttribute::Real)
        );

        registry.alias("first", "middle").alias("middle", "last");
        assert_eq!(registry.canonical_name("first"), "last");
        registry.register("last", SymbolAttribute::Integer);
        assert_eq!(
            registry.attributes("first"),
            SymbolAttributes::from(SymbolAttribute::Integer)
        );
    }

    #[test]
    fn direct_self_aliases_are_ignored() {
        let mut registry = SymbolRegistry::default();
        registry.alias("x", "x");
        assert!(registry.is_empty());
        assert_eq!(registry.canonical_name("x"), "x");
    }

    #[test]
    fn tags_are_exact_and_auto_register_unknown_names_in_the_default_namespace() {
        let mut registry = registry();
        registry.add_tag("mass", "parameter");
        registry.add_tags("mass", ["real", "positive"]);
        assert!(registry.has_tag("mass", "parameter"));
        assert!(registry.has_tag("physics::mass", "positive"));
        assert!(!registry.has_tag("mass", "other"));
        assert!(!registry.has_tag("unknown", "parameter"));
        assert_eq!(registry.canonical_name("mass"), "physics::mass");
    }

    #[test]
    fn unqualified_names_require_a_unique_suffix_without_a_default_namespace() {
        let mut registry = SymbolRegistry::default();
        registry.register("alpha::x", SymbolAttribute::Real);
        assert_eq!(registry.canonical_name("x"), "alpha::x");
        registry.register("beta::x", SymbolAttribute::Integer);
        assert_eq!(registry.canonical_name("x"), "x");

        registry.add_default_namespace("beta");
        assert_eq!(registry.canonical_name("x"), "beta::x");
        assert_eq!(
            registry.attributes("x"),
            SymbolAttributes::from(SymbolAttribute::Integer)
        );
    }

    #[test]
    fn unqualified_alias_and_entry_suffixes_must_share_canonical_identity() {
        let mut registry = SymbolRegistry::default();
        registry
            .register("ns1::x", SymbolAttribute::Real)
            .register("ns2::y", SymbolAttribute::Integer)
            .alias("ns2::x", "ns2::y");
        assert_eq!(registry.canonical_name("x"), "x");
        assert_eq!(registry.attributes("x"), SymbolAttributes::default());

        registry.set_default_namespace("ns2");
        assert_eq!(registry.canonical_name("x"), "ns2::y");
    }

    #[test]
    fn matching_entry_and_alias_with_the_same_identity_are_not_ambiguous() {
        let mut registry = SymbolRegistry::default();
        registry
            .register("ns1::x", SymbolAttribute::Real)
            .alias("ns2::x", "ns1::x");
        assert_eq!(registry.canonical_name("x"), "ns1::x");
        assert_eq!(
            registry.attributes("x"),
            SymbolAttributes::from(SymbolAttribute::Real)
        );
    }

    #[test]
    fn alias_chains_resolve_to_the_final_canonical_entry() {
        let mut registry = SymbolRegistry::default();
        registry
            .register("ns2::y", SymbolAttribute::Integer)
            .alias("ns2::z", "ns2::y")
            .alias("ns2::x", "ns2::z");
        assert_eq!(registry.canonical_name("ns2::x"), "ns2::y");
        assert_eq!(registry.canonical_name("x"), "ns2::y");
    }

    #[test]
    fn empty_registry_and_unknown_names_keep_existing_meaning() {
        let registry = SymbolRegistry::default();
        assert!(registry.is_empty());
        assert_eq!(registry.len(), 0);
        assert_eq!(registry.canonical_name("x"), "x");
        assert_eq!(registry.attributes("x"), SymbolAttributes::default());
        assert!(!registry.has_tag("x", "tag"));
        assert_eq!(registry.default_namespace(), None);
    }

    #[test]
    fn re_registering_replaces_attributes_and_retains_tags() {
        let mut registry = SymbolRegistry::default();
        registry
            .register("x", SymbolAttribute::Real)
            .add_tag("x", "parameter")
            .register("x", SymbolAttribute::Integer);
        assert_eq!(
            registry.attributes("x"),
            SymbolAttributes::from(SymbolAttribute::Integer)
        );
        assert!(registry.has_tag("x", "parameter"));
    }
}
