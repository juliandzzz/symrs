//! Typed schemas and reference resolution for the five UFO declaration tables.

use std::collections::{BTreeMap, BTreeSet};

use num_traits::Zero;
use symrs_core::Expr;

use super::super::{ColorRepresentation as Color, Particle, Spin, Statistics};
use super::expressions::{const_real, integer, real_literal};
use super::syntax::{Class, Declaration, Document, Reference, Scope, Value, formula};
use super::{
    Module, Site, UfoCoupling, UfoImportError, UfoLorentz, UfoParameter, UfoParameterKind,
    UfoParameterNature, UfoParticle, UfoVertex,
};

pub(super) struct Declarations {
    pub(super) parameters: Table<UfoParameter>,
    pub(super) couplings: Table<UfoCoupling>,
    pub(super) lorentz: Table<UfoLorentz>,
    pub(super) particles: ParticleTable,
    pub(super) vertices: Table<UfoVertex>,
}

impl Declarations {
    pub(super) fn decode(
        documents: &BTreeMap<Module, Document<'_>>,
    ) -> Result<Self, UfoImportError> {
        let parameters = decode(documents, Module::Parameters, |row| row.parameter())?;
        let couplings = decode(documents, Module::Couplings, |row| row.coupling())?;
        let lorentz = decode(documents, Module::Lorentz, |row| row.lorentz())?;
        let particles = decode_particles(documents, &parameters.data)?;
        let vertices = decode(documents, Module::Vertices, |row| {
            row.vertex(&particles.metadata, &lorentz.data, &couplings.data)
        })?;
        Ok(Self {
            parameters,
            couplings,
            lorentz,
            particles,
            vertices,
        })
    }
}

pub(super) struct Table<T> {
    pub(super) data: BTreeMap<String, T>,
    sites: BTreeMap<String, Site>,
}

impl<T> Table<T> {
    pub(super) fn iter(&self) -> impl Iterator<Item = (&str, Site, &T)> {
        self.data
            .iter()
            .map(|(binding, entry)| (binding.as_str(), self.sites[binding], entry))
    }
}

pub(super) struct ParticleTable {
    pub(super) metadata: BTreeMap<String, UfoParticle>,
    pub(super) fields: BTreeMap<String, Particle>,
}

fn decode<T: Named>(
    documents: &BTreeMap<Module, Document<'_>>,
    module: Module,
    mut decode_row: impl FnMut(&mut Fields<'_, '_>) -> Result<T, UfoImportError>,
) -> Result<Table<T>, UfoImportError> {
    let mut data = BTreeMap::new();
    let mut sites = BTreeMap::new();
    let mut names = BTreeSet::new();
    if let Some(document) = documents.get(&module) {
        for row in &document.rows {
            let mut fields =
                Fields::from_declaration(row, &document.scope, Class::for_module(module))?;
            let value = decode_row(&mut fields)?;
            fields.finish()?;
            if value.name().is_empty() || !names.insert(value.name().to_owned()) {
                return Err(row.site.error(format!(
                    "duplicate or empty declaration name {:?}",
                    value.name()
                )));
            }
            data.insert(row.binding.into(), value);
            sites.insert(row.binding.into(), row.site);
        }
    }
    Ok(Table { data, sites })
}

fn decode_particles(
    documents: &BTreeMap<Module, Document<'_>>,
    parameters: &BTreeMap<String, UfoParameter>,
) -> Result<ParticleTable, UfoImportError> {
    let document = &documents[&Module::Particles];
    let mut metadata: BTreeMap<String, UfoParticle> = BTreeMap::new();
    let mut fields: BTreeMap<String, Particle> = BTreeMap::new();
    let mut pdgs = BTreeSet::new();
    let mut names = BTreeSet::new();
    for row in &document.rows {
        let (particle, field) = match &row.value {
            Value::Call(
                Reference {
                    qualifier: Some(base),
                    name: "anti",
                },
                arguments,
            ) => {
                if !arguments.is_empty() {
                    return Err(row.site.error("Particle.anti() takes no arguments"));
                }
                let particle = metadata.get(*base).ok_or_else(|| {
                    row.site
                        .error("Particle.anti() requires a preceding local particle binding")
                })?;
                antiparticle(row.site, particle, &fields[*base])?
            }
            _ => {
                let mut schema = Fields::from_declaration(row, &document.scope, Class::Particle)?;
                schema.particle(parameters)?
            }
        };
        if particle.name.is_empty()
            || !names.insert(particle.name.clone())
            || !pdgs.insert(particle.pdg)
        {
            return Err(row
                .site
                .error("duplicate PDG code or duplicate/empty particle name"));
        }
        metadata.insert(row.binding.into(), particle);
        fields.insert(row.binding.into(), field);
    }
    if fields.is_empty() {
        return Err(UfoImportError::Sources(
            "particles.py defines no particles".into(),
        ));
    }
    Ok(ParticleTable { metadata, fields })
}

fn antiparticle(
    site: Site,
    particle: &UfoParticle,
    field: &Particle,
) -> Result<(UfoParticle, Particle), UfoImportError> {
    if particle.name == particle.anti_name {
        return Err(site.error("cannot apply .anti() to a self-conjugate particle"));
    }
    let pdg = particle
        .pdg
        .checked_neg()
        .ok_or_else(|| site.error("antiparticle PDG code overflow"))?;
    let color = if matches!(particle.color, -3 | 3) {
        -particle.color
    } else {
        particle.color
    };
    let anti = UfoParticle {
        name: particle.anti_name.clone(),
        anti_name: particle.name.clone(),
        pdg,
        color,
        charge: particle.charge.as_ref().map(std::ops::Neg::neg),
        texname: particle.antitexname.clone(),
        antitexname: particle.texname.clone(),
        quantum_numbers: particle
            .quantum_numbers
            .iter()
            .map(|(key, value)| (key.clone(), -value))
            .collect(),
        ..particle.clone()
    };
    let rule = Particle {
        name: anti.name.clone(),
        anti_name: anti.anti_name.clone(),
        pdg,
        color: field.color.conjugate(),
        ..field.clone()
    };
    Ok((anti, rule))
}

fn lookup<'a, T>(
    site: Site,
    declarations: &'a BTreeMap<String, T>,
    binding: &str,
) -> Result<&'a T, UfoImportError> {
    declarations
        .get(binding)
        .ok_or_else(|| site.error(format!("unresolved declaration reference {binding:?}")))
}

trait Named {
    fn name(&self) -> &str;
}
impl Named for UfoParameter {
    fn name(&self) -> &str {
        &self.name
    }
}
impl Named for UfoCoupling {
    fn name(&self) -> &str {
        &self.name
    }
}
impl Named for UfoLorentz {
    fn name(&self) -> &str {
        &self.name
    }
}
impl Named for UfoVertex {
    fn name(&self) -> &str {
        &self.name
    }
}

struct Fields<'a, 's> {
    entries: BTreeMap<&'s str, &'a Value<'s>>,
    site: Site,
    scope: &'a Scope<'s>,
}

impl<'a, 's> Fields<'a, 's> {
    fn from_declaration(
        row: &'a Declaration<'s>,
        scope: &'a Scope<'s>,
        class: Class,
    ) -> Result<Self, UfoImportError> {
        let Value::Call(function, arguments) = &row.value else {
            return Err(row.site.error(format!("expected a {class:?} declaration")));
        };
        if scope.constructor(*function) != Some(class) {
            return Err(row.site.error(format!("expected a {class:?} declaration")));
        }
        let mut entries = BTreeMap::new();
        for argument in arguments {
            let key = argument
                .key
                .ok_or_else(|| row.site.error("UFO constructors require keyword arguments"))?;
            if entries.insert(key, &argument.value).is_some() {
                return Err(row.site.error(format!("duplicate keyword {key:?}")));
            }
        }
        Ok(Self {
            entries,
            site: row.site,
            scope,
        })
    }

    fn parameter(&mut self) -> Result<UfoParameter, UfoImportError> {
        let name = self.text("name")?.to_owned();
        let nature = match self.text("nature")? {
            "external" => UfoParameterNature::External,
            "internal" => UfoParameterNature::Internal,
            _ => return Err(self.site.error("unknown parameter nature")),
        };
        let kind = match self.text("type")? {
            "real" => UfoParameterKind::Real,
            "complex" => UfoParameterKind::Complex,
            _ => return Err(self.site.error("unknown parameter type")),
        };
        let value = match self.required("value")? {
            Value::Text(value) => value.clone(),
            value => {
                let number = real_literal(self.site, value)?;
                format!("{}/{}", number.numer(), number.denom())
            }
        };
        let texname = self.optional_text("texname")?;
        let lhablock = self.optional_text("lhablock")?;
        let lhacode = self
            .entries
            .remove("lhacode")
            .map(|value| {
                sequence(self.site, "lhacode", value)?
                    .iter()
                    .map(|code| integer(self.site, "lhacode", code))
                    .collect()
            })
            .transpose()?;
        if lhablock.is_some() != lhacode.is_some() {
            return Err(self
                .site
                .error("lhablock and lhacode must be specified together"));
        }
        Ok(UfoParameter {
            name,
            nature,
            kind,
            value,
            texname,
            lhablock,
            lhacode,
        })
    }

    fn coupling(&mut self) -> Result<UfoCoupling, UfoImportError> {
        let name = self.text("name")?.to_owned();
        let value = self.text("value")?.to_owned();
        let mut order = BTreeMap::new();
        for (key, value) in dictionary(self.site, "order", self.required("order")?)? {
            let key = text(self.site, "order name", key)?;
            let exponent = u32::try_from(integer(self.site, "order exponent", value)?)
                .map_err(|_| self.site.error("order exponent must be nonnegative"))?;
            if key.is_empty() || order.insert(key.to_owned(), exponent).is_some() {
                return Err(self.site.error("duplicate or empty coupling order name"));
            }
        }
        Ok(UfoCoupling { name, value, order })
    }

    fn lorentz(&mut self) -> Result<UfoLorentz, UfoImportError> {
        Ok(UfoLorentz {
            name: self.text("name")?.to_owned(),
            spins: self
                .sequence("spins")?
                .iter()
                .map(|spin| integer(self.site, "spin", spin))
                .collect::<Result<_, _>>()?,
            structure: self.text("structure")?.to_owned(),
        })
    }

    fn particle(
        &mut self,
        parameters: &BTreeMap<String, UfoParameter>,
    ) -> Result<(UfoParticle, Particle), UfoImportError> {
        let name = self.text("name")?.to_owned();
        let anti_name = self.text("antiname")?.to_owned();
        let pdg = self.integer("pdg_code")?;
        let spin = self.integer("spin")?;
        let color = self.integer("color")?;
        let mass_value = self.required("mass")?;
        let (mass, mass_expr) = self.particle_parameter("mass", mass_value, parameters)?;
        let width = self
            .entries
            .remove("width")
            .map(|value| {
                self.particle_parameter("width", value, parameters)
                    .map(|(width, _)| width)
            })
            .transpose()?;
        let charge = self
            .entries
            .remove("charge")
            .map(|value| real_literal(self.site, value))
            .transpose()?;
        let texname = self.optional_text("texname")?;
        let antitexname = self.optional_text("antitexname")?;
        let line = self.optional_text("line")?;
        if self
            .entries
            .remove("propagator")
            .is_some_and(|value| !matches!(value, Value::None))
        {
            return Err(self.site.error("custom propagators are not supported"));
        }
        if self.optional_bool("propagating")? == Some(false) {
            return Err(self
                .site
                .error("non-propagating particles are not supported"));
        }
        let goldstone = self.optional_bool("goldstoneboson")?;
        let goldstone_alias = self.optional_bool("goldstone")?;
        if goldstone.is_some() && goldstone_alias.is_some() {
            return Err(self.site.error("duplicate goldstone/goldstoneboson flag"));
        }
        let mut quantum_numbers = BTreeMap::new();
        for (key, value) in std::mem::take(&mut self.entries) {
            quantum_numbers.insert(
                key.to_owned(),
                real_literal(self.site, value).map_err(|_| {
                    self.site.error(format!(
                        "unknown Particle field {key:?} or nonnumeric quantum number"
                    ))
                })?,
            );
        }
        let (rule_spin, statistics) = match spin {
            -1 => (Spin::Scalar, Statistics::Fermion),
            1 => (Spin::Scalar, Statistics::Boson),
            2 => (Spin::Fermion, Statistics::Fermion),
            3 => (Spin::Vector, Statistics::Boson),
            _ => return Err(self.site.error(format!("unsupported UFO spin {spin}"))),
        };
        let rule_color = match color {
            1 => Color::Singlet,
            3 => Color::Fundamental,
            -3 => Color::AntiFundamental,
            8 => Color::Adjoint,
            _ => {
                return Err(self
                    .site
                    .error(format!("unsupported UFO color representation {color}")));
            }
        };
        let field = Particle::with_standard_propagator(
            name.clone(),
            anti_name.clone(),
            pdg,
            rule_spin,
            statistics,
            rule_color,
            mass_expr,
        );
        Ok((
            UfoParticle {
                name,
                anti_name,
                pdg,
                spin,
                color,
                mass,
                width,
                charge,
                texname,
                antitexname,
                line,
                quantum_numbers,
                goldstone: goldstone.or(goldstone_alias).unwrap_or(false),
            },
            field,
        ))
    }

    fn particle_parameter(
        &self,
        field: &str,
        value: &Value<'_>,
        parameters: &BTreeMap<String, UfoParameter>,
    ) -> Result<(String, Expr), UfoImportError> {
        if matches!(value, Value::Reference(_)) {
            let binding = self.reference(field, value, Module::Parameters)?;
            let parameter = lookup(self.site, parameters, binding)?;
            if parameter.kind != UfoParameterKind::Real {
                return Err(self.site.error(format!("particle {field} must be real")));
            }
            let exact_zero = parameter.nature == UfoParameterNature::Internal
                && const_real(&formula(self.site, &parameter.value)?)
                    .is_some_and(|value| value.is_zero());
            let expr = if exact_zero {
                Expr::integer(0)
            } else {
                Expr::symbol(&parameter.name)
            };
            Ok((binding.into(), expr))
        } else {
            let value = real_literal(self.site, value)?;
            Ok((value.to_string(), Expr::from_normalized_rational(value)))
        }
    }

    fn vertex(
        &mut self,
        particles: &BTreeMap<String, UfoParticle>,
        lorentz: &BTreeMap<String, UfoLorentz>,
        couplings: &BTreeMap<String, UfoCoupling>,
    ) -> Result<UfoVertex, UfoImportError> {
        let site = self.site;
        let name = self.text("name")?.to_owned();
        let mut legs = Vec::new();
        let mut spins = Vec::new();
        for value in self.sequence("particles")? {
            let binding = self.reference("particles", value, Module::Particles)?;
            spins.push(lookup(site, particles, binding)?.spin);
            legs.push(binding.to_owned());
        }
        if legs.len() < 3 {
            return Err(site.error("tree vertices require at least three particle legs"));
        }
        let color = self
            .sequence("color")?
            .iter()
            .map(|value| Ok(text(site, "color", value)?.to_owned()))
            .collect::<Result<Vec<_>, UfoImportError>>()?;
        let mut structures = Vec::new();
        for value in self.sequence("lorentz")? {
            let binding = self.reference("lorentz", value, Module::Lorentz)?;
            if lookup(site, lorentz, binding)?.spins != spins {
                return Err(site.error(format!(
                    "Lorentz spins of {binding:?} do not match particle slots"
                )));
            }
            structures.push(binding.to_owned());
        }
        let mut terms = BTreeMap::new();
        for (key, value) in dictionary(site, "couplings", self.required("couplings")?)? {
            let Value::Tuple(key) = key else {
                return Err(site.error("coupling keys must be (color, Lorentz) tuples"));
            };
            let [c, l] = key.as_slice() else {
                return Err(site.error("coupling keys must have exactly two indices"));
            };
            let c = usize::try_from(integer(site, "color index", c)?)
                .ok()
                .filter(|&i| i < color.len())
                .ok_or_else(|| site.error("coupling color index is out of bounds"))?;
            let l = usize::try_from(integer(site, "Lorentz index", l)?)
                .ok()
                .filter(|&i| i < structures.len())
                .ok_or_else(|| site.error("coupling Lorentz index is out of bounds"))?;
            let binding = self.reference("couplings", value, Module::Couplings)?;
            lookup(site, couplings, binding)?;
            if terms.insert((c, l), binding.to_owned()).is_some() {
                return Err(site.error("duplicate (color, Lorentz) coupling slot"));
            }
        }
        if terms.is_empty() {
            return Err(site.error("vertex must have at least one coupling term"));
        }
        Ok(UfoVertex {
            name,
            particles: legs,
            color,
            lorentz: structures,
            couplings: terms,
        })
    }

    fn required(&mut self, field: &str) -> Result<&'a Value<'s>, UfoImportError> {
        self.entries
            .remove(field)
            .ok_or_else(|| self.site.error(format!("missing field {field:?}")))
    }

    fn text(&mut self, field: &str) -> Result<&'a str, UfoImportError> {
        text(self.site, field, self.required(field)?)
    }

    fn integer(&mut self, field: &str) -> Result<i32, UfoImportError> {
        integer(self.site, field, self.required(field)?)
    }

    fn sequence(&mut self, field: &str) -> Result<&'a [Value<'s>], UfoImportError> {
        sequence(self.site, field, self.required(field)?)
    }

    fn optional_text(&mut self, field: &str) -> Result<Option<String>, UfoImportError> {
        self.entries
            .remove(field)
            .map(|value| text(self.site, field, value).map(str::to_owned))
            .transpose()
    }

    fn optional_bool(&mut self, field: &str) -> Result<Option<bool>, UfoImportError> {
        self.entries
            .remove(field)
            .map(|value| match value {
                Value::Boolean(flag) => Ok(*flag),
                _ => Err(self.site.error(format!("expected a boolean for {field:?}"))),
            })
            .transpose()
    }

    fn reference(
        &self,
        field: &str,
        value: &Value<'s>,
        module: Module,
    ) -> Result<&'s str, UfoImportError> {
        if let Value::Reference(reference) = value
            && let Some(binding) = self.scope.reference(*reference, module)
        {
            return Ok(binding);
        }
        Err(self.site.error(format!(
            "expected a reference to {} in {field:?}",
            module.file()
        )))
    }

    fn finish(self) -> Result<(), UfoImportError> {
        if let Some((key, _)) = self.entries.first_key_value() {
            Err(self.site.error(format!("unknown field {key:?}")))
        } else {
            Ok(())
        }
    }
}

fn text<'a>(site: Site, field: &str, value: &'a Value<'_>) -> Result<&'a str, UfoImportError> {
    match value {
        Value::Text(value) => Ok(value),
        _ => Err(site.error(format!("expected a string for {field:?}"))),
    }
}

fn sequence<'a, 's>(
    site: Site,
    field: &str,
    value: &'a Value<'s>,
) -> Result<&'a [Value<'s>], UfoImportError> {
    match value {
        Value::List(values) | Value::Tuple(values) => Ok(values),
        _ => Err(site.error(format!("expected a list or tuple for {field:?}"))),
    }
}

fn dictionary<'a, 's>(
    site: Site,
    field: &str,
    value: &'a Value<'s>,
) -> Result<&'a [(Value<'s>, Value<'s>)], UfoImportError> {
    match value {
        Value::Dictionary(values) => Ok(values),
        _ => Err(site.error(format!("expected a dictionary for {field:?}"))),
    }
}
