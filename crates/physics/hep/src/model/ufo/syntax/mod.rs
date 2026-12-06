//! Parser for the non-executable UFO syntax subset.

mod lexer;

use std::collections::{BTreeMap, BTreeSet};

use self::lexer::{Lexer, Token, TokenKind};
use super::{Module, Site, UfoImportError, math_function};

pub(super) fn document(module: Module, source: &str) -> Result<Document<'_>, UfoImportError> {
    Parser::new(module, source)?.document(module)
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Reference<'s> {
    pub(super) qualifier: Option<&'s str>,
    pub(super) name: &'s str,
}

pub(super) struct Argument<'s> {
    pub(super) key: Option<&'s str>,
    pub(super) value: Value<'s>,
}

pub(super) enum Value<'s> {
    Number(&'s str),
    Text(String),
    Boolean(bool),
    None,
    Reference(Reference<'s>),
    Call(Reference<'s>, Vec<Argument<'s>>),
    List(Vec<Self>),
    Tuple(Vec<Self>),
    Dictionary(Vec<(Self, Self)>),
    Unary(bool, Box<Self>),
    Binary(Op, Box<Self>, Box<Self>),
}

#[derive(Clone, Copy)]
pub(super) enum Op {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Class {
    Particle,
    Parameter,
    Coupling,
    Lorentz,
    Vertex,
}

impl Class {
    pub(super) fn for_module(module: Module) -> Self {
        match module {
            Module::Particles => Self::Particle,
            Module::Parameters => Self::Parameter,
            Module::Couplings => Self::Coupling,
            Module::Lorentz => Self::Lorentz,
            Module::Vertices => Self::Vertex,
        }
    }

    fn named(name: &str) -> Option<Self> {
        Some(match name {
            "Particle" => Self::Particle,
            "Parameter" => Self::Parameter,
            "Coupling" => Self::Coupling,
            "Lorentz" => Self::Lorentz,
            "Vertex" => Self::Vertex,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy)]
enum ImportModule {
    Data(Module),
    Object,
    Function,
    Math,
    Future,
}

impl ImportModule {
    fn named(site: Site, name: &str) -> Result<Self, UfoImportError> {
        Ok(match name {
            "particles" => Self::Data(Module::Particles),
            "parameters" => Self::Data(Module::Parameters),
            "couplings" => Self::Data(Module::Couplings),
            "lorentz" => Self::Data(Module::Lorentz),
            "vertices" => Self::Data(Module::Vertices),
            "object_library" => Self::Object,
            "function_library" => Self::Function,
            "cmath" | "math" => Self::Math,
            "__future__" => Self::Future,
            _ => return Err(site.error(format!("unsupported import module {name:?}"))),
        })
    }

    fn member<'s>(self, site: Site, name: &'s str) -> Result<Import<'s>, UfoImportError> {
        match self {
            Self::Data(module) => return Ok(Import::Reference(module, name)),
            Self::Object => {
                if let Some(class) = Class::named(name) {
                    return Ok(Import::Constructor(class));
                }
                if matches!(
                    name,
                    "all_particles"
                        | "all_parameters"
                        | "all_couplings"
                        | "all_lorentz"
                        | "all_vertices"
                ) {
                    return Ok(Import::Inert);
                }
            }
            Self::Math if name == "pi" || math_function(name) => return Ok(Import::Inert),
            Self::Function
                if math_function(name) || matches!(name, "complexconjugate" | "re" | "im") =>
            {
                return Ok(Import::Inert);
            }
            Self::Future if matches!(name, "absolute_import" | "division") => {
                return Ok(Import::Inert);
            }
            _ => {}
        }
        Err(site.error(format!("unsupported imported name {name:?}")))
    }
}

#[derive(Clone, Copy)]
enum Import<'s> {
    Module(ImportModule),
    Reference(Module, &'s str),
    Constructor(Class),
    Inert,
}

pub(super) struct Scope<'s> {
    module: Module,
    imports: BTreeMap<&'s str, Import<'s>>,
}

impl<'s> Scope<'s> {
    pub(super) fn constructor(&self, function: Reference<'_>) -> Option<Class> {
        match function.qualifier {
            None => match self.imports.get(function.name) {
                Some(Import::Constructor(class)) => Some(*class),
                None => Class::named(function.name),
                _ => None,
            },
            Some(alias) => match self.imports.get(alias) {
                Some(Import::Module(ImportModule::Object)) => Class::named(function.name),
                _ => None,
            },
        }
    }

    pub(super) fn reference(&self, name: Reference<'s>, target: Module) -> Option<&'s str> {
        match name.qualifier {
            Some(alias) => match self.imports.get(alias) {
                Some(Import::Module(ImportModule::Data(module))) if *module == target => {
                    Some(name.name)
                }
                _ => None,
            },
            None => match self.imports.get(name.name) {
                Some(Import::Reference(module, binding)) if *module == target => Some(binding),
                None if target == self.module => Some(name.name),
                _ => None,
            },
        }
    }
}

pub(super) struct Document<'s> {
    pub(super) scope: Scope<'s>,
    pub(super) rows: Vec<Declaration<'s>>,
}

pub(super) struct Declaration<'s> {
    pub(super) binding: &'s str,
    pub(super) site: Site,
    pub(super) value: Value<'s>,
}

pub(super) fn formula(site: Site, source: &str) -> Result<Value<'_>, UfoImportError> {
    let mut parser = Parser::new(site.module, source)
        .map_err(|error| site.error(format!("formula: {error}")))?;
    parser.nesting = 1;
    let value = parser
        .expression(0, 0)
        .map_err(|error| site.error(format!("formula: {error}")))?;
    if !matches!(parser.peek(), TokenKind::Eof) {
        return Err(site.error("unexpected trailing formula tokens"));
    }
    Ok(value)
}

struct Parser<'s> {
    tokens: Vec<Token<'s>>,
    cursor: usize,
    nesting: usize,
}

impl<'s> Parser<'s> {
    fn new(module: Module, source: &'s str) -> Result<Self, UfoImportError> {
        Ok(Self {
            tokens: Lexer::new(module, source).tokens()?,
            cursor: 0,
            nesting: 0,
        })
    }

    fn document(mut self, module: Module) -> Result<Document<'s>, UfoImportError> {
        let mut document = Document {
            scope: Scope {
                module,
                imports: BTreeMap::new(),
            },
            rows: Vec::new(),
        };
        let mut bound = BTreeSet::new();
        let mut first = true;
        while !matches!(self.peek(), TokenKind::Eof) {
            if matches!(self.peek(), TokenKind::Eol) {
                self.advance();
                continue;
            }
            let site = self.site();
            if site.column != 1 {
                return Err(site.error("unexpected top-level indentation"));
            }
            if first && matches!(self.peek(), TokenKind::Text(_)) {
                self.advance();
            } else if self.keyword("from") {
                self.parse_from_import(site, &mut document.scope, &mut bound)?;
            } else if self.keyword("import") {
                self.import_modules(site, &mut document.scope, &mut bound)?;
            } else {
                let binding = self.identifier()?;
                self.require('=')?;
                let value = self.expression(0, 0)?;
                if !bound.insert(binding) {
                    return Err(site.error(format!("duplicate binding {binding:?}")));
                }
                document.rows.push(Declaration {
                    binding,
                    site,
                    value,
                });
            }
            first = false;
            if !matches!(self.peek(), TokenKind::Eof | TokenKind::Eol) {
                return Err(self.site().error("expected end of declarative statement"));
            }
        }
        Ok(document)
    }

    fn parse_from_import(
        &mut self,
        site: Site,
        scope: &mut Scope<'s>,
        bound: &mut BTreeSet<&'s str>,
    ) -> Result<(), UfoImportError> {
        let relative = self.punctuation('.');
        let parent = if relative && self.keyword("import") {
            None
        } else {
            let parent = ImportModule::named(site, self.identifier()?)?;
            if !self.keyword("import") {
                return Err(self.site().error("expected import"));
            }
            Some(parent)
        };
        let parenthesized = self.punctuation('(');
        let mut entry = |parser: &mut Self| {
            let name = parser.identifier()?;
            let import = match parent {
                Some(parent) => parent.member(site, name)?,
                None => Import::Module(ImportModule::named(site, name)?),
            };
            parser.bind_import(site, scope, bound, name, import)
        };
        if parenthesized {
            let imported = self.delimited(')', |parser| {
                entry(parser)?;
                Ok(())
            })?;
            if imported.is_empty() {
                return Err(site.error("empty import list"));
            }
        } else {
            loop {
                entry(self)?;
                if !self.punctuation(',') {
                    break;
                }
            }
        }
        Ok(())
    }

    fn import_modules(
        &mut self,
        site: Site,
        scope: &mut Scope<'s>,
        bound: &mut BTreeSet<&'s str>,
    ) -> Result<(), UfoImportError> {
        loop {
            let name = self.identifier()?;
            let module = ImportModule::named(site, name)?;
            self.bind_import(site, scope, bound, name, Import::Module(module))?;
            if !self.punctuation(',') {
                return Ok(());
            }
        }
    }

    fn bind_import(
        &mut self,
        site: Site,
        scope: &mut Scope<'s>,
        bound: &mut BTreeSet<&'s str>,
        name: &'s str,
        import: Import<'s>,
    ) -> Result<(), UfoImportError> {
        let alias = if self.keyword("as") {
            self.identifier()?
        } else {
            name
        };
        if !bound.insert(alias) {
            return Err(site.error(format!("duplicate import/binding {alias:?}")));
        }
        scope.imports.insert(alias, import);
        Ok(())
    }

    fn expression(&mut self, minimum: u8, depth: usize) -> Result<Value<'s>, UfoImportError> {
        if depth >= 32 {
            return Err(self.site().error("expression nesting exceeds 32"));
        }
        let mut value = if self.punctuation('+') {
            Value::Unary(false, Box::new(self.expression(5, depth + 1)?))
        } else if self.punctuation('-') {
            Value::Unary(true, Box::new(self.expression(5, depth + 1)?))
        } else {
            self.primary(depth + 1)?
        };
        let mut chain = 0;
        loop {
            let (operation, left, right) = match self.peek() {
                TokenKind::Punctuation('+') => (Op::Add, 1, 2),
                TokenKind::Punctuation('-') => (Op::Sub, 1, 2),
                TokenKind::Punctuation('*') => (Op::Mul, 3, 4),
                TokenKind::Punctuation('/') => (Op::Div, 3, 4),
                TokenKind::Power => (Op::Pow, 7, 7),
                _ => break,
            };
            if left < minimum {
                break;
            }
            chain += 1;
            if chain > 24 {
                return Err(self.site().error("expression operator chain exceeds 24"));
            }
            self.advance();
            let rhs = self.expression(right, depth + 1)?;
            value = Value::Binary(operation, Box::new(value), Box::new(rhs));
        }
        Ok(value)
    }

    fn primary(&mut self, depth: usize) -> Result<Value<'s>, UfoImportError> {
        let site = self.site();
        match self.advance() {
            TokenKind::Number(number) => Ok(Value::Number(number)),
            TokenKind::Text(mut text) => {
                while matches!(self.peek(), TokenKind::Text(_)) {
                    let TokenKind::Text(next) = self.advance() else {
                        unreachable!()
                    };
                    text.push_str(&next);
                }
                Ok(Value::Text(text))
            }
            TokenKind::Identifier("True") => Ok(Value::Boolean(true)),
            TokenKind::Identifier("False") => Ok(Value::Boolean(false)),
            TokenKind::Identifier("None") => Ok(Value::None),
            TokenKind::Identifier(first) if !reserved(first) => {
                let reference = if self.punctuation('.') {
                    Reference {
                        qualifier: Some(first),
                        name: self.identifier()?,
                    }
                } else {
                    Reference {
                        qualifier: None,
                        name: first,
                    }
                };
                if self.punctuation('(') {
                    let mut keyword = false;
                    let arguments = self.delimited(')', |parser| {
                        let argument = parser.expression(0, depth)?;
                        if parser.punctuation('=') {
                            let Value::Reference(Reference {
                                name,
                                qualifier: None,
                            }) = argument
                            else {
                                return Err(parser.site().error("expected keyword argument name"));
                            };
                            keyword = true;
                            Ok(Argument {
                                key: Some(name),
                                value: parser.expression(0, depth)?,
                            })
                        } else {
                            if keyword {
                                return Err(parser
                                    .site()
                                    .error("positional argument after keyword argument"));
                            }
                            Ok(Argument {
                                key: None,
                                value: argument,
                            })
                        }
                    })?;
                    Ok(Value::Call(reference, arguments))
                } else {
                    Ok(Value::Reference(reference))
                }
            }
            TokenKind::Punctuation('[') => Ok(Value::List(
                self.delimited(']', |parser| parser.expression(0, depth))?,
            )),
            TokenKind::Punctuation('{') => {
                Ok(Value::Dictionary(self.delimited('}', |parser| {
                    let key = parser.expression(0, depth)?;
                    parser.require(':')?;
                    Ok((key, parser.expression(0, depth)?))
                })?))
            }
            TokenKind::Punctuation('(') => {
                self.nesting += 1;
                let value = if self.punctuation(')') {
                    Value::Tuple(Vec::new())
                } else {
                    let first = self.expression(0, depth)?;
                    if self.punctuation(',') {
                        let mut values = vec![first];
                        values.extend(self.delimited(')', |parser| parser.expression(0, depth))?);
                        Value::Tuple(values)
                    } else {
                        self.require(')')?;
                        first
                    }
                };
                self.nesting -= 1;
                Ok(value)
            }
            _ => Err(site.error("expected a declarative value")),
        }
    }

    fn delimited<T>(
        &mut self,
        end: char,
        mut read: impl FnMut(&mut Self) -> Result<T, UfoImportError>,
    ) -> Result<Vec<T>, UfoImportError> {
        self.nesting += 1;
        let mut result = Vec::new();
        while !self.punctuation(end) {
            result.push(read(self)?);
            if !self.punctuation(',') {
                self.require(end)?;
                break;
            }
        }
        self.nesting -= 1;
        Ok(result)
    }

    fn identifier(&mut self) -> Result<&'s str, UfoImportError> {
        let site = self.site();
        match self.advance() {
            TokenKind::Identifier(name) if !reserved(name) => Ok(name),
            _ => Err(site.error("expected an identifier")),
        }
    }

    fn keyword(&mut self, keyword: &str) -> bool {
        if matches!(self.peek(), TokenKind::Identifier(name) if *name == keyword) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn punctuation(&mut self, expected: char) -> bool {
        if matches!(self.peek(), TokenKind::Punctuation(actual) if *actual == expected) {
            self.advance();
            true
        } else {
            false
        }
    }

    fn require(&mut self, expected: char) -> Result<(), UfoImportError> {
        if self.punctuation(expected) {
            Ok(())
        } else {
            Err(self.site().error(format!("expected {expected:?}")))
        }
    }

    fn peek(&mut self) -> &TokenKind<'s> {
        self.skip_lines();
        &self.tokens[self.cursor].kind
    }

    fn site(&mut self) -> Site {
        self.skip_lines();
        self.tokens[self.cursor].site
    }

    fn advance(&mut self) -> TokenKind<'s> {
        self.skip_lines();
        let kind = std::mem::replace(&mut self.tokens[self.cursor].kind, TokenKind::Eof);
        if !matches!(kind, TokenKind::Eof) {
            self.cursor += 1;
        }
        kind
    }

    fn skip_lines(&mut self) {
        while self.nesting != 0 && matches!(self.tokens[self.cursor].kind, TokenKind::Eol) {
            self.cursor += 1;
        }
    }
}

fn reserved(name: &str) -> bool {
    matches!(
        name,
        "False"
            | "None"
            | "True"
            | "and"
            | "as"
            | "assert"
            | "async"
            | "await"
            | "break"
            | "class"
            | "continue"
            | "def"
            | "del"
            | "elif"
            | "else"
            | "except"
            | "finally"
            | "for"
            | "from"
            | "global"
            | "if"
            | "import"
            | "in"
            | "is"
            | "lambda"
            | "nonlocal"
            | "not"
            | "or"
            | "pass"
            | "raise"
            | "return"
            | "try"
            | "while"
            | "with"
            | "yield"
    )
}
