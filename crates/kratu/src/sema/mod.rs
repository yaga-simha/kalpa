//! Semantic analysis, POD layout solver, `fsm` desugaring, and MIR lowering (Phase 1 `kratu-frontend`).

mod check;
pub(crate) use check::{
    ExprRef, expr_children, expr_children_after_lparen, paths_before_lparen, pattern_binding_token,
};

use std::collections::{HashMap, HashSet};

use kalpa_abi::{
    COMP_FLAG_DENSE, COMP_FLAG_ENTITY_EVENT, COMP_FLAG_GLOBAL_EVENT, COMP_FLAG_MESSAGE,
    COMP_FLAG_RESOURCE, COMP_FLAG_SPARSE, FIELD_TYPE_ARRAY,
};

use crate::diagnostic::{Diagnostic, Severity};
use crate::mir::types::{
    HostFnSig, HostSchema, HostTypeSchema, MirComponent, MirConst, MirEvent, MirField, MirModule,
    MirResource, MirState, MirType, align_up, compute_schema_hash,
};
use crate::mir::{lower, passes};
use crate::syntax::{
    ParseOutput, SyntaxKind, SyntaxNode, children_of, first_child, has_token, path_text, span_of,
    tokens_non_trivia,
};

pub(crate) const MAX_ARRAY_LEN: u32 = 65_536;
pub(crate) const MAX_POD_BYTES: u32 = 1_048_576;

/// Analyzes a [`ParseOutput`] against [`HostSchema`] and produces an optimized [`MirModule`].
pub fn analyze(parse: &ParseOutput, schema: &HostSchema) -> Result<MirModule, Vec<Diagnostic>> {
    analyze_with_warnings(parse, schema).map(|(mir, _)| mir)
}

/// Analyzes a [`ParseOutput`] against [`HostSchema`], returning both the [`MirModule`]
/// and any non-fatal compiler warnings (`W0101`–`W0104`).
pub fn analyze_with_warnings(
    parse: &ParseOutput,
    schema: &HostSchema,
) -> Result<(MirModule, Vec<Diagnostic>), Vec<Diagnostic>> {
    let parse_errors: Vec<Diagnostic> = parse
        .diagnostics
        .iter()
        .filter(|d| d.severity == Severity::Error)
        .cloned()
        .collect();
    if !parse_errors.is_empty() {
        return Err(parse_errors);
    }
    let Some(root) = parse.root() else {
        return Err(vec![diag_err(
            "E0405",
            0..0,
            "missing syntax tree root",
            "parse output has no CST root",
            None,
        )]);
    };

    let mut ctx = SemaCtx::new(schema, &parse.source);
    ctx.collect_and_check(&root);

    let errors: Vec<Diagnostic> = ctx
        .diags
        .iter()
        .filter(|d| d.severity == Severity::Error)
        .cloned()
        .collect();
    if !errors.is_empty() {
        return Err(errors);
    }

    let mut mir = lower::lower_module(&root, &ctx);
    passes::run_passes(&mut mir)?;

    let warnings: Vec<Diagnostic> = ctx
        .diags
        .into_iter()
        .filter(|d| d.severity == Severity::Warning)
        .collect();
    Ok((mir, warnings))
}

pub(crate) type SpanKey = (u16, u32, u32);

pub(crate) fn key_of(node: &SyntaxNode) -> SpanKey {
    let r = node.text_range();
    (node.kind() as u16, u32::from(r.start()), u32::from(r.end()))
}

pub(crate) fn token_key(tok: &crate::syntax::SyntaxToken) -> (u32, u32) {
    let r = tok.text_range();
    (u32::from(r.start()), u32::from(r.end()))
}

#[derive(Clone, Debug)]
pub(crate) enum ConstVal {
    Scalar(MirConst),
    OptionSome(MirType, Box<ConstVal>),
    OptionNone(MirType),
    Array(MirType, Vec<ConstVal>),
    Repeat(MirType, Box<ConstVal>, u32),
    Struct {
        ty: MirType,
        bytes: Vec<u8>,
        field_writes: Vec<(u32, ConstVal)>,
    },
}

impl ConstVal {
    pub(crate) fn ty(&self) -> MirType {
        match self {
            Self::Scalar(c) => c.ty(),
            Self::OptionSome(inner, _) | Self::OptionNone(inner) => {
                MirType::Option(Box::new(inner.clone()))
            }
            Self::Array(elem, elems) => MirType::Array(Box::new(elem.clone()), elems.len() as u32),
            Self::Repeat(elem, _, len) => MirType::Array(Box::new(elem.clone()), *len),
            Self::Struct { ty, .. } => ty.clone(),
        }
    }
}

pub(crate) fn checked_pod_option_size(inner: &MirType) -> Option<u32> {
    match inner {
        MirType::Entity => Some(8),
        MirType::Bool | MirType::Enum { .. } => Some(1),
        _ => {
            let (v_size, v_align) = inner.layout();
            let align = u64::from(v_align.max(1));
            let mask = align - 1;
            let val_off = (1u64 + mask) & !mask;
            let end = val_off.checked_add(u64::from(v_size))?;
            let total = end.checked_add(mask)? & !mask;
            u32::try_from(total).ok()
        }
    }
}

pub(crate) fn checked_type_weight(ty: &MirType) -> Option<u64> {
    let mut memo = HashMap::new();
    checked_type_weight_memo(ty, &mut memo)
}

fn checked_type_weight_memo<'a>(
    ty: &'a MirType,
    memo: &mut HashMap<(&'a str, u32, usize), u64>,
) -> Option<u64> {
    let w = match ty {
        MirType::Array(elem, len) => {
            let ew = checked_type_weight_memo(elem, memo)?.max(1);
            ew.checked_mul(u64::from(*len))?
        }
        MirType::Struct {
            name, size, fields, ..
        } => {
            let key = (name.as_str(), *size, fields.len());
            if !name.is_empty()
                && let Some(&cached) = memo.get(&key)
            {
                return Some(cached);
            }
            let mut sum = 0u64;
            for f in fields {
                if !f.is_padding {
                    let fw = checked_type_weight_memo(&f.ty, memo)?.max(1);
                    sum = sum.checked_add(fw)?;
                    if sum > u64::from(MAX_POD_BYTES) {
                        return None;
                    }
                }
            }
            let res = sum.max(u64::from(*size)).max(1);
            if !name.is_empty() && res <= u64::from(MAX_POD_BYTES) {
                memo.insert(key, res);
            }
            res
        }
        MirType::Option(inner) => {
            let iw = checked_type_weight_memo(inner, memo)?;
            let pod_sz = checked_pod_option_size(inner)?;
            iw.max(u64::from(pod_sz)).max(1)
        }
        other => u64::from(other.size()).max(1),
    };
    (w <= u64::from(MAX_POD_BYTES)).then_some(w)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RepeatCountEval {
    Count(u64),
    Overflow,
    Invalid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RepeatCountEvalErr {
    Overflow,
    Invalid,
}

#[derive(Clone, Debug)]
pub(crate) struct TypeDefInfo {
    pub(crate) name: String,
    pub(crate) is_extern: bool,
    pub(crate) is_tag: bool,
    pub(crate) is_relation: bool,
    pub(crate) sparse: bool,
    pub(crate) readonly: bool,
    pub(crate) size: u32,
    pub(crate) align: u32,
    pub(crate) flags: u32,
    pub(crate) schema_hash: u64,
    pub(crate) fields: Vec<MirField>,
    pub(crate) default_bytes: Vec<u8>,
    pub(crate) required_comps: Vec<String>,
    pub(crate) decl_span: core::ops::Range<usize>,
}

#[derive(Clone, Debug)]
pub(crate) struct FnSigInfo {
    pub(crate) params: Vec<(String, MirType)>,
    pub(crate) ret: MirType,
    pub(crate) decl_span: core::ops::Range<usize>,
}

#[derive(Clone, Debug)]
pub(crate) struct EventInfo {
    pub(crate) def: MirEvent,
    pub(crate) decl_span: core::ops::Range<usize>,
}

#[derive(Clone, Debug)]
pub(crate) struct FsmInfo {
    pub(crate) variants: Vec<(String, u8)>,
    pub(crate) default_variant: u32,
    pub(crate) enum_ty: MirType,
}

#[derive(Clone, Debug)]
pub(crate) enum CallTarget {
    MathIntrinsic(crate::mir::IntrinsicKind),
    VecCtor(MirType),
    ExternFn(HostFnSig),
    HelperFn { name: String, ret: MirType },
}

#[derive(Clone, Debug)]
pub(crate) enum MethodTarget {
    Option(crate::mir::OptionMethodKind, MirType),
    InlineStr(crate::mir::InlineStrMethodKind, u32),
    Input(u32, crate::mir::InputMethodKind, u32),
    GlobalTransform(crate::mir::GlobalTransformMethodKind),
}

pub(crate) struct SemaCtx<'a> {
    pub(crate) schema: &'a HostSchema,
    pub(crate) source: &'a str,
    pub(crate) diags: Vec<Diagnostic>,
    pub(crate) module_name: String,
    pub(crate) imports: Vec<String>,
    pub(crate) top_names: HashMap<String, core::ops::Range<usize>>,
    pub(crate) components: HashMap<String, TypeDefInfo>,
    pub(crate) comp_order: Vec<String>,
    pub(crate) resources: HashMap<String, TypeDefInfo>,
    pub(crate) res_order: Vec<String>,
    pub(crate) structs: HashMap<String, MirType>,
    pub(crate) struct_defaults: HashMap<String, Vec<u8>>,
    pub(crate) enums: HashMap<String, MirType>,
    pub(crate) states: HashMap<String, MirState>,
    pub(crate) state_order: Vec<String>,
    pub(crate) relations: Vec<String>,
    pub(crate) events: HashMap<String, EventInfo>,
    pub(crate) event_order: Vec<String>,
    pub(crate) messages: HashMap<String, TypeDefInfo>,
    pub(crate) msg_order: Vec<String>,
    pub(crate) consts: HashMap<String, (MirType, MirConst, core::ops::Range<usize>)>,
    pub(crate) const_vals: HashMap<String, (MirType, ConstVal, core::ops::Range<usize>)>,
    pub(crate) helper_fns: HashMap<String, FnSigInfo>,
    pub(crate) extern_fns: HashMap<String, HostFnSig>,
    pub(crate) extern_systems: HashSet<String>,
    pub(crate) extern_sets: HashSet<String>,
    pub(crate) local_systems: HashMap<String, core::ops::Range<usize>>,
    pub(crate) fsms: HashMap<String, FsmInfo>,
    pub(crate) used_items: HashSet<String>,
    pub(crate) scheduled_systems: HashSet<String>,
    pub(crate) schedule_sets: HashSet<String>,
    // Side-tables keyed by CST node SpanKey / token range for zero-recomputation lowering
    pub(crate) expr_types: HashMap<SpanKey, MirType>,
    pub(crate) token_types: HashMap<(u32, u32), MirType>,
    pub(crate) expr_consts: HashMap<SpanKey, MirConst>,
    pub(crate) call_targets: HashMap<SpanKey, CallTarget>,
    pub(crate) method_targets: HashMap<SpanKey, MethodTarget>,
    pub(crate) query_opt_aliases: HashMap<SpanKey, String>,
    pub(crate) res_access_indices: HashMap<SpanKey, u32>,
    pub(crate) swizzle_lvalues: HashSet<SpanKey>,
}

impl<'a> SemaCtx<'a> {
    fn new(schema: &'a HostSchema, source: &'a str) -> Self {
        let mut ctx = Self {
            schema,
            source,
            diags: Vec::new(),
            module_name: String::new(),
            imports: Vec::new(),
            top_names: HashMap::new(),
            components: HashMap::new(),
            comp_order: Vec::new(),
            resources: HashMap::new(),
            res_order: Vec::new(),
            structs: HashMap::new(),
            struct_defaults: HashMap::new(),
            enums: HashMap::new(),
            states: HashMap::new(),
            state_order: Vec::new(),
            relations: Vec::new(),
            events: HashMap::new(),
            event_order: Vec::new(),
            messages: HashMap::new(),
            msg_order: Vec::new(),
            consts: HashMap::new(),
            const_vals: HashMap::new(),
            helper_fns: HashMap::new(),
            extern_fns: HashMap::new(),
            extern_systems: HashSet::new(),
            extern_sets: HashSet::new(),
            local_systems: HashMap::new(),
            fsms: HashMap::new(),
            used_items: HashSet::new(),
            scheduled_systems: HashSet::new(),
            schedule_sets: HashSet::new(),
            expr_types: HashMap::new(),
            token_types: HashMap::new(),
            expr_consts: HashMap::new(),
            call_targets: HashMap::new(),
            method_targets: HashMap::new(),
            query_opt_aliases: HashMap::new(),
            res_access_indices: HashMap::new(),
            swizzle_lvalues: HashSet::new(),
        };
        // Built-in ChildOf relation (even if omitted from minimal test HostSchema).
        // `is_relation` stays `false` in MIR so ChildOf resolves via RESOLVE_KIND_COMP (`types.rs:981`).
        let child_of = schema
            .components
            .iter()
            .find(|c| c.name == "ChildOf")
            .cloned()
            .unwrap_or_else(|| HostTypeSchema {
                name: "ChildOf".into(),
                schema_hash: 0,
                size: 8,
                align: 8,
                readonly: true,
                fields: vec![crate::mir::HostFieldSchema {
                    name: "parent".into(),
                    ty: MirType::Entity,
                    offset: 0,
                    size: 8,
                    align: 8,
                    readonly: true,
                }],
                default_bytes: vec![0; 8],
            });
        ctx.insert_host_type(&child_of, false, false, false, false, 0..0, false);
        ctx
    }

    fn collect_and_check(&mut self, root: &SyntaxNode) {
        if self.source.lines().count() > 300 {
            self.diags.push(Diagnostic {
                code: "W0101",
                severity: Severity::Warning,
                span: 0..self.source.len().min(1),
                message: "script exceeds the 300-line Kratu complexity ceiling".into(),
                label: format!(
                    "file has {} lines (budget <= 300)",
                    self.source.lines().count()
                ),
                secondary: None,
                help: Some(
                    "split into focused modules via `use` or graduate hot logic to native Rust"
                        .into(),
                ),
            });
        }

        if let Some(mod_path) = first_child(root, SyntaxKind::Path) {
            self.module_name = path_text(&mod_path);
        }

        // Pass 1: Collect imports, externs, tags, relations, enums, states, substates, fsms, system/fn names
        self.collect_pass_1(root);
        // Pass 2: Resolve structs, components, resources, events, messages, require(), consts, fn signatures
        self.collect_pass_2(root);
        // Pass 3: Fn recursion cycle detection (E0206)
        self.check_fn_recursion(root);
        // Pass 4: Check fn, sys, on, fsm, schedule bodies
        check::check_bodies(self, root);
        // Pass 5: Emit W0102 for unused declarations
        self.emit_unused_warnings();
    }

    fn register_top_name(&mut self, name: &str, span: core::ops::Range<usize>) -> bool {
        if let Some(prev) = self.top_names.get(name) {
            self.diags.push(Diagnostic {
                code: "E0303",
                severity: Severity::Error,
                span,
                message: format!("duplicate declaration `{name}` in module"),
                label: "redeclared here".into(),
                secondary: Some((prev.clone(), "first declared here".into())),
                help: Some("rename the duplicate declaration".into()),
            });
            false
        } else {
            self.top_names.insert(name.to_owned(), span);
            true
        }
    }

    fn collect_pass_1(&mut self, root: &SyntaxNode) {
        for child in root.children() {
            match child.kind() {
                SyntaxKind::UseDecl => {
                    if let Some(p) = first_child(&child, SyntaxKind::Path) {
                        let txt = path_text(&p);
                        if txt == self.module_name {
                            self.diags.push(diag_err(
                                "E0301",
                                span_of(&p),
                                format!("module `{txt}` cannot import itself"),
                                "self-import",
                                None,
                            ));
                        } else if !self.imports.contains(&txt) {
                            self.imports.push(txt);
                        }
                    }
                }
                SyntaxKind::ExternDecl => self.collect_extern(&child),
                SyntaxKind::TagDecl => {
                    for tok in tokens_non_trivia(&child) {
                        if tok.kind() == SyntaxKind::Ident {
                            let name = tok.text().to_owned();
                            let sp = usize::from(tok.text_range().start())
                                ..usize::from(tok.text_range().end());
                            if self.register_top_name(&name, sp.clone()) {
                                let info = TypeDefInfo {
                                    name: name.clone(),
                                    is_extern: false,
                                    is_tag: true,
                                    is_relation: false,
                                    sparse: false,
                                    readonly: false,
                                    size: 0,
                                    align: 1,
                                    flags: COMP_FLAG_DENSE,
                                    schema_hash: compute_schema_hash(&name, 0, 1, 0, &[]),
                                    fields: Vec::new(),
                                    default_bytes: Vec::new(),
                                    required_comps: Vec::new(),
                                    decl_span: sp,
                                };
                                self.components.insert(name.clone(), info);
                                self.comp_order.push(name);
                            }
                        }
                    }
                }
                SyntaxKind::RelDecl => {
                    if let Some(tok) = tokens_non_trivia(&child)
                        .into_iter()
                        .find(|t| t.kind() == SyntaxKind::Ident)
                    {
                        let name = tok.text().to_owned();
                        let sp = usize::from(tok.text_range().start())
                            ..usize::from(tok.text_range().end());
                        if self.register_top_name(&name, sp.clone()) {
                            let field = MirField {
                                name: "target".into(),
                                ty: MirType::Entity,
                                offset: 0,
                                size: 8,
                                align: 8,
                                type_hash: MirType::Entity.type_hash(),
                                type_tag: MirType::Entity.abi_field_tag().unwrap_or(16),
                                is_padding: false,
                            };
                            let hash = compute_schema_hash(
                                &name,
                                8,
                                8,
                                kalpa_abi::COMP_FLAG_RELATION,
                                std::slice::from_ref(&field),
                            );
                            let info = TypeDefInfo {
                                name: name.clone(),
                                is_extern: false,
                                is_tag: false,
                                is_relation: true,
                                sparse: false,
                                readonly: true,
                                size: 8,
                                align: 8,
                                flags: kalpa_abi::COMP_FLAG_RELATION,
                                schema_hash: hash,
                                fields: vec![field],
                                default_bytes: vec![0; 8],
                                required_comps: Vec::new(),
                                decl_span: sp,
                            };
                            self.components.insert(name.clone(), info);
                            self.relations.push(name);
                        }
                    }
                }
                SyntaxKind::EnumDecl => self.collect_enum(&child),
                SyntaxKind::StateDecl => self.collect_state(&child, false),
                SyntaxKind::SubStateDecl => self.collect_state(&child, true),
                SyntaxKind::FsmDecl => self.collect_fsm_header(&child),
                SyntaxKind::SysDecl => {
                    if let Some(tok) = tokens_non_trivia(&child)
                        .into_iter()
                        .find(|t| t.kind() == SyntaxKind::Ident)
                    {
                        let name = tok.text().to_owned();
                        let sp = usize::from(tok.text_range().start())
                            ..usize::from(tok.text_range().end());
                        if self.register_top_name(&name, sp.clone()) {
                            self.local_systems.insert(name, sp);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn collect_extern(&mut self, node: &SyntaxNode) {
        let toks = tokens_non_trivia(node);
        let Some(second) = toks.get(1) else {
            return;
        };
        if second.kind() == SyntaxKind::KwFn {
            let Some(p) = first_child(node, SyntaxKind::Path) else {
                return;
            };
            let path = path_text(&p);
            let mut params = Vec::new();
            if let Some(pl) = first_child(node, SyntaxKind::ParamList) {
                for param in children_of(&pl, SyntaxKind::Param) {
                    if let Some(ty_n) = first_child(&param, SyntaxKind::Type) {
                        params.push(self.resolve_type_node(&ty_n, false));
                    }
                }
            }
            let ret = first_child(node, SyntaxKind::Type)
                .map_or(MirType::Unit, |t| self.resolve_type_node(&t, false));
            if let Some(sig) = self.schema.extern_fns.iter().find(|f| f.path == path) {
                if sig.params != params || sig.ret != ret {
                    self.diags.push(diag_err(
                        "E0401",
                        span_of(&p),
                        format!("`extern fn {path}` signature does not match `HostSchema`"),
                        "signature mismatch with host function",
                        Some("align parameter and return types with the registered `HostFnSig`"),
                    ));
                } else if self.register_top_name(&path, span_of(&p)) {
                    self.extern_fns.insert(path, sig.clone());
                }
            } else {
                self.diags.push(diag_err(
                    "E0101",
                    span_of(&p),
                    format!("unknown `extern fn {path}`"),
                    "not found in `HostSchema::extern_fns`",
                    None,
                ));
            }
            return;
        }

        let is_entity_ev = second.text() == "entity";
        let kind_kw = if is_entity_ev {
            toks.get(2).map_or("", |t| t.text())
        } else {
            second.text()
        };
        for p in children_of(node, SyntaxKind::Path) {
            let name = path_text(&p);
            let sp = span_of(&p);
            match kind_kw {
                "component" => {
                    if let Some(ht) = self.schema.components.iter().find(|c| c.name == name) {
                        let ht = ht.clone();
                        if name == "ChildOf" || self.register_top_name(&name, sp.clone()) {
                            self.insert_host_type(
                                &ht,
                                false,
                                false,
                                false,
                                false,
                                sp,
                                name != "ChildOf",
                            );
                        }
                    } else {
                        self.diags.push(diag_err(
                            "E0101",
                            sp,
                            format!("unknown `extern component {name}`"),
                            "not found in `HostSchema::components`",
                            None,
                        ));
                    }
                }
                "resource" => {
                    if let Some(ht) = self.schema.resources.iter().find(|c| c.name == name) {
                        let ht = ht.clone();
                        if self.register_top_name(&name, sp.clone()) {
                            self.insert_host_type(&ht, false, true, false, false, sp, true);
                        }
                    } else {
                        self.diags.push(diag_err(
                            "E0101",
                            sp,
                            format!("unknown `extern resource {name}`"),
                            "not found in `HostSchema::resources`",
                            None,
                        ));
                    }
                }
                "event" => {
                    if let Some(ht) = self.schema.events.iter().find(|c| c.name == name) {
                        let ht = ht.clone();
                        if self.register_top_name(&name, sp.clone()) {
                            self.insert_host_type(&ht, false, false, true, is_entity_ev, sp, true);
                        }
                    } else {
                        self.diags.push(diag_err(
                            "E0101",
                            sp,
                            format!("unknown `extern event {name}`"),
                            "not found in `HostSchema::events`",
                            None,
                        ));
                    }
                }
                "message" => {
                    if let Some(ht) = self.schema.messages.iter().find(|c| c.name == name) {
                        let ht = ht.clone();
                        if self.register_top_name(&name, sp.clone()) {
                            self.insert_host_type(&ht, false, false, false, true, sp, true);
                        }
                    } else {
                        self.diags.push(diag_err(
                            "E0101",
                            sp,
                            format!("unknown `extern message {name}`"),
                            "not found in `HostSchema::messages`",
                            None,
                        ));
                    }
                }
                "sys" => {
                    if self.schema.extern_systems.contains(&name) {
                        if self.register_top_name(&name, sp) {
                            self.extern_systems.insert(name);
                        }
                    } else {
                        self.diags.push(diag_err(
                            "E0101",
                            sp,
                            format!("unknown `extern sys {name}`"),
                            "not found in `HostSchema::extern_systems`",
                            None,
                        ));
                    }
                }
                "set" => {
                    if self.schema.extern_sets.contains(&name) {
                        if self.register_top_name(&name, sp) {
                            self.extern_sets.insert(name);
                        }
                    } else {
                        self.diags.push(diag_err(
                            "E0101",
                            sp,
                            format!("unknown `extern set {name}`"),
                            "not found in `HostSchema::extern_sets`",
                            None,
                        ));
                    }
                }
                _ => {}
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn insert_host_type(
        &mut self,
        ht: &HostTypeSchema,
        is_rel: bool,
        is_res: bool,
        is_event: bool,
        is_entity_or_msg: bool,
        sp: core::ops::Range<usize>,
        record_order: bool,
    ) {
        let fields: Vec<MirField> = ht
            .fields
            .iter()
            .map(|f| MirField {
                name: f.name.clone(),
                ty: f.ty.clone(),
                offset: f.offset,
                size: f.size,
                align: f.align,
                type_hash: f.ty.type_hash(),
                type_tag: f.ty.abi_field_tag().unwrap_or(0),
                is_padding: false,
            })
            .collect();
        let default_bytes = if ht.default_bytes.len() == ht.size as usize {
            ht.default_bytes.clone()
        } else {
            vec![0; ht.size as usize]
        };

        if is_res {
            let info = TypeDefInfo {
                name: ht.name.clone(),
                is_extern: true,
                is_tag: false,
                is_relation: false,
                sparse: false,
                readonly: ht.readonly,
                size: ht.size,
                align: ht.align,
                flags: COMP_FLAG_RESOURCE,
                schema_hash: ht.schema_hash,
                fields,
                default_bytes,
                required_comps: Vec::new(),
                decl_span: sp,
            };
            self.resources.insert(ht.name.clone(), info);
            if record_order {
                self.res_order.push(ht.name.clone());
            }
        } else if is_event {
            let info = EventInfo {
                def: MirEvent {
                    name: ht.name.clone(),
                    is_extern: true,
                    is_entity_event: is_entity_or_msg,
                    size: ht.size,
                    align: ht.align,
                    schema_hash: ht.schema_hash,
                    fields,
                    default_bytes,
                },
                decl_span: sp,
            };
            self.events.insert(ht.name.clone(), info);
            if record_order {
                self.event_order.push(ht.name.clone());
            }
        } else if is_entity_or_msg {
            let info = TypeDefInfo {
                name: ht.name.clone(),
                is_extern: true,
                is_tag: false,
                is_relation: false,
                sparse: false,
                readonly: ht.readonly,
                size: ht.size,
                align: ht.align,
                flags: COMP_FLAG_MESSAGE,
                schema_hash: ht.schema_hash,
                fields,
                default_bytes,
                required_comps: Vec::new(),
                decl_span: sp,
            };
            self.messages.insert(ht.name.clone(), info);
            if record_order {
                self.msg_order.push(ht.name.clone());
            }
        } else {
            let info = TypeDefInfo {
                name: ht.name.clone(),
                is_extern: true,
                is_tag: false,
                is_relation: is_rel,
                sparse: false,
                readonly: ht.readonly || is_rel || ht.name == "ChildOf",
                size: ht.size,
                align: ht.align,
                flags: if is_rel {
                    kalpa_abi::COMP_FLAG_RELATION
                } else {
                    COMP_FLAG_DENSE
                },
                schema_hash: ht.schema_hash,
                fields,
                default_bytes,
                required_comps: Vec::new(),
                decl_span: sp,
            };
            self.components.insert(ht.name.clone(), info);
            if record_order {
                self.comp_order.push(ht.name.clone());
            }
        }
    }

    fn collect_enum(&mut self, node: &SyntaxNode) {
        let Some(name_tok) = tokens_non_trivia(node)
            .into_iter()
            .find(|t| t.kind() == SyntaxKind::Ident)
        else {
            return;
        };
        let name = name_tok.text().to_owned();
        let sp =
            usize::from(name_tok.text_range().start())..usize::from(name_tok.text_range().end());
        if !self.register_top_name(&name, sp) {
            return;
        }
        let mut variants = Vec::new();
        let mut seen_disc = HashSet::new();
        let mut seen_names = HashSet::new();
        let mut next_disc: u16 = 0;

        for v in children_of(node, SyntaxKind::EnumVariant) {
            let vtoks = tokens_non_trivia(&v);
            let Some(vname_tok) = vtoks.iter().find(|t| t.kind() == SyntaxKind::Ident) else {
                continue;
            };
            let vname = vname_tok.text().to_owned();
            if !seen_names.insert(vname.clone()) {
                self.diags.push(diag_err(
                    "E0303",
                    span_of(&v),
                    format!("duplicate enum variant `{name}::{vname}`"),
                    "duplicate variant",
                    None,
                ));
            }
            let disc = if let Some(int_tok) = vtoks.iter().find(|t| t.kind() == SyntaxKind::IntLit)
            {
                match parse_int_u64(int_tok.text()) {
                    Some((val, _)) if val <= 255 => {
                        next_disc = (val as u16) + 1;
                        val as u8
                    }
                    _ => {
                        self.diags.push(diag_err(
                            "E0105",
                            span_of(&v),
                            format!(
                                "enum discriminant out of `u8` range `0..=255` on `{name}::{vname}`"
                            ),
                            "discriminant must be in `0..=255`",
                            None,
                        ));
                        0
                    }
                }
            } else if next_disc > 255 {
                self.diags.push(diag_err(
                    "E0105",
                    span_of(&v),
                    format!("enum `{name}` exceeds 256 `#[repr(u8)]` variants"),
                    "too many variants",
                    None,
                ));
                255
            } else {
                let d = next_disc as u8;
                next_disc += 1;
                d
            };
            if !seen_disc.insert(disc) {
                self.diags.push(diag_err(
                    "E0105",
                    span_of(&v),
                    format!("duplicate discriminant `{disc}` in enum `{name}`"),
                    "duplicate discriminant",
                    None,
                ));
            }
            variants.push((vname, disc));
        }

        self.enums
            .insert(name.clone(), MirType::Enum { name, variants });
    }

    fn collect_state(&mut self, node: &SyntaxNode, is_sub: bool) {
        let Some(name_tok) = tokens_non_trivia(node)
            .into_iter()
            .find(|t| t.kind() == SyntaxKind::Ident)
        else {
            return;
        };
        let name = name_tok.text().to_owned();
        let sp =
            usize::from(name_tok.text_range().start())..usize::from(name_tok.text_range().end());
        if !self.register_top_name(&name, sp) {
            return;
        }
        let parent = if is_sub {
            if let Some(p) = first_child(node, SyntaxKind::Path) {
                let txt = path_text(&p);
                let mut parts = txt.split("::");
                match (parts.next(), parts.next(), parts.next()) {
                    (Some(ps), Some(pv), None) => {
                        if let Some(st) = self.states.get(ps) {
                            if let Some(idx) = st.variants.iter().position(|v| v == pv) {
                                self.used_items.insert(ps.to_owned());
                                Some((ps.to_owned(), idx as u32))
                            } else {
                                self.diags.push(diag_err(
                                    "E0107",
                                    span_of(&p),
                                    format!("unknown variant `{pv}` in state `{ps}`"),
                                    "unknown parent state variant",
                                    None,
                                ));
                                None
                            }
                        } else {
                            self.diags.push(diag_err(
                                "E0107",
                                span_of(&p),
                                format!("unknown parent state `{ps}` in `substate`"),
                                "parent state not declared",
                                None,
                            ));
                            None
                        }
                    }
                    _ => {
                        self.diags.push(diag_err(
                            "E0107",
                            span_of(&p),
                            "substate parent must be `State::Variant`",
                            "expected `State::Variant`",
                            None,
                        ));
                        None
                    }
                }
            } else {
                None
            }
        } else {
            None
        };

        let (variants, default_variant) = self.collect_state_variants(node, &name);
        self.states.insert(
            name.clone(),
            MirState {
                name: name.clone(),
                parent,
                variants,
                default_variant,
            },
        );
        self.state_order.push(name);
    }

    fn collect_state_variants(&mut self, node: &SyntaxNode, owner: &str) -> (Vec<String>, u32) {
        let mut variants = Vec::new();
        let mut default_idx: Option<u32> = None;
        for (idx, v) in children_of(node, SyntaxKind::StateVariant)
            .into_iter()
            .enumerate()
        {
            if let Some(tok) = tokens_non_trivia(&v)
                .into_iter()
                .find(|t| t.kind() == SyntaxKind::Ident)
            {
                variants.push(tok.text().to_owned());
            }
            for attr in children_of(&v, SyntaxKind::Attr) {
                if attr_name(&attr) == "default" {
                    if default_idx.is_some() {
                        self.diags.push(diag_err(
                            "E0109",
                            span_of(&attr),
                            format!("multiple `@default` variants in `{owner}`"),
                            "at most one `@default` is allowed",
                            None,
                        ));
                    } else {
                        default_idx = Some(idx as u32);
                    }
                }
            }
        }
        (variants, default_idx.unwrap_or(0))
    }

    fn collect_fsm_header(&mut self, node: &SyntaxNode) {
        let Some(name_tok) = tokens_non_trivia(node)
            .into_iter()
            .find(|t| t.kind() == SyntaxKind::Ident)
        else {
            return;
        };
        let name = name_tok.text().to_owned();
        let sp =
            usize::from(name_tok.text_range().start())..usize::from(name_tok.text_range().end());
        if !self.register_top_name(&name, sp.clone()) {
            return;
        }
        let (var_names, default_variant) = self.collect_state_variants(node, &name);
        let variants: Vec<(String, u8)> = var_names
            .iter()
            .enumerate()
            .map(|(i, n)| (n.clone(), i as u8))
            .collect();
        let enum_ty = MirType::Enum {
            name: name.clone(),
            variants: variants.clone(),
        };
        let field = MirField {
            name: "state".into(),
            ty: enum_ty.clone(),
            offset: 0,
            size: 1,
            align: 1,
            type_hash: enum_ty.type_hash(),
            type_tag: enum_ty.abi_field_tag().unwrap_or(20),
            is_padding: false,
        };
        let hash = compute_schema_hash(&name, 1, 1, 0, std::slice::from_ref(&field));
        let reqs = self.collect_require_names(node);
        let info = TypeDefInfo {
            name: name.clone(),
            is_extern: false,
            is_tag: false,
            is_relation: false,
            sparse: false,
            readonly: false,
            size: 1,
            align: 1,
            flags: COMP_FLAG_DENSE,
            schema_hash: hash,
            fields: vec![field],
            default_bytes: vec![default_variant as u8],
            required_comps: reqs,
            decl_span: sp,
        };
        self.components.insert(name.clone(), info);
        self.comp_order.push(name.clone());
        self.enums.insert(name.clone(), enum_ty.clone());
        self.fsms.insert(
            name.clone(),
            FsmInfo {
                variants,
                default_variant,
                enum_ty,
            },
        );
    }

    fn collect_require_names(&mut self, node: &SyntaxNode) -> Vec<String> {
        let mut reqs = Vec::new();
        if let Some(rc) = first_child(node, SyntaxKind::RequireClause) {
            for p in children_of(&rc, SyntaxKind::Path) {
                reqs.push(path_text(&p));
            }
        }
        reqs
    }

    fn collect_pass_2(&mut self, root: &SyntaxNode) {
        let struct_nodes = children_of(root, SyntaxKind::StructDecl);
        let struct_names: HashSet<String> = struct_nodes
            .iter()
            .filter_map(|s| {
                tokens_non_trivia(s)
                    .into_iter()
                    .find(|t| t.kind() == SyntaxKind::Ident)
                    .map(|t| t.text().to_owned())
            })
            .collect();

        // Collect non-struct `const` declarations BEFORE structs/components so `[T; N]` works!
        let const_nodes = children_of(root, SyntaxKind::ConstDecl);
        let mut deferred_consts = Vec::new();
        for c in &const_nodes {
            let uses_struct = first_child(c, SyntaxKind::Type)
                .is_some_and(|t| type_mentions_any(&t, &struct_names));
            if uses_struct {
                deferred_consts.push(c);
            } else {
                self.collect_const(c);
            }
        }

        for s in &struct_nodes {
            self.collect_struct(s);
        }
        // Resolve remaining struct-typed `const` declarations after structs are known.
        for c in deferred_consts {
            self.collect_const(c);
        }

        for c in children_of(root, SyntaxKind::CompDecl) {
            self.collect_pod_decl(&c, PodDeclKind::Component);
        }
        for r in children_of(root, SyntaxKind::ResDecl) {
            self.collect_pod_decl(&r, PodDeclKind::Resource);
        }
        for e in children_of(root, SyntaxKind::EventDecl) {
            self.collect_pod_decl(&e, PodDeclKind::Event);
        }
        for m in children_of(root, SyntaxKind::MsgDecl) {
            self.collect_pod_decl(&m, PodDeclKind::Message);
        }
        // Validate require(...) targets on components & fsms
        for c in children_of(root, SyntaxKind::CompDecl) {
            self.validate_require_targets(&c);
        }
        for f in children_of(root, SyntaxKind::FsmDecl) {
            self.validate_require_targets(&f);
        }
        // Helper fn signatures
        for f in children_of(root, SyntaxKind::FnDecl) {
            self.collect_fn_sig(&f);
        }
    }

    fn validate_require_targets(&mut self, node: &SyntaxNode) {
        if let Some(rc) = first_child(node, SyntaxKind::RequireClause) {
            for p in children_of(&rc, SyntaxKind::Path) {
                let name = path_text(&p);
                if !self.components.contains_key(&name) {
                    self.diags.push(diag_err(
                        "E0101",
                        span_of(&p),
                        format!("unknown component `{name}` in `require(...)`"),
                        "undeclared component",
                        None,
                    ));
                } else {
                    self.used_items.insert(name);
                }
            }
        }
    }

    fn collect_struct(&mut self, node: &SyntaxNode) {
        let Some(tok) = tokens_non_trivia(node)
            .into_iter()
            .find(|t| t.kind() == SyntaxKind::Ident)
        else {
            return;
        };
        let name = tok.text().to_owned();
        let sp = usize::from(tok.text_range().start())..usize::from(tok.text_range().end());
        if !self.register_top_name(&name, sp) {
            return;
        }
        let no_pad = has_attr(node, "no_pad");
        let (size, align, fields, default_bytes) = self.solve_field_block(node, no_pad);
        self.struct_defaults.insert(name.clone(), default_bytes);
        self.structs.insert(
            name.clone(),
            MirType::Struct {
                name,
                size,
                align,
                fields,
            },
        );
    }

    fn collect_pod_decl(&mut self, node: &SyntaxNode, kind: PodDeclKind) {
        let toks = tokens_non_trivia(node);
        let name_tok = match kind {
            PodDeclKind::Event if toks.first().is_some_and(|t| t.text() == "entity") => toks.get(2),
            _ => toks.iter().find(|t| t.kind() == SyntaxKind::Ident),
        };
        let Some(tok) = name_tok else { return };
        let name = tok.text().to_owned();
        let sp = usize::from(tok.text_range().start())..usize::from(tok.text_range().end());
        if !self.register_top_name(&name, sp.clone()) {
            return;
        }
        let no_pad = has_attr(node, "no_pad");
        let sparse = has_attr(node, "sparse");
        let (size, align, fields, default_bytes) = self.solve_field_block(node, no_pad);
        match kind {
            PodDeclKind::Component => {
                let flags = if sparse {
                    COMP_FLAG_SPARSE
                } else {
                    COMP_FLAG_DENSE
                };
                if !sparse && size > 64 {
                    self.diags.push(Diagnostic {
                        code: "W0104",
                        severity: Severity::Warning,
                        span: sp.clone(),
                        message: format!(
                            "dense component `{name}` is {size} B (> 64 B cache line)"
                        ),
                        label: "exceeds 64 B dense budget".into(),
                        secondary: None,
                        help: Some(
                            "split cold metadata into a separate component via `require(...)`"
                                .into(),
                        ),
                    });
                }
                let reqs = self.collect_require_names(node);
                let hash = compute_schema_hash(&name, size, align, flags, &fields);
                self.components.insert(
                    name.clone(),
                    TypeDefInfo {
                        name: name.clone(),
                        is_extern: false,
                        is_tag: false,
                        is_relation: false,
                        sparse,
                        readonly: false,
                        size,
                        align,
                        flags,
                        schema_hash: hash,
                        fields,
                        default_bytes,
                        required_comps: reqs,
                        decl_span: sp,
                    },
                );
                self.comp_order.push(name);
            }
            PodDeclKind::Resource => {
                let hash = compute_schema_hash(&name, size, align, COMP_FLAG_RESOURCE, &fields);
                self.resources.insert(
                    name.clone(),
                    TypeDefInfo {
                        name: name.clone(),
                        is_extern: false,
                        is_tag: false,
                        is_relation: false,
                        sparse: false,
                        readonly: false,
                        size,
                        align,
                        flags: COMP_FLAG_RESOURCE,
                        schema_hash: hash,
                        fields,
                        default_bytes,
                        required_comps: Vec::new(),
                        decl_span: sp,
                    },
                );
                self.res_order.push(name);
            }
            PodDeclKind::Event => {
                let is_entity = toks.first().is_some_and(|t| t.text() == "entity");
                let flags = if is_entity {
                    COMP_FLAG_ENTITY_EVENT
                } else {
                    COMP_FLAG_GLOBAL_EVENT
                };
                let hash = compute_schema_hash(&name, size, align, flags, &fields);
                self.events.insert(
                    name.clone(),
                    EventInfo {
                        def: MirEvent {
                            name: name.clone(),
                            is_extern: false,
                            is_entity_event: is_entity,
                            size,
                            align,
                            schema_hash: hash,
                            fields,
                            default_bytes,
                        },
                        decl_span: sp,
                    },
                );
                self.event_order.push(name);
            }
            PodDeclKind::Message => {
                let hash = compute_schema_hash(&name, size, align, COMP_FLAG_MESSAGE, &fields);
                self.messages.insert(
                    name.clone(),
                    TypeDefInfo {
                        name: name.clone(),
                        is_extern: false,
                        is_tag: false,
                        is_relation: false,
                        sparse: false,
                        readonly: false,
                        size,
                        align,
                        flags: COMP_FLAG_MESSAGE,
                        schema_hash: hash,
                        fields,
                        default_bytes,
                        required_comps: Vec::new(),
                        decl_span: sp,
                    },
                );
                self.msg_order.push(name);
            }
        }
    }

    fn solve_field_block(
        &mut self,
        owner: &SyntaxNode,
        no_pad: bool,
    ) -> (u32, u32, Vec<MirField>, Vec<u8>) {
        let Some(fb) = first_child(owner, SyntaxKind::FieldBlock) else {
            return (0, 1, Vec::new(), Vec::new());
        };
        let mut offset = 0u32;
        let mut total_weight = 0u64;
        let mut max_align = 1u32;
        let mut pad_idx = 0u32;
        let mut fields = Vec::new();
        let mut defaults: Vec<(u32, MirType, ConstVal)> = Vec::new();
        let mut seen_fields = HashSet::new();

        for fd in children_of(&fb, SyntaxKind::FieldDecl) {
            let Some(ftok) = tokens_non_trivia(&fd)
                .into_iter()
                .find(|t| t.kind() == SyntaxKind::Ident)
            else {
                continue;
            };
            let fname = ftok.text().to_owned();
            if !seen_fields.insert(fname.clone()) {
                self.diags.push(diag_err(
                    "E0303",
                    span_of(&fd),
                    format!("duplicate field `{fname}`"),
                    "duplicate field name",
                    None,
                ));
            }
            let Some(ty_n) = first_child(&fd, SyntaxKind::Type) else {
                continue;
            };
            let ty = self.resolve_type_node(&ty_n, true);
            if matches!(ty, MirType::Unit | MirType::Usize) {
                self.diags.push(diag_err(
                    "E0103",
                    span_of(&ty_n),
                    format!(
                        "non-POD type `{}` cannot be stored in fields",
                        ty.canonical_name()
                    ),
                    "banned in stored POD",
                    Some("use `u32` or `u64` instead"),
                ));
            }
            let (f_size, f_align) = ty.layout();
            max_align = max_align.max(f_align);
            let aligned = align_up(offset, f_align);
            if aligned > offset {
                let pad_len = aligned - offset;
                if no_pad {
                    self.diags.push(diag_err(
                        "E0104",
                        span_of(&fd),
                        format!(
                            "`@no_pad` forbids {pad_len}-byte alignment padding before `{fname}`"
                        ),
                        "implicit alignment gap",
                        Some("reorder fields largest-alignment-first or drop `@no_pad`"),
                    ));
                }
                let pad_ty = MirType::Array(Box::new(MirType::U8), pad_len);
                fields.push(MirField {
                    name: format!("_kalpa_pad_{pad_idx}"),
                    type_hash: pad_ty.type_hash(),
                    type_tag: FIELD_TYPE_ARRAY,
                    ty: pad_ty,
                    offset,
                    size: pad_len,
                    align: 1,
                    is_padding: true,
                });
                pad_idx += 1;
            }
            offset = aligned;
            let next_offset = offset.checked_add(f_size);
            let next_weight = checked_type_weight(&ty)
                .map(|w| w.max(1))
                .and_then(|w| total_weight.checked_add(w));
            if offset > MAX_POD_BYTES
                || next_offset.is_none_or(|end| end > MAX_POD_BYTES)
                || next_weight.is_none_or(|w| w > u64::from(MAX_POD_BYTES))
            {
                self.diags.push(diag_err(
                    "E0104",
                    span_of(&fb),
                    format!("POD type size exceeds maximum of {MAX_POD_BYTES} bytes"),
                    "POD size exceeds compile-time limit",
                    None,
                ));
                return (0, max_align, Vec::new(), Vec::new());
            }
            total_weight = next_weight.unwrap_or(u64::from(MAX_POD_BYTES));
            let def_val = if has_token(&fd, SyntaxKind::Eq) {
                let prev_diags = self.diags.len();
                let evaluated =
                    if let Some(def_expr) = fd.children().find(|c| is_expr_kind(c.kind())) {
                        self.eval_const_val(&def_expr, &ty)
                    } else if let Some(tok) = after_eq_lit_token(&fd) {
                        self.eval_const_token(&tok, &ty).map(ConstVal::Scalar)
                    } else {
                        None
                    };
                match evaluated {
                    Some(v) => v,
                    None => {
                        if self.diags.len() == prev_diags {
                            self.diags.push(diag_err(
                                "E0102",
                                span_of(&fd),
                                format!(
                                    "cannot evaluate constant default for field `{fname}` of type `{}`",
                                    ty.canonical_name()
                                ),
                                "invalid constant initializer",
                                None,
                            ));
                        }
                        self.default_const_val_for_type(&ty)
                    }
                }
            } else {
                self.default_const_val_for_type(&ty)
            };
            defaults.push((offset, ty.clone(), def_val));
            fields.push(MirField {
                name: fname,
                type_hash: ty.type_hash(),
                type_tag: ty.abi_field_tag().unwrap_or(0),
                ty,
                offset,
                size: f_size,
                align: f_align,
                is_padding: false,
            });
            offset = next_offset.unwrap_or(MAX_POD_BYTES);
        }

        let total_size = if fields.is_empty() {
            0
        } else {
            align_up(offset, max_align)
        };
        if total_size > MAX_POD_BYTES {
            self.diags.push(diag_err(
                "E0104",
                span_of(&fb),
                format!(
                    "POD type size ({total_size} bytes) exceeds maximum of {MAX_POD_BYTES} bytes"
                ),
                "POD size exceeds compile-time limit",
                None,
            ));
            return (0, max_align, Vec::new(), Vec::new());
        }
        if total_size > offset {
            let pad_len = total_size - offset;
            if no_pad {
                self.diags.push(diag_err(
                    "E0104",
                    span_of(&fb),
                    format!("`@no_pad` forbids {pad_len}-byte tail padding"),
                    "tail alignment gap",
                    Some("reorder fields or add explicit padding field"),
                ));
            }
            let pad_ty = MirType::Array(Box::new(MirType::U8), pad_len);
            fields.push(MirField {
                name: format!("_kalpa_pad_{pad_idx}"),
                type_hash: pad_ty.type_hash(),
                type_tag: FIELD_TYPE_ARRAY,
                ty: pad_ty,
                offset,
                size: pad_len,
                align: 1,
                is_padding: true,
            });
        }

        let mut default_bytes = vec![0u8; total_size as usize];
        for (off, ty, cval) in defaults {
            self.write_const_val_bytes(&mut default_bytes, off as usize, &ty, &cval);
        }
        (total_size, max_align, fields, default_bytes)
    }

    pub(crate) fn resolve_type_node(&mut self, node: &SyntaxNode, stored: bool) -> MirType {
        if let Some(arr) = first_child(node, SyntaxKind::ArrayType) {
            let elem = first_child(&arr, SyntaxKind::Type)
                .map_or(MirType::Unit, |t| self.resolve_type_node(&t, stored));
            let mut size_overflow = false;
            let raw_len: u64 = if let Some(int_tok) = tokens_non_trivia(&arr)
                .into_iter()
                .find(|t| t.kind() == SyntaxKind::IntLit)
            {
                if let Some((v, suf)) = parse_int_u64(int_tok.text()) {
                    if matches!(suf, Some("_f32" | "_f64")) {
                        self.diags.push(diag_err(
                            "E0102",
                            span_of(&arr),
                            "array length must be an integer constant",
                            "expected integer constant",
                            None,
                        ));
                        0
                    } else {
                        v
                    }
                } else {
                    size_overflow = true;
                    0
                }
            } else if let Some(p) = first_child(&arr, SyntaxKind::Path) {
                let cname = path_text(&p);
                if let Some((_, cval, _)) = self.consts.get(&cname).cloned() {
                    self.used_items.insert(cname);
                    match cval {
                        MirConst::U32(n) => u64::from(n),
                        MirConst::I32(n) if n >= 0 => n as u64,
                        MirConst::U64(n) => n,
                        MirConst::I64(n) if n >= 0 => n as u64,
                        _ => {
                            self.diags.push(diag_err(
                                "E0102",
                                span_of(&p),
                                "array length must be an integer constant",
                                "expected integer constant",
                                None,
                            ));
                            0
                        }
                    }
                } else {
                    self.diags.push(diag_err(
                        "E0101",
                        span_of(&p),
                        format!("unknown constant `{cname}` for array length"),
                        "undeclared constant",
                        None,
                    ));
                    0
                }
            } else {
                0
            };
            let (elem_size, _) = elem.layout();
            let total_bytes = u64::from(elem_size).checked_mul(raw_len);
            let total_weight =
                checked_type_weight(&elem).and_then(|w| w.max(1).checked_mul(raw_len));
            let len = if size_overflow || raw_len > u64::from(MAX_ARRAY_LEN) {
                self.diags.push(diag_err(
                    "E0104",
                    span_of(&arr),
                    format!("array length exceeds maximum of {MAX_ARRAY_LEN} elements"),
                    "array exceeds compile-time element limit",
                    None,
                ));
                0
            } else if total_bytes.is_none_or(|b| b > u64::from(MAX_POD_BYTES))
                || total_weight.is_none_or(|w| w > u64::from(MAX_POD_BYTES))
            {
                self.diags.push(diag_err(
                    "E0104",
                    span_of(&arr),
                    format!("array byte size exceeds maximum of {MAX_POD_BYTES} bytes"),
                    "array exceeds compile-time POD size limit",
                    None,
                ));
                0
            } else {
                raw_len as u32
            };
            return MirType::Array(Box::new(elem), len);
        }
        if let Some(opt) = first_child(node, SyntaxKind::OptionType) {
            let inner = first_child(&opt, SyntaxKind::Type)
                .map_or(MirType::Unit, |t| self.resolve_type_node(&t, stored));
            if let MirType::Enum {
                ref name,
                ref variants,
            } = inner
                && (variants.len() > 255 || variants.iter().any(|(_, d)| *d == 255))
            {
                self.diags.push(diag_err(
                    "E0105",
                    span_of(&opt),
                    format!("`Option<{name}>` reserves discriminant 255 for `None`"),
                    "enum has >255 variants or discriminant 255",
                    Some("keep variants <= 255 and avoid explicit discriminant `255`"),
                ));
            }
            if checked_pod_option_size(&inner).is_none_or(|sz| sz > MAX_POD_BYTES)
                || checked_type_weight(&inner).is_none_or(|w| w > u64::from(MAX_POD_BYTES))
            {
                self.diags.push(diag_err(
                    "E0104",
                    span_of(&opt),
                    format!(
                        "`Option<{}>` exceeds maximum POD size of {MAX_POD_BYTES} bytes",
                        inner.canonical_name()
                    ),
                    "POD size exceeds compile-time limit",
                    None,
                ));
                return MirType::Option(Box::new(MirType::Unit));
            }
            return MirType::Option(Box::new(inner));
        }
        if let Some(istr) = first_child(node, SyntaxKind::InlineStrType) {
            let int_tok = tokens_non_trivia(&istr)
                .into_iter()
                .find(|t| t.kind() == SyntaxKind::IntLit);
            let parsed_cap = int_tok.as_ref().and_then(|t| parse_int_u64(t.text()));
            let raw_cap = parsed_cap.map(|(v, _)| v).unwrap_or(0);
            let overflow = int_tok.is_some() && parsed_cap.is_none();
            let cap = if overflow
                || raw_cap == 0
                || !raw_cap.is_multiple_of(4)
                || raw_cap > u64::from(MAX_POD_BYTES - 4)
            {
                self.diags.push(diag_err(
                    "E0104",
                    span_of(&istr),
                    format!("`InlineStr<{raw_cap}>` capacity must be a positive multiple of 4 (<= {} bytes)", MAX_POD_BYTES - 4),
                    "invalid `InlineStr` capacity",
                    Some("use a multiple of 4 such as `InlineStr<32>` or `InlineStr<64>`"),
                ));
                0
            } else {
                raw_cap as u32
            };
            return MirType::InlineStr(cap);
        }
        if has_token(node, SyntaxKind::LParen) {
            return MirType::Unit;
        }
        let Some(p) = first_child(node, SyntaxKind::Path) else {
            return MirType::Unit;
        };
        let name = path_text(&p);
        match name.as_str() {
            "bool" => MirType::Bool,
            "u8" => MirType::U8,
            "i8" => MirType::I8,
            "u16" => MirType::U16,
            "i16" => MirType::I16,
            "u32" => MirType::U32,
            "i32" => MirType::I32,
            "u64" => MirType::U64,
            "i64" => MirType::I64,
            "f32" => MirType::F32,
            "f64" => MirType::F64,
            "vec2" => MirType::Vec2,
            "vec3" => MirType::Vec3,
            "vec4" => MirType::Vec4,
            "quat" => MirType::Quat,
            "mat4" => MirType::Mat4,
            "Entity" => MirType::Entity,
            "usize" if !stored => MirType::Usize,
            "usize" | "isize" | "String" | "str" | "char" | "Vec" | "Box" | "HashMap" => {
                self.diags.push(diag_err(
                    "E0103",
                    span_of(&p),
                    format!("non-POD type `{name}` is forbidden in Kratu POD schemas"),
                    "non-POD wire type",
                    Some("use `InlineStr<N>`, `[T; N]`, `u32`/`u64`, or `u8` instead"),
                ));
                MirType::U32
            }
            _ => {
                if let Some(st) = self.structs.get(&name).cloned() {
                    self.used_items.insert(name);
                    st
                } else if let Some(en) = self.enums.get(&name).cloned() {
                    self.used_items.insert(name);
                    en
                } else {
                    self.diags.push(diag_err(
                        "E0101",
                        span_of(&p),
                        format!("unknown type `{name}`"),
                        "undeclared type",
                        None,
                    ));
                    MirType::Unit
                }
            }
        }
    }

    fn collect_const(&mut self, node: &SyntaxNode) {
        let Some(tok) = tokens_non_trivia(node)
            .into_iter()
            .find(|t| t.kind() == SyntaxKind::Ident)
        else {
            return;
        };
        let name = tok.text().to_owned();
        let sp = usize::from(tok.text_range().start())..usize::from(tok.text_range().end());
        if !self.register_top_name(&name, sp.clone()) {
            return;
        }
        let Some(ty_n) = first_child(node, SyntaxKind::Type) else {
            return;
        };
        let ty = self.resolve_type_node(&ty_n, true);
        let prev_diags = self.diags.len();
        if let Some(expr_n) = node.children().find(|c| is_expr_kind(c.kind())) {
            if let Some(cval) = self.eval_const_val(&expr_n, &ty) {
                self.expr_types.insert(key_of(&expr_n), ty.clone());
                if let ConstVal::Scalar(ref mc) = cval {
                    self.expr_consts.insert(key_of(&expr_n), mc.clone());
                    self.consts
                        .insert(name.clone(), (ty.clone(), mc.clone(), sp.clone()));
                }
                self.const_vals.insert(name, (ty, cval, sp));
            } else {
                if self.diags.len() == prev_diags {
                    self.diags.push(diag_err(
                        "E0102",
                        span_of(&expr_n),
                        format!(
                            "cannot evaluate constant `{name}` of type `{}`",
                            ty.canonical_name()
                        ),
                        "expected compile-time constant matching declared type",
                        None,
                    ));
                }
                let val = self.default_const_val_for_type(&ty);
                if let ConstVal::Scalar(ref mc) = val {
                    self.consts
                        .insert(name.clone(), (ty.clone(), mc.clone(), sp.clone()));
                }
                self.const_vals.insert(name, (ty, val, sp));
            }
        } else if let Some(tok) = after_eq_lit_token(node) {
            if let Some(mc) = self.eval_const_token(&tok, &ty) {
                self.consts
                    .insert(name.clone(), (ty.clone(), mc.clone(), sp.clone()));
                self.const_vals.insert(name, (ty, ConstVal::Scalar(mc), sp));
            } else {
                if self.diags.len() == prev_diags {
                    self.diags.push(diag_err(
                        "E0102",
                        usize::from(tok.text_range().start())..usize::from(tok.text_range().end()),
                        format!(
                            "constant `{name}` initializer does not match type `{}`",
                            ty.canonical_name()
                        ),
                        "constant type mismatch",
                        None,
                    ));
                }
                let val = self.default_const_val_for_type(&ty);
                if let ConstVal::Scalar(ref mc) = val {
                    self.consts
                        .insert(name.clone(), (ty.clone(), mc.clone(), sp.clone()));
                }
                self.const_vals.insert(name, (ty, val, sp));
            }
        }
    }

    fn collect_fn_sig(&mut self, node: &SyntaxNode) {
        let Some(tok) = tokens_non_trivia(node)
            .into_iter()
            .find(|t| t.kind() == SyntaxKind::Ident)
        else {
            return;
        };
        let name = tok.text().to_owned();
        let sp = usize::from(tok.text_range().start())..usize::from(tok.text_range().end());
        if !self.register_top_name(&name, sp.clone()) {
            return;
        }
        let mut params = Vec::new();
        if let Some(pl) = first_child(node, SyntaxKind::ParamList) {
            for p in children_of(&pl, SyntaxKind::Param) {
                let p_name = tokens_non_trivia(&p)
                    .into_iter()
                    .find(|t| t.kind() == SyntaxKind::Ident)
                    .map_or_else(String::new, |t| t.text().to_owned());
                let p_ty = first_child(&p, SyntaxKind::Type)
                    .map_or(MirType::Unit, |t| self.resolve_type_node(&t, false));
                params.push((p_name, p_ty));
            }
        }
        let ret = first_child(node, SyntaxKind::Type)
            .map_or(MirType::Unit, |t| self.resolve_type_node(&t, false));
        self.helper_fns.insert(
            name,
            FnSigInfo {
                params,
                ret,
                decl_span: sp,
            },
        );
    }

    fn check_fn_recursion(&mut self, root: &SyntaxNode) {
        let mut adj: HashMap<String, Vec<(String, core::ops::Range<usize>)>> = HashMap::new();
        for f in children_of(root, SyntaxKind::FnDecl) {
            let Some(name_tok) = tokens_non_trivia(&f)
                .into_iter()
                .find(|t| t.kind() == SyntaxKind::Ident)
            else {
                continue;
            };
            let fname = name_tok.text().to_owned();
            let mut calls = Vec::new();
            for call in f.descendants().filter(|n| n.kind() == SyntaxKind::CallExpr) {
                if let Some(p) = call.children().find(|c| c.kind() == SyntaxKind::Path) {
                    let target = path_text(&p);
                    if self.helper_fns.contains_key(&target) {
                        calls.push((target, span_of(&p)));
                    }
                }
            }
            adj.insert(fname, calls);
        }

        let mut state: HashMap<String, u8> = HashMap::new();
        let names: Vec<String> = self.helper_fns.keys().cloned().collect();
        for n in names {
            self.dfs_cycle(&n, &adj, &mut state);
        }
    }

    fn dfs_cycle(
        &mut self,
        node: &str,
        adj: &HashMap<String, Vec<(String, core::ops::Range<usize>)>>,
        state: &mut HashMap<String, u8>,
    ) {
        if state.get(node).copied() == Some(2) {
            return;
        }
        state.insert(node.to_owned(), 1);
        if let Some(edges) = adj.get(node) {
            for (next, sp) in edges {
                match state.get(next).copied() {
                    Some(1) => {
                        self.diags.push(diag_err(
                            "E0206",
                            sp.clone(),
                            format!("recursive call cycle detected involving `fn {next}`"),
                            "recursion is forbidden in Kratu",
                            Some("use a bounded `for i in 0..N` loop or an `extern fn`"),
                        ));
                    }
                    None => self.dfs_cycle(next, adj, state),
                    _ => {}
                }
            }
        }
        state.insert(node.to_owned(), 2);
    }

    fn emit_unused_warnings(&mut self) {
        let mut unused: Vec<(core::ops::Range<usize>, String, &'static str)> = Vec::new();
        for (name, (_, _, sp)) in &self.const_vals {
            if !name.starts_with('_') && !self.used_items.contains(name) {
                unused.push((sp.clone(), name.clone(), "const"));
            }
        }
        for (name, info) in &self.components {
            if !info.is_extern
                && !name.starts_with('_')
                && !self.fsms.contains_key(name)
                && !self.used_items.contains(name)
            {
                unused.push((
                    info.decl_span.clone(),
                    name.clone(),
                    if info.is_tag {
                        "tag"
                    } else if info.is_relation {
                        "relation"
                    } else {
                        "component"
                    },
                ));
            }
        }
        for (name, info) in &self.resources {
            if !info.is_extern && !name.starts_with('_') && !self.used_items.contains(name) {
                unused.push((info.decl_span.clone(), name.clone(), "resource"));
            }
        }
        for (name, info) in &self.events {
            if !info.def.is_extern && !name.starts_with('_') && !self.used_items.contains(name) {
                unused.push((info.decl_span.clone(), name.clone(), "event"));
            }
        }
        for (name, info) in &self.messages {
            if !info.is_extern && !name.starts_with('_') && !self.used_items.contains(name) {
                unused.push((info.decl_span.clone(), name.clone(), "message"));
            }
        }
        for (name, sig) in &self.helper_fns {
            if !name.starts_with('_') && !self.used_items.contains(name) {
                unused.push((sig.decl_span.clone(), name.clone(), "fn"));
            }
        }
        for (name, sp) in &self.local_systems {
            if !name.starts_with('_') && !self.scheduled_systems.contains(name) {
                unused.push((sp.clone(), name.clone(), "sys"));
            }
        }
        unused.sort_by_key(|(sp, _, _)| sp.start);
        for (sp, name, kind) in unused {
            self.diags.push(Diagnostic {
                code: "W0102",
                severity: Severity::Warning,
                span: sp,
                message: format!("unused {kind} `{name}`"),
                label: if kind == "sys" {
                    "never scheduled in any `schedule` block".into()
                } else {
                    "unused declaration".into()
                },
                secondary: None,
                help: Some("remove dead item or prefix with `_`".into()),
            });
        }
    }

    pub(crate) fn eval_const_token(
        &mut self,
        tok: &crate::syntax::SyntaxToken,
        expected: &MirType,
    ) -> Option<MirConst> {
        let sp = usize::from(tok.text_range().start())..usize::from(tok.text_range().end());
        let mc = match tok.kind() {
            SyntaxKind::KwTrue | SyntaxKind::KwFalse => {
                if *expected != MirType::Bool && *expected != MirType::Unit {
                    return None;
                }
                MirConst::Bool(tok.kind() == SyntaxKind::KwTrue)
            }
            SyntaxKind::StringLit => {
                if !matches!(expected, MirType::InlineStr(_) | MirType::Unit) {
                    return None;
                }
                let s = unescape_str(tok.text());
                if let MirType::InlineStr(cap) = expected
                    && s.len() > *cap as usize
                {
                    self.diags.push(diag_err(
                        "E0111",
                        sp,
                        format!(
                            "string literal ({} bytes) exceeds `InlineStr<{cap}>` capacity",
                            s.len()
                        ),
                        "string exceeds capacity",
                        None,
                    ));
                }
                MirConst::Str(s)
            }
            SyntaxKind::IntLit => {
                let (v, suf) = parse_int_u64(tok.text())?;
                let mc = match (suf, expected) {
                    (Some("_u8"), _) => MirConst::U8(v as u8),
                    (Some("_i8"), _) => MirConst::I8(v as i8),
                    (Some("_u16"), _) => MirConst::U16(v as u16),
                    (Some("_i16"), _) => MirConst::I16(v as i16),
                    (Some("_u32"), _) => MirConst::U32(v as u32),
                    (Some("_i32"), _) => MirConst::I32(v as i32),
                    (Some("_u64"), _) => MirConst::U64(v),
                    (Some("_i64"), _) => MirConst::I64(v as i64),
                    (Some("_f32"), _) => MirConst::F32(v as f32),
                    (Some("_f64"), _) => MirConst::F64(v as f64),
                    (None, MirType::U8) => MirConst::U8(v as u8),
                    (None, MirType::I8) => MirConst::I8(v as i8),
                    (None, MirType::U16) => MirConst::U16(v as u16),
                    (None, MirType::I16) => MirConst::I16(v as i16),
                    (None, MirType::U32) => MirConst::U32(v as u32),
                    (None, MirType::I32) => MirConst::I32(v as i32),
                    (None, MirType::U64) => MirConst::U64(v),
                    (None, MirType::I64) => MirConst::I64(v as i64),
                    (None, MirType::Usize) => MirConst::Usize(v as usize),
                    (None, MirType::Unit) => {
                        if v > u32::MAX as u64 {
                            MirConst::I64(v as i64)
                        } else {
                            MirConst::I32(v as i32)
                        }
                    }
                    _ => return None,
                };
                if *expected != MirType::Unit && mc.ty() != *expected {
                    return None;
                }
                mc
            }
            SyntaxKind::FloatLit => {
                let (v, suf) = parse_float_f64(tok.text())?;
                let mc = match (suf, expected) {
                    (Some("_f64"), _) => MirConst::F64(v),
                    (Some("_f32"), _) => MirConst::F32(v as f32),
                    (None, MirType::F64) => MirConst::F64(v),
                    (None, MirType::F32 | MirType::Unit) => MirConst::F32(v as f32),
                    _ => return None,
                };
                if *expected != MirType::Unit && mc.ty() != *expected {
                    return None;
                }
                mc
            }
            _ => return None,
        };
        let recorded_ty = if matches!(expected, MirType::InlineStr(_)) {
            expected.clone()
        } else {
            mc.ty()
        };
        self.token_types.insert(token_key(tok), recorded_ty);
        Some(mc)
    }

    fn eval_const_ref(&mut self, ex: &ExprRef, expected: &MirType) -> Option<ConstVal> {
        match ex {
            ExprRef::Node(n) => self.eval_const_val(n, expected),
            ExprRef::Tok(t) => self.eval_const_token(t, expected).map(ConstVal::Scalar),
        }
    }

    pub(crate) fn eval_repeat_count_expr(
        &mut self,
        ex: &ExprRef,
        is_local: &dyn Fn(&str) -> bool,
    ) -> RepeatCountEval {
        match self.eval_repeat_count_i128(ex, is_local) {
            Ok(v) if v >= 0 => match u64::try_from(v) {
                Ok(n) => RepeatCountEval::Count(n),
                Err(_) => RepeatCountEval::Overflow,
            },
            Ok(_) | Err(RepeatCountEvalErr::Invalid) => RepeatCountEval::Invalid,
            Err(RepeatCountEvalErr::Overflow) => RepeatCountEval::Overflow,
        }
    }

    fn eval_repeat_count_i128(
        &mut self,
        ex: &ExprRef,
        is_local: &dyn Fn(&str) -> bool,
    ) -> Result<i128, RepeatCountEvalErr> {
        match ex {
            ExprRef::Tok(t) => {
                if t.kind() != SyntaxKind::IntLit {
                    return Err(RepeatCountEvalErr::Invalid);
                }
                let Some((v, suf)) = parse_int_u64(t.text()) else {
                    return Err(RepeatCountEvalErr::Overflow);
                };
                if matches!(suf, Some("_f32" | "_f64")) {
                    return Err(RepeatCountEvalErr::Invalid);
                }
                Ok(i128::from(v))
            }
            ExprRef::Node(node) => match node.kind() {
                SyntaxKind::ParenExpr => {
                    let Some(inner) = expr_children(node).into_iter().next() else {
                        return Err(RepeatCountEvalErr::Invalid);
                    };
                    self.eval_repeat_count_i128(&inner, is_local)
                }
                SyntaxKind::Path => {
                    let name = path_text(node);
                    if is_local(&name) {
                        return Err(RepeatCountEvalErr::Invalid);
                    }
                    let Some((_, cval, _)) = self.consts.get(&name).cloned() else {
                        return Err(RepeatCountEvalErr::Invalid);
                    };
                    self.used_items.insert(name);
                    const_as_i128(&cval).ok_or(RepeatCountEvalErr::Invalid)
                }
                SyntaxKind::UnaryExpr => {
                    let op = tokens_non_trivia(node).first().map(|t| t.kind());
                    let Some(inner) = expr_children(node).into_iter().next() else {
                        return Err(RepeatCountEvalErr::Invalid);
                    };
                    let v = self.eval_repeat_count_i128(&inner, is_local)?;
                    match op {
                        Some(SyntaxKind::Minus) => {
                            v.checked_neg().ok_or(RepeatCountEvalErr::Overflow)
                        }
                        Some(SyntaxKind::Tilde) => Ok(!v),
                        _ => Err(RepeatCountEvalErr::Invalid),
                    }
                }
                SyntaxKind::BinaryExpr => {
                    let ch = expr_children(node);
                    if ch.len() < 2 {
                        return Err(RepeatCountEvalErr::Invalid);
                    }
                    let op = binary_op_kind(node);
                    let lhs = self.eval_repeat_count_i128(&ch[0], is_local);
                    let rhs = self.eval_repeat_count_i128(&ch[1], is_local);
                    let (l, r) = match (lhs, rhs) {
                        (Ok(l), Ok(r)) => (l, r),
                        (Err(RepeatCountEvalErr::Invalid), _)
                        | (_, Err(RepeatCountEvalErr::Invalid)) => {
                            return Err(RepeatCountEvalErr::Invalid);
                        }
                        (Err(RepeatCountEvalErr::Overflow), _)
                        | (_, Err(RepeatCountEvalErr::Overflow)) => {
                            return Err(RepeatCountEvalErr::Overflow);
                        }
                    };
                    match op {
                        Some(SyntaxKind::Plus) => {
                            l.checked_add(r).ok_or(RepeatCountEvalErr::Overflow)
                        }
                        Some(SyntaxKind::Minus) => {
                            l.checked_sub(r).ok_or(RepeatCountEvalErr::Overflow)
                        }
                        Some(SyntaxKind::Star) => {
                            l.checked_mul(r).ok_or(RepeatCountEvalErr::Overflow)
                        }
                        Some(SyntaxKind::Slash) => {
                            if r == 0 {
                                Err(RepeatCountEvalErr::Invalid)
                            } else {
                                l.checked_div(r).ok_or(RepeatCountEvalErr::Overflow)
                            }
                        }
                        Some(SyntaxKind::Percent) => {
                            if r == 0 {
                                Err(RepeatCountEvalErr::Invalid)
                            } else {
                                l.checked_rem(r).ok_or(RepeatCountEvalErr::Overflow)
                            }
                        }
                        Some(SyntaxKind::Amp) => Ok(l & r),
                        Some(SyntaxKind::Pipe) => Ok(l | r),
                        Some(SyntaxKind::Caret) => Ok(l ^ r),
                        Some(SyntaxKind::Shl) => {
                            if r < 0 {
                                Err(RepeatCountEvalErr::Invalid)
                            } else if r >= 64 {
                                if l == 0 {
                                    Ok(0)
                                } else {
                                    Err(RepeatCountEvalErr::Overflow)
                                }
                            } else {
                                l.checked_mul(1i128 << (r as u32))
                                    .ok_or(RepeatCountEvalErr::Overflow)
                            }
                        }
                        Some(SyntaxKind::Shr) => {
                            if r < 0 {
                                Err(RepeatCountEvalErr::Invalid)
                            } else if r >= 128 {
                                Ok(if l < 0 { -1 } else { 0 })
                            } else {
                                Ok(l >> (r as u32))
                            }
                        }
                        _ => Err(RepeatCountEvalErr::Invalid),
                    }
                }
                SyntaxKind::CastExpr => {
                    let target = if let Some(ty) = self.expr_types.get(&key_of(node)).cloned() {
                        ty
                    } else if let Some(t) = first_child(node, SyntaxKind::Type) {
                        self.resolve_type_node(&t, false)
                    } else {
                        return Err(RepeatCountEvalErr::Invalid);
                    };
                    if !target.is_int() {
                        return Err(RepeatCountEvalErr::Invalid);
                    }
                    let Some(inner) = expr_children(node).into_iter().next() else {
                        return Err(RepeatCountEvalErr::Invalid);
                    };
                    let v = self.eval_repeat_count_i128(&inner, is_local)?;
                    if v < 0 {
                        return Ok(v);
                    }
                    let fits = match target {
                        MirType::U8 => u8::try_from(v).is_ok(),
                        MirType::I8 => i8::try_from(v).is_ok(),
                        MirType::U16 => u16::try_from(v).is_ok(),
                        MirType::I16 => i16::try_from(v).is_ok(),
                        MirType::U32 => u32::try_from(v).is_ok(),
                        MirType::I32 => i32::try_from(v).is_ok(),
                        MirType::U64 => u64::try_from(v).is_ok(),
                        MirType::I64 => i64::try_from(v).is_ok(),
                        MirType::Usize => usize::try_from(v).is_ok(),
                        _ => false,
                    };
                    if fits {
                        Ok(v)
                    } else {
                        Err(RepeatCountEvalErr::Overflow)
                    }
                }
                _ => Err(RepeatCountEvalErr::Invalid),
            },
        }
    }

    pub(crate) fn eval_const_val(
        &mut self,
        node: &SyntaxNode,
        expected: &MirType,
    ) -> Option<ConstVal> {
        let toks = tokens_non_trivia(node);
        match node.kind() {
            SyntaxKind::ParenExpr => {
                let first = expr_children(node).into_iter().next()?;
                self.eval_const_ref(&first, expected)
            }
            SyntaxKind::SomeExpr => {
                let inner_exp = match expected {
                    MirType::Option(i) => (**i).clone(),
                    _ => MirType::Unit,
                };
                let arg = expr_children(node).into_iter().next()?;
                let val = self.eval_const_ref(&arg, &inner_exp)?;
                let inner_ty = if inner_exp == MirType::Unit {
                    val.ty()
                } else {
                    inner_exp
                };
                if checked_pod_option_size(&inner_ty).is_none_or(|sz| sz > MAX_POD_BYTES)
                    || checked_type_weight(&inner_ty).is_none_or(|w| w > u64::from(MAX_POD_BYTES))
                {
                    self.diags.push(diag_err(
                        "E0104",
                        span_of(node),
                        format!(
                            "`Option<{}>` exceeds maximum POD size of {MAX_POD_BYTES} bytes",
                            inner_ty.canonical_name()
                        ),
                        "POD size exceeds compile-time limit",
                        None,
                    ));
                    return None;
                }
                self.expr_types
                    .insert(key_of(node), MirType::Option(Box::new(inner_ty.clone())));
                Some(ConstVal::OptionSome(inner_ty, Box::new(val)))
            }
            SyntaxKind::ArrayExpr => {
                let elems_raw = expr_children(node);
                let is_repeat = has_token(node, SyntaxKind::Semi);
                let (exp_elem, exp_len) = match expected {
                    MirType::Array(e, n) => ((**e).clone(), Some(*n)),
                    _ => (MirType::Unit, None),
                };
                if is_repeat && elems_raw.len() == 2 {
                    let val = self.eval_const_ref(&elems_raw[0], &exp_elem)?;
                    let count_u64 = match self.eval_repeat_count_expr(&elems_raw[1], &|_| false) {
                        RepeatCountEval::Count(v) => v,
                        RepeatCountEval::Overflow => {
                            self.diags.push(diag_err(
                                "E0104",
                                span_of(node),
                                format!(
                                    "constant array repeat count exceeds maximum of {MAX_ARRAY_LEN} elements"
                                ),
                                "array exceeds compile-time limit",
                                None,
                            ));
                            return None;
                        }
                        RepeatCountEval::Invalid => return None,
                    };
                    let elem_ty = if exp_elem == MirType::Unit {
                        val.ty()
                    } else {
                        exp_elem
                    };
                    let (elem_size, _) = elem_ty.layout();
                    let weight_ok = checked_type_weight(&elem_ty)
                        .and_then(|w| w.max(1).checked_mul(count_u64))
                        .is_some_and(|b| b <= u64::from(MAX_POD_BYTES));
                    if count_u64 > u64::from(MAX_ARRAY_LEN)
                        || u64::from(elem_size)
                            .checked_mul(count_u64)
                            .is_none_or(|b| b > u64::from(MAX_POD_BYTES))
                        || !weight_ok
                    {
                        self.diags.push(diag_err(
                            "E0104",
                            span_of(node),
                            format!(
                                "constant array repeat count ({count_u64}) exceeds compile-time limits (max {MAX_ARRAY_LEN} elements / {MAX_POD_BYTES} bytes)"
                            ),
                            "array exceeds compile-time limit",
                            None,
                        ));
                        return None;
                    }
                    let count = count_u64 as u32;
                    if let Some(el) = exp_len
                        && count != el
                    {
                        self.diags.push(diag_err(
                            "E0111",
                            span_of(node),
                            format!("array length mismatch: expected {el}, found {count}"),
                            "length mismatch",
                            None,
                        ));
                        return None;
                    }
                    self.expr_types.insert(
                        key_of(node),
                        MirType::Array(Box::new(elem_ty.clone()), count),
                    );
                    Some(ConstVal::Repeat(elem_ty, Box::new(val), count))
                } else {
                    if elems_raw.len() as u64 > u64::from(MAX_ARRAY_LEN) {
                        self.diags.push(diag_err(
                            "E0104",
                            span_of(node),
                            format!(
                                "array length ({}) exceeds maximum of {MAX_ARRAY_LEN} elements",
                                elems_raw.len()
                            ),
                            "array exceeds compile-time element limit",
                            None,
                        ));
                        return None;
                    }
                    if let Some(el) = exp_len
                        && elems_raw.len() as u32 != el
                    {
                        self.diags.push(diag_err(
                            "E0111",
                            span_of(node),
                            format!(
                                "array length mismatch: expected {el}, found {}",
                                elems_raw.len()
                            ),
                            "length mismatch",
                            None,
                        ));
                        return None;
                    }
                    let mut elem_ty = exp_elem;
                    let mut out = Vec::with_capacity(elems_raw.len());
                    for e in &elems_raw {
                        let v = self.eval_const_ref(e, &elem_ty)?;
                        if elem_ty == MirType::Unit {
                            elem_ty = v.ty();
                        } else if v.ty() != elem_ty && !matches!(elem_ty, MirType::InlineStr(_)) {
                            return None;
                        }
                        out.push(v);
                    }
                    let (elem_size, _) = elem_ty.layout();
                    let list_len = out.len() as u64;
                    let weight_ok = checked_type_weight(&elem_ty)
                        .and_then(|w| w.max(1).checked_mul(list_len))
                        .is_some_and(|b| b <= u64::from(MAX_POD_BYTES));
                    if u64::from(elem_size)
                        .checked_mul(list_len)
                        .is_none_or(|b| b > u64::from(MAX_POD_BYTES))
                        || !weight_ok
                    {
                        self.diags.push(diag_err(
                            "E0104",
                            span_of(node),
                            format!("array byte size exceeds maximum of {MAX_POD_BYTES} bytes"),
                            "array exceeds compile-time POD size limit",
                            None,
                        ));
                        return None;
                    }
                    self.expr_types.insert(
                        key_of(node),
                        MirType::Array(Box::new(elem_ty.clone()), out.len() as u32),
                    );
                    Some(ConstVal::Array(elem_ty, out))
                }
            }
            SyntaxKind::StructLitExpr => {
                let p = first_child(node, SyntaxKind::Path)?;
                let name = path_text(&p);
                let st_ty = self.structs.get(&name)?.clone();
                if *expected != MirType::Unit && *expected != st_ty {
                    return None;
                }
                self.used_items.insert(name.clone());
                let fields = match &st_ty {
                    MirType::Struct { fields, .. } => fields.clone(),
                    _ => return None,
                };
                let mut bytes = self.struct_defaults.get(&name).cloned().unwrap_or_else(|| {
                    let sz = st_ty.size();
                    if sz <= MAX_POD_BYTES {
                        vec![0u8; sz as usize]
                    } else {
                        Vec::new()
                    }
                });
                let mut field_writes = Vec::new();
                if let Some(fil) = first_child(node, SyntaxKind::FieldInitList) {
                    for fi in children_of(&fil, SyntaxKind::FieldInit) {
                        let Some(ftok) = tokens_non_trivia(&fi)
                            .into_iter()
                            .find(|t| t.kind() == SyntaxKind::Ident)
                        else {
                            continue;
                        };
                        let fname = ftok.text();
                        let Some(f) = fields.iter().find(|f| !f.is_padding && f.name == fname)
                        else {
                            self.diags.push(diag_err(
                                "E0106",
                                span_of(&fi),
                                format!("unknown field `{fname}` on `{name}`"),
                                "no such field",
                                None,
                            ));
                            return None;
                        };
                        let ex = expr_children(&fi).into_iter().next()?;
                        let fval = self.eval_const_ref(&ex, &f.ty)?;
                        self.write_const_val_bytes(&mut bytes, f.offset as usize, &f.ty, &fval);
                        field_writes.push((f.offset, fval));
                    }
                }
                self.expr_types.insert(key_of(node), st_ty.clone());
                Some(ConstVal::Struct {
                    ty: st_ty,
                    bytes,
                    field_writes,
                })
            }
            SyntaxKind::CallExpr => {
                let p = first_child(node, SyntaxKind::Path)?;
                let name = path_text(&p);
                if matches!(name.as_str(), "vec2" | "vec3" | "vec4" | "quat")
                    && let Some(al) = first_child(node, SyntaxKind::ArgList)
                {
                    let mut floats = Vec::new();
                    for ch in expr_children(&al) {
                        match self.eval_const_ref(&ch, &MirType::F32)? {
                            ConstVal::Scalar(MirConst::F32(f)) => floats.push(f),
                            ConstVal::Scalar(MirConst::Vec2(v)) => floats.extend(v),
                            ConstVal::Scalar(MirConst::Vec3(v)) => floats.extend(v),
                            ConstVal::Scalar(MirConst::Vec4(v)) => floats.extend(v),
                            _ => return None,
                        }
                    }
                    let mc = match (name.as_str(), floats.as_slice()) {
                        ("vec2", [s]) => MirConst::Vec2([*s, *s]),
                        ("vec2", [x, y]) => MirConst::Vec2([*x, *y]),
                        ("vec3", [s]) => MirConst::Vec3([*s, *s, *s]),
                        ("vec3", [x, y, z]) => MirConst::Vec3([*x, *y, *z]),
                        ("vec4", [s]) => MirConst::Vec4([*s, *s, *s, *s]),
                        ("vec4", [x, y, z, w]) => MirConst::Vec4([*x, *y, *z, *w]),
                        ("quat", [x, y, z, w]) => MirConst::Quat([*x, *y, *z, *w]),
                        _ => return None,
                    };
                    if *expected != MirType::Unit && mc.ty() != *expected {
                        return None;
                    }
                    return Some(ConstVal::Scalar(mc));
                }
                None
            }
            SyntaxKind::Path => {
                let txt = path_text(node);
                if txt == "None" {
                    if let MirType::Option(inner) = expected {
                        return Some(ConstVal::OptionNone((**inner).clone()));
                    }
                    return None;
                }
                if let Some((cty, cval, _)) = self.const_vals.get(&txt).cloned() {
                    self.used_items.insert(txt);
                    if *expected == MirType::Unit || cty == *expected {
                        return Some(cval);
                    }
                    return None;
                }
                if let Some(c) = self.eval_builtin_vec_const(&txt, expected) {
                    if *expected == MirType::Unit || c.ty() == *expected {
                        return Some(ConstVal::Scalar(c));
                    }
                    return None;
                }
                if let Some((ename, vname)) = txt.split_once("::")
                    && let Some(MirType::Enum { variants, .. }) = self.enums.get(ename)
                    && let Some((_, d)) = variants.iter().find(|(vn, _)| vn == vname)
                {
                    let ety = MirType::Enum {
                        name: ename.to_owned(),
                        variants: variants.clone(),
                    };
                    if *expected == MirType::Unit || ety == *expected {
                        self.used_items.insert(ename.to_owned());
                        return Some(ConstVal::Scalar(MirConst::EnumVariant {
                            enum_name: ename.to_owned(),
                            discriminant: *d,
                            ty: ety,
                        }));
                    }
                }
                None
            }
            SyntaxKind::UnaryExpr => {
                let op = toks.first().map(|t| t.kind())?;
                let inner_ex = expr_children(node).into_iter().next()?;
                let c = match self.eval_const_ref(&inner_ex, expected)? {
                    ConstVal::Scalar(s) => s,
                    _ => return None,
                };
                let res = match op {
                    SyntaxKind::Minus => match c {
                        MirConst::F32(v) => MirConst::F32(-v),
                        MirConst::F64(v) => MirConst::F64(-v),
                        MirConst::I8(v) => MirConst::I8(v.wrapping_neg()),
                        MirConst::I16(v) => MirConst::I16(v.wrapping_neg()),
                        MirConst::I32(v) => MirConst::I32(v.wrapping_neg()),
                        MirConst::I64(v) => MirConst::I64(v.wrapping_neg()),
                        MirConst::Vec2([x, y]) => MirConst::Vec2([-x, -y]),
                        MirConst::Vec3([x, y, z]) => MirConst::Vec3([-x, -y, -z]),
                        MirConst::Vec4([x, y, z, w]) => MirConst::Vec4([-x, -y, -z, -w]),
                        _ => return None,
                    },
                    SyntaxKind::Bang => match c {
                        MirConst::Bool(b) => MirConst::Bool(!b),
                        _ => return None,
                    },
                    SyntaxKind::Tilde => match c {
                        MirConst::U8(v) => MirConst::U8(!v),
                        MirConst::I8(v) => MirConst::I8(!v),
                        MirConst::U16(v) => MirConst::U16(!v),
                        MirConst::I16(v) => MirConst::I16(!v),
                        MirConst::U32(v) => MirConst::U32(!v),
                        MirConst::I32(v) => MirConst::I32(!v),
                        MirConst::U64(v) => MirConst::U64(!v),
                        MirConst::I64(v) => MirConst::I64(!v),
                        _ => return None,
                    },
                    _ => return None,
                };
                Some(ConstVal::Scalar(res))
            }
            SyntaxKind::BinaryExpr => self.eval_const_binary(node, expected),
            SyntaxKind::CastExpr => {
                let ex = expr_children(node).into_iter().next()?;
                let target = first_child(node, SyntaxKind::Type)
                    .map(|t| self.resolve_type_node(&t, false))?;
                if *expected != MirType::Unit && *expected != target {
                    return None;
                }
                let ConstVal::Scalar(src) = self.eval_const_ref(&ex, &MirType::Unit)? else {
                    return None;
                };
                eval_const_cast(src, &target).map(ConstVal::Scalar)
            }
            _ => None,
        }
    }

    fn eval_const_binary(&mut self, node: &SyntaxNode, expected: &MirType) -> Option<ConstVal> {
        let ch = expr_children(node);
        let op = binary_op_kind(node)?;
        if ch.len() < 2 {
            return None;
        }
        let is_cmp = matches!(
            op,
            SyntaxKind::EqEq
                | SyntaxKind::Ne
                | SyntaxKind::Lt
                | SyntaxKind::Le
                | SyntaxKind::Gt
                | SyntaxKind::Ge
        );
        let is_logic = matches!(op, SyntaxKind::AndAnd | SyntaxKind::OrOr);
        let hint = if is_logic {
            MirType::Bool
        } else if is_cmp {
            MirType::Unit
        } else {
            expected.clone()
        };
        let mut lval = self.eval_const_ref(&ch[0], &hint)?;
        let mut lty = lval.ty();
        let r_hint = if matches!(op, SyntaxKind::Star | SyntaxKind::Slash)
            && matches!(lty, MirType::Vec2 | MirType::Vec3 | MirType::Vec4)
        {
            MirType::F32
        } else {
            lty.clone()
        };
        let rval = self.eval_const_ref(&ch[1], &r_hint)?;
        let rty = rval.ty();
        if check::is_unsuffixed_num_expr(&ch[0]) && lty != rty {
            let can_adapt = (lty == MirType::I32 && rty.is_int())
                || (lty == MirType::F32 && rty == MirType::F64);
            if can_adapt {
                lval = self.eval_const_ref(&ch[0], &rty)?;
                lty = lval.ty();
            }
        }
        let (ConstVal::Scalar(lc), ConstVal::Scalar(rc)) = (lval, rval) else {
            return None;
        };
        let out = eval_scalar_binary(op, lc, rc)?;
        if *expected != MirType::Unit && out.ty() != *expected {
            return None;
        }
        let _ = lty;
        Some(ConstVal::Scalar(out))
    }

    pub(crate) fn eval_builtin_vec_const(
        &self,
        path: &str,
        _expected: &MirType,
    ) -> Option<MirConst> {
        Some(match path {
            "vec2::ZERO" => MirConst::Vec2([0.0, 0.0]),
            "vec2::ONE" => MirConst::Vec2([1.0, 1.0]),
            "vec2::X" => MirConst::Vec2([1.0, 0.0]),
            "vec2::Y" => MirConst::Vec2([0.0, 1.0]),
            "vec3::ZERO" => MirConst::Vec3([0.0, 0.0, 0.0]),
            "vec3::ONE" => MirConst::Vec3([1.0, 1.0, 1.0]),
            "vec3::X" => MirConst::Vec3([1.0, 0.0, 0.0]),
            "vec3::Y" => MirConst::Vec3([0.0, 1.0, 0.0]),
            "vec3::Z" => MirConst::Vec3([0.0, 0.0, 1.0]),
            "vec3::UP" => MirConst::Vec3([0.0, 1.0, 0.0]),
            "vec4::ZERO" => MirConst::Vec4([0.0, 0.0, 0.0, 0.0]),
            "vec4::ONE" => MirConst::Vec4([1.0, 1.0, 1.0, 1.0]),
            "vec4::X" => MirConst::Vec4([1.0, 0.0, 0.0, 0.0]),
            "vec4::Y" => MirConst::Vec4([0.0, 1.0, 0.0, 0.0]),
            "vec4::Z" => MirConst::Vec4([0.0, 0.0, 1.0, 0.0]),
            "vec4::W" => MirConst::Vec4([0.0, 0.0, 0.0, 1.0]),
            "quat::IDENTITY" => MirConst::Quat([0.0, 0.0, 0.0, 1.0]),
            "mat4::IDENTITY" => MirConst::Mat4([
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ]),
            _ => return None,
        })
    }

    pub(crate) fn default_const_for_type(&self, ty: &MirType) -> MirConst {
        match ty {
            MirType::Unit => MirConst::Unit,
            MirType::Bool => MirConst::Bool(false),
            MirType::U8 => MirConst::U8(0),
            MirType::I8 => MirConst::I8(0),
            MirType::U16 => MirConst::U16(0),
            MirType::I16 => MirConst::I16(0),
            MirType::U32 => MirConst::U32(0),
            MirType::I32 => MirConst::I32(0),
            MirType::U64 => MirConst::U64(0),
            MirType::I64 => MirConst::I64(0),
            MirType::Usize => MirConst::Usize(0),
            MirType::F32 => MirConst::F32(0.0),
            MirType::F64 => MirConst::F64(0.0),
            MirType::Vec2 => MirConst::Vec2([0.0; 2]),
            MirType::Vec3 => MirConst::Vec3([0.0; 3]),
            MirType::Vec4 => MirConst::Vec4([0.0; 4]),
            MirType::Quat => MirConst::Quat([0.0, 0.0, 0.0, 1.0]),
            MirType::Mat4 => MirConst::Mat4([
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ]),
            MirType::Enum { name, variants } => MirConst::EnumVariant {
                enum_name: name.clone(),
                discriminant: variants.first().map_or(0, |v| v.1),
                ty: ty.clone(),
            },
            _ => MirConst::Unit,
        }
    }

    pub(crate) fn default_const_val_for_type(&self, ty: &MirType) -> ConstVal {
        match ty {
            MirType::Option(inner) => ConstVal::OptionNone((**inner).clone()),
            MirType::Array(elem, len) => {
                let (es, _) = elem.layout();
                let within_cap = *len <= MAX_ARRAY_LEN
                    && u64::from(es)
                        .checked_mul(u64::from(*len))
                        .is_some_and(|b| b <= u64::from(MAX_POD_BYTES))
                    && checked_type_weight(elem)
                        .and_then(|w| w.max(1).checked_mul(u64::from(*len)))
                        .is_some_and(|b| b <= u64::from(MAX_POD_BYTES));
                if within_cap {
                    let def = self.default_const_val_for_type(elem);
                    ConstVal::Repeat((**elem).clone(), Box::new(def), *len)
                } else {
                    ConstVal::Array((**elem).clone(), Vec::new())
                }
            }
            MirType::Struct { name, .. } => {
                let bytes = self.struct_defaults.get(name).cloned().unwrap_or_else(|| {
                    let sz = ty.size();
                    if sz <= MAX_POD_BYTES {
                        vec![0u8; sz as usize]
                    } else {
                        Vec::new()
                    }
                });
                ConstVal::Struct {
                    ty: ty.clone(),
                    bytes,
                    field_writes: Vec::new(),
                }
            }
            _ => ConstVal::Scalar(self.default_const_for_type(ty)),
        }
    }

    fn write_const_val_bytes(&self, buf: &mut [u8], off: usize, ty: &MirType, val: &ConstVal) {
        match val {
            ConstVal::Scalar(mc) => self.write_const_bytes(buf, off, ty, mc),
            ConstVal::OptionNone(inner) => {
                if off < buf.len() {
                    match inner {
                        MirType::Bool => buf[off] = 2,
                        MirType::Enum { .. } => buf[off] = 255,
                        MirType::Entity => {
                            if off + 8 <= buf.len() {
                                buf[off..off + 8].fill(0);
                            }
                        }
                        _ => {
                            buf[off] = 0;
                        }
                    }
                }
            }
            ConstVal::OptionSome(inner, inner_val) => {
                if off < buf.len() {
                    match inner {
                        MirType::Bool => {
                            if let ConstVal::Scalar(MirConst::Bool(b)) = inner_val.as_ref() {
                                buf[off] = u8::from(*b);
                            }
                        }
                        MirType::Enum { .. } => {
                            if let ConstVal::Scalar(MirConst::EnumVariant {
                                discriminant, ..
                            }) = inner_val.as_ref()
                            {
                                buf[off] = *discriminant;
                            }
                        }
                        MirType::Entity => {
                            self.write_const_val_bytes(buf, off, inner, inner_val);
                        }
                        _ => {
                            let (_, _, value_offset) = MirType::pod_option_layout(inner);
                            buf[off] = 1;
                            self.write_const_val_bytes(
                                buf,
                                off + value_offset as usize,
                                inner,
                                inner_val,
                            );
                        }
                    }
                }
            }
            ConstVal::Array(elem_ty, elems) => {
                let stride = elem_ty.size() as usize;
                for (idx, elem) in elems.iter().enumerate() {
                    self.write_const_val_bytes(buf, off + idx * stride, elem_ty, elem);
                }
            }
            ConstVal::Repeat(elem_ty, elem, count) => {
                let count = *count as usize;
                let stride = elem_ty.size() as usize;
                if let Some(total_bytes) = count.checked_mul(stride)
                    && count > 0
                    && stride > 0
                    && off
                        .checked_add(total_bytes)
                        .is_some_and(|end| end <= buf.len())
                {
                    self.write_const_val_bytes(buf, off, elem_ty, elem);
                    let mut filled = stride;
                    while filled < total_bytes {
                        let chunk = filled.min(total_bytes - filled);
                        buf.copy_within(off..off + chunk, off + filled);
                        filled += chunk;
                    }
                }
            }
            ConstVal::Struct { bytes, .. } => {
                if off + bytes.len() <= buf.len() {
                    buf[off..off + bytes.len()].copy_from_slice(bytes);
                }
            }
        }
    }

    fn write_const_bytes(&self, buf: &mut [u8], off: usize, ty: &MirType, val: &MirConst) {
        if let MirType::Option(inner) = ty {
            match inner.as_ref() {
                MirType::Bool if off < buf.len() => buf[off] = 2,
                MirType::Enum { .. } if off < buf.len() => buf[off] = 255,
                _ => {}
            }
            return;
        }
        if let MirType::Struct { name, .. } = ty {
            if let Some(def) = self.struct_defaults.get(name)
                && off + def.len() <= buf.len()
            {
                buf[off..off + def.len()].copy_from_slice(def);
            }
            return;
        }
        let slice: &[u8] = match val {
            MirConst::Bool(b) => &[u8::from(*b)],
            MirConst::U8(v) => &[*v],
            MirConst::I8(v) => &v.to_le_bytes(),
            MirConst::U16(v) => &v.to_le_bytes(),
            MirConst::I16(v) => &v.to_le_bytes(),
            MirConst::U32(v) => &v.to_le_bytes(),
            MirConst::I32(v) => &v.to_le_bytes(),
            MirConst::U64(v) => &v.to_le_bytes(),
            MirConst::I64(v) => &v.to_le_bytes(),
            MirConst::F32(v) => &v.to_le_bytes(),
            MirConst::F64(v) => &v.to_le_bytes(),
            MirConst::EnumVariant { discriminant, .. } => &[*discriminant],
            MirConst::Vec2(v) => {
                for (i, f) in v.iter().enumerate() {
                    let p = off + i * 4;
                    if p + 4 <= buf.len() {
                        buf[p..p + 4].copy_from_slice(&f.to_le_bytes());
                    }
                }
                return;
            }
            MirConst::Vec3(v) => {
                for (i, f) in v.iter().enumerate() {
                    let p = off + i * 4;
                    if p + 4 <= buf.len() {
                        buf[p..p + 4].copy_from_slice(&f.to_le_bytes());
                    }
                }
                return;
            }
            MirConst::Vec4(v) | MirConst::Quat(v) => {
                for (i, f) in v.iter().enumerate() {
                    let p = off + i * 4;
                    if p + 4 <= buf.len() {
                        buf[p..p + 4].copy_from_slice(&f.to_le_bytes());
                    }
                }
                return;
            }
            MirConst::Mat4(v) => {
                for (i, f) in v.iter().enumerate() {
                    let p = off + i * 4;
                    if p + 4 <= buf.len() {
                        buf[p..p + 4].copy_from_slice(&f.to_le_bytes());
                    }
                }
                return;
            }
            MirConst::Str(s) => {
                if let MirType::InlineStr(cap) = ty
                    && off + 4 + (*cap as usize) <= buf.len()
                {
                    let n = s.len().min(*cap as usize);
                    buf[off..off + 4].copy_from_slice(&(n as u32).to_le_bytes());
                    buf[off + 4..off + 4 + n].copy_from_slice(&s.as_bytes()[..n]);
                }
                return;
            }
            _ => return,
        };
        if off + slice.len() <= buf.len() {
            buf[off..off + slice.len()].copy_from_slice(slice);
        }
    }

    pub(crate) fn mir_components(&self) -> Vec<MirComponent> {
        self.comp_order
            .iter()
            .filter_map(|n| self.components.get(n))
            .map(|c| MirComponent {
                name: c.name.clone(),
                is_extern: c.is_extern,
                size: c.size,
                align: c.align,
                flags: c.flags,
                schema_hash: c.schema_hash,
                fields: c.fields.clone(),
                default_bytes: c.default_bytes.clone(),
                required_comps: c.required_comps.clone(),
            })
            .collect()
    }

    pub(crate) fn mir_resources(&self) -> Vec<MirResource> {
        self.res_order
            .iter()
            .filter_map(|n| self.resources.get(n))
            .map(|r| MirResource {
                name: r.name.clone(),
                is_extern: r.is_extern,
                readonly: r.readonly,
                size: r.size,
                align: r.align,
                schema_hash: r.schema_hash,
                fields: r.fields.clone(),
                default_bytes: r.default_bytes.clone(),
            })
            .collect()
    }

    pub(crate) fn mir_messages(&self) -> Vec<MirComponent> {
        self.msg_order
            .iter()
            .filter_map(|n| self.messages.get(n))
            .map(|m| MirComponent {
                name: m.name.clone(),
                is_extern: m.is_extern,
                size: m.size,
                align: m.align,
                flags: m.flags,
                schema_hash: m.schema_hash,
                fields: m.fields.clone(),
                default_bytes: m.default_bytes.clone(),
                required_comps: Vec::new(),
            })
            .collect()
    }
}

#[derive(Copy, Clone)]
enum PodDeclKind {
    Component,
    Resource,
    Event,
    Message,
}

pub(crate) fn diag_err(
    code: &'static str,
    span: core::ops::Range<usize>,
    message: impl Into<String>,
    label: impl Into<String>,
    help: Option<&str>,
) -> Diagnostic {
    Diagnostic {
        code,
        severity: Severity::Error,
        span,
        message: message.into(),
        label: label.into(),
        secondary: None,
        help: help.map(str::to_owned),
    }
}

pub(crate) fn has_attr(node: &SyntaxNode, name: &str) -> bool {
    children_of(node, SyntaxKind::Attr)
        .into_iter()
        .any(|a| attr_name(&a) == name)
}

pub(crate) fn attr_name(attr: &SyntaxNode) -> String {
    tokens_non_trivia(attr)
        .into_iter()
        .find(|t| t.kind() == SyntaxKind::Ident)
        .map_or_else(String::new, |t| t.text().to_owned())
}

pub(crate) fn is_expr_kind(kind: SyntaxKind) -> bool {
    matches!(
        kind,
        SyntaxKind::Path
            | SyntaxKind::ParenExpr
            | SyntaxKind::ArrayExpr
            | SyntaxKind::UnaryExpr
            | SyntaxKind::BinaryExpr
            | SyntaxKind::CastExpr
            | SyntaxKind::CallExpr
            | SyntaxKind::FieldExpr
            | SyntaxKind::IndexExpr
            | SyntaxKind::StructLitExpr
            | SyntaxKind::InStateExpr
            | SyntaxKind::SomeExpr
            | SyntaxKind::IfExpr
            | SyntaxKind::MatchExpr
            | SyntaxKind::Block
            | SyntaxKind::ChainExpr
    )
}

pub(crate) fn parse_int_u64(raw: &str) -> Option<(u64, Option<&str>)> {
    let (body, suf) = if let Some(idx) = raw.rfind('_') {
        let candidate = &raw[idx..];
        if matches!(
            candidate,
            "_u8" | "_u16" | "_u32" | "_u64" | "_i8" | "_i16" | "_i32" | "_i64" | "_f32" | "_f64"
        ) {
            (&raw[..idx], Some(candidate))
        } else {
            (raw, None)
        }
    } else {
        (raw, None)
    };
    let clean: String = body.chars().filter(|&c| c != '_').collect();
    let val = if let Some(h) = clean.strip_prefix("0x") {
        u64::from_str_radix(h, 16).ok()?
    } else if let Some(b) = clean.strip_prefix("0b") {
        u64::from_str_radix(b, 2).ok()?
    } else if let Some(o) = clean.strip_prefix("0o") {
        u64::from_str_radix(o, 8).ok()?
    } else {
        clean.parse::<u64>().ok()?
    };
    Some((val, suf))
}

pub(crate) fn parse_float_f64(raw: &str) -> Option<(f64, Option<&str>)> {
    let (body, suf) = if let Some(idx) = raw.rfind('_') {
        let candidate = &raw[idx..];
        if matches!(candidate, "_f32" | "_f64") {
            (&raw[..idx], Some(candidate))
        } else {
            (raw, None)
        }
    } else {
        (raw, None)
    };
    let clean: String = body.chars().filter(|&c| c != '_').collect();
    Some((clean.parse::<f64>().ok()?, suf))
}

pub(crate) fn unescape_str(raw: &str) -> String {
    let inner = raw
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(raw);
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('0') => out.push('\0'),
                Some('\\') => out.push('\\'),
                Some('"') => out.push('"'),
                Some('\'') => out.push('\''),
                Some(o) => out.push(o),
                None => break,
            }
        } else {
            out.push(c);
        }
    }
    out
}

pub(crate) fn binary_op_kind(node: &SyntaxNode) -> Option<SyntaxKind> {
    tokens_non_trivia(node)
        .into_iter()
        .map(|t| t.kind())
        .find(|k| {
            matches!(
                k,
                SyntaxKind::Plus
                    | SyntaxKind::Minus
                    | SyntaxKind::Star
                    | SyntaxKind::Slash
                    | SyntaxKind::Percent
                    | SyntaxKind::EqEq
                    | SyntaxKind::Ne
                    | SyntaxKind::Lt
                    | SyntaxKind::Le
                    | SyntaxKind::Gt
                    | SyntaxKind::Ge
                    | SyntaxKind::AndAnd
                    | SyntaxKind::OrOr
                    | SyntaxKind::Amp
                    | SyntaxKind::Pipe
                    | SyntaxKind::Caret
                    | SyntaxKind::Shl
                    | SyntaxKind::Shr
            )
        })
}

fn after_eq_lit_token(node: &SyntaxNode) -> Option<crate::syntax::SyntaxToken> {
    let mut seen_eq = false;
    for t in tokens_non_trivia(node) {
        if t.kind() == SyntaxKind::Eq {
            seen_eq = true;
        } else if seen_eq
            && matches!(
                t.kind(),
                SyntaxKind::IntLit
                    | SyntaxKind::FloatLit
                    | SyntaxKind::StringLit
                    | SyntaxKind::KwTrue
                    | SyntaxKind::KwFalse
            )
        {
            return Some(t);
        }
    }
    None
}

fn type_mentions_any(ty_node: &SyntaxNode, names: &HashSet<String>) -> bool {
    if names.is_empty() {
        return false;
    }
    ty_node
        .descendants()
        .filter(|n| n.kind() == SyntaxKind::Path)
        .any(|p| names.contains(&path_text(&p)))
}

fn eval_const_cast(src: MirConst, target: &MirType) -> Option<MirConst> {
    match (src, target) {
        (MirConst::Bool(b), MirType::U8) => Some(MirConst::U8(u8::from(b))),
        (MirConst::Bool(b), MirType::I32) => Some(MirConst::I32(i32::from(b))),
        (MirConst::Bool(b), MirType::U32) => Some(MirConst::U32(u32::from(b))),
        (MirConst::F32(v), MirType::F32) => Some(MirConst::F32(v)),
        (MirConst::F32(v), MirType::F64) => Some(MirConst::F64(f64::from(v))),
        (MirConst::F64(v), MirType::F32) => Some(MirConst::F32(v as f32)),
        (MirConst::F64(v), MirType::F64) => Some(MirConst::F64(v)),
        (MirConst::F32(v), t) if t.is_int() => eval_float_to_int(f64::from(v), t),
        (MirConst::F64(v), t) if t.is_int() => eval_float_to_int(v, t),
        (c, MirType::F32) if c.ty().is_int() => Some(MirConst::F32(const_as_i128(&c)? as f32)),
        (c, MirType::F64) if c.ty().is_int() => Some(MirConst::F64(const_as_i128(&c)? as f64)),
        (c, t) if c.ty().is_int() && t.is_int() => {
            let n = const_as_i128(&c)?;
            int_from_i128(n, t)
        }
        _ => None,
    }
}

fn eval_float_to_int(v: f64, target: &MirType) -> Option<MirConst> {
    Some(match target {
        MirType::U8 => MirConst::U8(v as u8),
        MirType::I8 => MirConst::I8(v as i8),
        MirType::U16 => MirConst::U16(v as u16),
        MirType::I16 => MirConst::I16(v as i16),
        MirType::U32 => MirConst::U32(v as u32),
        MirType::I32 => MirConst::I32(v as i32),
        MirType::U64 => MirConst::U64(v as u64),
        MirType::I64 => MirConst::I64(v as i64),
        MirType::Usize => MirConst::Usize(v as usize),
        _ => return None,
    })
}

fn const_as_i128(c: &MirConst) -> Option<i128> {
    Some(match c {
        MirConst::U8(v) => i128::from(*v),
        MirConst::I8(v) => i128::from(*v),
        MirConst::U16(v) => i128::from(*v),
        MirConst::I16(v) => i128::from(*v),
        MirConst::U32(v) => i128::from(*v),
        MirConst::I32(v) => i128::from(*v),
        MirConst::U64(v) => i128::from(*v),
        MirConst::I64(v) => i128::from(*v),
        MirConst::Usize(v) => *v as i128,
        _ => return None,
    })
}

fn int_from_i128(v: i128, target: &MirType) -> Option<MirConst> {
    Some(match target {
        MirType::U8 => MirConst::U8(v as u8),
        MirType::I8 => MirConst::I8(v as i8),
        MirType::U16 => MirConst::U16(v as u16),
        MirType::I16 => MirConst::I16(v as i16),
        MirType::U32 => MirConst::U32(v as u32),
        MirType::I32 => MirConst::I32(v as i32),
        MirType::U64 => MirConst::U64(v as u64),
        MirType::I64 => MirConst::I64(v as i64),
        MirType::Usize => MirConst::Usize(v as usize),
        _ => return None,
    })
}

fn eval_scalar_binary(op: SyntaxKind, lhs: MirConst, rhs: MirConst) -> Option<MirConst> {
    match (lhs, rhs) {
        (MirConst::Bool(a), MirConst::Bool(b)) => Some(match op {
            SyntaxKind::AndAnd => MirConst::Bool(a && b),
            SyntaxKind::OrOr => MirConst::Bool(a || b),
            SyntaxKind::EqEq => MirConst::Bool(a == b),
            SyntaxKind::Ne => MirConst::Bool(a != b),
            _ => return None,
        }),
        (MirConst::F32(a), MirConst::F32(b)) => Some(match op {
            SyntaxKind::Plus => MirConst::F32(a + b),
            SyntaxKind::Minus => MirConst::F32(a - b),
            SyntaxKind::Star => MirConst::F32(a * b),
            SyntaxKind::Slash => MirConst::F32(a / b),
            SyntaxKind::Percent => MirConst::F32(a % b),
            SyntaxKind::EqEq => MirConst::Bool(a == b),
            SyntaxKind::Ne => MirConst::Bool(a != b),
            SyntaxKind::Lt => MirConst::Bool(a < b),
            SyntaxKind::Le => MirConst::Bool(a <= b),
            SyntaxKind::Gt => MirConst::Bool(a > b),
            SyntaxKind::Ge => MirConst::Bool(a >= b),
            _ => return None,
        }),
        (MirConst::F64(a), MirConst::F64(b)) => Some(match op {
            SyntaxKind::Plus => MirConst::F64(a + b),
            SyntaxKind::Minus => MirConst::F64(a - b),
            SyntaxKind::Star => MirConst::F64(a * b),
            SyntaxKind::Slash => MirConst::F64(a / b),
            SyntaxKind::Percent => MirConst::F64(a % b),
            SyntaxKind::EqEq => MirConst::Bool(a == b),
            SyntaxKind::Ne => MirConst::Bool(a != b),
            SyntaxKind::Lt => MirConst::Bool(a < b),
            SyntaxKind::Le => MirConst::Bool(a <= b),
            SyntaxKind::Gt => MirConst::Bool(a > b),
            SyntaxKind::Ge => MirConst::Bool(a >= b),
            _ => return None,
        }),
        (MirConst::Vec2(a), MirConst::Vec2(b)) => Some(match op {
            SyntaxKind::Plus => MirConst::Vec2([a[0] + b[0], a[1] + b[1]]),
            SyntaxKind::Minus => MirConst::Vec2([a[0] - b[0], a[1] - b[1]]),
            SyntaxKind::EqEq => MirConst::Bool(a == b),
            SyntaxKind::Ne => MirConst::Bool(a != b),
            _ => return None,
        }),
        (MirConst::Vec2(a), MirConst::F32(s)) => Some(match op {
            SyntaxKind::Star => MirConst::Vec2([a[0] * s, a[1] * s]),
            SyntaxKind::Slash => MirConst::Vec2([a[0] / s, a[1] / s]),
            _ => return None,
        }),
        (MirConst::Vec3(a), MirConst::Vec3(b)) => Some(match op {
            SyntaxKind::Plus => MirConst::Vec3([a[0] + b[0], a[1] + b[1], a[2] + b[2]]),
            SyntaxKind::Minus => MirConst::Vec3([a[0] - b[0], a[1] - b[1], a[2] - b[2]]),
            SyntaxKind::EqEq => MirConst::Bool(a == b),
            SyntaxKind::Ne => MirConst::Bool(a != b),
            _ => return None,
        }),
        (MirConst::Vec3(a), MirConst::F32(s)) => Some(match op {
            SyntaxKind::Star => MirConst::Vec3([a[0] * s, a[1] * s, a[2] * s]),
            SyntaxKind::Slash => MirConst::Vec3([a[0] / s, a[1] / s, a[2] / s]),
            _ => return None,
        }),
        (MirConst::Vec4(a), MirConst::Vec4(b)) => Some(match op {
            SyntaxKind::Plus => {
                MirConst::Vec4([a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]])
            }
            SyntaxKind::Minus => {
                MirConst::Vec4([a[0] - b[0], a[1] - b[1], a[2] - b[2], a[3] - b[3]])
            }
            SyntaxKind::EqEq => MirConst::Bool(a == b),
            SyntaxKind::Ne => MirConst::Bool(a != b),
            _ => return None,
        }),
        (MirConst::Vec4(a), MirConst::F32(s)) => Some(match op {
            SyntaxKind::Star => MirConst::Vec4([a[0] * s, a[1] * s, a[2] * s, a[3] * s]),
            SyntaxKind::Slash => MirConst::Vec4([a[0] / s, a[1] / s, a[2] / s, a[3] / s]),
            _ => return None,
        }),
        (l, r) if l.ty() == r.ty() && l.ty().is_int() => {
            let ty = l.ty();
            let a = const_as_i128(&l)?;
            let b = const_as_i128(&r)?;
            let bits = ty.size().saturating_mul(8).max(1);
            match op {
                SyntaxKind::EqEq => Some(MirConst::Bool(a == b)),
                SyntaxKind::Ne => Some(MirConst::Bool(a != b)),
                SyntaxKind::Lt => Some(MirConst::Bool(a < b)),
                SyntaxKind::Le => Some(MirConst::Bool(a <= b)),
                SyntaxKind::Gt => Some(MirConst::Bool(a > b)),
                SyntaxKind::Ge => Some(MirConst::Bool(a >= b)),
                SyntaxKind::Plus => int_from_i128(a.wrapping_add(b), &ty),
                SyntaxKind::Minus => int_from_i128(a.wrapping_sub(b), &ty),
                SyntaxKind::Star => int_from_i128(a.wrapping_mul(b), &ty),
                SyntaxKind::Slash => {
                    if b == 0 {
                        None
                    } else {
                        int_from_i128(a.wrapping_div(b), &ty)
                    }
                }
                SyntaxKind::Percent => {
                    if b == 0 {
                        None
                    } else {
                        int_from_i128(a.wrapping_rem(b), &ty)
                    }
                }
                SyntaxKind::Amp => int_from_i128(a & b, &ty),
                SyntaxKind::Pipe => int_from_i128(a | b, &ty),
                SyntaxKind::Caret => int_from_i128(a ^ b, &ty),
                SyntaxKind::Shl => {
                    let sh = (b as u32) % bits;
                    int_from_i128(a.wrapping_shl(sh), &ty)
                }
                SyntaxKind::Shr => {
                    let sh = (b as u32) % bits;
                    int_from_i128(a.wrapping_shr(sh), &ty)
                }
                _ => None,
            }
        }
        _ => None,
    }
}
