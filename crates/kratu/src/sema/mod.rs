//! Semantic analysis, deterministic `#[repr(C)]` POD layout solving, `fsm` desugaring,
//! and MIR lowering handoff for Kratu v0.1.
//!
//! # Intent
//! Transform a lossless syntax tree (`ParseOutput`) and host schema (`HostSchema`) into a
//! statically verified `MirModule`—proving termination, ECS borrow disjointness, read-only host
//! safety, `@par` data-race freedom, exhaustive pattern matching, and exact `#[repr(C)]` memory
//! layouts before any JIT code or Rust code is emitted.
//!
//! # How It Delivers
//! Parsing produces a **lossless Concrete Syntax Tree (CST)** (`rowan::SyntaxNode`) that knows
//! *syntax* ("there is an identifier followed by `{ ... }`"), but not *meaning* ("is that
//! identifier a declared component, what byte offset does each field live at, and is this `@par`
//! loop thread-safe?").
//!
//! `crates/kratu/src/sema` answers those questions in **five linear passes** before handing its
//! resolved side-tables to `mir::lower` and the 4 ECS MIR optimization passes:
//!
//! ```text
//! ParseOutput (lossless CST) + HostSchema (Bevy host components/resources/extern fns)
//!   │
//!   ├─► Pre-check: Advisory script-length lint (`W0101`) + module name
//!   ├─► Pass 1 (collect_pass_1): Forward declarations & shallow symbols
//!   │     use, extern, tag, relation, enum, state/substate, fsm header, sys names
//!   ├─► Pass 2 (collect_pass_2): Dependency-ordered POD layout & constant solving
//!   │     scalar consts ─► structs ─► struct consts ─► component/resource/event/message
//!   │       ─► require(...) validation ─► helper fn signatures
//!   ├─► Pass 3 (check_fn_recursion): 3-color DFS over local fn call graph (E0206)
//!   ├─► Pass 4 (check::check_bodies): Full type, borrow, effect & chain checking
//!   ├─► Pass 5 (emit_unused_warnings): Dead-code lint sweep (W0102)
//!   └─► If 0 errors: mir::lower::lower_module(&root, &ctx) ─► mir::passes::run_passes(&mut mir)
//! ```
//!
//! # Constraints & Order of Operations
//! - **Parse-first gate:** [`analyze`] and [`analyze_with_warnings`] abort immediately if
//!   `ParseOutput::diagnostics` contains any `Severity::Error` so sema never cascades on broken CSTs.
//! - **Dependency order in Pass 2:** Scalar/array-length `const`s resolve *before* `struct`s (so
//!   `[T; N]` fields can reference `N`), while struct-typed `const`s resolve *after* `struct` layouts.
//! - **Zero-error MIR handoff:** If Pass 1–4 emitted any `Severity::Error`, [`analyze`] returns
//!   `Err(errors)` without lowering partial/invalid IR to MIR.
//!
//! # Outcomes
//! Returns `Ok((MirModule, Vec<Diagnostic>))` (warnings `W0101`–`W0104`) on success, or
//! `Err(Vec<Diagnostic>)` with exact UTF-8 byte spans and fix-it hints (`E0101`–`E0405`).
//!
//! # Example
//! ```
//! let parsed = kratu::parse("module demo;\ncomponent Vel { v: f32 = 1.0 }\nsys go { query(v: &Vel).count(); }\nschedule Update { go }\n");
//! let (mir, warnings) = kratu::sema::analyze_with_warnings(&parsed, &kratu::HostSchema::default()).unwrap();
//! assert!(warnings.is_empty());
//! assert_eq!(mir.components[0].size, 4);
//! ```
//!
//! ## Submodule Map
//!
//! - `mod.rs` (this file): Public API ([`analyze`], [`analyze_with_warnings`]), `SemaCtx` state &
//!   side-tables, Passes 1–3 & 5, and compact diagnostic helpers.
//! - `cst.rs`: Lossless CST helpers (`ExprRef`, `SpanKey`, literal decoders, attribute queries).
//! - `builtins.rs`: Data-driven tables for built-in types, vector constants, math intrinsics,
//!   `debug::gizmo_*` signatures, binary operator classes, and built-in methods.
//! - `layout.rs`: Deterministic `#[repr(C)]` POD layout solver (`_kalpa_pad_N`), `Option<T>`
//!   niche sizing, and compile-time DoS guards (`MAX_ARRAY_LEN`, `MAX_POD_BYTES`, DAG weight).
//! - `const_eval.rs`: Constant evaluator (`ConstVal`), repeat-count solver, and `default_bytes`
//!   serialization.
//! - `check.rs`: Pass 4 body checker for `fn`, `sys`, `on`, `schedule`, statements, and `spawn`/field initializers.
//! - `expr.rs`: L-value mutability checks, expression typing, operators, calls, methods, `if let`
//!   optional-column aliasing, and `match` exhaustiveness (`E0112`).
//! - `query.rs`: Fluent `query(...)` / `messages<M>()` chain validator, `fsm` transition checker,
//!   Auto-`@par` rules, 63-column ABI cap, and nested `.entity(id)` disjoint-borrow checks.
//!
//! ---
//!
//! ## Deterministic `#[repr(C)]` POD Layout & `_kalpa_pad_N` Padding
//!
//! Every Kratu `struct`, `component`, `resource`, `event`, and `message` uses C-ABI layout so
//! Cranelift JIT code and Bevy's Rust runtime share raw memory identically. `layout::solve_field_block`
//! aligns each field via `align_up(offset, field.align)` and inserts explicit zeroed `_kalpa_pad_N`
//! fields for every inter-field and tail alignment gap:
//!
//! ```text
//! component Example {
//!     flag:  u8  = 1,       // size 1, align 1
//!     speed: f32 = 5.0,     // size 4, align 4  (needs 3 B pad before offset 4!)
//!     kind:  u8  = 2,       // size 1, align 1  (needs 3 B tail pad to align 4!)
//! }
//!
//! Byte offset:  0     1     2     3     4     5     6     7     8     9    10    11
//!              ┌─────┬─────────────────┬───────────────────────┬─────┬─────────────┐
//!              │flag │ _kalpa_pad_0[3] │      speed (f32)      │kind │_kalpa_pad_1 │
//!              │0x01 │  00   00   00   │   00   00   A0   40   │0x02 │  00  00  00 │
//!              └─────┴─────────────────┴───────────────────────┴─────┴─────────────┘
//!              size = 12 B, align = 4 B, schema_hash = FNV-1a(name, size, align, flags, user fields)
//! ```
//!
//! - `@no_pad` rejects any implicit inter-field or tail gap (`E0104`).
//! - Dense components `> 64 B` (one CPU cache line) trigger `W0104` unless marked `@sparse`.
//! - `_kalpa_pad_N` fields are excluded from `schema_hash` computation and user field lookups.
//!
//! ---
//!
//! ## `Option<T>` Niche Selection (POD ABI)
//!
//! ```text
//! ┌──────────────────┬──────┬───────┬───────────────────────────────────────────────┐
//! │ Kratu Type       │ Size │ Align │ Physical Byte Encoding                        │
//! ├──────────────────┼──────┼───────┼───────────────────────────────────────────────┤
//! │ Option<Entity>   │  8 B │  8 B  │ EntityNiche: 0_u64 = None, non-zero = Some(e) │
//! │ Option<bool>     │  1 B │  1 B  │ BoolNiche:   0 = false, 1 = true, 2 = None    │
//! │ Option<MyEnum>   │  1 B │  1 B  │ EnumNiche:   0..=254 = variant, 255 = None*   │
//! │ Option<Other T>  │ pad  │  a(T) │ PodTag: { is_some: u8 (0|1), _pad, value: T } │
//! └──────────────────┴──────┴───────┴───────────────────────────────────────────────┘
//! * `E0105` rejects `Option<MyEnum>` if `MyEnum` has >255 variants or explicit discriminant `255`.
//! ```
//!
//! ---
//!
//! ## `fsm` Desugaring Model
//!
//! An `fsm Name for entity query(...) { ... }` declaration is pure syntactic sugar:
//! 1. **Pass 1 (`collect_fsm_header`):** Registers `Name` as a 1-byte dense `#[repr(u8)]`
//!    component (`default_bytes = [default_variant]`) *and* as a `MirType::Enum`.
//! 2. **Pass 4 (`query::check_fsm`):** Checks every `transition From -> To when ... [do |c| ...]`
//!    against the single header query plus an implicit mutable `__fsm_state` column.
//! 3. **MIR Lowering:** Lowers into one fused system scheduled in `FixedUpdate` by default.
//!
//! ---
//!
//! ## Diagnostic Code Reference
//!
//! | Code | Severity | Meaning |
//! |------|----------|---------|
//! | `E0001` | Error | Lexical error (`syntax::lexer`) |
//! | `E0002` | Error | Syntax / placement error (`break`/`continue` outside `for`, missing `OnEnter` state) |
//! | `E0101` | Error | Unknown / undeclared symbol (type, component, resource, event, message, state, fn, key) |
//! | `E0102` | Error | Type mismatch, bad arity, non-const repeat count, or unevaluable `const` |
//! | `E0103` | Error | Forbidden non-POD type (`String`, `Vec`, `usize` in stored fields, etc.) |
//! | `E0104` | Error | POD layout / size violation (`@no_pad` gap, `MAX_ARRAY_LEN`, `MAX_POD_BYTES`, `InlineStr`) |
//! | `E0105` | Error | Enum discriminant out of `0..=255`, duplicate discriminant, or `Option<Enum>` using `255` |
//! | `E0106` | Error | Unknown field, unknown method, or invalid vector swizzle |
//! | `E0107` | Error | Invalid `substate` parent (`State::Variant` missing or undeclared) |
//! | `E0108` | Error | Unknown state variant in an `fsm` `transition From -> To` |
//! | `E0109` | Error | Multiple `@default` attributes on a `state`, `substate`, or `fsm` |
//! | `E0111` | Error | Array length mismatch or string literal exceeding `InlineStr<N>` capacity |
//! | `E0112` | Error | Non-exhaustive `match` expression |
//! | `E0201` | Error | Conflicting ECS borrow (resource, query term, nested `.entity(id)`, send+read message) |
//! | `E0202` | Error | `@par` violation (`&mut` resource write, `send`/`.send`, `.reduce`, `messages<M>()`) |
//! | `E0203` | Error | Query exceeds 63-column `ChunkView` dirty-bitmask ABI limit |
//! | `E0204` | Error | ECS query or command used inside a pure helper `fn` |
//! | `E0205` | Error | Forbidden unbounded `while` / `loop` (`syntax::parser`) |
//! | `E0206` | Error | Recursive helper `fn` call cycle |
//! | `E0207` | Error | Malformed fluent chain (missing sink, multiple sinks, or out-of-order clause) |
//! | `E0208` | Error | Invalid `once` placement inside `chain` or with `before`/`after`/`when` modifiers |
//! | `E0301` | Error | Unresolved identifier, shorthand field, query column, or module self-import |
//! | `E0302` | Error | Mutating an immutable local, `&T` borrow, or read-only host component/resource/relation |
//! | `E0303` | Error | Duplicate top-level declaration, enum variant, or struct/component field |
//! | `E0401` | Error | `extern fn` signature disagrees with registered `HostFnSig` |
//! | `E0402` | Error | Invalid log format placeholder count/type or invalid `debug::gizmo_*` call |
//! | `E0403` | Error | Global `event` vs targeted `entity event` mismatch in `on` or `trigger` |
//! | `E0405` | Error | Internal frontend invariant failure (e.g. missing CST root) |
//! | `W0101` | Warning | Advisory script-length lint |
//! | `W0102` | Warning | Unused local variable, declaration, or unscheduled `sys` |
//! | `W0103` | Warning | `spawn { ... }` inside a `for` loop (prefer `spawn_batch`) |
//! | `W0104` | Warning | Dense component exceeds 64-byte cache-line budget |

mod builtins;
mod check;
mod const_eval;
mod cst;
mod expr;
mod layout;
mod query;

pub(crate) use const_eval::{ConstVal, RepeatCountEval};
pub(crate) use cst::{
    ExprRef, SpanKey, binary_op_kind, expr_children, expr_children_after_lparen,
    expr_children_iter, has_attr, is_expr_kind, key_of, non_trivia_tokens, nth_expr_child,
    parse_float_f64, parse_int_u64, paths_before_lparen, token_key, two_expr_children,
    unescape_str,
};

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use kalpa_abi::{
    COMP_FLAG_DENSE, COMP_FLAG_ENTITY_EVENT, COMP_FLAG_GLOBAL_EVENT, COMP_FLAG_MESSAGE,
    COMP_FLAG_RELATION, COMP_FLAG_RESOURCE, COMP_FLAG_SPARSE,
};

use cst::{first_ident, first_ident_name_span, token_span, type_mentions_any};

use crate::diagnostic::{Diagnostic, Severity};
use crate::mir::types::{
    HostFieldSchema, HostFnSig, HostSchema, HostTypeSchema, MirComponent, MirConst, MirEvent,
    MirField, MirModule, MirResource, MirState, MirType, compute_schema_hash,
};
use crate::mir::{lower, passes};
use crate::syntax::{
    ParseOutput, SyntaxKind, SyntaxNode, children_of, first_child, path_text, span_of,
    tokens_non_trivia,
};

/// Internal semantic type representation keeping `MirType::Unit` strict while allowing
/// non-cascading error recovery (`Error`) and diverging control flow (`Never`) inside `sema`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum SemaTy {
    Known(MirType),
    Never,
    Error,
}

impl SemaTy {
    pub(super) fn unit() -> Self {
        Self::Known(MirType::Unit)
    }

    pub(super) fn is_error(&self) -> bool {
        matches!(self, Self::Error)
    }

    pub(super) fn is_never(&self) -> bool {
        matches!(self, Self::Never)
    }

    pub(super) fn into_mir(self) -> MirType {
        match self {
            Self::Known(ty) => ty,
            Self::Never | Self::Error => MirType::Unit,
        }
    }

    pub(super) fn as_known(&self) -> Option<&MirType> {
        match self {
            Self::Known(ty) => Some(ty),
            Self::Never | Self::Error => None,
        }
    }

    pub(super) fn is_int(&self) -> bool {
        matches!(self, Self::Known(ty) if ty.is_int())
    }

    pub(super) fn canonical_name(&self) -> String {
        match self {
            Self::Known(ty) => ty.canonical_name(),
            Self::Never => "!".into(),
            Self::Error => "<error>".into(),
        }
    }
}

/// Analyzes a [`ParseOutput`] against [`HostSchema`] and produces an optimized [`MirModule`].
///
/// # Intent
/// Convenience wrapper around [`analyze_with_warnings`] when the caller only needs fatal errors
/// or the compiled [`MirModule`] (ignoring `W0101`–`W0104` lints).
///
/// # How It Delivers
/// Delegates directly to [`analyze_with_warnings`] and discards the warning vector on `Ok`.
///
/// # Constraints & Order of Operations
/// Aborts before semantic analysis if `parse.diagnostics` contains any [`Severity::Error`].
///
/// # Outcomes
/// Returns `Ok(MirModule)` or `Err(Vec<Diagnostic>)`.
pub fn analyze(parse: &ParseOutput, schema: &HostSchema) -> Result<MirModule, Vec<Diagnostic>> {
    analyze_with_warnings(parse, schema).map(|(mir, _)| mir)
}

/// Analyzes a [`ParseOutput`] against [`HostSchema`], returning both the optimized [`MirModule`]
/// and any non-fatal compiler warnings (`W0101`–`W0104`).
///
/// # Intent
/// Provide the full frontend-to-middle-end driver used by `kratu::analyze`, `kratu_lsp`, and
/// test harnesses that inspect both errors and non-fatal lints.
///
/// # How It Delivers
/// 1. Checks `parse.diagnostics` for parse errors; if non-empty, returns them immediately.
/// 2. Extracts `parse.root()` (emitting `E0405` if missing).
/// 3. Runs `SemaCtx::collect_and_check` (5 semantic passes).
/// 4. If no `Severity::Error` was recorded, runs `mir::lower::lower_module` and `mir::passes::run_passes`.
///
/// # Constraints & Order of Operations
/// Warnings (`W0101`–`W0104`) never block MIR lowering or live hot-reload; only `Severity::Error`
/// aborts compilation.
///
/// # Outcomes
/// Returns `Ok((MirModule, warnings))` or `Err(errors)`.
#[cfg_attr(feature = "profiling", hotpath::measure)]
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

    let warnings = ctx
        .diags
        .into_iter()
        .filter(|d| d.severity == Severity::Warning)
        .collect();
    Ok((mir, warnings))
}

/// Solved metadata for a local or host-extern component, tag, relation, resource, or message.
#[derive(Clone, Debug)]
pub(crate) struct TypeDefInfo {
    /// Canonical Kratu type name.
    pub(crate) name: String,
    /// `true` if imported from `HostSchema` via `extern`.
    pub(crate) is_extern: bool,
    /// `true` for zero-sized `tag Name;` declarations.
    pub(crate) is_tag: bool,
    /// `true` for user-declared `relation Name;` (`COMP_FLAG_RELATION`, 8 B `target: Entity`).
    pub(crate) is_relation: bool,
    /// `true` for `@sparse` components (`COMP_FLAG_SPARSE`).
    pub(crate) sparse: bool,
    /// `true` for immutable host types, `ChildOf`, and `relation`s (`E0302` on `&mut`).
    pub(crate) readonly: bool,
    /// Total `#[repr(C)]` byte size (`0` for tags).
    pub(crate) size: u32,
    /// Total `#[repr(C)]` alignment (`1` for tags).
    pub(crate) align: u32,
    /// ABI `COMP_FLAG_*` bitflags.
    pub(crate) flags: u32,
    /// Canonical 64-bit FNV-1a schema hash (`0` skips check on unpinned host externs).
    pub(crate) schema_hash: u64,
    /// Solved fields including `_kalpa_pad_N` gaps.
    pub(crate) fields: Vec<MirField>,
    /// Pre-baked `default_bytes` image of length `size` (or empty if ZST).
    pub(crate) default_bytes: Vec<u8>,
    /// Component names listed in `require(...)` (`MirComponent::required_comps`).
    pub(crate) required_comps: Vec<String>,
    /// Source span of the declaration (used for `W0102` and `E0303` secondary notes).
    pub(crate) decl_span: Range<usize>,
}

impl TypeDefInfo {
    /// Constructs a module-local POD [`TypeDefInfo`] and computes its canonical FNV-1a `schema_hash`.
    fn local(
        name: String,
        size: u32,
        align: u32,
        flags: u32,
        fields: Vec<MirField>,
        default_bytes: Vec<u8>,
        decl_span: Range<usize>,
    ) -> Self {
        let schema_hash = compute_schema_hash(&name, size, align, flags, &fields);
        Self {
            name,
            is_extern: false,
            is_tag: false,
            is_relation: false,
            sparse: flags == COMP_FLAG_SPARSE,
            readonly: false,
            size,
            align,
            flags,
            schema_hash,
            fields,
            default_bytes,
            required_comps: Vec::new(),
            decl_span,
        }
    }

    /// Views this POD type as a [`MirType::Struct`] for expression and query typing.
    pub(super) fn to_struct_type(&self) -> MirType {
        MirType::Struct {
            name: self.name.clone(),
            size: self.size,
            align: self.align,
            fields: self.fields.clone(),
        }
    }

    /// Projects this component or message into its frozen MIR descriptor.
    fn to_mir_component(&self, include_reqs: bool) -> MirComponent {
        MirComponent {
            name: self.name.clone(),
            is_extern: self.is_extern,
            size: self.size,
            align: self.align,
            flags: self.flags,
            schema_hash: self.schema_hash,
            fields: self.fields.clone(),
            default_bytes: self.default_bytes.clone(),
            required_comps: if include_reqs {
                self.required_comps.clone()
            } else {
                Vec::new()
            },
            enum_variants: None,
        }
    }
}

/// Signature of a pure module-local helper `fn`.
#[derive(Clone, Debug)]
pub(crate) struct FnSigInfo {
    /// Ordered `(param_name, param_type)` pairs.
    pub(crate) params: Vec<(String, MirType)>,
    /// Return type (`MirType::Unit` for void helpers).
    pub(crate) ret: MirType,
    /// Source span of the `fn` header (for `W0102` unused diagnostics).
    pub(crate) decl_span: Range<usize>,
}

/// Solved descriptor for a global `event` or targeted `entity event`.
#[derive(Clone, Debug)]
pub(crate) struct EventInfo {
    /// Frozen MIR event descriptor (including `is_entity_event` and `default_bytes`).
    pub(crate) def: MirEvent,
    /// Declaration span (for `W0102` unused-event warnings).
    pub(crate) decl_span: Range<usize>,
}

impl EventInfo {
    /// Views this event payload as a [`MirType::Struct`] for observer bindings and `trigger` literals.
    pub(super) fn to_struct_type(&self) -> MirType {
        MirType::Struct {
            name: self.def.name.clone(),
            size: self.def.size,
            align: self.def.align,
            fields: self.def.fields.clone(),
        }
    }
}

/// Desugared enum metadata for an `fsm Name { ... }` declaration.
#[derive(Clone, Debug)]
pub(crate) struct FsmInfo {
    /// `(variant_name, u8_discriminant)` pairs in declaration order.
    pub(crate) variants: Vec<(String, u8)>,
    /// `@default` variant discriminant (or `0` when omitted).
    pub(crate) default_variant: u32,
    /// Synthesized `MirType::Enum` shared by the 1-byte FSM component and `match` lowering.
    pub(crate) enum_ty: MirType,
}

/// Resolved target of a `CallExpr` recorded in `SemaCtx::call_targets` for zero-recomputation lowering.
#[derive(Clone, Debug)]
pub(crate) enum CallTarget {
    /// One of the 12 built-in math intrinsics (`abs`, `sin`, `dot`, `mix`, ...).
    MathIntrinsic(crate::mir::IntrinsicKind),
    /// Vector/quaternion constructor (`vec2`, `vec3`, `vec4`, `quat`).
    VecCtor(MirType),
    /// Direct-linked C-ABI host leaf declared via `extern fn`.
    ExternFn(HostFnSig),
    /// Module-local non-recursive pure helper `fn`.
    HelperFn {
        /// Helper function name.
        name: String,
        /// Return type.
        ret: MirType,
    },
}

/// Resolved target of a method call `FieldExpr` recorded in `SemaCtx::method_targets`.
#[derive(Clone, Debug)]
pub(crate) enum MethodTarget {
    /// `Option<T>` method (`.is_some()`, `.is_none()`, `.unwrap_or(...)`).
    Option(crate::mir::OptionMethodKind, MirType),
    /// `InlineStr<N>` method (`.len()`, `.is_empty()`).
    InlineStr(crate::mir::InlineStrMethodKind, u32),
    /// `InputSnapshot` key/mouse query (`.is_pressed`, `.just_pressed`, `.mouse_pressed`).
    Input(u32, crate::mir::InputMethodKind, u32),
    /// `GlobalTransform` read-only accessor (`.translation()`, `.forward()`, `.right()`, `.up()`).
    GlobalTransform(crate::mir::GlobalTransformMethodKind),
}

/// Central semantic-analysis context and side-table registry shared with `mir::lower`.
///
/// # Intent
/// Hold every resolved declaration table (`components`, `resources`, `structs`, `enums`, `states`,
/// `events`, `messages`, `consts`, `helper_fns`, `fsms`) alongside span-keyed expression side-tables
/// so `mir::lower` can translate the CST in one deterministic pass without re-running type
/// inference.
pub(crate) struct SemaCtx<'a> {
    pub(crate) schema: &'a HostSchema,
    pub(crate) source: &'a str,
    pub(crate) diags: Vec<Diagnostic>,
    pub(crate) module_name: String,
    pub(crate) imports: Vec<String>,
    pub(crate) top_names: HashMap<String, Range<usize>>,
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
    pub(crate) consts: HashMap<String, (MirType, MirConst, Range<usize>)>,
    pub(crate) const_vals: HashMap<String, (MirType, ConstVal, Range<usize>)>,
    pub(crate) helper_fns: HashMap<String, FnSigInfo>,
    pub(crate) extern_fns: HashMap<String, HostFnSig>,
    pub(crate) extern_systems: HashSet<String>,
    pub(crate) extern_sets: HashSet<String>,
    pub(crate) local_systems: HashMap<String, Range<usize>>,
    pub(crate) fsms: HashMap<String, FsmInfo>,
    pub(crate) used_items: HashSet<String>,
    pub(crate) scheduled_systems: HashSet<String>,
    pub(crate) schedule_sets: HashSet<String>,
    // Side-tables keyed by CST SpanKey / token range for zero-recomputation MIR lowering.
    pub(crate) expr_types: HashMap<SpanKey, MirType>,
    pub(crate) token_types: HashMap<(u32, u32), MirType>,
    pub(crate) expr_consts: HashMap<SpanKey, MirConst>,
    pub(crate) call_targets: HashMap<SpanKey, CallTarget>,
    pub(crate) method_targets: HashMap<SpanKey, MethodTarget>,
    pub(crate) query_opt_aliases: HashMap<SpanKey, String>,
    pub(crate) res_access_indices: HashMap<SpanKey, u32>,
    pub(crate) swizzle_lvalues: HashSet<SpanKey>,
}

/// Category of a `HostTypeSchema` imported via `extern` or pre-seeded as built-in (`ChildOf`).
#[derive(Copy, Clone)]
enum HostItemKind {
    /// `extern component ...`
    Component,
    /// `extern resource ...`
    Resource,
    /// `extern [entity] event ...`
    Event { is_entity: bool },
    /// `extern message ...`
    Message,
}

impl HostItemKind {
    /// Maps an `extern` keyword token pair to its [`HostItemKind`].
    fn from_kw(kw: &str, is_entity_ev: bool) -> Option<Self> {
        Some(match kw {
            "component" => Self::Component,
            "resource" => Self::Resource,
            "event" => Self::Event {
                is_entity: is_entity_ev,
            },
            "message" => Self::Message,
            _ => return None,
        })
    }

    /// Returns `(kratu_keyword, host_schema_field)` for clear `E0101` error messages.
    fn label_and_schema(self) -> (&'static str, &'static str) {
        match self {
            Self::Component => ("component", "HostSchema::components"),
            Self::Resource => ("resource", "HostSchema::resources"),
            Self::Event { .. } => ("event", "HostSchema::events"),
            Self::Message => ("message", "HostSchema::messages"),
        }
    }

    /// Projects the matching slice from [`HostSchema`].
    fn schema_slice(self, schema: &HostSchema) -> &[HostTypeSchema] {
        match self {
            Self::Component => &schema.components,
            Self::Resource => &schema.resources,
            Self::Event { .. } => &schema.events,
            Self::Message => &schema.messages,
        }
    }
}

/// Kind of user-declared POD block (`component`, `resource`, `event`, `message`).
#[derive(Copy, Clone)]
enum PodDeclKind {
    Component,
    Resource,
    Event,
    Message,
}

/// 3-color DFS node state for helper-function recursion cycle detection (`E0206`).
#[derive(Copy, Clone, PartialEq, Eq)]
enum VisitState {
    /// Currently on the active DFS stack (re-entering indicates a cycle).
    Visiting,
    /// Subgraph fully checked and known acyclic.
    Visited,
}

impl<'a> SemaCtx<'a> {
    /// Initializes an empty `SemaCtx` and pre-seeds Bevy's built-in read-only `ChildOf` component.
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

        // Pre-seed Bevy's built-in `ChildOf` component even when omitted from minimal test schemas.
        // `is_relation` stays `false` in MIR so `ChildOf` resolves via `RESOLVE_KIND_COMP`.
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
                fields: vec![HostFieldSchema {
                    name: "parent".into(),
                    ty: MirType::Entity,
                    offset: 0,
                    size: 8,
                    align: 8,
                    readonly: true,
                }],
                default_bytes: vec![0; 8],
            });
        ctx.insert_host_type(&child_of, HostItemKind::Component, 0..0, false);
        ctx
    }

    // --- Compact, domain-typed diagnostic builders ---

    /// Pushes a fatal compiler error without a `= help:` hint.
    pub(super) fn err(
        &mut self,
        code: &'static str,
        span: Range<usize>,
        msg: impl Into<String>,
        label: impl Into<String>,
    ) {
        self.diags.push(diag_err(code, span, msg, label, None));
    }

    /// Pushes a fatal compiler error with an actionable `= help:` fix-it suggestion.
    pub(super) fn err_help(
        &mut self,
        code: &'static str,
        span: Range<usize>,
        msg: impl Into<String>,
        label: impl Into<String>,
        help: &str,
    ) {
        self.diags
            .push(diag_err(code, span, msg, label, Some(help)));
    }

    /// Pushes a fatal compiler error that also highlights an earlier conflicting span.
    pub(super) fn err_with_secondary(
        &mut self,
        code: &'static str,
        span: Range<usize>,
        msg: impl Into<String>,
        label: impl Into<String>,
        secondary: (Range<usize>, &str),
        help: Option<&str>,
    ) {
        self.diags.push(Diagnostic {
            code,
            severity: Severity::Error,
            span,
            message: msg.into(),
            label: label.into(),
            secondary: Some((secondary.0, secondary.1.to_owned())),
            help: help.map(str::to_owned),
        });
    }

    /// Emits `E0101` for an unknown declared item (`type`, `component`, `resource`, `event`, ...).
    pub(super) fn err_unknown(&mut self, span: Range<usize>, kind: &str, name: &str) {
        self.err(
            "E0101",
            span,
            format!("unknown {kind} `{name}`"),
            format!("undeclared {kind}"),
        );
    }

    /// Emits `E0106` for an unknown struct/component/message field access or initializer.
    pub(super) fn err_field(&mut self, span: Range<usize>, owner: &str, field: &str) {
        self.err(
            "E0106",
            span,
            format!("unknown field `{field}` on `{owner}`"),
            "no such field",
        );
    }

    /// Emits `E0102` for a type mismatch between `expected` and `found`.
    pub(super) fn err_mismatch(
        &mut self,
        span: Range<usize>,
        context: &str,
        expected: &MirType,
        found: &MirType,
        label: &str,
    ) {
        let msg = format!(
            "{context}: expected `{}`, found `{}`",
            expected.canonical_name(),
            found.canonical_name()
        );
        self.err("E0102", span, msg, label);
    }

    /// Pushes a non-fatal compiler warning (`W0101`–`W0104`).
    pub(super) fn warn(
        &mut self,
        code: &'static str,
        span: Range<usize>,
        msg: impl Into<String>,
        label: impl Into<String>,
        help: &str,
    ) {
        self.diags.push(Diagnostic {
            code,
            severity: Severity::Warning,
            span,
            message: msg.into(),
            label: label.into(),
            secondary: None,
            help: Some(help.to_owned()),
        });
    }

    /// Marks `name` as used if it is a declared component, or emits `E0101` with `context`.
    pub(super) fn require_component(
        &mut self,
        name: &str,
        span: Range<usize>,
        context: &str,
    ) -> bool {
        if self.components.contains_key(name) {
            self.used_items.insert(name.to_owned());
            true
        } else {
            self.err(
                "E0101",
                span,
                format!("unknown component `{name}` {context}"),
                "undeclared component",
            );
            false
        }
    }

    // --- 5-Pass Pipeline Driver ---

    /// Runs the advisory script-length lint (`W0101`) followed by Semantic Passes 1 through 5.
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    fn collect_and_check(&mut self, root: &SyntaxNode) {
        let lines = self.source.lines().count();
        if lines > 300 {
            self.warn(
                "W0101",
                0..self.source.len().min(1),
                "script exceeds the 300-line Kratu complexity ceiling",
                format!("file has {lines} lines (budget <= 300)"),
                "split into focused modules via `use` or graduate hot logic to native Rust",
            );
        }
        if let Some(mod_path) = first_child(root, SyntaxKind::Path) {
            self.module_name = path_text(&mod_path);
        }

        self.collect_pass_1(root);
        self.collect_pass_2(root);
        self.check_fn_recursion(root);
        check::check_bodies(self, root);
        self.emit_unused_warnings();
    }

    /// Registers a top-level item name, emitting `E0303` with secondary span if already declared.
    pub(super) fn register_top_name(&mut self, name: &str, span: Range<usize>) -> bool {
        if let Some(prev) = self.top_names.get(name).cloned() {
            let msg = format!("duplicate declaration `{name}` in module");
            let help = Some("rename the duplicate declaration");
            self.err_with_secondary(
                "E0303",
                span,
                msg,
                "redeclared here",
                (prev, "first declared here"),
                help,
            );
            false
        } else {
            self.top_names.insert(name.to_owned(), span);
            true
        }
    }

    // --- Pass 1: Forward Declarations & Shallow Symbols ---

    /// Pass 1: imports, `extern` bindings, zero-sized tags, relations, enums, states/substates,
    /// `fsm` headers, and local `sys` names (order-independent so later passes can resolve forward refs).
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    fn collect_pass_1(&mut self, root: &SyntaxNode) {
        let mut substates = Vec::new();
        for child in root.children() {
            match child.kind() {
                SyntaxKind::UseDecl => self.collect_use(&child),
                SyntaxKind::ExternDecl => self.collect_extern(&child),
                SyntaxKind::TagDecl => self.collect_tags(&child),
                SyntaxKind::RelDecl => self.collect_relation(&child),
                SyntaxKind::EnumDecl => self.collect_enum(&child),
                SyntaxKind::StateDecl => self.collect_state(&child, false),
                SyntaxKind::SubStateDecl => substates.push(child),
                SyntaxKind::FsmDecl => self.collect_fsm_header(&child),
                SyntaxKind::SysDecl => {
                    if let Some((name, sp)) = first_ident_name_span(&child)
                        && self.register_top_name(&name, sp.clone())
                    {
                        self.local_systems.insert(name, sp);
                    }
                }
                _ => {}
            }
        }
        // Resolve `substate` declarations topologically after all `state` declarations so
        // forward-declared parent states/substates work in any declaration order.
        while !substates.is_empty() {
            let (ready, rest): (Vec<_>, Vec<_>) = substates.into_iter().partition(|sub| {
                first_child(sub, SyntaxKind::Path)
                    .and_then(|p| path_text(&p).split("::").next().map(str::to_owned))
                    .is_some_and(|ps| self.states.contains_key(&ps))
            });
            if ready.is_empty() {
                for sub in rest {
                    self.collect_state(&sub, true);
                }
                break;
            }
            for sub in ready {
                self.collect_state(&sub, true);
            }
            substates = rest;
        }
    }

    /// Records a `use path;` import, rejecting self-imports (`E0301`).
    fn collect_use(&mut self, node: &SyntaxNode) {
        let Some(p) = first_child(node, SyntaxKind::Path) else {
            return;
        };
        let txt = path_text(&p);
        if txt == self.module_name {
            self.err(
                "E0301",
                span_of(&p),
                format!("module `{txt}` cannot import itself"),
                "self-import",
            );
        } else if !self.imports.contains(&txt) {
            self.imports.push(txt);
        }
    }

    /// Registers one or more zero-sized `tag A, B;` components (`size = 0, align = 1`).
    fn collect_tags(&mut self, node: &SyntaxNode) {
        for tok in tokens_non_trivia(node)
            .into_iter()
            .filter(|t| t.kind() == SyntaxKind::Ident)
        {
            let (name, sp) = (tok.text().to_owned(), token_span(&tok));
            if self.register_top_name(&name, sp.clone()) {
                let mut info = TypeDefInfo::local(
                    name.clone(),
                    0,
                    1,
                    COMP_FLAG_DENSE,
                    Vec::new(),
                    Vec::new(),
                    sp,
                );
                info.is_tag = true;
                self.components.insert(name.clone(), info);
                self.comp_order.push(name);
            }
        }
    }

    /// Registers a `relation Name;` as an immutable 8-byte `target: Entity` component (`COMP_FLAG_RELATION`).
    fn collect_relation(&mut self, node: &SyntaxNode) {
        let Some((name, sp)) = first_ident_name_span(node) else {
            return;
        };
        if !self.register_top_name(&name, sp.clone()) {
            return;
        }
        // User Kratu relations hold an immutable 8 B `target: Entity` (`E0302` on `&mut`).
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
        let mut info = TypeDefInfo::local(
            name.clone(),
            8,
            8,
            COMP_FLAG_RELATION,
            vec![field],
            vec![0; 8],
            sp,
        );
        info.is_relation = true;
        info.readonly = true;
        self.components.insert(name.clone(), info);
        self.relations.push(name);
    }

    /// Imports `extern component/resource/event/message/sys/set/fn` symbols from [`HostSchema`].
    fn collect_extern(&mut self, node: &SyntaxNode) {
        let toks = tokens_non_trivia(node);
        let Some(second) = toks.get(1) else { return };
        if second.kind() == SyntaxKind::KwFn {
            self.collect_extern_fn(node);
            return;
        }

        let is_entity_ev = second.text() == "entity";
        let kind_kw = if is_entity_ev {
            toks.get(2).map_or("", |t| t.text())
        } else {
            second.text()
        };

        for p in children_of(node, SyntaxKind::Path) {
            let (name, sp) = (path_text(&p), span_of(&p));
            if let Some(kind) = HostItemKind::from_kw(kind_kw, is_entity_ev) {
                self.import_host_type(&name, sp, kind);
            } else if matches!(kind_kw, "sys" | "set") {
                let is_sys = kind_kw == "sys";
                let (allowed, field) = if is_sys {
                    (&self.schema.extern_systems, "extern_systems")
                } else {
                    (&self.schema.extern_sets, "extern_sets")
                };
                if allowed.contains(&name) {
                    if self.register_top_name(&name, sp) {
                        if is_sys {
                            self.extern_systems.insert(name);
                        } else {
                            self.extern_sets.insert(name);
                        }
                    }
                } else {
                    self.err(
                        "E0101",
                        sp,
                        format!("unknown `extern {kind_kw} {name}`"),
                        format!("not found in `HostSchema::{field}`"),
                    );
                }
            }
        }
    }

    /// Validates an `extern fn` signature against `HostSchema::extern_fns` (`E0101` / `E0401`).
    fn collect_extern_fn(&mut self, node: &SyntaxNode) {
        let Some(p) = first_child(node, SyntaxKind::Path) else {
            return;
        };
        let path = path_text(&p);
        let params: Vec<MirType> = first_child(node, SyntaxKind::ParamList)
            .into_iter()
            .flat_map(|pl| children_of(&pl, SyntaxKind::Param))
            .filter_map(|param| first_child(&param, SyntaxKind::Type))
            .map(|ty_n| self.resolve_type_node(&ty_n, false))
            .collect();
        let ret = first_child(node, SyntaxKind::Type)
            .map_or(MirType::Unit, |t| self.resolve_type_node(&t, false));

        let Some(sig) = self
            .schema
            .extern_fns
            .iter()
            .find(|f| f.path == path)
            .cloned()
        else {
            self.err(
                "E0101",
                span_of(&p),
                format!("unknown `extern fn {path}`"),
                "not found in `HostSchema::extern_fns`",
            );
            return;
        };
        if sig.params != params || sig.ret != ret {
            let msg = format!("`extern fn {path}` signature does not match `HostSchema`");
            let help = "align parameter and return types with the registered `HostFnSig`";
            self.err_help(
                "E0401",
                span_of(&p),
                msg,
                "signature mismatch with host function",
                help,
            );
        } else if self.register_top_name(&path, span_of(&p)) {
            self.extern_fns.insert(path, sig);
        }
    }

    /// Resolves a named host item from `HostSchema` into `SemaCtx` (`ChildOf` merges without duplicate errors).
    fn import_host_type(&mut self, name: &str, sp: Range<usize>, kind: HostItemKind) {
        let Some(ht) = kind
            .schema_slice(self.schema)
            .iter()
            .find(|c| c.name == name)
            .cloned()
        else {
            let (label_kw, schema_field) = kind.label_and_schema();
            self.err(
                "E0101",
                sp,
                format!("unknown `extern {label_kw} {name}`"),
                format!("not found in `{schema_field}`"),
            );
            return;
        };
        let is_child_of = matches!(kind, HostItemKind::Component) && name == "ChildOf";
        if is_child_of || self.register_top_name(name, sp.clone()) {
            self.insert_host_type(&ht, kind, sp, !is_child_of);
        }
    }

    /// Converts a [`HostTypeSchema`] into `TypeDefInfo` / `MirEvent` and records declaration order.
    fn insert_host_type(
        &mut self,
        ht: &HostTypeSchema,
        kind: HostItemKind,
        decl_span: Range<usize>,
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
        let make_info = |flags, readonly| TypeDefInfo {
            name: ht.name.clone(),
            is_extern: true,
            is_tag: false,
            is_relation: false,
            sparse: false,
            readonly,
            size: ht.size,
            align: ht.align,
            flags,
            schema_hash: ht.schema_hash,
            fields: fields.clone(),
            default_bytes: default_bytes.clone(),
            required_comps: Vec::new(),
            decl_span: decl_span.clone(),
        };

        let (order, name) = match kind {
            HostItemKind::Resource => {
                self.resources
                    .insert(ht.name.clone(), make_info(COMP_FLAG_RESOURCE, ht.readonly));
                (&mut self.res_order, ht.name.clone())
            }
            HostItemKind::Event { is_entity } => {
                let def = MirEvent {
                    name: ht.name.clone(),
                    is_extern: true,
                    is_entity_event: is_entity,
                    size: ht.size,
                    align: ht.align,
                    schema_hash: ht.schema_hash,
                    fields,
                    default_bytes,
                };
                self.events
                    .insert(ht.name.clone(), EventInfo { def, decl_span });
                (&mut self.event_order, ht.name.clone())
            }
            HostItemKind::Message => {
                self.messages
                    .insert(ht.name.clone(), make_info(COMP_FLAG_MESSAGE, ht.readonly));
                (&mut self.msg_order, ht.name.clone())
            }
            HostItemKind::Component => {
                let ro = ht.readonly || ht.name == "ChildOf";
                self.components
                    .insert(ht.name.clone(), make_info(COMP_FLAG_DENSE, ro));
                (&mut self.comp_order, ht.name.clone())
            }
        };
        if record_order {
            order.push(name);
        }
    }

    /// Collects a `#[repr(u8)]` `enum`, validating `0..=255` discriminants and uniqueness (`E0105`/`E0303`).
    fn collect_enum(&mut self, node: &SyntaxNode) {
        let Some((name, sp)) = first_ident_name_span(node) else {
            return;
        };
        if !self.register_top_name(&name, sp) {
            return;
        }
        let (mut variants, mut seen_disc, mut seen_names, mut next_disc) =
            (Vec::new(), HashSet::new(), HashSet::new(), 0u16);

        for v in children_of(node, SyntaxKind::EnumVariant) {
            let vtoks = tokens_non_trivia(&v);
            let Some(vname_tok) = vtoks.iter().find(|t| t.kind() == SyntaxKind::Ident) else {
                continue;
            };
            let vname = vname_tok.text().to_owned();
            if !seen_names.insert(vname.clone()) {
                self.err(
                    "E0303",
                    span_of(&v),
                    format!("duplicate enum variant `{name}::{vname}`"),
                    "duplicate variant",
                );
            }
            let disc = if let Some(int_tok) = vtoks.iter().find(|t| t.kind() == SyntaxKind::IntLit)
            {
                match parse_int_u64(int_tok.text()) {
                    Some((val, suf)) if val <= 255 && !matches!(suf, Some("_f32" | "_f64")) => {
                        next_disc = (val as u16) + 1;
                        val as u8
                    }
                    _ => {
                        let msg = format!(
                            "enum discriminant out of `u8` range `0..=255` on `{name}::{vname}`"
                        );
                        self.err(
                            "E0105",
                            span_of(&v),
                            msg,
                            "discriminant must be in `0..=255`",
                        );
                        0
                    }
                }
            } else if next_disc > 255 {
                self.err(
                    "E0105",
                    span_of(&v),
                    format!("enum `{name}` exceeds 256 `#[repr(u8)]` variants"),
                    "too many variants",
                );
                255
            } else {
                let d = next_disc as u8;
                next_disc += 1;
                d
            };
            if !seen_disc.insert(disc) {
                self.err(
                    "E0105",
                    span_of(&v),
                    format!("duplicate discriminant `{disc}` in enum `{name}`"),
                    "duplicate discriminant",
                );
            }
            variants.push((vname, disc));
        }
        self.enums
            .insert(name.clone(), MirType::Enum { name, variants });
    }

    /// Collects a `state` or `substate` declaration and its `@default` variant (`E0109`).
    fn collect_state(&mut self, node: &SyntaxNode, is_sub: bool) {
        let Some((name, sp)) = first_ident_name_span(node) else {
            return;
        };
        if !self.register_top_name(&name, sp) {
            return;
        }
        let parent = is_sub
            .then(|| first_child(node, SyntaxKind::Path))
            .flatten()
            .and_then(|p| self.resolve_substate_parent(&p));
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

    /// Resolves `substate Sub of ParentState::Variant` against Pass 1 `states` (`E0107`).
    fn resolve_substate_parent(&mut self, p: &SyntaxNode) -> Option<(String, u32)> {
        let txt = path_text(p);
        let mut parts = txt.split("::");
        let (Some(ps), Some(pv), None) = (parts.next(), parts.next(), parts.next()) else {
            self.err(
                "E0107",
                span_of(p),
                "substate parent must be `State::Variant`",
                "expected `State::Variant`",
            );
            return None;
        };
        let Some(st) = self.states.get(ps) else {
            self.err(
                "E0107",
                span_of(p),
                format!("unknown parent state `{ps}` in `substate`"),
                "parent state not declared",
            );
            return None;
        };
        if let Some(idx) = st.variants.iter().position(|v| v == pv) {
            self.used_items.insert(ps.to_owned());
            Some((ps.to_owned(), idx as u32))
        } else {
            self.err(
                "E0107",
                span_of(p),
                format!("unknown variant `{pv}` in state `{ps}`"),
                "unknown parent state variant",
            );
            None
        }
    }

    /// Collects variant names and validates uniqueness (`E0303`) and at most one `@default` (`E0109`).
    fn collect_state_variants(&mut self, node: &SyntaxNode, owner: &str) -> (Vec<String>, u32) {
        let (mut variants, mut seen, mut default_idx) = (Vec::new(), HashSet::new(), None);
        for v in children_of(node, SyntaxKind::StateVariant) {
            let Some(tok) = first_ident(&v) else {
                continue;
            };
            let vname = tok.text().to_owned();
            if !seen.insert(vname.clone()) {
                self.err(
                    "E0303",
                    span_of(&v),
                    format!("duplicate variant `{owner}::{vname}`"),
                    "duplicate variant",
                );
                continue;
            }
            let idx = variants.len();
            variants.push(vname);
            for attr in children_of(&v, SyntaxKind::Attr) {
                if cst::attr_name(&attr) == "default" {
                    if default_idx.is_some() {
                        self.err(
                            "E0109",
                            span_of(&attr),
                            format!("multiple `@default` variants in `{owner}`"),
                            "at most one `@default` is allowed",
                        );
                    } else {
                        default_idx = Some(idx as u32);
                    }
                }
            }
        }
        (variants, default_idx.unwrap_or(0))
    }

    /// Registers an `fsm` declaration as both a 1-byte dense `#[repr(u8)]` component and a `MirType::Enum`.
    fn collect_fsm_header(&mut self, node: &SyntaxNode) {
        let Some((name, sp)) = first_ident_name_span(node) else {
            return;
        };
        if !self.register_top_name(&name, sp.clone()) {
            return;
        }
        let (var_names, default_variant) = self.collect_state_variants(node, &name);
        if var_names.len() > 256 {
            self.err_help(
                "E0105",
                sp.clone(),
                format!(
                    "`fsm {name}` has {} variants (maximum 256 `#[repr(u8)]`)",
                    var_names.len()
                ),
                "exceeds 256 variants",
                "split into sub-states or reduce variants to <= 256",
            );
        }
        let variants: Vec<(String, u8)> = var_names
            .into_iter()
            .take(256)
            .enumerate()
            .map(|(i, n)| (n, i as u8))
            .collect();
        let default_variant = default_variant.min(255);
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
        let mut info = TypeDefInfo::local(
            name.clone(),
            1,
            1,
            COMP_FLAG_DENSE,
            vec![field],
            vec![default_variant as u8],
            sp,
        );
        info.required_comps = collect_require_names(node);
        self.components.insert(name.clone(), info);
        self.comp_order.push(name.clone());
        self.enums.insert(name.clone(), enum_ty.clone());
        self.fsms.insert(
            name,
            FsmInfo {
                variants,
                default_variant,
                enum_ty,
            },
        );
    }

    // --- Pass 2: Dependency-Ordered POD Layout, Constants & Helper Signatures ---

    /// Pass 2: solves constants, structs, components, resources, events, messages, `require(...)`,
    /// and pure helper `fn` signatures in strict dependency order.
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    fn collect_pass_2(&mut self, root: &SyntaxNode) {
        let struct_nodes = children_of(root, SyntaxKind::StructDecl);
        let struct_names: HashSet<String> = struct_nodes
            .iter()
            .filter_map(|s| first_ident(s).map(|t| t.text().to_owned()))
            .collect();

        // Scalar/array-length `const`s resolve before `struct`s so `[T; N]` fields can use them;
        // struct-typed `const`s resolve immediately after `struct` layouts are solved.
        let const_nodes = children_of(root, SyntaxKind::ConstDecl);
        let (deferred_consts, early_consts): (Vec<_>, Vec<_>) = const_nodes.iter().partition(|c| {
            first_child(c, SyntaxKind::Type).is_some_and(|t| type_mentions_any(&t, &struct_names))
        });

        for c in early_consts {
            self.collect_const(c);
        }
        let struct_order = self.topo_sort_structs(&struct_nodes);
        for idx in struct_order {
            self.collect_struct(&struct_nodes[idx]);
        }
        for c in deferred_consts {
            self.collect_const(c);
        }
        for (kind, pod_kind) in [
            (SyntaxKind::CompDecl, PodDeclKind::Component),
            (SyntaxKind::ResDecl, PodDeclKind::Resource),
            (SyntaxKind::EventDecl, PodDeclKind::Event),
            (SyntaxKind::MsgDecl, PodDeclKind::Message),
        ] {
            for decl in children_of(root, kind) {
                self.collect_pod_decl(&decl, pod_kind);
            }
        }
        let mut req_adj: HashMap<String, Vec<(String, Range<usize>)>> = HashMap::new();
        for kind in [SyntaxKind::CompDecl, SyntaxKind::FsmDecl] {
            for node in children_of(root, kind) {
                let cname = first_ident(&node).map(|t| t.text().to_owned());
                if let Some(rc) = first_child(&node, SyntaxKind::RequireClause) {
                    for p in children_of(&rc, SyntaxKind::Path) {
                        let target = path_text(&p);
                        let sp = span_of(&p);
                        if self.require_component(&target, sp.clone(), "in `require(...)`")
                            && let Some(ref owner) = cname
                        {
                            req_adj.entry(owner.clone()).or_default().push((target, sp));
                        }
                    }
                }
            }
        }
        let mut req_visit = HashMap::new();
        let req_keys: Vec<String> = req_adj.keys().cloned().collect();
        for owner in req_keys {
            self.dfs_graph_cycle(
                &owner,
                &req_adj,
                &mut req_visit,
                "E0201",
                "cyclic `require(...)` dependency involving component",
                "cyclic `require` edge",
                "break the component requirement cycle",
            );
        }
        for f in children_of(root, SyntaxKind::FnDecl) {
            self.collect_fn_sig(&f);
        }
    }

    /// Topologically orders `struct` declarations so forward references resolve in any order
    /// and cyclic `struct` definitions are rejected (`E0104`).
    fn topo_sort_structs(&mut self, nodes: &[SyntaxNode]) -> Vec<usize> {
        let mut first_idx = HashMap::new();
        for (i, n) in nodes.iter().enumerate() {
            if let Some(tok) = first_ident(n) {
                first_idx.entry(tok.text().to_owned()).or_insert(i);
            }
        }
        let mut deps: Vec<Vec<(usize, Range<usize>)>> = vec![Vec::new(); nodes.len()];
        for (i, n) in nodes.iter().enumerate() {
            if let Some(fb) = first_child(n, SyntaxKind::FieldBlock) {
                for fd in children_of(&fb, SyntaxKind::FieldDecl) {
                    if let Some(ty) = first_child(&fd, SyntaxKind::Type) {
                        for p in ty.descendants().filter(|d| d.kind() == SyntaxKind::Path) {
                            let name = path_text(&p);
                            if let Some(&dep_i) = first_idx.get(&name) {
                                deps[i].push((dep_i, span_of(&p)));
                            }
                        }
                    }
                }
            }
        }
        fn visit(
            ctx: &mut SemaCtx<'_>,
            idx: usize,
            deps: &[Vec<(usize, Range<usize>)>],
            state: &mut [u8],
            order: &mut Vec<usize>,
        ) {
            if state[idx] == 2 {
                return;
            }
            state[idx] = 1;
            for (dep, sp) in &deps[idx] {
                if state[*dep] == 1 {
                    ctx.err(
                        "E0104",
                        sp.clone(),
                        "cyclic `struct` field layout is infinite size",
                        "cyclic struct reference",
                    );
                } else if state[*dep] == 0 {
                    visit(ctx, *dep, deps, state, order);
                }
            }
            state[idx] = 2;
            order.push(idx);
        }
        let mut state = vec![0u8; nodes.len()];
        let mut order = Vec::with_capacity(nodes.len());
        for i in 0..nodes.len() {
            visit(self, i, &deps, &mut state, &mut order);
        }
        order
    }

    /// Solves a POD `struct` layout and caches its `default_bytes` for field defaults and literals.
    fn collect_struct(&mut self, node: &SyntaxNode) {
        let Some((name, sp)) = first_ident_name_span(node) else {
            return;
        };
        if !self.register_top_name(&name, sp) {
            return;
        }
        let (size, align, fields, default_bytes) =
            self.solve_field_block(node, has_attr(node, "no_pad"));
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

    /// Solves a `component`, `resource`, `[entity] event`, or `message` block (`W0104` if dense > 64 B).
    fn collect_pod_decl(&mut self, node: &SyntaxNode, kind: PodDeclKind) {
        let toks = tokens_non_trivia(node);
        let is_entity_ev = matches!(kind, PodDeclKind::Event)
            && toks.first().is_some_and(|t| t.text() == "entity");
        let name_tok = if is_entity_ev {
            toks.get(2)
        } else {
            toks.iter().find(|t| t.kind() == SyntaxKind::Ident)
        };
        let Some(tok) = name_tok else { return };
        let (name, sp) = (tok.text().to_owned(), token_span(tok));
        if !self.register_top_name(&name, sp.clone()) {
            return;
        }
        let (no_pad, sparse) = (has_attr(node, "no_pad"), has_attr(node, "sparse"));
        let (size, align, fields, default_bytes) = self.solve_field_block(node, no_pad);

        match kind {
            PodDeclKind::Component => {
                let flags = if sparse {
                    COMP_FLAG_SPARSE
                } else {
                    COMP_FLAG_DENSE
                };
                if !sparse && size > 64 {
                    self.warn(
                        "W0104",
                        sp.clone(),
                        format!("dense component `{name}` is {size} B (> 64 B cache line)"),
                        "exceeds 64 B dense budget",
                        "split cold metadata into a separate component via `require(...)`",
                    );
                }
                let mut info =
                    TypeDefInfo::local(name.clone(), size, align, flags, fields, default_bytes, sp);
                info.required_comps = collect_require_names(node);
                self.components.insert(name.clone(), info);
                self.comp_order.push(name);
            }
            PodDeclKind::Resource => {
                let info = TypeDefInfo::local(
                    name.clone(),
                    size,
                    align,
                    COMP_FLAG_RESOURCE,
                    fields,
                    default_bytes,
                    sp,
                );
                self.resources.insert(name.clone(), info);
                self.res_order.push(name);
            }
            PodDeclKind::Event => {
                let flags = if is_entity_ev {
                    COMP_FLAG_ENTITY_EVENT
                } else {
                    COMP_FLAG_GLOBAL_EVENT
                };
                let schema_hash = compute_schema_hash(&name, size, align, flags, &fields);
                let def = MirEvent {
                    name: name.clone(),
                    is_extern: false,
                    is_entity_event: is_entity_ev,
                    size,
                    align,
                    schema_hash,
                    fields,
                    default_bytes,
                };
                self.events
                    .insert(name.clone(), EventInfo { def, decl_span: sp });
                self.event_order.push(name);
            }
            PodDeclKind::Message => {
                let info = TypeDefInfo::local(
                    name.clone(),
                    size,
                    align,
                    COMP_FLAG_MESSAGE,
                    fields,
                    default_bytes,
                    sp,
                );
                self.messages.insert(name.clone(), info);
                self.msg_order.push(name);
            }
        }
    }

    /// Collects a pure helper `fn` parameter list and return type for Pass 3/4 call checking.
    fn collect_fn_sig(&mut self, node: &SyntaxNode) {
        let Some((name, sp)) = first_ident_name_span(node) else {
            return;
        };
        if !self.register_top_name(&name, sp.clone()) {
            return;
        }
        let mut seen_params = HashSet::new();
        let params: Vec<(String, MirType)> = first_child(node, SyntaxKind::ParamList)
            .into_iter()
            .flat_map(|pl| children_of(&pl, SyntaxKind::Param))
            .map(|p| {
                let p_name = first_ident(&p).map_or_else(String::new, |t| t.text().to_owned());
                if !p_name.is_empty() && !seen_params.insert(p_name.clone()) {
                    self.err(
                        "E0303",
                        span_of(&p),
                        format!("duplicate parameter `{p_name}` in `fn {name}`"),
                        "duplicate parameter",
                    );
                }
                let p_ty = first_child(&p, SyntaxKind::Type)
                    .map_or(MirType::Unit, |t| self.resolve_type_node(&t, false));
                (p_name, p_ty)
            })
            .collect();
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

    // --- Pass 3: Helper Function Call-Graph Cycle Detection (E0206) ---

    /// Runs a 3-color DFS over local `fn` definitions to reject direct and mutual recursion (`E0206`).
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    fn check_fn_recursion(&mut self, root: &SyntaxNode) {
        let mut adj: HashMap<String, Vec<(String, Range<usize>)>> = HashMap::new();
        for f in children_of(root, SyntaxKind::FnDecl) {
            let Some(name_tok) = first_ident(&f) else {
                continue;
            };
            let calls = f
                .descendants()
                .filter(|n| n.kind() == SyntaxKind::CallExpr)
                .filter_map(|call| first_child(&call, SyntaxKind::Path))
                .filter_map(|p| {
                    let target = path_text(&p);
                    self.helper_fns
                        .contains_key(&target)
                        .then(|| (target, span_of(&p)))
                })
                .collect();
            adj.insert(name_tok.text().to_owned(), calls);
        }

        let mut visit = HashMap::new();
        let names: Vec<String> = self.helper_fns.keys().cloned().collect();
        for name in names {
            self.dfs_graph_cycle(
                &name,
                &adj,
                &mut visit,
                "E0206",
                "recursive call cycle detected involving `fn`",
                "recursion is forbidden in Kratu",
                "use a bounded `for i in 0..N` loop or an `extern fn`",
            );
        }
    }

    /// Recursive 3-color DFS helper rejecting direct and mutual cycles in call or `require` graphs.
    #[allow(clippy::too_many_arguments)]
    fn dfs_graph_cycle(
        &mut self,
        node: &str,
        adj: &HashMap<String, Vec<(String, Range<usize>)>>,
        visit: &mut HashMap<String, VisitState>,
        code: &'static str,
        msg_prefix: &str,
        label: &str,
        help: &str,
    ) {
        if visit.get(node) == Some(&VisitState::Visited) {
            return;
        }
        visit.insert(node.to_owned(), VisitState::Visiting);
        if let Some(edges) = adj.get(node) {
            for (next, sp) in edges {
                match visit.get(next) {
                    Some(VisitState::Visiting) => {
                        let msg = format!("{msg_prefix} `{next}`");
                        self.err_help(code, sp.clone(), msg, label, help);
                    }
                    None => self.dfs_graph_cycle(next, adj, visit, code, msg_prefix, label, help),
                    Some(VisitState::Visited) => {}
                }
            }
        }
        visit.insert(node.to_owned(), VisitState::Visited);
    }

    // --- Pass 5: Dead-Code Warning Sweep (W0102) ---

    /// Emits `W0102` warnings for unreferenced local declarations and unscheduled `sys` items
    /// (unless prefixed with `_`), sorted deterministically by source byte offset.
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    fn emit_unused_warnings(&mut self) {
        let mut unused: Vec<(Range<usize>, String, &'static str)> = Vec::new();
        let mut record = |name: &str, sp: &Range<usize>, kind: &'static str, used: bool| {
            if !name.starts_with('_') && !used {
                unused.push((sp.clone(), name.to_owned(), kind));
            }
        };

        for (n, (_, _, sp)) in &self.const_vals {
            record(n, sp, "const", self.used_items.contains(n));
        }
        for (n, info) in &self.components {
            if !info.is_extern && !self.fsms.contains_key(n) {
                let kind = if info.is_tag {
                    "tag"
                } else if info.is_relation {
                    "relation"
                } else {
                    "component"
                };
                record(n, &info.decl_span, kind, self.used_items.contains(n));
            }
        }
        for (n, info) in &self.resources {
            if !info.is_extern {
                record(n, &info.decl_span, "resource", self.used_items.contains(n));
            }
        }
        for (n, info) in &self.events {
            if !info.def.is_extern {
                record(n, &info.decl_span, "event", self.used_items.contains(n));
            }
        }
        for (n, info) in &self.messages {
            if !info.is_extern {
                record(n, &info.decl_span, "message", self.used_items.contains(n));
            }
        }
        for (n, sig) in &self.helper_fns {
            record(n, &sig.decl_span, "fn", self.used_items.contains(n));
        }
        for (n, sp) in &self.local_systems {
            record(n, sp, "sys", self.scheduled_systems.contains(n));
        }

        unused.sort_by_key(|(sp, _, _)| sp.start);
        for (sp, name, kind) in unused {
            let label = if kind == "sys" {
                "never scheduled in any `schedule` block"
            } else {
                "unused declaration"
            };
            self.warn(
                "W0102",
                sp,
                format!("unused {kind} `{name}`"),
                label,
                "remove dead item or prefix with `_`",
            );
        }
    }

    // --- MIR Export Projection Helpers (consumed by `mir::lower`) ---

    /// Projects local and extern components (including tags, relations, and FSM enums) into MIR order.
    pub(crate) fn mir_components(&self) -> Vec<MirComponent> {
        self.comp_order
            .iter()
            .filter_map(|n| self.components.get(n))
            .map(|c| c.to_mir_component(true))
            .collect()
    }

    /// Projects local and extern singleton resources into MIR order.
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

    /// Projects local and extern double-buffered message schemas into MIR order.
    pub(crate) fn mir_messages(&self) -> Vec<MirComponent> {
        self.msg_order
            .iter()
            .filter_map(|n| self.messages.get(n))
            .map(|m| m.to_mir_component(false))
            .collect()
    }
}

/// Extracts component names from a `require(...)` CST child node.
fn collect_require_names(node: &SyntaxNode) -> Vec<String> {
    first_child(node, SyntaxKind::RequireClause)
        .into_iter()
        .flat_map(|rc| children_of(&rc, SyntaxKind::Path))
        .map(|p| path_text(&p))
        .collect()
}

/// Builds a standalone fatal error [`Diagnostic`] with no secondary span.
pub(crate) fn diag_err(
    code: &'static str,
    span: Range<usize>,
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

#[cfg(test)]
mod tests {
    //! Focused unit tests for `kratu::sema` invariants: `#[repr(C)]` padding (`_kalpa_pad_N`),
    //! `@no_pad`, `Option<T>` niches, DoS structural-weight bounds, `fsm` desugaring, and literal
    //! decoding.

    use super::layout::{MAX_ARRAY_LEN, checked_pod_option_size, checked_type_weight};
    use super::*;
    use crate::parse;

    /// Verifies `#[repr(C)]` inter-field & tail `_kalpa_pad_N` insertion, default byte packing,
    /// and `@no_pad` rejection (`E0104`).
    #[test]
    fn pod_layout_inserts_kalpa_pad_and_packs_default_bytes() {
        let src = r#"
            module test::layout;
            component _Padded {
                flag: u8 = 1,
                speed: f32 = 5.0,
                kind: u8 = 2,
            }
        "#;
        let (mir, warns) = analyze_with_warnings(&parse(src), &HostSchema::default()).unwrap();
        assert!(warns.is_empty());
        let comp = &mir.components[0];
        assert_eq!((comp.size, comp.align), (12, 4));
        let names: Vec<&str> = comp.fields.iter().map(|f| f.name.as_str()).collect();
        assert_eq!(
            names,
            ["flag", "_kalpa_pad_0", "speed", "kind", "_kalpa_pad_1"]
        );
        assert!(comp.fields[1].is_padding && comp.fields[4].is_padding);
        assert_eq!(comp.default_bytes[0], 1);
        assert_eq!(&comp.default_bytes[4..8], &5.0_f32.to_le_bytes());
        assert_eq!(comp.default_bytes[8], 2);

        let bad_no_pad = "module t;\n@no_pad component _Bad { a: u8, b: u32 }\n";
        let errs = analyze(&parse(bad_no_pad), &HostSchema::default()).unwrap_err();
        assert!(errs.iter().any(|d| d.code == "E0104"));
    }

    /// Verifies `Option<T>` niche sizes (`Entity` = 8 B, `bool`/`Enum` = 1 B, `f32` = 8 B `PodTag`)
    /// and that an enum using discriminant `255` is rejected inside `Option<E>` with `E0105`.
    #[test]
    fn option_niche_sizing_and_enum_255_rejection() {
        assert_eq!(checked_pod_option_size(&MirType::Entity), Some(8));
        assert_eq!(checked_pod_option_size(&MirType::Bool), Some(1));
        assert_eq!(checked_pod_option_size(&MirType::F32), Some(8));

        let src =
            "module test::opt;\nenum Bad { Max = 255 }\ncomponent _Holder { x: Option<Bad> }\n";
        let errs = analyze(&parse(src), &HostSchema::default()).unwrap_err();
        assert!(errs.iter().any(|d| d.code == "E0105"));
    }

    /// Verifies memoized `checked_type_weight` bounds ZST nested arrays within `MAX_POD_BYTES`.
    #[test]
    fn type_weight_guards_zst_arrays_and_pod_limits() {
        let zst_arr = MirType::Array(
            Box::new(MirType::Array(Box::new(MirType::U8), 0)),
            MAX_ARRAY_LEN,
        );
        let huge_zst = MirType::Array(Box::new(zst_arr), MAX_ARRAY_LEN);
        assert_eq!(checked_type_weight(&huge_zst), None);
        assert_eq!(checked_type_weight(&MirType::Vec4), Some(16));
    }

    /// Verifies `fsm` desugaring registers a 1-byte dense component with `@default` byte,
    /// rejects unknown transition variants (`E0108`), and defaults to `FixedUpdate` schedule.
    #[test]
    fn fsm_header_desugars_to_dense_enum_and_validates_transitions() {
        let ok = r#"
            module test::brain;
            fsm Brain for entity {
                Idle,
                @default Alert,
                transition Idle -> Alert when true do |c| {};
            }
        "#;
        let (mir, _) = analyze_with_warnings(&parse(ok), &HostSchema::default()).unwrap();
        let comp = mir.components.iter().find(|c| c.name == "Brain").unwrap();
        assert_eq!((comp.size, comp.align), (1, 1));
        assert_eq!(comp.default_bytes, vec![1]);
        assert!(
            mir.schedules
                .iter()
                .any(|s| s.system == "Brain" && s.schedule == "FixedUpdate")
        );

        let bad = "module test::brain_bad;\nfsm Brain for entity { Idle, transition Idle -> Missing when true; }\n";
        let errs = analyze(&parse(bad), &HostSchema::default()).unwrap_err();
        assert!(errs.iter().any(|d| d.code == "E0108"));
    }

    /// Verifies numeric literal parsing (radices, underscores, suffixes) and string unescaping.
    #[test]
    fn literal_parsers_decode_radices_suffixes_and_escapes() {
        assert_eq!(
            parse_int_u64("0xDEAD_BEEF_u32"),
            Some((0xDEAD_BEEF, Some("_u32")))
        );
        assert_eq!(parse_int_u64("0b1010_0101"), Some((0b1010_0101, None)));
        assert_eq!(parse_int_u64("0o755_u16"), Some((0o755, Some("_u16"))));
        assert_eq!(parse_float_f64("1_000.5_f64"), Some((1000.5, Some("_f64"))));
        assert_eq!(unescape_str(r#""a\nb\t\"c\\""#), "a\nb\t\"c\\");
    }

    /// Verifies direct and mutual helper `fn` recursion cycles are rejected with `E0206`.
    #[test]
    fn recursion_detector_rejects_direct_and_mutual_cycles() {
        let mutual = r#"
            module test::rec;
            fn a(x: i32) -> i32 { b(x) }
            fn b(x: i32) -> i32 { a(x) }
            sys s { let _v = a(1); }
            schedule Update { s }
        "#;
        let errs = analyze(&parse(mutual), &HostSchema::default()).unwrap_err();
        assert!(errs.iter().any(|d| d.code == "E0206"));
    }

    /// Verifies read-only enforcement (`E0302` on `&mut ChildOf`), `@par` safety (`E0202`),
    /// and nested `.entity(id)` disjoint borrow checks (`E0201`).
    #[test]
    fn ecs_borrow_readonly_and_par_safety_rules() {
        let src = r#"
            module test::safety;
            component Pos { x: f32 = 0.0 }
            message Ping { v: u32 = 0 }

            @par
            sys bad_par {
                query(p: &mut Pos).send(|c| Ping { v: 1_u32 });
            }

            sys bad_nested {
                query(c: &mut ChildOf, p: &mut Pos).for_each(|row| {
                    query(p2: &Pos).entity(row.c.parent).for_each(|inner| {
                        let _x = inner.p2.x;
                    });
                });
            }

            schedule Update { bad_par, bad_nested }
        "#;
        let errs = analyze(&parse(src), &HostSchema::default()).unwrap_err();
        for code in ["E0202", "E0302", "E0201"] {
            assert!(
                errs.iter().any(|d| d.code == code),
                "expected {code}, got: {errs:#?}"
            );
        }
    }

    #[test]
    fn p0_optional_write_fsm_dup_require_cycle_and_par_filter_rejected() {
        let opt_write = "module t;\ncomponent A { x: f32 }\nsys s { query(a: ?&mut A).update(|c| { c.a.x = 1.0; }); }\nschedule Update { s }\n";
        assert!(
            analyze(&parse(opt_write), &HostSchema::default())
                .unwrap_err()
                .iter()
                .any(|d| d.code == "E0201")
        );

        let fsm_dup = "module t;\nfsm State for entity query(s: &mut State) { A, B, transition A -> B when true; }\n";
        assert!(
            analyze(&parse(fsm_dup), &HostSchema::default())
                .unwrap_err()
                .iter()
                .any(|d| d.code == "E0201")
        );

        let req_cycle =
            "module t;\ncomponent A require(B) { x: f32 }\ncomponent B require(A) { y: f32 }\n";
        assert!(
            analyze(&parse(req_cycle), &HostSchema::default())
                .unwrap_err()
                .iter()
                .any(|d| d.code == "E0201")
        );

        let par_filter = "module t;\ncomponent P { x: f32 }\nresource R { d: f32 }\n@par sys s(r: &mut R) { query(p: &mut P).filter(|c| { r.d = 0.0; true }).update(|c| {}); }\nschedule Update { s }\n";
        assert!(
            analyze(&parse(par_filter), &HostSchema::default())
                .unwrap_err()
                .iter()
                .any(|d| d.code == "E0202")
        );

        let nested_changed = "module t;\ncomponent P { x: f32 }\nsys s { query(e: Entity, p: &mut P).for_each(|c| { query(q: Entity).changed<P>().entity(c.e).count(); }); }\nschedule Update { s }\n";
        assert!(
            analyze(&parse(nested_changed), &HostSchema::default())
                .unwrap_err()
                .iter()
                .any(|d| d.code == "E0201")
        );
    }

    #[test]
    fn p0_strict_unit_and_operator_payload_and_pattern_validation() {
        for bad in [
            "module t;\nfn f() -> i32 {}\n",
            "module t;\nfn f() -> i32 { return; }\n",
            "module t;\nsys s { return 42; }\nschedule Update { s }\n",
            "module t;\nsys s { let _x: i32 = (); }\nschedule Update { s }\n",
            "module t;\nsys s { let _x = () + 42; }\nschedule Update { s }\n",
            "module t;\nsys s { let _x = true + false; }\nschedule Update { s }\n",
            "module t;\nsys s { let _x = -true; }\nschedule Update { s }\n",
            "module t;\nsys s { let _x = \"hi\" as Entity; }\nschedule Update { s }\n",
            "module t;\nsys s { let _x = sin(\"hi\", 1); }\nschedule Update { s }\n",
            "module t;\nsys s { let mut b = true; b /= false; }\nschedule Update { s }\n",
            "module t;\nsys s { trigger(42); }\nschedule Update { s }\n",
            "module t;\nsys s { send(42); }\nschedule Update { s }\n",
            "module t;\ncomponent P { x: f32 }\nextern component GlobalTransform;\nsys s { query(e: Entity, p: &P).for_each(|c| { remove<GlobalTransform>(c.e); }); }\nschedule Update { s }\n",
            "module t;\nsys s { for i in true..\"x\" {} }\nschedule Update { s }\n",
            "module t;\nsys s { spawn_batch(\"a\"..true, |i| {}); }\nschedule Update { s }\n",
            "module t;\nenum A { X, Y }\nenum B { X, Y }\nsys s { let _ = match A::X { B::X => 1, B::Y => 2 }; }\nschedule Update { s }\n",
            "module t;\nsys s { let o: Option<Option<i32>> = None; let _ = match o { Some(Some(x)) => x, None => 0 }; }\nschedule Update { s }\n",
        ] {
            let errs = analyze(&parse(bad), &HostSchema::standard()).unwrap_err();
            assert!(
                errs.iter().any(|d| d.code != "E0002"),
                "expected semantic error (got only parse error) for:\n{bad}\n{errs:#?}"
            );
        }

        let enum_255 = "module t;\nenum E { V255 = 255 }\nsys s { let _o = Some(E::V255); }\nschedule Update { s }\n";
        assert!(
            analyze(&parse(enum_255), &HostSchema::default())
                .unwrap_err()
                .iter()
                .any(|d| d.code == "E0105")
        );

        let ok_ret = "module t;\nfn f() -> i32 { return 42; }\nsys s { let _ = f(); }\nschedule Update { s }\n";
        assert!(analyze(&parse(ok_ret), &HostSchema::default()).is_ok());
    }

    #[test]
    fn p1_overflow_empty_arrays_order_independence_and_schedule_checks() {
        for bad in [
            "module t;\nsys s { let _a: u8 = 256_u8; }\nschedule Update { s }\n",
            "module t;\nsys s { let _a: i8 = -129_i8; }\nschedule Update { s }\n",
            "module t;\nsys s { let _b = 99999999999999999999999; }\nschedule Update { s }\n",
            "module t;\nsys s { let _c = [0_u32; (-1_i32) as u32]; }\nschedule Update { s }\n",
            "module t;\ncomponent A { s: InlineStr<32_f32> }\n",
            "module t;\nsys s { let _e = []; }\nschedule Update { s }\n",
            "module t;\nsys s { let z: [u32; 0] = []; let _x = z[0]; }\nschedule Update { s }\n",
            "module t;\nstate S { A, A }\n",
            "module t;\nresource R { a: f32 }\nresource R2 { b: f32 }\nsys s(r: &R, r: &R2) {}\nschedule Update { s }\n",
            "module t;\nsys s {}\nschedule Update before(MissingSet) { s }\n",
            "module t;\nsys s {}\nschedule Update when true { s }\n",
        ] {
            assert!(
                analyze(&parse(bad), &HostSchema::default()).is_err(),
                "expected error for:\n{bad}"
            );
        }

        let mut huge_fsm = String::from("module t;\nfsm Big for entity {\n");
        for i in 0..257 {
            huge_fsm.push_str(&format!("    V{i},\n"));
        }
        huge_fsm.push_str("}\n");
        assert!(
            analyze(&parse(&huge_fsm), &HostSchema::default())
                .unwrap_err()
                .iter()
                .any(|d| d.code == "E0105")
        );

        let forward_ok = r#"
            module t::fwd;
            substate Sub of Root::B { SubA, SubB }
            state Root { A, B }
            struct Outer { inner: Inner }
            struct Inner { v: i8 = -128_i8 }
            component Boxed { o: Outer }
            sys s {
                let mut b: i8 = -128_i8;
                b += 1_i8;
                let _ = query(x: &Boxed).filter(|| true).count();
            }
            schedule Update { s }
        "#;
        assert!(analyze(&parse(forward_ok), &HostSchema::default()).is_ok());
    }
}
