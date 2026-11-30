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
    COMP_FLAG_OPAQUE_RES, COMP_FLAG_RELATION, COMP_FLAG_RESOURCE, COMP_FLAG_SPARSE,
};

use builtins::lookup_ease_leaf;
use cst::{first_ident, first_ident_name_span, token_span, type_mentions_any};

use crate::diagnostic::{Diagnostic, Severity};
use crate::mir::types::{
    ExternParamMode, HostFieldSchema, HostFnSig, HostItemKind as MirHostItemKind, HostSchema,
    HostTypeSchema, MirComponent, MirConst, MirEnumVariant, MirEvent, MirField, MirHostImport,
    MirModule, MirResource, MirState, MirType, compute_schema_hash,
};
use crate::mir::{lower, passes};
use crate::syntax::{
    ParseOutput, SyntaxKind, SyntaxNode, SyntaxNodePtr, children_of, first_child, path_text,
    span_of, tokens_non_trivia,
};

/// Internal semantic type representation keeping `MirType::Unit` strict while allowing
/// non-cascading error recovery (`Error`) and diverging control flow (`Never`) inside `sema`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum SemaTy {
    Known(MirType),
    /// Unconstrained integer literal/variable resolved via union-find before MIR lowering.
    IntVar(u32),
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
            Self::IntVar(_) | Self::Never | Self::Error => MirType::Unit,
        }
    }

    pub(super) fn as_known(&self) -> Option<&MirType> {
        match self {
            Self::Known(ty) => Some(ty),
            Self::IntVar(_) | Self::Never | Self::Error => None,
        }
    }

    pub(super) fn is_int(&self) -> bool {
        matches!(self, Self::Known(ty) if ty.is_int()) || matches!(self, Self::IntVar(_))
    }

    pub(super) fn canonical_name(&self) -> String {
        match self {
            Self::Known(ty) => ty.canonical_name(),
            Self::IntVar(_) => "{integer}".into(),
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
    /// `true` for `extern opaque resource` (`COMP_FLAG_OPAQUE_RES`).
    pub(crate) is_opaque: bool,
    /// `true` for immutable host types, `ChildOf`, and `relation`s (`E0302` on `&mut` and no direct construct).
    pub(crate) readonly: bool,
    /// `true` for user-declared `@immutable component`s (`E0302` on `&mut`; `spawn`/`insert` allowed).
    pub(crate) immutable: bool,
    /// Total `#[repr(C)]` byte size (`0` for tags and opaque resources).
    pub(crate) size: u32,
    /// Total `#[repr(C)]` alignment (`1` for tags and opaque resources).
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
    /// Tagged-union variant layouts when this component is a payload `fsm`.
    pub(crate) tagged_variants: Option<Vec<MirEnumVariant>>,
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
            is_opaque: false,
            readonly: false,
            immutable: false,
            size,
            align,
            flags,
            schema_hash,
            fields,
            default_bytes,
            required_comps: Vec::new(),
            tagged_variants: None,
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
            tagged_variants: self.tagged_variants.clone(),
            immutable: self.immutable,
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

/// Solved signature and CST body reference for a compile-time `prefab Name(params...) { ... }` template.
#[derive(Clone, Debug)]
pub(crate) struct PrefabInfo {
    /// Ordered POD parameters `(name, resolved_ty, span)`.
    pub(crate) params: Vec<(String, MirType, Range<usize>)>,
    /// Direct `SpawnBody` CST node for Pass 4 checking and MIR compile-time expansion.
    pub(crate) spawn_body: Option<SyntaxNode>,
    /// Source span of the prefab name identifier.
    pub(crate) decl_span: Range<usize>,
    /// `true` when this prefab (or any transitively spread prefab) declares `children [...]`.
    pub(crate) has_children: bool,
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
    /// `FrameTime::wrapped_secs(period)` periodic phase helper.
    FrameTimeWrappedSecs(u32),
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
    pub(crate) has_prelude: bool,
    pub(crate) prelude_items: HashSet<String>,
    pub(crate) top_names: HashMap<String, Range<usize>>,
    pub(crate) components: HashMap<String, TypeDefInfo>,
    pub(crate) comp_order: Vec<String>,
    pub(crate) resources: HashMap<String, TypeDefInfo>,
    pub(crate) res_order: Vec<String>,
    pub(crate) opaque_resources: HashSet<String>,
    pub(crate) structs: HashMap<String, MirType>,
    pub(crate) struct_defaults: HashMap<String, Vec<u8>>,
    pub(crate) extern_structs: HashSet<String>,
    pub(crate) enums: HashMap<String, MirType>,
    pub(crate) tagged_enums: HashMap<String, MirType>,
    pub(crate) tagged_variant_defaults: HashMap<(String, u8), Vec<u8>>,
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
    /// Named template observers (`on handler(ev: EvType, ...)`): `handler -> (obs_idx, ev_type, span)`.
    pub(crate) obs_templates: HashMap<String, (u32, String, Range<usize>)>,
    pub(crate) fsms: HashMap<String, FsmInfo>,
    pub(crate) prefabs: HashMap<String, PrefabInfo>,
    pub(crate) used_items: HashSet<String>,
    pub(crate) scheduled_systems: HashSet<String>,
    pub(crate) schedule_sets: HashSet<String>,
    pub(crate) sys_fuel_limits: HashMap<String, u32>,
    pub(crate) obs_fuel_limits: HashMap<SpanKey, u32>,
    pub(crate) static_for_trips: HashMap<SyntaxNodePtr, u32>,
    pub(crate) host_imports: Vec<MirHostImport>,
    pub(crate) candidate_host_imports: HashMap<String, MirHostImport>,
    deferred_tagged_enums: HashMap<String, Vec<(String, u8, SyntaxNode)>>,
    #[allow(clippy::type_complexity)]
    deferred_tagged_fsms:
        HashMap<String, (SyntaxNode, Range<usize>, Vec<(String, u8, SyntaxNode)>, u32)>,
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
enum SemaHostItemKind {
    /// `extern struct ...`
    Struct,
    /// `extern component ...`
    Component,
    /// `extern resource ...`
    Resource,
    /// `extern opaque resource ...`
    OpaqueResource,
    /// `extern [entity] event ...`
    Event { is_entity: bool },
    /// `extern message ...`
    Message,
}

impl SemaHostItemKind {
    /// Maps an `extern` keyword token pair to its [`SemaHostItemKind`].
    fn from_kw(kw: &str, is_entity_ev: bool, is_opaque_res: bool) -> Option<Self> {
        Some(match kw {
            "struct" => Self::Struct,
            "component" => Self::Component,
            "resource" if is_opaque_res => Self::OpaqueResource,
            "resource" => Self::Resource,
            "event" => Self::Event {
                is_entity: is_entity_ev,
            },
            "message" => Self::Message,
            _ => return None,
        })
    }

    fn to_mir_kind(self) -> MirHostItemKind {
        match self {
            Self::Struct => MirHostItemKind::Struct,
            Self::Component => MirHostItemKind::Component,
            Self::Resource => MirHostItemKind::Resource,
            Self::OpaqueResource => MirHostItemKind::OpaqueResource,
            Self::Event { is_entity: true } => MirHostItemKind::EntityEvent,
            Self::Event { is_entity: false } => MirHostItemKind::Event,
            Self::Message => MirHostItemKind::Message,
        }
    }

    /// Returns `(kratu_keyword, host_schema_field)` for clear `E0101` error messages.
    fn label_and_schema(self) -> (&'static str, &'static str) {
        match self {
            Self::Struct => ("struct", "HostSchema::structs"),
            Self::Component => ("component", "HostSchema::components"),
            Self::Resource => ("resource", "HostSchema::resources"),
            Self::OpaqueResource => ("opaque resource", "HostSchema::resources"),
            Self::Event { .. } => ("event", "HostSchema::events"),
            Self::Message => ("message", "HostSchema::messages"),
        }
    }

    /// Projects the matching slice from [`HostSchema`].
    fn schema_slice(self, schema: &HostSchema) -> &[HostTypeSchema] {
        match self {
            Self::Struct => &schema.structs,
            Self::Component => &schema.components,
            Self::Resource | Self::OpaqueResource => &schema.resources,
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
        let est_exprs = (source.len() / 16).clamp(32, 4096);
        let est_toks = (source.len() / 64).clamp(16, 1024);
        let mut ctx = Self {
            schema,
            source,
            diags: Vec::new(),
            module_name: String::new(),
            imports: Vec::new(),
            has_prelude: false,
            prelude_items: HashSet::new(),
            top_names: HashMap::with_capacity(32),
            components: HashMap::with_capacity(24),
            comp_order: Vec::with_capacity(24),
            resources: HashMap::with_capacity(12),
            res_order: Vec::with_capacity(12),
            structs: HashMap::new(),
            struct_defaults: HashMap::new(),
            extern_structs: HashSet::new(),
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
            local_systems: HashMap::with_capacity(16),
            obs_templates: HashMap::new(),
            fsms: HashMap::new(),
            prefabs: HashMap::new(),
            used_items: HashSet::with_capacity(32),
            scheduled_systems: HashSet::with_capacity(16),
            schedule_sets: HashSet::new(),
            opaque_resources: HashSet::new(),
            tagged_enums: HashMap::new(),
            tagged_variant_defaults: HashMap::new(),
            sys_fuel_limits: HashMap::new(),
            obs_fuel_limits: HashMap::new(),
            static_for_trips: HashMap::new(),
            host_imports: Vec::new(),
            candidate_host_imports: HashMap::new(),
            deferred_tagged_enums: HashMap::new(),
            deferred_tagged_fsms: HashMap::new(),
            expr_types: HashMap::with_capacity(est_exprs),
            token_types: HashMap::with_capacity(est_toks),
            expr_consts: HashMap::new(),
            call_targets: HashMap::with_capacity(est_toks / 2),
            method_targets: HashMap::new(),
            query_opt_aliases: HashMap::new(),
            res_access_indices: HashMap::with_capacity(32),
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
                rust_import_path: "bevy::prelude::ChildOf".into(),
                fields: vec![HostFieldSchema {
                    name: "parent".into(),
                    ty: MirType::Entity,
                    offset: 0,
                    size: 8,
                    align: 8,
                    readonly: true,
                }],
                default_bytes: vec![0; 8],
                ..HostTypeSchema::default()
            });
        ctx.insert_host_type(&child_of, SemaHostItemKind::Component, 0..0, false);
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

        self.validate_attrs(root);
        self.collect_pass_1(root);
        self.collect_pass_2(root);
        self.check_fn_recursion(root);
        self.check_prefab_cycles(root);
        check::check_bodies(self, root);
        self.collect_referenced_host_imports();
        self.emit_unused_warnings();
    }

    /// Collects sorted `MirHostImport` entries for every referenced host item.
    fn collect_referenced_host_imports(&mut self) {
        let mut names: HashSet<&str> = HashSet::new();
        for n in &self.used_items {
            names.insert(n.as_str());
        }
        for n in &self.scheduled_systems {
            names.insert(n.as_str());
        }
        for n in &self.schedule_sets {
            names.insert(n.as_str());
        }
        let mut sorted: Vec<&str> = names.into_iter().collect();
        sorted.sort_unstable();
        for name in sorted {
            if let Some(imp) = self.candidate_host_imports.get(name) {
                self.host_imports.push(imp.clone());
            }
        }
    }

    /// Validates attribute placement and arguments (`@immutable`, `@fuel(N)`).
    fn validate_attrs(&mut self, root: &SyntaxNode) {
        for attr in root.descendants().filter(|n| n.kind() == SyntaxKind::Attr) {
            let name = cst::attr_name(&attr);
            if name == "immutable" {
                let on_comp = attr
                    .parent()
                    .is_some_and(|p| p.kind() == SyntaxKind::CompDecl);
                if !on_comp {
                    self.err(
                        "E0002",
                        span_of(&attr),
                        "`@immutable` is only supported on `component` declarations",
                        "invalid `@immutable` placement",
                    );
                }
                if tokens_non_trivia(&attr)
                    .iter()
                    .any(|t| t.kind() == SyntaxKind::LParen)
                {
                    self.err(
                        "E0002",
                        span_of(&attr),
                        "`@immutable` does not accept arguments",
                        "unexpected attribute arguments",
                    );
                }
            } else if name == "fuel" {
                let parent = attr.parent();
                let valid_parent = parent.as_ref().is_some_and(|p| {
                    matches!(
                        p.kind(),
                        SyntaxKind::SysDecl | SyntaxKind::ObsDecl | SyntaxKind::FsmDecl
                    )
                });
                if !valid_parent {
                    self.err(
                        "E0002",
                        span_of(&attr),
                        "`@fuel(N)` is only supported on `sys`, `on`, and `fsm` declarations",
                        "invalid `@fuel` placement",
                    );
                    continue;
                }
                let inner: Vec<_> = attr
                    .descendants_with_tokens()
                    .filter_map(rowan::NodeOrToken::into_token)
                    .filter(|t| {
                        !matches!(
                            t.kind(),
                            SyntaxKind::Whitespace
                                | SyntaxKind::LineComment
                                | SyntaxKind::BlockComment
                        )
                    })
                    .skip_while(|t| t.kind() != SyntaxKind::LParen)
                    .skip(1)
                    .take_while(|t| t.kind() != SyntaxKind::RParen)
                    .collect();
                let fuel_val = match inner.as_slice() {
                    [tok] if tok.kind() == SyntaxKind::IntLit => match parse_int_u64(tok.text()) {
                        Some((v, suf))
                            if v >= 1
                                && v <= u32::MAX as u64
                                && !matches!(suf, Some("_f32" | "_f64")) =>
                        {
                            Some(v as u32)
                        }
                        _ => None,
                    },
                    _ => None,
                };
                let Some(val) = fuel_val else {
                    self.err(
                        "E0002",
                        span_of(&attr),
                        "`@fuel(N)` requires a single positive integer literal `N >= 1`",
                        "invalid `@fuel` argument",
                    );
                    continue;
                };
                if let Some(p) = parent {
                    match p.kind() {
                        SyntaxKind::SysDecl | SyntaxKind::FsmDecl => {
                            if let Some(id) = first_ident(&p) {
                                let owner = id.text().to_owned();
                                if let std::collections::hash_map::Entry::Vacant(e) =
                                    self.sys_fuel_limits.entry(owner.clone())
                                {
                                    e.insert(val);
                                } else {
                                    self.err(
                                        "E0002",
                                        span_of(&attr),
                                        format!("duplicate `@fuel` attribute on `{owner}`"),
                                        "duplicate `@fuel`",
                                    );
                                }
                            }
                        }
                        SyntaxKind::ObsDecl => {
                            let k = key_of(&p);
                            if let std::collections::hash_map::Entry::Vacant(e) =
                                self.obs_fuel_limits.entry(k)
                            {
                                e.insert(val);
                            } else {
                                self.err(
                                    "E0002",
                                    span_of(&attr),
                                    "duplicate `@fuel` attribute on `on` observer",
                                    "duplicate `@fuel`",
                                );
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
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
        let mut obs_idx = 0u32;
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
                SyntaxKind::ObsDecl => {
                    let toks = tokens_non_trivia(&child);
                    let is_lifecycle = toks.get(1).is_some_and(|t| {
                        matches!(t.text(), "add" | "remove")
                            && toks.get(2).is_some_and(|g| g.kind() == SyntaxKind::Lt)
                    });
                    if !is_lifecycle {
                        let paths = children_of(&child, SyntaxKind::Path);
                        if paths.len() >= 2 {
                            let hname = path_text(&paths[0]);
                            let hsp = span_of(&paths[0]);
                            let ev_name = path_text(&paths[1]);
                            if self.register_top_name(&hname, hsp.clone()) {
                                self.obs_templates
                                    .insert(hname, (obs_idx, ev_name, hsp));
                            }
                        }
                    }
                    obs_idx += 1;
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
    ///
    /// `use kalpa::prelude;` is a virtual import that registers the standard Kalpa host schema
    /// (`Transform`, `FrameTime`, `InputSnapshot`, `SurfaceParams`, `AppExit`,
    /// `math::quat_from_euler`, etc.) idempotently without adding a module dependency.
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
        } else if txt == "kalpa::prelude" {
            self.import_kalpa_prelude(span_of(&p));
        } else if !self.imports.contains(&txt) {
            self.imports.push(txt);
        }
    }

    /// Idempotently registers every item in `HostSchema::standard()`, preferring entries from
    /// `self.schema` (e.g. runtime `TransformLayout` offsets) with `standard_host_schema()` fallback.
    fn import_kalpa_prelude(&mut self, sp: Range<usize>) {
        if self.has_prelude {
            return;
        }
        self.has_prelude = true;
        let std_schema = crate::mir::schema::cached_standard_host_schema();
        for std_c in &std_schema.components {
            if std_c.name == "ChildOf" {
                // `ChildOf` is pre-seeded in `SemaCtx::new` with `record_order = false`.
                self.prelude_items.insert("ChildOf".to_owned());
                continue;
            }
            let ht = self
                .schema
                .components
                .iter()
                .find(|c| c.name == std_c.name)
                .unwrap_or(std_c);
            self.register_prelude_type(ht, SemaHostItemKind::Component, sp.clone());
        }
        for std_r in &std_schema.resources {
            let ht = self
                .schema
                .resources
                .iter()
                .find(|r| r.name == std_r.name)
                .unwrap_or(std_r);
            self.register_prelude_type(ht, SemaHostItemKind::Resource, sp.clone());
        }
        for std_m in &std_schema.messages {
            let ht = self
                .schema
                .messages
                .iter()
                .find(|m| m.name == std_m.name)
                .unwrap_or(std_m);
            self.register_prelude_type(ht, SemaHostItemKind::Message, sp.clone());
        }
        for std_e in &std_schema.events {
            let ht = self
                .schema
                .events
                .iter()
                .find(|e| e.name == std_e.name)
                .unwrap_or(std_e);
            self.register_prelude_type(
                ht,
                SemaHostItemKind::Event { is_entity: false },
                sp.clone(),
            );
        }
        for std_f in &std_schema.extern_fns {
            let sig = self
                .schema
                .extern_fns
                .iter()
                .find(|f| f.path == std_f.path)
                .unwrap_or(std_f)
                .clone();
            if self.extern_fns.contains_key(&sig.path) {
                continue;
            }
            if self.register_top_name(&sig.path, sp.clone()) {
                self.prelude_items.insert(sig.path.clone());
                self.record_fn_host_import(&sig);
                self.extern_fns.insert(sig.path.clone(), sig);
            }
        }
    }

    /// Registers one prelude host type idempotently against prior explicit `extern` declarations,
    /// while preserving `E0303` on local declaration collisions.
    fn register_prelude_type(
        &mut self,
        ht: &HostTypeSchema,
        kind: SemaHostItemKind,
        sp: Range<usize>,
    ) {
        if self.top_names.contains_key(&ht.name) {
            let already_extern = match kind {
                SemaHostItemKind::Struct => self.extern_structs.contains(&ht.name),
                SemaHostItemKind::Component => {
                    self.components.get(&ht.name).is_some_and(|i| i.is_extern)
                }
                SemaHostItemKind::Resource | SemaHostItemKind::OpaqueResource => {
                    self.resources.get(&ht.name).is_some_and(|i| i.is_extern)
                }
                SemaHostItemKind::Event { .. } => {
                    self.events.get(&ht.name).is_some_and(|i| i.def.is_extern)
                }
                SemaHostItemKind::Message => {
                    self.messages.get(&ht.name).is_some_and(|i| i.is_extern)
                }
            };
            if already_extern {
                return;
            }
            let _ = self.register_top_name(&ht.name, sp);
            return;
        }
        self.top_names.insert(ht.name.clone(), sp.clone());
        self.prelude_items.insert(ht.name.clone());
        self.insert_host_type(ht, kind, sp, true);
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

    /// Imports `extern [opaque] component/resource/event/message/sys/set/fn` symbols from [`HostSchema`].
    fn collect_extern(&mut self, node: &SyntaxNode) {
        let toks = tokens_non_trivia(node);
        let Some(second) = toks.get(1) else { return };
        if second.kind() == SyntaxKind::KwFn {
            self.collect_extern_fn(node);
            return;
        }

        let is_entity_ev = second.text() == "entity";
        let is_opaque_res = second.text() == "opaque";
        let kind_kw = if is_entity_ev || is_opaque_res {
            toks.get(2).map_or("", |t| t.text())
        } else {
            second.text()
        };

        for p in children_of(node, SyntaxKind::Path) {
            let (name, sp) = (path_text(&p), span_of(&p));
            if let Some(kind) = SemaHostItemKind::from_kw(kind_kw, is_entity_ev, is_opaque_res) {
                self.import_host_type(&name, sp, kind);
            } else if matches!(kind_kw, "sys" | "set") {
                let is_sys = kind_kw == "sys";
                let (allowed, field) = if is_sys {
                    (&self.schema.extern_systems, "extern_systems")
                } else {
                    (&self.schema.extern_sets, "extern_sets")
                };
                if allowed.contains(&name) {
                    if !self.prelude_items.remove(&name) && self.register_top_name(&name, sp) {
                        if is_sys {
                            self.extern_systems.insert(name);
                        } else {
                            self.candidate_host_imports.insert(
                                name.clone(),
                                MirHostImport {
                                    canonical_name: name.clone(),
                                    kind: MirHostItemKind::Set,
                                    rust_import_path: name.clone(),
                                    rust_plugin_path: None,
                                    is_sync_component: false,
                                },
                            );
                            self.extern_sets.insert(name);
                        }
                    }
                } else {
                    let expected_kind = if is_sys {
                        None
                    } else {
                        Some(MirHostItemKind::Set)
                    };
                    self.emit_missing_host_item_err(
                        sp,
                        format!("unknown `extern {kind_kw} {name}`"),
                        format!("not found in `HostSchema::{field}`"),
                        &name,
                        expected_kind,
                    );
                }
            }
        }
    }

    /// Emits `E0101` with a Cargo feature hint if `name` is registered in `schema.disabled_catalog`.
    fn emit_missing_host_item_err(
        &mut self,
        sp: Range<usize>,
        msg: String,
        label: String,
        name: &str,
        expected_kind: Option<MirHostItemKind>,
    ) {
        let disabled = self.schema.disabled_catalog.iter().find(|entry| {
            entry.canonical_name == name && expected_kind.is_none_or(|k| entry.kind == k)
        });
        if let Some(entry) = disabled {
            let help = format!("enable Cargo feature `{}` on host", entry.required_feature);
            self.err_help("E0101", sp, msg, label, &help);
        } else {
            self.err("E0101", sp, msg, label);
        }
    }

    /// Records a candidate [`MirHostImport`] for an active [`HostFnSig`] (if it carries a Rust path).
    fn record_fn_host_import(&mut self, sig: &HostFnSig) {
        if let Some(ref rust_import_path) = sig.rust_import_path
            && !rust_import_path.is_empty()
        {
            self.candidate_host_imports.insert(
                sig.path.clone(),
                MirHostImport {
                    canonical_name: sig.path.clone(),
                    kind: MirHostItemKind::ExternFn,
                    rust_import_path: rust_import_path.clone(),
                    rust_plugin_path: None,
                    is_sync_component: rust_import_path.starts_with("kalpa_sync::"),
                },
            );
        }
    }

    /// Validates an `extern fn` signature against `HostSchema::extern_fns` (`E0101` / `E0401`).
    fn collect_extern_fn(&mut self, node: &SyntaxNode) {
        let Some(p) = first_child(node, SyntaxKind::Path) else {
            return;
        };
        let path = path_text(&p);
        let mut params = Vec::new();
        let mut param_modes = Vec::new();
        if let Some(pl) = first_child(node, SyntaxKind::ParamList) {
            for param in children_of(&pl, SyntaxKind::Param) {
                let (ty, mode) = self.resolve_extern_fn_param_type(&param);
                params.push(ty);
                param_modes.push(mode);
            }
        }
        let ret = first_child(node, SyntaxKind::Type).map_or(MirType::Unit, |t| {
            let rty = self.resolve_type_node(&t, false);
            if matches!(rty, MirType::OpaqueResource(_)) {
                self.err_help(
                    "E0103",
                    span_of(&t),
                    "opaque host resources cannot be returned by value from `extern fn`",
                    "opaque resource return type",
                    "borrow opaque resources via `&R` / `&mut R` parameters",
                );
            }
            rty
        });

        let sig = self
            .schema
            .extern_fns
            .iter()
            .find(|f| f.path == path)
            .cloned()
            .or_else(|| {
                let in_disabled = self
                    .schema
                    .disabled_catalog
                    .iter()
                    .any(|e| e.canonical_name == path);
                if in_disabled {
                    None
                } else {
                    lookup_ease_leaf(&path).map(|(sym, ps, r)| HostFnSig {
                        path: path.clone(),
                        symbol: sym.to_owned(),
                        params: ps.to_vec(),
                        param_modes: Vec::new(),
                        ret: r,
                        rust_import_path: None,
                        required_feature: None,
                    })
                }
            });

        let Some(sig) = sig else {
            self.emit_missing_host_item_err(
                span_of(&p),
                format!("unknown `extern fn {path}`"),
                "not found in `HostSchema::extern_fns`".to_owned(),
                &path,
                Some(MirHostItemKind::ExternFn),
            );
            return;
        };
        let sig_modes = if sig.param_modes.is_empty() {
            vec![ExternParamMode::Value; sig.params.len()]
        } else {
            sig.param_modes.clone()
        };
        let params_match = sig.params.len() == params.len()
            && sig
                .params
                .iter()
                .zip(params.iter())
                .all(|(a, b)| mir_type_structurally_matches(a, b));
        if !params_match
            || sig_modes != param_modes
            || !mir_type_structurally_matches(&sig.ret, &ret)
        {
            let msg = format!("`extern fn {path}` signature does not match `HostSchema`");
            let help = "align parameter and return types with the registered `HostFnSig`";
            self.err_help(
                "E0401",
                span_of(&p),
                msg,
                "signature mismatch with host function",
                help,
            );
        } else if !self.prelude_items.remove(&path) && self.register_top_name(&path, span_of(&p)) {
            let mut resolved_sig = sig;
            resolved_sig.params = params;
            resolved_sig.param_modes = param_modes;
            resolved_sig.ret = ret;
            self.record_fn_host_import(&resolved_sig);
            for pt in &resolved_sig.params {
                self.seed_referenced_host_structs(pt);
            }
            self.seed_referenced_host_structs(&resolved_sig.ret);
            self.extern_fns.insert(path, resolved_sig);
        }
    }

    /// Auto-seeds any [`HostSchema::structs`] entries referenced recursively by imported fields or signatures.
    fn seed_referenced_host_structs(&mut self, ty: &MirType) {
        match ty {
            MirType::Struct { name, fields, .. } => {
                if !self.structs.contains_key(name)
                    && let Some(ht) = self.schema.structs.iter().find(|s| &s.name == name).cloned()
                {
                    if self.register_top_name(&ht.name, 0..0) {
                        self.insert_host_type(&ht, SemaHostItemKind::Struct, 0..0, false);
                    }
                } else {
                    for f in fields {
                        if !f.is_padding {
                            self.seed_referenced_host_structs(&f.ty);
                        }
                    }
                }
            }
            MirType::Array(inner, _) | MirType::Option(inner) => {
                self.seed_referenced_host_structs(inner);
            }
            MirType::Tuple(ts) => {
                for t in ts {
                    self.seed_referenced_host_structs(t);
                }
            }
            MirType::TaggedEnum { variants, .. } => {
                for v in variants {
                    for f in &v.fields {
                        if !f.is_padding {
                            self.seed_referenced_host_structs(&f.ty);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    /// Resolves a named host item from `HostSchema` into `SemaCtx` (`ChildOf` merges without duplicate errors).
    fn import_host_type(&mut self, name: &str, sp: Range<usize>, kind: SemaHostItemKind) {
        let Some(ht) = kind
            .schema_slice(self.schema)
            .iter()
            .find(|c| c.name == name)
            .cloned()
        else {
            let (label_kw, schema_field) = kind.label_and_schema();
            self.emit_missing_host_item_err(
                sp,
                format!("unknown `extern {label_kw} {name}`"),
                format!("not found in `{schema_field}`"),
                name,
                Some(kind.to_mir_kind()),
            );
            return;
        };
        if matches!(kind, SemaHostItemKind::OpaqueResource) && !ht.is_opaque() {
            self.err_help(
                "E0102",
                sp,
                format!("`{name}` is a POD resource, not an opaque resource"),
                "expected opaque host resource",
                &format!("declare with `extern resource {name};`"),
            );
            return;
        }
        if matches!(kind, SemaHostItemKind::Resource) && ht.is_opaque() {
            self.err_help(
                "E0103",
                sp,
                format!("`{name}` is an opaque host resource and cannot be imported as POD"),
                "opaque resource requires `opaque` qualifier",
                &format!("declare with `extern opaque resource {name};`"),
            );
            return;
        }
        let is_child_of = matches!(kind, SemaHostItemKind::Component) && name == "ChildOf";
        let already_auto_struct =
            matches!(kind, SemaHostItemKind::Struct) && self.extern_structs.contains(name);
        if is_child_of {
            self.prelude_items.remove(name);
            self.insert_host_type(&ht, kind, sp, false);
        } else if already_auto_struct || self.prelude_items.remove(name) {
            // Already registered idempotently via `use kalpa::prelude;` or auto-seeded host struct.
        } else if self.register_top_name(name, sp.clone()) {
            self.insert_host_type(&ht, kind, sp, true);
        }
    }

    /// Converts a [`HostTypeSchema`] into `TypeDefInfo` / `MirEvent` and records declaration order.
    fn insert_host_type(
        &mut self,
        ht: &HostTypeSchema,
        kind: SemaHostItemKind,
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
        for f in &fields {
            if !f.is_padding {
                self.seed_referenced_host_structs(&f.ty);
            }
        }
        let default_bytes = if ht.default_bytes.len() == ht.size as usize {
            ht.default_bytes.clone()
        } else {
            vec![0; ht.size as usize]
        };
        let effective_kind = if matches!(kind, SemaHostItemKind::Resource) && ht.is_opaque() {
            SemaHostItemKind::OpaqueResource
        } else {
            kind
        };
        let is_opaque = matches!(effective_kind, SemaHostItemKind::OpaqueResource);
        let is_sparse = matches!(effective_kind, SemaHostItemKind::Component) && ht.is_sparse;
        let make_info = |flags, readonly| TypeDefInfo {
            name: ht.name.clone(),
            is_extern: true,
            is_tag: false,
            is_relation: false,
            sparse: is_sparse,
            is_opaque,
            readonly,
            immutable: false,
            size: if is_opaque { 0 } else { ht.size },
            align: if is_opaque { 1 } else { ht.align },
            flags,
            schema_hash: ht.schema_hash,
            fields: if is_opaque {
                Vec::new()
            } else {
                fields.clone()
            },
            default_bytes: if is_opaque {
                Vec::new()
            } else {
                default_bytes.clone()
            },
            required_comps: Vec::new(),
            tagged_variants: None,
            decl_span: decl_span.clone(),
        };

        if !ht.rust_import_path.is_empty() {
            let is_sync_component = ht.rust_import_path.starts_with("kalpa_sync::")
                || ht.rust_plugin_path.as_deref() == Some("kalpa_sync::KalpaSyncPlugin");
            self.candidate_host_imports.insert(
                ht.name.clone(),
                MirHostImport {
                    canonical_name: ht.name.clone(),
                    kind: effective_kind.to_mir_kind(),
                    rust_import_path: ht.rust_import_path.clone(),
                    rust_plugin_path: ht.rust_plugin_path.clone(),
                    is_sync_component,
                },
            );
        }

        let (order, name) = match effective_kind {
            SemaHostItemKind::Struct => {
                self.extern_structs.insert(ht.name.clone());
                self.structs.insert(
                    ht.name.clone(),
                    MirType::Struct {
                        name: ht.name.clone(),
                        size: ht.size,
                        align: ht.align,
                        fields,
                    },
                );
                self.struct_defaults.insert(ht.name.clone(), default_bytes);
                return;
            }
            SemaHostItemKind::Resource => {
                self.resources
                    .insert(ht.name.clone(), make_info(COMP_FLAG_RESOURCE, ht.readonly));
                (&mut self.res_order, ht.name.clone())
            }
            SemaHostItemKind::OpaqueResource => {
                self.opaque_resources.insert(ht.name.clone());
                self.resources.insert(
                    ht.name.clone(),
                    make_info(COMP_FLAG_OPAQUE_RES, ht.readonly),
                );
                (&mut self.res_order, ht.name.clone())
            }
            SemaHostItemKind::Event { is_entity } => {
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
            SemaHostItemKind::Message => {
                self.messages
                    .insert(ht.name.clone(), make_info(COMP_FLAG_MESSAGE, ht.readonly));
                (&mut self.msg_order, ht.name.clone())
            }
            SemaHostItemKind::Component => {
                let ro = ht.readonly || ht.name == "ChildOf";
                let flags = if ht.is_sparse {
                    COMP_FLAG_SPARSE
                } else {
                    COMP_FLAG_DENSE
                };
                self.components
                    .insert(ht.name.clone(), make_info(flags, ro));
                (&mut self.comp_order, ht.name.clone())
            }
        };
        if record_order {
            order.push(name);
        }
    }

    /// Collects a `#[repr(u8)]` unit `enum` or defers a `#[repr(C, u8)]` tagged-union `enum` to Pass 2 (`E0105`/`E0303`).
    fn collect_enum(&mut self, node: &SyntaxNode) {
        let Some((name, sp)) = first_ident_name_span(node) else {
            return;
        };
        if !self.register_top_name(&name, sp) {
            return;
        }
        let mut variant_nodes = Vec::new();
        let (mut seen_disc, mut seen_names, mut next_disc) = (HashSet::new(), HashSet::new(), 0u16);
        let mut has_payload = false;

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
                continue;
            }
            if first_child(&v, SyntaxKind::FieldBlock).is_some() {
                has_payload = true;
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
            variant_nodes.push((vname, disc, v));
        }

        if has_payload {
            self.deferred_tagged_enums.insert(name, variant_nodes);
        } else {
            let variants: Vec<(String, u8)> = variant_nodes
                .into_iter()
                .map(|(vn, d, _)| (vn, d))
                .collect();
            self.enums
                .insert(name.clone(), MirType::Enum { name, variants });
        }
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
            if node.kind() != SyntaxKind::FsmDecl
                && first_child(&v, SyntaxKind::FieldBlock).is_some()
            {
                self.err_help(
                    "E0105",
                    span_of(&v),
                    format!("`state {owner}` variant `{vname}` cannot carry fields"),
                    "fields are only allowed on `enum` and `fsm` variants",
                    "use `fsm` or `enum` for POD tagged-union variant payloads",
                );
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

    /// Registers an `fsm` declaration as a dense component and `Enum` / `TaggedEnum`.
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
        let default_variant = default_variant.min(255);
        let variant_nodes: Vec<SyntaxNode> = children_of(node, SyntaxKind::StateVariant);
        let has_payload = variant_nodes
            .iter()
            .any(|v| first_child(v, SyntaxKind::FieldBlock).is_some());

        if has_payload {
            let mut specs = Vec::new();
            let mut seen = HashSet::new();
            for v in variant_nodes {
                let Some(tok) = first_ident(&v) else {
                    continue;
                };
                let vname = tok.text().to_owned();
                if !seen.insert(vname.clone()) {
                    continue;
                }
                let disc = specs.len();
                if disc >= 256 {
                    break;
                }
                specs.push((vname, disc as u8, v));
            }
            self.comp_order.push(name.clone());
            self.deferred_tagged_fsms
                .insert(name, (node.clone(), sp, specs, default_variant));
            return;
        }

        let variants: Vec<(String, u8)> = var_names
            .into_iter()
            .take(256)
            .enumerate()
            .map(|(i, n)| (n, i as u8))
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

    /// Pass 2: solves constants, structs, tagged enums/FSMs, components, resources, events,
    /// messages, `require(...)`, and pure helper `fn` signatures in strict dependency order.
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    fn collect_pass_2(&mut self, root: &SyntaxNode) {
        let struct_nodes = children_of(root, SyntaxKind::StructDecl);
        let mut deferred_type_names: HashSet<String> = struct_nodes
            .iter()
            .filter_map(|s| first_ident(s).map(|t| t.text().to_owned()))
            .collect();
        deferred_type_names.extend(self.deferred_tagged_enums.keys().cloned());
        deferred_type_names.extend(self.deferred_tagged_fsms.keys().cloned());

        // Scalar/array-length `const`s resolve before `struct`s/tagged enums so `[T; N]` fields can use them;
        // struct/tagged-enum-typed `const`s resolve immediately after layouts are solved.
        let const_nodes = children_of(root, SyntaxKind::ConstDecl);
        let (deferred_consts, early_consts): (Vec<_>, Vec<_>) = const_nodes.iter().partition(|c| {
            first_child(c, SyntaxKind::Type)
                .is_some_and(|t| type_mentions_any(&t, &deferred_type_names))
        });

        for c in early_consts {
            self.collect_const(c);
        }
        self.solve_layout_decls_topo(&struct_nodes);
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
        for p in children_of(root, SyntaxKind::PrefabDecl) {
            self.collect_prefab_sig(&p);
        }
    }

    /// Topologically orders `struct`s, tagged `enum`s, and tagged `fsm`s (`E0104` on layout cycles).
    fn solve_layout_decls_topo(&mut self, struct_nodes: &[SyntaxNode]) {
        enum LayoutDeclItem {
            Struct(SyntaxNode),
            TaggedEnum(String),
            TaggedFsm(String),
        }

        let mut items: Vec<LayoutDeclItem> = Vec::new();
        let mut first_idx: HashMap<String, usize> = HashMap::new();

        for n in struct_nodes {
            let idx = items.len();
            if let Some(tok) = first_ident(n) {
                first_idx.entry(tok.text().to_owned()).or_insert(idx);
            }
            items.push(LayoutDeclItem::Struct(n.clone()));
        }
        let mut tagged_enum_names: Vec<String> =
            self.deferred_tagged_enums.keys().cloned().collect();
        tagged_enum_names.sort();
        for name in tagged_enum_names {
            let idx = items.len();
            first_idx.entry(name.clone()).or_insert(idx);
            items.push(LayoutDeclItem::TaggedEnum(name));
        }
        let mut tagged_fsm_names: Vec<String> = self.deferred_tagged_fsms.keys().cloned().collect();
        tagged_fsm_names.sort();
        for name in tagged_fsm_names {
            let idx = items.len();
            first_idx.entry(name.clone()).or_insert(idx);
            items.push(LayoutDeclItem::TaggedFsm(name));
        }

        let collect_fb_deps = |fb: &SyntaxNode,
                               first_idx: &HashMap<String, usize>,
                               out: &mut Vec<(usize, Range<usize>)>| {
            for fd in children_of(fb, SyntaxKind::FieldDecl) {
                if let Some(ty) = first_child(&fd, SyntaxKind::Type) {
                    for p in ty.descendants().filter(|d| d.kind() == SyntaxKind::Path) {
                        let dep_name = path_text(&p);
                        if let Some(&dep_i) = first_idx.get(&dep_name) {
                            out.push((dep_i, span_of(&p)));
                        }
                    }
                }
            }
        };

        let mut deps: Vec<Vec<(usize, Range<usize>)>> = vec![Vec::new(); items.len()];
        for (i, item) in items.iter().enumerate() {
            match item {
                LayoutDeclItem::Struct(n) => {
                    if let Some(fb) = first_child(n, SyntaxKind::FieldBlock) {
                        collect_fb_deps(&fb, &first_idx, &mut deps[i]);
                    }
                }
                LayoutDeclItem::TaggedEnum(name) => {
                    if let Some(specs) = self.deferred_tagged_enums.get(name) {
                        for (_, _, vnode) in specs {
                            if let Some(fb) = first_child(vnode, SyntaxKind::FieldBlock) {
                                collect_fb_deps(&fb, &first_idx, &mut deps[i]);
                            }
                        }
                    }
                }
                LayoutDeclItem::TaggedFsm(name) => {
                    if let Some((_, _, specs, _)) = self.deferred_tagged_fsms.get(name) {
                        for (_, _, vnode) in specs {
                            if let Some(fb) = first_child(vnode, SyntaxKind::FieldBlock) {
                                collect_fb_deps(&fb, &first_idx, &mut deps[i]);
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
                        "cyclic type field layout is infinite size",
                        "cyclic layout reference",
                    );
                } else if state[*dep] == 0 {
                    visit(ctx, *dep, deps, state, order);
                }
            }
            state[idx] = 2;
            order.push(idx);
        }

        let mut state = vec![0u8; items.len()];
        let mut order = Vec::with_capacity(items.len());
        for i in 0..items.len() {
            visit(self, i, &deps, &mut state, &mut order);
        }

        for idx in order {
            match &items[idx] {
                LayoutDeclItem::Struct(n) => self.collect_struct(n),
                LayoutDeclItem::TaggedEnum(name) => self.solve_tagged_enum(name),
                LayoutDeclItem::TaggedFsm(name) => self.solve_tagged_fsm(name),
            }
        }
    }

    fn record_tagged_variant_defaults(&mut self, name: &str, var_defaults: &[(u8, Vec<u8>)]) {
        for (disc, pdefs) in var_defaults {
            self.tagged_variant_defaults
                .insert((name.to_owned(), *disc), pdefs.clone());
        }
    }

    /// Computes `#[repr(C, u8)]` tagged-union enum layout and registers it into `enums` / `tagged_enums`.
    fn solve_tagged_enum(&mut self, name: &str) {
        let Some(specs) = self.deferred_tagged_enums.get(name).cloned() else {
            return;
        };
        let sp = self.top_names.get(name).cloned().unwrap_or(0..0);
        let (size, align, variants, var_defaults) = self.solve_tagged_enum_variants(sp, &specs);
        self.record_tagged_variant_defaults(name, &var_defaults);
        let default_bytes =
            Self::build_tagged_enum_default_bytes(size, &variants, &var_defaults, 0);
        let tagged_ty = MirType::TaggedEnum {
            name: name.to_owned(),
            size,
            align,
            variants,
        };
        self.struct_defaults.insert(name.to_owned(), default_bytes);
        self.enums.insert(name.to_owned(), tagged_ty.clone());
        self.tagged_enums.insert(name.to_owned(), tagged_ty);
    }

    /// Computes `#[repr(C, u8)]` tagged-union `fsm` component layout and registers `components` / `fsms`.
    fn solve_tagged_fsm(&mut self, name: &str) {
        let Some((node, sp, specs, default_variant)) = self.deferred_tagged_fsms.get(name).cloned()
        else {
            return;
        };
        let default_idx = (default_variant as usize).min(specs.len().saturating_sub(1));
        let (size, align, variants, var_defaults) =
            self.solve_tagged_enum_variants(sp.clone(), &specs);
        self.record_tagged_variant_defaults(name, &var_defaults);
        let default_bytes =
            Self::build_tagged_enum_default_bytes(size, &variants, &var_defaults, default_idx);
        let tagged_ty = MirType::TaggedEnum {
            name: name.to_owned(),
            size,
            align,
            variants: variants.clone(),
        };
        let unit_variants: Vec<(String, u8)> = variants
            .iter()
            .map(|v| (v.name.clone(), v.discriminant))
            .collect();
        let field = MirField {
            name: "state".into(),
            ty: tagged_ty.clone(),
            offset: 0,
            size,
            align,
            type_hash: tagged_ty.type_hash(),
            type_tag: tagged_ty.abi_field_tag().unwrap_or(20),
            is_padding: false,
        };
        let mut info = TypeDefInfo::local(
            name.to_owned(),
            size,
            align,
            COMP_FLAG_DENSE,
            vec![field],
            default_bytes,
            sp,
        );
        info.required_comps = collect_require_names(&node);
        info.tagged_variants = Some(variants);
        self.components.insert(name.to_owned(), info);
        self.enums.insert(name.to_owned(), tagged_ty.clone());
        self.tagged_enums.insert(name.to_owned(), tagged_ty.clone());
        self.fsms.insert(
            name.to_owned(),
            FsmInfo {
                variants: unit_variants,
                default_variant,
                enum_ty: tagged_ty,
            },
        );
    }

    /// Builds the full `size`-byte default image for the `idx`-th tagged-union variant.
    fn build_tagged_enum_default_bytes(
        size: u32,
        variants: &[MirEnumVariant],
        var_defaults: &[(u8, Vec<u8>)],
        idx: usize,
    ) -> Vec<u8> {
        let mut buf = vec![0u8; size as usize];
        if let (Some(v), Some((_, pdefs))) = (variants.get(idx), var_defaults.get(idx)) {
            if !buf.is_empty() {
                buf[0] = v.discriminant;
            }
            let off = v.payload_offset as usize;
            if let Some(dst) = buf.get_mut(off..off.saturating_add(pdefs.len())) {
                dst.copy_from_slice(pdefs);
            }
        }
        buf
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
                info.immutable = has_attr(node, "immutable");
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

    /// Collects a compile-time `prefab Name(params...) { ... }` signature and enforces POD parameter types (`E0103`).
    fn collect_prefab_sig(&mut self, node: &SyntaxNode) {
        let Some((name, sp)) = cst::prefab_name_span(node) else {
            return;
        };
        if !self.register_top_name(&name, sp.clone()) {
            return;
        }
        let mut seen_params = HashSet::new();
        let params: Vec<(String, MirType, Range<usize>)> = first_child(node, SyntaxKind::ParamList)
            .into_iter()
            .flat_map(|pl| children_of(&pl, SyntaxKind::Param))
            .map(|p| {
                let p_name = first_ident(&p).map_or_else(String::new, |t| t.text().to_owned());
                let p_sp = span_of(&p);
                if !p_name.is_empty() && !seen_params.insert(p_name.clone()) {
                    self.err(
                        "E0303",
                        p_sp.clone(),
                        format!("duplicate parameter `{p_name}` in `prefab {name}`"),
                        "duplicate parameter",
                    );
                }
                let p_ty = first_child(&p, SyntaxKind::Type).map_or(MirType::Unit, |t| {
                    let st = self.resolve_type_node_sema(&t, true);
                    let ty = st.into_mir();
                    if ty == MirType::Unit {
                        self.err_help(
                            "E0103",
                            span_of(&t),
                            "non-POD unit type `()` cannot be used as a `prefab` parameter",
                            "non-POD parameter type",
                            "use a concrete POD type such as `f32`, `u32`, `vec3`, or `struct`",
                        );
                    }
                    ty
                });
                (p_name, p_ty, p_sp)
            })
            .collect();
        let spawn_body = first_child(node, SyntaxKind::SpawnBody);
        self.prefabs.insert(
            name,
            PrefabInfo {
                params,
                spawn_body,
                decl_span: sp,
                has_children: false,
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

    /// Runs a 3-color DFS over `prefab` spreads (`E0206`) and computes transitive `has_children`.
    #[cfg_attr(feature = "profiling", hotpath::measure)]
    fn check_prefab_cycles(&mut self, root: &SyntaxNode) {
        let mut adj: HashMap<String, Vec<(String, Range<usize>)>> = HashMap::new();
        let mut direct_spreads: HashMap<String, Vec<String>> = HashMap::new();
        let mut direct_children: HashMap<String, bool> = HashMap::new();

        for pnode in children_of(root, SyntaxKind::PrefabDecl) {
            let Some((name, sp)) = cst::prefab_name_span(&pnode) else {
                continue;
            };
            if !self
                .prefabs
                .get(&name)
                .is_some_and(|info| info.decl_span == sp)
            {
                continue;
            }
            let edges: Vec<(String, Range<usize>)> = pnode
                .descendants()
                .filter(|n| n.kind() == SyntaxKind::PrefabSpread)
                .filter_map(|spread| first_child(&spread, SyntaxKind::Path))
                .filter_map(|p| {
                    let target = path_text(&p);
                    self.prefabs
                        .contains_key(&target)
                        .then(|| (target, span_of(&p)))
                })
                .collect();
            adj.insert(name.clone(), edges);

            if let Some(sb) = first_child(&pnode, SyntaxKind::SpawnBody) {
                direct_children.insert(
                    name.clone(),
                    first_child(&sb, SyntaxKind::ChildrenBlock).is_some(),
                );
                let spreads: Vec<String> = children_of(&sb, SyntaxKind::PrefabSpread)
                    .iter()
                    .filter_map(|spread| first_child(spread, SyntaxKind::Path))
                    .map(|p| path_text(&p))
                    .collect();
                direct_spreads.insert(name, spreads);
            }
        }

        let mut visit = HashMap::new();
        let mut names: Vec<String> = self.prefabs.keys().cloned().collect();
        names.sort();
        for name in &names {
            self.dfs_graph_cycle(
                name,
                &adj,
                &mut visit,
                "E0206",
                "cyclic `prefab` template recursion involving",
                "cyclic prefab spread is forbidden in Kratu",
                "break the cycle between `prefab` templates",
            );
        }

        fn has_children_rec(
            name: &str,
            direct_children: &HashMap<String, bool>,
            direct_spreads: &HashMap<String, Vec<String>>,
            visiting: &mut HashSet<String>,
            memo: &mut HashMap<String, bool>,
        ) -> bool {
            if let Some(&cached) = memo.get(name) {
                return cached;
            }
            if !visiting.insert(name.to_owned()) {
                return false;
            }
            let mut has = direct_children.get(name).copied().unwrap_or(false);
            if !has && let Some(targets) = direct_spreads.get(name) {
                for t in targets {
                    if has_children_rec(t, direct_children, direct_spreads, visiting, memo) {
                        has = true;
                        break;
                    }
                }
            }
            visiting.remove(name);
            memo.insert(name.to_owned(), has);
            has
        }

        let mut visiting = HashSet::new();
        let mut memo = HashMap::new();
        for name in &names {
            let has = has_children_rec(
                name,
                &direct_children,
                &direct_spreads,
                &mut visiting,
                &mut memo,
            );
            if let Some(info) = self.prefabs.get_mut(name) {
                info.has_children = has;
            }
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
                is_opaque: r.is_opaque,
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

/// Structural [`MirType`] equivalence allowing manifest-loaded structs (`type_hash == 0`,
/// omitting `_kalpa_pad_N`) to match compiler-solved component structs cleanly.
fn mir_type_structurally_matches(a: &MirType, b: &MirType) -> bool {
    match (a, b) {
        (MirType::Option(x), MirType::Option(y)) => mir_type_structurally_matches(x, y),
        (MirType::Array(x, nx), MirType::Array(y, ny)) => {
            nx == ny && mir_type_structurally_matches(x, y)
        }
        (
            MirType::Struct {
                name: na,
                size: sa,
                align: aa,
                fields: fa,
            },
            MirType::Struct {
                name: nb,
                size: sb,
                align: ab,
                fields: fb,
            },
        ) => {
            if na != nb || sa != sb || aa != ab {
                return false;
            }
            let fa_nonpad: Vec<_> = fa.iter().filter(|f| !f.is_padding).collect();
            let fb_nonpad: Vec<_> = fb.iter().filter(|f| !f.is_padding).collect();
            fa_nonpad.len() == fb_nonpad.len()
                && fa_nonpad.into_iter().zip(fb_nonpad).all(|(x, y)| {
                    x.name == y.name
                        && x.offset == y.offset
                        && x.size == y.size
                        && mir_type_structurally_matches(&x.ty, &y.ty)
                })
        }
        _ => a == b,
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

    fn run_sema<'a>(src: &'a str, schema: &'a HostSchema) -> Result<SemaCtx<'a>, Vec<Diagnostic>> {
        let parsed = crate::parse(src);
        let parse_errs: Vec<_> = parsed
            .diagnostics
            .iter()
            .filter(|d| d.severity == Severity::Error)
            .cloned()
            .collect();
        if !parse_errs.is_empty() {
            return Err(parse_errs);
        }
        let Some(root) = parsed.root() else {
            return Err(Vec::new());
        };
        let mut ctx = SemaCtx::new(schema, src);
        ctx.collect_and_check(&root);
        let errs: Vec<_> = ctx
            .diags
            .iter()
            .filter(|d| d.severity == Severity::Error)
            .cloned()
            .collect();
        if errs.is_empty() { Ok(ctx) } else { Err(errs) }
    }

    #[test]
    fn disabled_catalog_emits_feature_hint_and_collects_host_imports() {
        use crate::mir::types::{DisabledFeatureSymbol, HostItemKind as MKind};

        let mut schema = HostSchema::standard();
        schema.disabled_catalog.push(DisabledFeatureSymbol {
            canonical_name: "avian::raycast".into(),
            kind: MKind::ExternFn,
            required_feature: "kalpa/avian3d".into(),
        });
        schema.disabled_catalog.push(DisabledFeatureSymbol {
            canonical_name: "SpatialWorld".into(),
            kind: MKind::OpaqueResource,
            required_feature: "kalpa/avian3d".into(),
        });
        let missing_src = "module d;\nextern opaque resource SpatialWorld;\nextern fn avian::raycast() -> bool;\n";
        let errs = run_sema(missing_src, &schema)
            .err()
            .expect("expected E0101 errors");
        let hinted: Vec<_> = errs.iter().filter(|d| d.code == "E0101").collect();
        assert_eq!(hinted.len(), 2, "{errs:#?}");
        assert!(
            hinted
                .iter()
                .all(|d| d.help.as_deref() == Some("enable Cargo feature `kalpa/avian3d` on host")),
            "{hinted:#?}"
        );

        let used_src = r#"
            module hi;
            use kalpa::prelude;
            sys s(time: &FrameTime) {
                let _ = query(tf: &mut Transform, sp: &SurfaceParams).update(|c| {
                    c.tf.translation.x += time.dt;
                });
            }
            schedule Update { s }
        "#;
        let std_schema = HostSchema::standard();
        let ctx = run_sema(used_src, &std_schema).unwrap();
        let names: Vec<&str> = ctx
            .host_imports
            .iter()
            .map(|h| h.canonical_name.as_str())
            .collect();
        assert!(names.contains(&"Transform"), "{names:?}");
        assert!(names.contains(&"SurfaceParams"), "{names:?}");
        assert!(!names.contains(&"SurfaceAssets"), "{names:?}");
    }

    #[test]
    fn opaque_resource_borrows_and_restrictions() {
        use crate::mir::types::HostItemKind as MKind;

        let mut schema = HostSchema::standard();
        schema.resources.push(HostTypeSchema {
            name: "SpatialWorld".into(),
            kind: MKind::OpaqueResource,
            size: 0,
            align: 1,
            readonly: false,
            rust_import_path: "kalpa_avian3d::SpatialWorld".into(),
            ..HostTypeSchema::default()
        });
        schema.extern_fns.push(HostFnSig {
            path: "avian::raycast".into(),
            symbol: "host_avian_raycast".into(),
            params: vec![
                MirType::OpaqueResource("SpatialWorld".into()),
                MirType::Vec3,
            ],
            param_modes: vec![ExternParamMode::Ref, ExternParamMode::Value],
            ret: MirType::Bool,
            rust_import_path: Some("kalpa_avian3d::raycast".into()),
            required_feature: Some("kalpa/avian3d".into()),
        });
        schema.extern_fns.push(HostFnSig {
            path: "avian::step".into(),
            symbol: "host_avian_step".into(),
            params: vec![MirType::OpaqueResource("SpatialWorld".into()), MirType::F32],
            param_modes: vec![ExternParamMode::RefMut, ExternParamMode::Value],
            ret: MirType::Unit,
            ..HostFnSig::default()
        });

        let ok = r#"
            module opq;
            extern opaque resource SpatialWorld;
            extern fn avian::raycast(w: &SpatialWorld, p: vec3) -> bool;
            extern fn avian::step(w: &mut SpatialWorld, dt: f32);
            sys tick(w: &mut SpatialWorld) {
                let _a = avian::raycast(&w, vec3(0.0));
                let _b = avian::raycast(w, vec3(1.0));
                avian::step(&mut w, 0.016f32);
                avian::step(w, 0.016);
            }
            schedule Update { tick }
        "#;
        let ctx = run_sema(ok, &schema).expect("valid opaque resource calls");
        assert!(ctx.opaque_resources.contains("SpatialWorld"));
        assert!(
            ctx.mir_resources()
                .iter()
                .any(|r| r.name == "SpatialWorld" && r.is_opaque)
        );

        for bad in [
            "module b;\nextern opaque resource SpatialWorld;\nsys s(w: &SpatialWorld) { let _x = w; }\nschedule Update { s }\n",
            "module b;\nextern opaque resource SpatialWorld;\nsys s(w: &SpatialWorld) { let _x = w.foo; }\nschedule Update { s }\n",
            "module b;\nextern opaque resource SpatialWorld;\nsys s { let _x = SpatialWorld {}; }\nschedule Update { s }\n",
            "module b;\nextern opaque resource SpatialWorld;\ncomponent Bad { w: SpatialWorld }\n",
            "module b;\nextern opaque resource SpatialWorld;\nextern fn avian::step(w: &mut SpatialWorld, dt: f32);\nsys s(w: &SpatialWorld) { avian::step(&mut w, 0.1); }\nschedule Update { s }\n",
        ] {
            assert!(
                run_sema(bad, &schema).is_err(),
                "expected failure for:\n{bad}"
            );
        }
    }

    #[test]
    fn tagged_union_enum_and_fsm_layout_patterns_and_exhaustiveness() {
        let ok = r#"
            module te;
            enum Packet {
                Empty,
                Hit { flag: bool, dist: f32 },
            }
            fsm AiState for entity {
                @default
                Idle,
                Attack { remaining: f32, count: u16 },
                transition Idle -> Attack when || false;
            }
            sys s {
                let mut pkt = Packet::Hit { flag: true, dist: 2.5f32 };
                let _x = match pkt {
                    Packet::Empty => 0.0,
                    Packet::Hit { dist, .. } => dist,
                };
                if let Packet::Hit { dist: d, flag } = pkt {
                    let _ = (d, flag);
                }
                let _opt: Option<Packet> = Some(Packet::Empty);
            }
            schedule Update { s, AiState }
        "#;
        let def_schema = HostSchema::default();
        let ctx = run_sema(ok, &def_schema).expect("tagged enum & fsm");
        // #[repr(C, u8)] for Hit { flag: bool (1/1 @0), dist: f32 (4/4 @4) } inside union:
        // inner size=8, align=4 -> payload_offset = align_up(1, 4) = 4, total_size = align_up(4+8, 4) = 12.
        let pkt_ty = ctx
            .tagged_enums
            .get("Packet")
            .expect("Packet in tagged_enums");
        assert_eq!(pkt_ty.size(), 12);
        assert_eq!(pkt_ty.align(), 4);
        assert_eq!(
            MirType::Option(Box::new(pkt_ty.clone())).option_layout(),
            Some(crate::mir::types::OptionLayout::TaggedEnumNiche { size: 12, align: 4 })
        );
        // AiState: remaining: f32 (@0, 4B), count: u16 (@4, 2B) => inner=8, align=4; payload_offset=4; size=12.
        let fsm_comp = ctx.components.get("AiState").expect("AiState component");
        assert_eq!(fsm_comp.size, 12);
        assert_eq!(fsm_comp.align, 4);
        assert!(fsm_comp.tagged_variants.is_some());

        let non_exhaustive = r#"
            module te2;
            enum Packet { Empty, Hit { x: f32 } }
            sys s {
                let _ = match Packet::Empty { Packet::Empty => 1 };
            }
            schedule Update { s }
        "#;
        assert!(
            run_sema(non_exhaustive, &HostSchema::default())
                .err()
                .expect("expected E0112")
                .iter()
                .any(|d| d.code == "E0112")
        );

        let bad_state_fields = "module st;\nstate S { A { x: f32 } }\n";
        assert!(
            run_sema(bad_state_fields, &HostSchema::default())
                .err()
                .expect("expected E0105")
                .iter()
                .any(|d| d.code == "E0105")
        );
    }

    #[test]
    fn disjoint_nested_entity_lookup_and_relation_traversal_and_w0105() {
        let src = r#"
            module q2;
            component Pos { x: f32 }
            @sparse
            component FastTag { v: u32 }
            tag Player;
            tag Enemy;
            relation TargetOf;

            sys s {
                query(p: &mut Pos, rel: &TargetOf)
                    .with<Player>()
                    .update(|c| {
                        let _ = query(tp: &Pos)
                            .without<Player>()
                            .entity(c.rel.target)
                            .for_each(|t| {
                                let _ = t.tp.x;
                            });
                    });
                let mut target_e: Option<Entity> = None;
                query(parent: Entity).for_each(|p| {
                    target_e = Some(p.parent);
                });
                if let Some(te) = target_e {
                    query(e: Entity, pos: &Pos).children_of(te).for_each(|c| {
                        insert(c.e, { Pos { x: 1.0 } });
                        insert(c.e, { FastTag { v: 2 } });
                    });
                    query(e: Entity).related_from<TargetOf>(te).for_each(|c| {
                        remove<Pos>(c.e);
                    });
                }
            }
            schedule Update { s }
        "#;
        let def_schema = HostSchema::default();
        let ctx = run_sema(src, &def_schema).expect("disjoint nested query + traversal");
        let w0105_count = ctx.diags.iter().filter(|d| d.code == "W0105").count();
        // Pos insert + Pos remove -> 2 W0105 warnings; FastTag is @sparse -> 0 warnings.
        assert_eq!(w0105_count, 2, "{:#?}", ctx.diags);

        let non_disjoint = r#"
            module q3;
            component Pos { x: f32 }
            relation TargetOf;
            sys s {
                query(p: &mut Pos, rel: &TargetOf).update(|c| {
                    let _ = query(tp: &Pos).entity(c.rel.target).count();
                });
            }
            schedule Update { s }
        "#;
        assert!(
            run_sema(non_disjoint, &HostSchema::default())
                .err()
                .expect("expected E0201")
                .iter()
                .any(|d| d.code == "E0201")
        );
    }

    #[test]
    fn static_for_trips_fuel_wrapped_secs_gamepad_and_ease() {
        let ok = r#"
            module f2;
            use kalpa::prelude;

            @fuel(128000)
            sys heavy(time: &FrameTime, input: &InputSnapshot) {
                let phase = time.wrapped_secs(2.0f32);
                let curve = ease::cubic_in_out(phase);
                let stick = input.gamepad_left_stick();
                let trig = input.gamepad_right_trigger();
                let btn = input.gamepad_pressed(GamepadButton::South);
                let jbtn = input.gamepad_just_pressed(GamepadButton::East);
                let mut acc = curve + stick.x + trig;
                if btn || jbtn { acc += 1.0; }
                for i in 0..400 {
                    for j in 0..300 {
                        acc += 0.001;
                    }
                }
            }
            schedule Update { heavy }
        "#;
        let std_schema = HostSchema::standard();
        let ctx = run_sema(ok, &std_schema).expect("@fuel + builtins");
        assert_eq!(ctx.sys_fuel_limits.get("heavy").copied(), Some(128_000));
        assert_eq!(ctx.static_for_trips.len(), 2);

        let exceed_default = r#"
            module f3;
            sys too_much {
                for i in 0..300 {
                    for j in 0..300 {
                    }
                }
            }
            schedule Update { too_much }
        "#;
        assert!(
            run_sema(exceed_default, &HostSchema::default())
                .err()
                .expect("expected E0205")
                .iter()
                .any(|d| d.code == "E0205")
        );
    }
}
