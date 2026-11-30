//! Standalone idiomatic Bevy `0.20.1` Rust transpiler (`#![forbid(unsafe_code)]`).
//!
//! # Intent
//!
//! Graduate an analyzed [`MirModule`] out of the live JIT sandbox into standalone,
//! human-readable, `#![forbid(unsafe_code)]` Bevy `0.20.1` Rust source code—preserving
//! author-chosen variable names, inline `Query<...>` signatures, idiomatic `glam` vector
//! operations, and clean formatting, with zero `CmdBuf`, zero `kalpa_runtime`, and zero
//! string-templated `MaterialExtension` boilerplate.
//!
//! # How It Delivers
//!
//! ## 1. Idiomatic Bevy `0.20.1` Type & Primitive Mapping
//!
//! | Kratu Construct | Generated Bevy `0.20.1` Rust |
//! |---|---|
//! | `component` (dense / `@sparse`) | `#[derive(Component)]` + `#[component(summary_tick)]` or `#[component(storage = "SparseSet")]` + `#[require(...)]` |
//! | `fsm` (desugared enum component) | `#[repr(u8)] #[derive(Component, ...)] pub enum Name { ... }` + snake_case `update_<name>` system |
//! | `state` / `substate` | `#[derive(States, ...)]` / `#[derive(SubStates, ...)]` with `#[source(Parent = Parent::Var)]` |
//! | `relation Foo;` | Paired `#[relationship(relationship_target = FooSources)] pub struct Foo(pub Entity);` + `FooSources(Vec<Entity>)` |
//! | `event` / `entity event` | `#[derive(Event)]` / `#[derive(EntityEvent)]` with `#[event_target] pub entity: Entity` |
//! | `message` | `#[derive(Message)]` (except `AppExit`, mapped to `bevy::app::AppExit`) |
//! | `FrameTime` | Only accessed parameters: `time: Res<Time>`, `fixed_time: Res<Time<Fixed>>`, `frame_count: Option<Res<FrameCount>>` |
//! | `InputSnapshot` | Only accessed parameters: `keys: Res<ButtonInput<KeyCode>>`, `mouse: Res<ButtonInput<MouseButton>>` |
//! | `EntityName` / `DespawnOnExit` | `Name` / `bevy::state::state_scoped::DespawnOnExit` |
//! | `SurfaceParams`, `ShaderUniforms`, `SurfaceAssets`, `MeshSource`, `LightParams`, `CameraParams` | Shared `use kalpa_sync::{KalpaSyncPlugin, ...};` + `app.add_plugins(KalpaSyncPlugin);` (omitted completely for pure-ECS scripts) |
//!
//! ## 2. Hand-Written System, Query & `ParamSet` Generation
//!
//! - **Collision-free author naming:** Reserves user local/loop/accumulator names upfront via
//!   [`NameScope`], then binds system resources (`time`, `cfg`, `mut score`), queries
//!   (`query` / `mut query` or `mut queries: ParamSet<(...)>`), row tuples (`|(mut m, mut tf)|`),
//!   and observers (`on_add_raider`, `on_damaged`) using the original Kratu names.
//! - **Inline `Query<...>` signatures:** Emits clean `Query<(&mut A, &B), (With<C>, Without<D>)>`
//!   directly in system and `ParamSet` signatures without synthetic `'w, 's` type aliases.
//! - **Body-first parameter discovery:** Each system/observer body is emitted into a temporary
//!   buffer *before* its function signature (`TranspileCtx::emit_proc`), so unused `Commands`,
//!   `Time` halves, `InputSnapshot` halves, `Local<bool>`, and mutable column markers are omitted.
//! - **Optional hoisting & shadowing:** `if let` / `if c.opt.is_some()` guards fold into
//!   `if let Some(ref [mut] opt) = opt`, cleanly shadowing the optional binding and rewriting
//!   `.is_some()` -> `true`.
//! - **Clean expressions & layout:** Emits `Vec3::ZERO`/`Quat::IDENTITY`, `.lerp(...)`, direct
//!   `Quat::from_euler(EulerRot::XYZ, v.x, v.y, v.z)`, precedence-aware parentheses, and
//!   multi-line `commands.spawn(( ... ))` and system signatures.
//!
//! # Constraints & Order of Operations
//!
//! 1. **Emit types & bodies first, imports last:** `TranspileCtx::emit_all` resolves module-level
//!    names, emits POD structs/enums/components/states/relations/resources/events/messages,
//!    `KratuSet`, helpers, systems, observers, and `<Mod>Plugin` into `TranspileCtx::out`,
//!    accumulating `sync: BTreeSet` and `istr: bool` along the way.
//! 2. **Minimal header synthesis:** `transpile_rust` prepends `#![forbid(unsafe_code)]`,
//!    `use bevy::prelude::*;`, and—only when referenced—`use kalpa_sync::{KalpaSyncPlugin, ...};`
//!    and `use kalpa_abi::InlineStr;`.
//! 3. **Dev-only node stripping:** `MirStmt::DebugGizmo` and `.probe(...)` are omitted so
//!    graduated Rust code contains zero live-debugger/JIT artifacts.
//! 4. **Zero-copy `kalpa_sync` vector adapters:** `sync_v4` (`SurfaceParams`, `LightParams`,
//!    `CameraParams`, `MeshSource`) and `ShaderUniforms.params` convert transparently between
//!    Kratu `Vec4` and `kalpa_sync`'s `[f32; 4]` / `[[f32; 4]; 8]` ABI fields.
//!
//! # Outcomes
//!
//! Returns a formatted, standalone Rust module string ready to compile against `bevy 0.20.1`
//! (plus `kalpa_sync` / `kalpa_abi` only if rendering sync components or `InlineStr` are used).
//!
//! # Examples
//!
//! ```rust,ignore
//! use kratu::{analyze, parse, transpile_rust};
//!
//! let src = r#"
//! module demo::health;
//! component Health { hp: f32 = 100.0 }
//! sys regen {
//!     query(h: &mut Health).update(|c| { c.h.hp = min(100.0, c.h.hp + 1.0); });
//! }
//! schedule Update { regen }
//! "#;
//!
//! let mir = analyze(&parse(src), &host_schema).expect("valid script");
//! let rust_src = transpile_rust(&mir)?;
//! assert!(rust_src.contains("pub fn regen(mut query: Query<&mut Health>)"));
//! ```

use crate::backend_types::{JIT_LOOP_FUEL, KratuError};
use crate::mir::schema::cached_standard_host_schema;
use crate::mir::types::*;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
#[cfg(not(target_arch = "wasm32"))]
use std::io::Write as _;
use std::mem;
#[cfg(not(target_arch = "wasm32"))]
use std::process::{Command, Stdio};

macro_rules! w { ($c:expr, $($t:tt)*) => {{ let s = format!($($t)*); $c.out.push_str(&s); $c.out.push('\n'); }}; }
macro_rules! wi { ($c:expr, $($t:tt)*) => {{ let s = format!($($t)*); for _ in 0..$c.ind { $c.out.push_str("    "); } $c.out.push_str(&s); $c.out.push('\n'); }}; }
macro_rules! f { ($($t:tt)*) => {{ format!($($t)*) }}; }
macro_rules! push { ($v:expr, $($t:tt)*) => {{ $v.push(format!($($t)*)); }}; }
macro_rules! cases { ($e:expr; $($p:pat $(if $g:expr)? => $r:expr),* $(,)?) => { match $e { $($p $(if $g)? => $r),* } }; }
macro_rules! iff {
    ($c:expr, $t:expr, $f:expr) => {{ if $c { $t } else { $f } }};
}
macro_rules! on {
    (let $p:pat = $e:expr, $b:expr) => {{
        if let $p = $e {
            $b;
        }
    }};
    ($c:expr, $b:expr) => {{
        if $c {
            $b;
        }
    }};
}
macro_rules! each {
    ($it:expr, $p:pat => $b:expr) => {{
        for $p in $it {
            $b;
        }
    }};
}
macro_rules! j {
    ($it:expr, $e:expr) => {{ $it.map($e).collect::<Vec<_>>().join(", ") }};
}

const BOPS: &str = "+ - * / % == != < <= > >= && || & | ^ << >>";
const AOPS: &str = "= += -= *= /= %= &= |= ^= <<= >>=";
const KW: &str = "abstract as async await become box break const continue do dyn else enum extern false final fn for gen if impl in let loop macro match mod move mut override priv pub ref return static struct trait true try type typeof unsafe unsized use virtual where while yield";

type Blk<'b> = (&'b [MirStmt], Option<&'b MirExpr>);
type ProcIn<'a> = (
    &'a [MirResParam],
    &'a [MirQueryChain],
    &'a [MirStmt],
    Option<&'a MirObserver>,
);

/// Per-query resolved Rust binding names.
#[derive(Default, Clone)]
struct QueryBindings {
    /// Query variable name (`query`, `query_1`, `q0` inside `ParamSet`).
    q_var: String,
    /// Optional `Entity` binding (`e`, `entity`).
    ent_var: String,
    /// Message loop variable (`msg`).
    msg_var: String,
    /// Counter variable when `.update`/`.for_each` result is bound (`count`).
    cnt_var: String,
    /// Per-`term_idx` row binding name (`m`, `tf`, `surf`, `state`).
    cols: HashMap<u32, String>,
}

/// Collision-free per-procedure identifier allocator.
#[derive(Default)]
struct NameScope {
    reserved: HashSet<String>,
    used: HashSet<String>,
}

impl NameScope {
    /// Builds a scope pre-seeded with every user-declared local/loop/accumulator identifier.
    fn from_proc(
        params: &[MirResParam],
        qs: &[MirQueryChain],
        body: &[MirStmt],
        obs: Option<&MirObserver>,
    ) -> Self {
        let mut s = Self::default();
        if let Some(o) = obs
            && let Some(tb) = &o.target_binding
            && o.event_binding.is_some()
        {
            s.reserved.insert(ident(tb));
        }
        for p in params {
            let _ = &p.name;
        }
        collect_reserved_stmts(body, &mut s.reserved);
        for q in qs {
            collect_reserved_query(q, &mut s.reserved);
        }
        s
    }

    /// Allocates a unique Rust identifier based on `preferred`, avoiding `reserved` and `used`.
    fn alloc(&mut self, preferred: &str) -> String {
        let base = sanitize_var(preferred);
        if !self.reserved.contains(&base) && !self.used.contains(&base) {
            self.used.insert(base.clone());
            return base;
        }
        let mut n = 2usize;
        loop {
            let cand = f! {"{base}_{n}"};
            if !self.reserved.contains(&cand) && !self.used.contains(&cand) {
                self.used.insert(cand.clone());
                return cand;
            }
            n += 1;
        }
    }

    /// Allocates a row-scoped identifier and records it in `pushed` for later release.
    fn alloc_row(&mut self, preferred: &str, pushed: &mut Vec<String>) -> String {
        let name = self.alloc(preferred);
        pushed.push(name.clone());
        name
    }

    /// Releases row-scoped identifiers when exiting a query loop.
    fn release(&mut self, pushed: &[String]) {
        for name in pushed {
            self.used.remove(name);
        }
    }
}

/// Target control-flow for `MirStmt::Return(None)` emitted inside a query callback body.
#[derive(Clone, Debug, PartialEq, Eq)]
enum CallbackReturn {
    /// Inside a Rust closure (`par_iter`/`par_iter_mut`): `return;` exits the per-item closure.
    Closure,
    /// Inside a sequential `for` loop with no intervening loop containing `return`: `continue;`.
    Continue,
    /// Inside a labeled block (`'cb: { ... }`) for `.entity(id)` or nested-loop returns: `break 'cb;`.
    BreakLabel(String),
}

/// Per-system / per-observer usage ledger populated while emitting the function body so the
/// signature only requests parameters (`Commands`, `On<E>`, `Time`, `Input`, `State`, `Message*`,
/// `Entity`, mutable columns) that are actually referenced.
#[derive(Default)]
struct ProcUsage {
    /// Bit `0`: `commands`; bit `1`: event trigger used; bit `2`: iterator closure (`par`/`.any`).
    flags: u8,
    /// `[0]=NextState, [1]=State, [2]=MessageWriter, [3]=MessageReader`.
    sets: [BTreeSet<String>; 4],
    /// Bitmask of accessed fields per `MirResParam` index.
    res: BTreeMap<u32, u8>,
    /// Per-`(query_idx, term_idx)` bitmask: bit `0` = hoisted `Some`, bit `1` = opt write, bit `2` = write.
    cols: HashMap<(u32, u32), u8>,
    /// Star count (`1` for `Some(x)`, `2` for `Some(ref [mut] x)`) for currently hoisted optionals.
    hoist_stars: HashMap<(u32, u32), u8>,
    /// `(query_idx, term_idx)` columns actually read or written in emitted code.
    col_reads: HashSet<(u32, u32)>,
    /// Message `query_idx`s whose bound `msg` variable is actually referenced.
    msg_used: HashSet<u32>,
    /// Message types read multiple times (or inside loops) that must be buffered once at system entry.
    msg_bufs: BTreeMap<String, String>,
    /// Queries that require `Entity` in their Bevy `Query<...>` tuple.
    ent_q: BTreeSet<u32>,
    /// Resources currently snapshotted into local `Copy`/`Clone` bindings inside `spawn_batch`.
    copied_res: HashSet<u32>,
    /// Query columns currently snapshotted into local `Copy`/`Clone` bindings inside `spawn_batch`.
    copied_cols: HashSet<(u32, u32)>,
    /// Temporary expression substitutions active inside `spawn_batch` (e.g. `InputMethod`, `FrameTime`).
    sb_exprs: HashMap<usize, String>,
    /// `InputSnapshot` local bindings (`(res_idx, field_offset)` -> local var name) cached at proc entry.
    input_field_vars: HashMap<(u32, u32), String>,
    /// Relationship target queries (`rel_name` -> `Query<&Children>` / `Query<&RelSources>` var name).
    rel_queries: BTreeMap<String, String>,
    /// Active loop fuel variable name (`__kratu_fuel`) when dynamic `ForRange` loops exist in scope.
    fuel_var: Option<String>,
    /// True when `fuel_var` is a `&mut u32` parameter (inside helper `fn`s) rather than an owned `u32`.
    fuel_is_ref: bool,
    /// Per-system fuel budget (`sys.fuel_limit.unwrap_or(JIT_LOOP_FUEL)`).
    fuel_limit: u32,
    /// Helper fn parameter names actually referenced in body.
    hf_reads: HashSet<String>,
    /// Active early-return lowering when emitting a query callback (`Update` / `ForEach`) body.
    cb_return: Option<CallbackReturn>,
    /// Per-procedure collision-free name scope.
    scope: NameScope,
    /// Resolved parameter names.
    cmd_var: String,
    once_var: String,
    ev_var: String,
    pset_var: String,
    res_vars: HashMap<u32, String>,
    time_vars: HashMap<(u32, u8), String>,
    input_vars: HashMap<(u32, u8), String>,
    set_vars: [BTreeMap<String, String>; 4],
    q_binds: HashMap<u32, QueryBindings>,
    local_names: HashMap<String, String>,
    /// Outer-block locals guaranteed to be overwritten before read after the current block exits.
    overwritten_after: HashSet<String>,
    /// Outer-block locals guaranteed to be overwritten before read after the innermost `ForRange` exits.
    loop_after_oa: Option<HashSet<String>>,
    /// Loop-safe `overwritten_after` candidates valid across `continue` in the innermost `ForRange`.
    loop_continue_oa: Option<HashSet<String>>,
    /// Locals declared inside the active `CallbackReturn::{Continue, BreakLabel}` query callback body.
    cb_inner_locals: HashSet<String>,
    /// Outer locals in `overwritten_after` at query entry that are not read anywhere in the query.
    cb_return_oa: HashSet<String>,
    /// Local variable names assigned via `AssignOp::Assign` anywhere in the current procedure.
    assign_candidates: BTreeSet<String>,
    /// Emits `#[allow(unused_assignments)]` on the enclosing `fn` when a branch `Assign` is overwritten later.
    allow_unused_assignments: bool,
}

impl ProcUsage {
    fn return_exits_scope(&self, name: &str) -> bool {
        matches!(self.cb_return, None | Some(CallbackReturn::Closure))
            || self.cb_inner_locals.contains(name)
            || self.cb_return_oa.contains(name)
    }
}

/// Code-generation cursor and module-wide import/set accumulator for [`transpile_rust`].
struct TranspileCtx<'a> {
    mir: &'a MirModule,
    out: String,
    ind: usize,
    qs: &'a [MirQueryChain],
    pset: HashMap<u32, usize>,
    pset_groups: Vec<Vec<u32>>,
    pset_child: HashSet<u32>,
    host_imports: BTreeMap<String, BTreeSet<String>>,
    host_plugins: BTreeSet<String>,
    istr: bool,
    helpers_needed: BTreeSet<(&'static str, &'static str)>,
    ease_helpers_needed: BTreeSet<&'static str>,
    sets: BTreeMap<String, String>,
    dyn_sets: BTreeMap<String, String>,
    once: HashSet<String>,
    sys_names: HashMap<String, String>,
    obs_names: Vec<String>,
    fuel_helpers: HashSet<String>,
    u: ProcUsage,
}

/// Formats generated Rust source with `rustfmt --edition 2024`, returning `None` if `rustfmt`
/// is unavailable, running on `wasm32`, or exits non-zero so callers fall back cleanly.
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub fn format_rust(code: &str) -> Option<String> {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = code;
        None
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut child = Command::new("rustfmt")
            .args(["--edition", "2024", "--emit", "stdout"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(code.as_bytes()).ok()?;
        }
        let output = child.wait_with_output().ok()?;
        if !output.status.success() {
            return None;
        }
        String::from_utf8(output.stdout).ok()
    }
}

/// Transpiles an analyzed [`MirModule`] into standalone idiomatic Bevy `0.20.1` Rust source,
/// formatted with `rustfmt --edition 2024` when available.
///
/// # Intent
///
/// Provide a one-click graduation path from live-scripted `.kratu` modules to static Rust
/// plugins that read like hand-written Bevy `0.20.1` code, without changing ECS semantics or
/// introducing `unsafe` code.
///
/// # How It Delivers
///
/// Runs [`transpile_rust_unformatted`] and formats the result with [`format_rust`], falling back
/// cleanly to the unformatted output if `rustfmt` is not on `$PATH`.
///
/// # Constraints & Order of Operations
///
/// - Expects `mir` to have passed `crate::analyze` (including all 4 ECS MIR passes, which
///   set `MirQueryChain::needs_param_set` and strip/keep `BuildProfile` nodes as configured).
/// - Emits `#![forbid(unsafe_code)]` at line 1 and never references `kalpa_runtime` or `CmdBuf`.
///
/// # Outcomes
///
/// Returns `Ok(String)` containing a complete, `rustfmt`-formatted, self-contained Rust source file.
///
/// # Examples
///
/// ```rust,ignore
/// let mir = kratu::analyze(&kratu::parse(src), &schema).expect("valid script");
/// let rust_code = kratu::transpile_rust(&mir)?;
/// assert!(rust_code.starts_with("#![forbid(unsafe_code)]"));
/// ```
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub fn transpile_rust(mir: &MirModule) -> Result<String, KratuError> {
    let raw = transpile_rust_unformatted(mir)?;
    Ok(format_rust(&raw).unwrap_or(raw))
}

/// Transpiles an analyzed [`MirModule`] into standalone Bevy `0.20.1` Rust source without
/// invoking `rustfmt`.
#[cfg_attr(feature = "profiling", hotpath::measure)]
pub fn transpile_rust_unformatted(mir: &MirModule) -> Result<String, KratuError> {
    let mut c = TranspileCtx {
        mir,
        out: String::with_capacity(16_384),
        ind: 0,
        qs: &[],
        pset: HashMap::new(),
        pset_groups: Vec::new(),
        pset_child: HashSet::new(),
        host_imports: BTreeMap::new(),
        host_plugins: BTreeSet::new(),
        istr: false,
        helpers_needed: BTreeSet::new(),
        ease_helpers_needed: BTreeSet::new(),
        sets: BTreeMap::new(),
        dyn_sets: BTreeMap::new(),
        once: HashSet::new(),
        sys_names: HashMap::new(),
        obs_names: Vec::new(),
        fuel_helpers: compute_fuel_helpers(mir),
        u: ProcUsage::default(),
    };
    c.emit_all();
    let mut h = String::with_capacity(c.out.len() + 256);
    h.push_str(
        "#![forbid(unsafe_code)]\n#![allow(dead_code, missing_docs)]\nuse bevy::prelude::*;\n",
    );
    on! {c.istr && (c.out.contains("InlineStr<") || c.out.contains("InlineStr::")), h.push_str("use kalpa_abi::InlineStr;\n")};
    for (mod_path, items) in &c.host_imports {
        if items.len() == 1 {
            if let Some(item) = items.iter().next() {
                let _ = writeln!(h, "use {mod_path}::{item};");
            }
        } else if !items.is_empty() {
            let joined: Vec<&str> = items.iter().map(String::as_str).collect();
            let _ = writeln!(h, "use {mod_path}::{{{}}};", joined.join(", "));
        }
    }
    h.push('\n');
    h.push_str(&c.out);
    Ok(h)
}

impl<'a> TranspileCtx<'a> {
    /// Captures everything written to `self.out` during `f(self)` into a separate `String`.
    fn sub(&mut self, f: impl FnOnce(&mut Self)) -> String {
        let o = mem::replace(&mut self.out, String::with_capacity(256));
        f(self);
        mem::replace(&mut self.out, o)
    }
    /// Records a host import path (module + item) and optional plugin path from `MirHostImport` or `standard_host_schema()`.
    fn record_import_paths(&mut self, import_path: &str, plugin_path: Option<&str>) {
        if !import_path.is_empty()
            && !import_path.starts_with("bevy::")
            && let Some((mod_path, item)) = import_path.rsplit_once("::")
        {
            self.host_imports
                .entry(mod_path.to_owned())
                .or_default()
                .insert(item.to_owned());
        }
        if let Some(pp) = plugin_path
            && let Some((mod_path, plugin_ident)) = pp.rsplit_once("::")
        {
            if !mod_path.starts_with("bevy::") {
                self.host_imports
                    .entry(mod_path.to_owned())
                    .or_default()
                    .insert(plugin_ident.to_owned());
            }
            self.host_plugins.insert(plugin_ident.to_owned());
        }
    }

    /// Looks up `(rust_import_path, rust_plugin_path)` for host symbol `n` via `MirModule::host_imports`
    /// with `cached_standard_host_schema()` fallback when `host_imports` is empty/unpopulated.
    fn lookup_host_paths(&self, n: &str) -> Option<(&'a str, Option<&'a str>)> {
        if let Some(hi) = self.mir.host_imports.iter().find(|h| {
            h.canonical_name == n
                && (!h.rust_import_path.is_empty() || h.rust_plugin_path.is_some())
        }) {
            return Some((hi.rust_import_path.as_str(), hi.rust_plugin_path.as_deref()));
        }
        if self.mir.host_imports.is_empty()
            || self.mir.host_imports.iter().all(|h| h.canonical_name != n)
        {
            let std_schema = cached_standard_host_schema();
            for t in std_schema
                .components
                .iter()
                .chain(std_schema.structs.iter())
                .chain(std_schema.resources.iter())
                .chain(std_schema.events.iter())
                .chain(std_schema.messages.iter())
            {
                if t.name == n && (!t.rust_import_path.is_empty() || t.rust_plugin_path.is_some()) {
                    return Some((t.rust_import_path.as_str(), t.rust_plugin_path.as_deref()));
                }
            }
            if let Some(f) = std_schema.extern_fns.iter().find(|f| f.path == n)
                && let Some(rp) = &f.rust_import_path
            {
                return Some((rp.as_str(), None));
            }
        }
        None
    }

    /// Looks up the imported Rust `SystemSet` path for an `extern set` canonical name, if present.
    fn lookup_host_set_path(&self, raw: &str) -> Option<String> {
        self.mir
            .host_imports
            .iter()
            .find(|h| h.kind == HostItemKind::Set && h.canonical_name == raw)
            .map(|h| {
                let mapped = if h.rust_import_path.is_empty() {
                    h.canonical_name.as_str()
                } else {
                    h.rust_import_path.as_str()
                };
                match mapped {
                    "avian::PhysicsSystems" | "PhysicsUpdate" => {
                        "avian3d::prelude::PhysicsSystems::StepSimulation".to_owned()
                    }
                    other => other.to_owned(),
                }
            })
    }

    /// Returns `true` if component `n` is a sync component requiring `Changed<T>` equality guards.
    fn is_sync_comp(&self, n: &str) -> bool {
        if let Some(hi) = self.mir.host_imports.iter().find(|h| h.canonical_name == n) {
            return hi.is_sync_component;
        }
        matches!(
            n,
            "SurfaceParams"
                | "ShaderUniforms"
                | "SurfaceAssets"
                | "MeshSource"
                | "LightParams"
                | "CameraParams"
                | "BodyCollider"
                | "BodyVelocity"
                | "BodyForce"
                | "RigidBodyConfig"
        )
    }

    /// Records table-driven host imports and plugin registrations for host type/symbol `n`.
    fn note_n(&mut self, n: &str) {
        if let Some((ip, pp)) = self.lookup_host_paths(n) {
            if bevy_picking_event_path(n).is_some() {
                self.record_import_paths("", pp);
            } else {
                self.record_import_paths(ip, pp);
            }
        }
    }

    /// Returns the Rust type identifier for host symbol `n` (tail of `rust_import_path` if present).
    fn host_rust_ident(&self, n: &str) -> String {
        if n == "EntityName" {
            return "Name".into();
        }
        if n == "AppExit" {
            return "bevy::app::AppExit".into();
        }
        if let Some((ip, _)) = self.lookup_host_paths(n)
            && !ip.is_empty()
            && let Some((_, tail)) = ip.rsplit_once("::")
        {
            return tail.to_owned();
        }
        ident(n)
    }

    /// Recursively notes `InlineStr` and host crate imports required by `ty`.
    fn note_ty(&mut self, ty: &MirType) {
        cases! { ty;
            MirType::InlineStr(_) => self.istr = true,
            MirType::Array(i, _) | MirType::Option(i) => self.note_ty(i),
            MirType::Tuple(ts) => each! {ts, t => self.note_ty(t)},
            MirType::Struct { name, fields, .. } => {
                self.note_n(name);
                if self.lookup_host_paths(name).is_none()
                    && !matches!(
                        name.as_str(),
                        "EntityName"
                            | "SurfaceAssets"
                            | "MeshSource"
                            | "SpriteAssets"
                            | "WorldText"
                            | "GltfScene"
                            | "AnimClip"
                            | "PlaySound"
                    )
                {
                    each! {fields, f => on! {!f.is_padding, self.note_ty(&f.ty)}};
                }
            },
            MirType::TaggedEnum { variants, .. } => {
                for v in variants {
                    for f in &v.fields {
                        if !f.is_padding {
                            self.note_ty(&f.ty);
                        }
                    }
                }
            },
            MirType::OpaqueResource(name) => self.note_n(name),
            _ => {}
        }
    }
    /// Tests bitmask `b` on query column `(q, t)` inside the current `ProcUsage`.
    fn col(&self, q: u32, t: u32, b: u8) -> bool {
        self.u.cols.get(&(q, t)).is_some_and(|v| v & b != 0)
    }
    /// Sets bitmask `b` on query column `(q, t)` inside the current `ProcUsage`.
    fn set_col(&mut self, q: u32, t: u32, b: u8) {
        *self.u.cols.entry((q, t)).or_default() |= b;
    }
    /// Marks `Commands` as used in the current system/observer and returns `"<cmd>."`.
    fn cmd(&mut self) -> String {
        self.u.flags |= 1;
        if self.u.cmd_var.is_empty() {
            self.u.cmd_var = self.u.scope.alloc("commands");
        }
        f! {"{}.", self.u.cmd_var}
    }
    /// Marks the observer event parameter as used and returns `"*ev"` or `"ev"`.
    fn ev(&mut self, d: bool) -> String {
        self.u.flags |= 2;
        iff! {d, f! {"*{}", self.u.ev_var}, self.u.ev_var.clone()}
    }
    /// Returns the resolved variable name for `NextState`/`State`/`MessageWriter`/`MessageReader`.
    fn set_var(&mut self, slot: usize, key: &str) -> String {
        self.u.sets[slot].insert(key.to_owned());
        if let Some(existing) = self.u.set_vars[slot].get(key) {
            return existing.clone();
        }
        let pref = match slot {
            0 => f! {"next_{}", snake(key)},
            1 => snake(key),
            2 => f! {"{}_events", snake(key)},
            _ => f! {"{}_reader", snake(key)},
        };
        let v = self.u.scope.alloc(&pref);
        self.u.set_vars[slot].insert(key.to_owned(), v.clone());
        v
    }
    /// Returns the resolved variable name for `FrameTime` sub-resource (`0`: Time, `1`: Fixed, `2`: FrameCount).
    fn time_var(&mut self, idx: u32, kind: u8) -> String {
        if let Some(v) = self.u.time_vars.get(&(idx, kind)) {
            return v.clone();
        }
        let pref = match kind {
            0 => "time",
            1 => "fixed_time",
            _ => "frame_count",
        };
        let v = self.u.scope.alloc(pref);
        self.u.time_vars.insert((idx, kind), v.clone());
        v
    }
    /// Returns the resolved variable name for `InputSnapshot` sub-resource
    /// (`0`: keys, `1`: mouse, `2`: primary_window, `3`: mouse_motion, `4`: mouse_scroll, `5`: gamepads).
    fn input_var(&mut self, idx: u32, kind: u8) -> String {
        if let Some(v) = self.u.input_vars.get(&(idx, kind)) {
            return v.clone();
        }
        let pref = match kind {
            0 => "keys",
            1 => "mouse",
            2 => "primary_window",
            3 => "mouse_motion",
            4 => "mouse_scroll",
            _ => "gamepads",
        };
        let v = self.u.scope.alloc(pref);
        self.u.input_vars.insert((idx, kind), v.clone());
        v
    }
    /// Returns the resolved `Query<&Children>` / `Query<&RelSources>` variable name for `rel_name`.
    fn rel_query_var(&mut self, rel_name: &str) -> String {
        if let Some(v) = self.u.rel_queries.get(rel_name) {
            return v.clone();
        }
        let pref = if rel_name == "ChildOf" {
            "children_query".to_owned()
        } else {
            f! {"{}_sources_query", snake(rel_name)}
        };
        let v = self.u.scope.alloc(&pref);
        self.u.rel_queries.insert(rel_name.to_owned(), v.clone());
        v
    }
    /// Returns `true` if `name` is declared as a `substate` in `self.mir.states`.
    fn is_substate(&self, name: &str) -> bool {
        self.mir
            .states
            .iter()
            .any(|s| s.name == name && s.parent.is_some())
    }
    /// Returns the resolved `Query`/`ParamSet` variable name for `query_idx`.
    fn q_var(&self, qi: u32) -> &str {
        self.u
            .q_binds
            .get(&qi)
            .map_or("query", |b| b.q_var.as_str())
    }
    /// Returns the resolved `Entity` binding name for `query_idx`.
    fn ent_var(&self, qi: u32) -> &str {
        self.u
            .q_binds
            .get(&qi)
            .map_or("entity", |b| b.ent_var.as_str())
    }
    /// Returns the resolved column binding name for `(query_idx, term_idx)`.
    fn col_var(&self, qi: u32, ti: u32) -> &str {
        self.u
            .q_binds
            .get(&qi)
            .and_then(|b| b.cols.get(&ti))
            .map_or("col", String::as_str)
    }
    /// Returns `true` when `(q, t)` refers to a non-`Copy` (`Clone`-only) prelude component.
    fn is_clone_only_col(&self, q: u32, t: u32) -> bool {
        self.qs
            .iter()
            .find(|x| x.query_idx == q)
            .and_then(|x| x.terms.iter().find(|m| m.term_idx == Some(t)))
            .is_some_and(|m| {
                matches!(
                    m.comp_name.as_str(),
                    "EntityName" | "SurfaceAssets" | "ChildOf"
                )
            })
    }
    /// Emits an owned inner `T` expression for a hoisted (or `spawn_batch`-copied) optional column.
    fn hoisted_col_val_expr(&self, q: u32, t: u32) -> String {
        let vn = self.col_var(q, t);
        let clone_only = self.is_clone_only_col(q, t);
        if self.u.copied_cols.contains(&(q, t)) {
            iff! {clone_only, f! {"{vn}.clone()"}, vn.to_owned()}
        } else {
            let stars = "*".repeat(self.u.hoist_stars.get(&(q, t)).copied().unwrap_or(1) as usize);
            if clone_only {
                if stars.len() > 1 {
                    f! {"({stars}{vn}).clone()"}
                } else {
                    f! {"{vn}.clone()"}
                }
            } else {
                f! {"{stars}{vn}"}
            }
        }
    }
    /// Returns `true` if term `t` of mutable query `q` is `MirQueryAccess::OptWrite`.
    fn is_ow(&self, q: u32, t: u32) -> bool {
        each! {self.qs, x => on! {x.query_idx == q && q_mut(x), each! {&x.terms, m => on! {m.term_idx == Some(t) && m.access == MirQueryAccess::OptWrite, return true}}}};
        false
    }
    /// Emits `e` as an expression, automatically dereferencing borrowed query/resource items.
    fn ex(&mut self, e: &MirExpr) -> String {
        self.ex_for(e, None)
    }
    /// Emits `e` with an optional expected destination [`MirType`] (widening `InlineStr<N>`).
    fn ex_for(&mut self, e: &MirExpr, expected: Option<&MirType>) -> String {
        self.ex_m(e, true, expected)
    }

    /// Resolves clean module-level snake_case names for FSM systems and observers without collisions.
    fn init_module_names(&mut self) {
        let mut used: HashSet<String> =
            self.mir.helper_fns.iter().map(|h| ident(&h.name)).collect();
        for s in &self.mir.systems {
            if !s
                .name
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_uppercase())
            {
                used.insert(ident(&s.name));
            }
        }
        let mut alloc_mod = |pref: &str| -> String {
            let base = sanitize_var(pref);
            if used.insert(base.clone()) {
                return base;
            }
            let mut n = 2usize;
            loop {
                let cand = f! {"{base}_{n}"};
                if used.insert(cand.clone()) {
                    return cand;
                }
                n += 1;
            }
        };
        for s in &self.mir.systems {
            let resolved = if s
                .name
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_uppercase())
            {
                alloc_mod(&f! {"update_{}", snake(&s.name)})
            } else {
                ident(&s.name)
            };
            self.sys_names.insert(s.name.clone(), resolved);
        }
        for o in &self.mir.observers {
            let base = if o.is_template {
                ident(&o.name)
            } else {
                match o.kind {
                    MirObserverKind::Global | MirObserverKind::Entity => {
                        f! {"on_{}", snake(&o.target_name)}
                    }
                    MirObserverKind::OnAdd => f! {"on_add_{}", snake(&o.target_name)},
                    MirObserverKind::OnRemove => f! {"on_remove_{}", snake(&o.target_name)},
                }
            };
            self.obs_names.push(alloc_mod(&base));
        }
    }

    /// Emits the entire module body (types, `KratuSet`, helpers, systems, observers, `Plugin`).
    fn emit_all(&mut self) {
        self.init_module_names();
        let sdefs = collect_struct_defs(self.mir);
        each! { &self.mir.schedules, e => {
            each! {[&e.set_name, &e.before_set, &e.after_set].into_iter().flatten(), raw => on! {self.lookup_host_set_path(raw).is_none() && !self.sets.contains_key(raw), {
                let b = safe_set_variant(pascal(raw));
                let (mut cand, mut n) = (b.clone(), 2usize);
                while self.sets.values().any(|v| v == &cand) { cand = f! {"{b}_{n}"}; n += 1; }
                self.sets.insert(raw.clone(), cand);
            }}};
        }};
        each! { &self.mir.schedules, e => {
            on! {e.once_phase.is_some(), {
                self.once.insert(e.system.clone());
                let k = sched_key(e);
                if !self.dyn_sets.contains_key(&k) {
                    let b = safe_set_variant(f! {"Dyn{}", pascal(&k)});
                    let (mut cand, mut n) = (b.clone(), 2usize);
                    while self.sets.values().any(|v| v == &cand) || self.dyn_sets.values().any(|v| v == &cand) {
                        cand = f! {"{b}_{n}"};
                        n += 1;
                    }
                    self.dyn_sets.insert(k, cand);
                }
            }};
        }};
        each! { &self.mir.structs, st => on! {let MirType::Struct { name, fields, .. } = st, on! {!self.mir.host_imports.iter().any(|h| h.canonical_name == *name), self.pod("#[repr(C)]\n#[derive(Copy, Clone, Debug, PartialEq)]", name, fields, sdefs.get(name.as_str()).copied().unwrap_or(&[]))} }};
        each! { &self.mir.enums, en => {
            match en {
                MirType::Enum { name, variants } => self.enm("#[repr(u8)]\n#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]", name, variants, 0),
                MirType::TaggedEnum { name, variants, .. } => {
                    let def_bs = self
                        .mir
                        .enum_defaults
                        .iter()
                        .find(|(k, _)| k == name)
                        .map_or_else(
                            || sdefs.get(name.as_str()).copied().unwrap_or(&[]),
                            |(_, b)| b.as_slice(),
                        );
                    self.tagged_enm("#[repr(C, u8)]\n#[derive(Copy, Clone, Debug, PartialEq)]", name, variants, 0, def_bs);
                }
                _ => {}
            }
        }};
        each! { &self.mir.components, mc => on! {!mc.is_extern, {
            let st = iff! {mc.flags & 1 == 0, "summary_tick", "storage = \"SparseSet\""};
            let imm = iff! {mc.immutable, "\n#[component(immutable)]", ""};
            let rqs: Vec<_> = mc.required_comps.iter().map(|r| { self.note_n(r); comp_rn_ident(r) }).collect();
            let rq = iff! {rqs.is_empty(), String::new(), f! {"\n#[require({})]", rqs.join(", ")}};
            if let Some(vs) = &mc.tagged_variants { let h = f! {"#[repr(C, u8)]\n#[derive(Component, Copy, Clone, Debug, PartialEq)]\n#[component({st})]{imm}{rq}"}; self.tagged_enm(&h, &mc.name, vs, mc.default_bytes.first().copied().unwrap_or(0), &mc.default_bytes); }
            else if let Some(vs) = &mc.enum_variants { let h = f! {"#[repr(u8)]\n#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]\n#[component({st})]{imm}{rq}"}; self.enm(&h, &mc.name, vs, mc.default_bytes.first().copied().unwrap_or(0)); }
            else if mc.size == 0 { w! {self, "#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq)]\n#[component({st})]{imm}{rq}\npub struct {};\n", ident(&mc.name)}; }
            else { let h = f! {"#[derive(Component, Copy, Clone, Debug, PartialEq)]\n#[component({st})]{imm}{rq}"}; self.pod(&h, &mc.name, &mc.fields, &mc.default_bytes); }
        }}};
        each! { &self.mir.states, s => {
            let h = match &s.parent { Some((p, pv)) => f! {"#[derive(SubStates, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]\n#[source({} = {}::{})]", ident(p), ident(p), state_var(self.mir, p, *pv)}, None => "#[derive(States, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]".into() };
            self.enm(&h, &s.name, &s.variants.iter().enumerate().map(|(i, v)| (v.clone(), i as u8)).collect::<Vec<_>>(), s.default_variant as u8);
        }};
        each! { &self.mir.relations, rel => { let r = ident(rel); let rs = ident(&f! {"{rel}Sources"}); w! {self, "#[derive(Component, Copy, Clone, Debug, PartialEq, Eq)]\n#[relationship(relationship_target = {rs})]\npub struct {r}(pub Entity);\n#[derive(Component, Debug, Default)]\n#[relationship_target(relationship = {r})]\npub struct {rs}(Vec<Entity>);\n"}; }};
        each! { &self.mir.resources, r => on! {!r.is_extern, self.pod("#[derive(Resource, Copy, Clone, Debug, PartialEq)]", &r.name, &r.fields, &r.default_bytes)} };
        each! { &self.mir.events, ev => on! {!ev.is_extern, {
            let hdr = if ev.is_entity_event {
                "#[derive(EntityEvent, Copy, Clone, Debug, PartialEq)]\n#[entity_event(propagate, auto_propagate)]"
            } else {
                "#[derive(Event, Copy, Clone, Debug, PartialEq)]"
            };
            self.pod(hdr, &ev.name, &ev.fields, &ev.default_bytes);
        }}};
        each! { &self.mir.messages, m => on! {!m.is_extern && m.name != "AppExit", self.pod("#[derive(Message, Copy, Clone, Debug, PartialEq)]", &m.name, &m.fields, &m.default_bytes)} };
        on! {!self.sets.is_empty() || !self.dyn_sets.is_empty(), { w! {self, "#[derive(SystemSet, Copy, Clone, Debug, PartialEq, Eq, Hash)]\npub enum KratuSet {{"}; each! {self.sets.values().chain(self.dyn_sets.values()).cloned().collect::<Vec<_>>(), v => w! {self, "    {v},"}}; w! {self, "}}\n"}; }};
        each! { &self.mir.helper_fns, hf => {
            each! {&hf.params, (_, t) => self.note_ty(t)}; self.note_ty(&hf.ret);
            (self.qs, self.pset, self.pset_groups, self.pset_child, self.ind) = (&[], HashMap::new(), Vec::new(), HashSet::new(), 1);
            let mut scope = NameScope::from_proc(&[], &[], &hf.body, None);
            each! {&hf.params, (pn, _) => { scope.reserved.insert(ident(pn)); }};
            let mut assign_candidates = BTreeSet::new();
            collect_assign_candidates(&hf.body, &mut assign_candidates);
            let need_fuel = self.fuel_helpers.contains(&hf.name);
            let fuel_var = need_fuel.then(|| scope.alloc("__kratu_fuel"));
            self.u = ProcUsage {
                scope,
                assign_candidates,
                fuel_var: fuel_var.clone(),
                fuel_is_ref: need_fuel,
                fuel_limit: JIT_LOOP_FUEL,
                ..Default::default()
            };
            let ret_ty = (hf.ret != MirType::Unit).then_some(&hf.ret);
            let hb = self.sub(|c| c.stmts_inner(&hf.body, ret_ty, None));
            let mut param_parts: Vec<String> = hf
                .params
                .iter()
                .map(|(n, t)| {
                    let id = ident(n);
                    let pn = iff! {self.u.hf_reads.contains(n) || id.starts_with('_'), id, prefix_underscore(&id)};
                    f! {"{pn}: {}", rust_ty(t)}
                })
                .collect();
            if let Some(fv) = fuel_var {
                param_parts.push(f! {"{fv}: &mut u32"});
            }
            let params_s = param_parts.join(", ");
            on! {self.u.allow_unused_assignments, w! {self, "#[allow(unused_assignments)]"}};
            w! {self, "pub fn {}({params_s}){} {{\n{hb}}}\n", ident(&hf.name), iff! {hf.ret == MirType::Unit, String::new(), f! {" -> {}", rust_ty(&hf.ret)}}};
        }};
        each! { &self.mir.systems, s => {
            let fn_name = self.sys_names.get(&s.name).cloned().unwrap_or_else(|| ident(&s.name));
            let fuel_limit = s.fuel_limit.unwrap_or(JIT_LOOP_FUEL);
            self.emit_proc(&fn_name, &s.name, fuel_limit, (&s.params, &s.queries, &s.body, None));
        }};
        for idx in 0..self.mir.observers.len() {
            let o = &self.mir.observers[idx];
            let fn_name = self
                .obs_names
                .get(idx)
                .cloned()
                .unwrap_or_else(|| ident(&o.name));
            self.note_n(&o.target_name);
            let fuel_limit = o.fuel_limit.unwrap_or(JIT_LOOP_FUEL);
            self.emit_proc(
                &fn_name,
                &o.name,
                fuel_limit,
                (&o.params, &o.queries, &o.body, Some(o)),
            );
        }
        self.emit_math_helpers();
        self.emit_plugin();
    }

    /// Emits a POD struct (component, resource, event, message, or plain `struct`), deriving
    /// `Default` when every field is zero-defaulted or synthesizing `impl Default` from `bs`.
    fn pod(&mut self, hdr: &str, name: &str, fs: &[MirField], bs: &[u8]) {
        let (n, ev_tgt) = (ident(name), hdr.contains("EntityEvent"));
        let tgt_f = ev_target_field(self.mir, name);
        on! {!fs.iter().any(|f| !f.is_padding) && !ev_tgt && !hdr.contains("Component"), return w! {self, "{hdr}\n#[derive(Default)]\npub struct {n};\n"}};
        let mut deriv = !ev_tgt;
        each! {fs, f => on! {!f.is_padding && !is_zero_def(&f.ty, bs, f.offset as usize), deriv = false}};
        let hdr_fmt = iff! {deriv, merge_derive_default(hdr), hdr.to_owned()};
        w! {self, "{hdr_fmt}\npub struct {n} {{"};
        on! {ev_tgt, w! {self, "    #[event_target]\n    pub {tgt_f}: Entity,"}};
        each! {fs, f => on! {!f.is_padding, { self.note_ty(&f.ty); w! {self, "    pub {}: {},", ident(&f.name), rust_ty(&f.ty)}; }}};
        on! {deriv, return w! {self, "}}\n"}};
        w! {self, "}}\nimpl Default for {n} {{\n    fn default() -> Self {{\n        Self {{"};
        on! {ev_tgt, w! {self, "            {tgt_f}: Entity::PLACEHOLDER,"}};
        each! {fs, f => on! {!f.is_padding, w! {self, "            {}: {},", ident(&f.name), dec_def(self.mir, &f.ty, bs, f.offset as usize)}}};
        w! {self, "        }}\n    }}\n}}\n"};
    }

    /// Emits a `#[repr(u8)]` / `States` / `SubStates` enum with `#[default]` on variant `def`.
    fn enm(&mut self, hdr: &str, name: &str, vars: &[(String, u8)], def: u8) {
        let (st, hm) = (hdr.contains("States"), vars.iter().any(|(_, d)| *d == def));
        w! {self, "{hdr}\npub enum {} {{", ident(name)};
        each! {vars.iter().enumerate(), (i, (vn, disc)) => w! {self, "{}    {}{},", iff! {(hm && *disc == def) || (!hm && i == 0), "    #[default]\n", ""}, ident(vn), iff! {st, String::new(), f! {" = {disc}"}}}};
        w! {self, "}}\n"};
    }

    /// Emits a `#[repr(C, u8)]` tagged-union enum and `impl Default` using variant `def` (or variant 0).
    fn tagged_enm(&mut self, hdr: &str, name: &str, vars: &[MirEnumVariant], def: u8, bs: &[u8]) {
        let en = ident(name);
        w! {self, "{hdr}\npub enum {en} {{"};
        for v in vars {
            let vn = ident(&v.name);
            let fields: Vec<&MirField> = v.fields.iter().filter(|f| !f.is_padding).collect();
            if fields.is_empty() {
                w! {self, "    {vn} = {},", v.discriminant};
            } else {
                for f in &fields {
                    self.note_ty(&f.ty);
                }
                let fs = j! {fields.iter(), |f| f! {"{}: {}", ident(&f.name), rust_ty(&f.ty)}};
                w! {self, "    {vn} {{ {fs} }} = {},", v.discriminant};
            }
        }
        w! {self, "}}"};
        if let Some(dv) = vars
            .iter()
            .find(|v| v.discriminant == def)
            .or_else(|| vars.first())
        {
            let dvn = ident(&dv.name);
            let fields: Vec<&MirField> = dv.fields.iter().filter(|f| !f.is_padding).collect();
            let body = if fields.is_empty() {
                f! {"{en}::{dvn}"}
            } else {
                let fs = j! {fields.iter(), |f| f! {"{}: {}", ident(&f.name), dec_def(self.mir, &f.ty, bs, f.offset as usize)}};
                f! {"{en}::{dvn} {{ {fs} }}"}
            };
            w! {self, "impl Default for {en} {{\n    fn default() -> Self {{\n        {body}\n    }}\n}}\n"};
        } else {
            w! {self, ""};
        }
    }

    /// Pre-allocates clean parameter names for the current system/observer before body emission.
    fn init_proc_scope(
        &mut self,
        res: &[MirResParam],
        qs: &[MirQueryChain],
        body: &[MirStmt],
        obs: Option<&MirObserver>,
        once: bool,
    ) {
        let mut scope = NameScope::from_proc(res, qs, body, obs);
        let mut u = ProcUsage::default();
        if let Some(o) = obs {
            let pref = o.event_binding.as_deref().unwrap_or("trigger");
            u.ev_var = scope.alloc(pref);
        }
        if once {
            u.once_var = scope.alloc("has_run");
        }
        for (idx, p) in res.iter().enumerate() {
            if !matches!(
                p.res_name.as_str(),
                "FrameTime" | "InputSnapshot" | "TransformLayout"
            ) {
                let pref = if p.name.is_empty() {
                    snake(&p.res_name)
                } else {
                    p.name.clone()
                };
                u.res_vars.insert(idx as u32, scope.alloc(&pref));
            }
        }
        let mut any_pset = false;
        let mut standalone_count = 0usize;
        for q in qs {
            if !q.is_message {
                if q.needs_param_set {
                    any_pset = true;
                } else {
                    standalone_count += 1;
                }
            }
        }
        if any_pset {
            u.pset_var = scope.alloc("queries");
        }
        let mut p_idx = 0usize;
        let mut s_idx = 0usize;
        for q in qs {
            if !q.is_message {
                let mut qb = QueryBindings::default();
                if self.pset.contains_key(&q.query_idx) {
                    qb.q_var = scope.alloc(&f! {"q{p_idx}"});
                    p_idx += 1;
                } else {
                    s_idx += 1;
                    let pref =
                        iff! {standalone_count == 1, "query".to_owned(), f! {"query_{s_idx}"}};
                    qb.q_var = scope.alloc(&pref);
                }
                u.q_binds.insert(q.query_idx, qb);
            } else {
                u.q_binds.insert(q.query_idx, QueryBindings::default());
            }
        }
        let multi_msgs = collect_multi_messages(body);
        for mn in multi_msgs {
            let pref = f! {"{}_msgs", snake(&mn)};
            u.msg_bufs.insert(mn, scope.alloc(&pref));
        }
        collect_assign_candidates(body, &mut u.assign_candidates);
        u.scope = scope;
        self.u = u;
    }

    /// Emits one Bevy system or observer with human-readable signatures and inline `Query` types.
    fn emit_proc(
        &mut self,
        fn_name: &str,
        raw_name: &str,
        fuel_limit: u32,
        (res, qs, body, obs): ProcIn<'a>,
    ) {
        (self.qs, self.ind) = (qs, 1);
        self.pset.clear();
        self.pset_groups.clear();
        self.pset_child.clear();
        each! {qs, q => each! {&q.terms, t => self.note_n(&t.comp_name)}};
        build_pset_groups(
            body,
            &mut self.pset,
            &mut self.pset_groups,
            &mut self.pset_child,
        );
        for q in qs {
            if !q.is_message && q.needs_param_set && !self.pset.contains_key(&q.query_idx) {
                let slot = self.pset_groups.len();
                self.pset.insert(q.query_idx, slot);
                self.pset_groups.push(vec![q.query_idx]);
            }
        }
        let once = obs.is_none() && self.once.contains(raw_name);
        self.init_proc_scope(res, qs, body, obs, once);
        self.u.fuel_limit = fuel_limit;
        let need_outer_fuel = has_dynamic_for_or_fuel_helper(body, &self.fuel_helpers, true);
        if need_outer_fuel {
            self.u.fuel_var = Some(self.u.scope.alloc("__kratu_fuel"));
        }

        let body_s = self.sub(|c| {
            on! {once, w! {c, "    if *{} {{\n        return;\n    }}\n    *{} = true;", c.u.once_var, c.u.once_var}};
            if let Some(fv) = &c.u.fuel_var {
                w! {c, "    let mut {fv}: u32 = {};", c.u.fuel_limit};
            }
            c.stmts(body, false);
        });
        let mut prelude = String::new();
        for (&(res_idx, off), vn) in &self.u.input_field_vars.clone() {
            match off {
                72 => {
                    let wv = self.input_var(res_idx, 2);
                    let _ = writeln!(
                        prelude,
                        "    let {vn}: Vec2 = {wv}.as_ref().and_then(|w| w.cursor_position()).unwrap_or(Vec2::ZERO);"
                    );
                }
                80 => {
                    let mv = self.input_var(res_idx, 3);
                    let _ = writeln!(prelude, "    let {vn}: Vec2 = {mv}.delta;");
                }
                _ => {
                    let sv = self.input_var(res_idx, 4);
                    let _ = writeln!(prelude, "    let {vn}: Vec2 = {sv}.delta;");
                }
            }
        }
        for (mn, buf_vn) in &self.u.msg_bufs.clone() {
            if self.u.sets[3].contains(mn) {
                let rv = self.set_var(3, mn);
                let mt = comp_rn_ident(mn);
                let _ = writeln!(
                    prelude,
                    "    let {buf_vn}: Vec<{mt}> = {rv}.read().cloned().collect();"
                );
            }
        }
        let fb = if prelude.is_empty() {
            body_s
        } else {
            f! {"{prelude}{body_s}"}
        };

        let mut sig = Vec::new();
        on! {let Some(o) = obs, {
            let has_stop = stmts_have_stop_prop(body);
            let ev_param = iff! {self.u.flags & 2 != 0, self.u.ev_var.as_str(), "_trigger"};
            let ev_mut = iff! {has_stop && self.u.flags & 2 != 0, "mut ", ""};
            let ev_ty = cases! { o.kind;
                MirObserverKind::Global | MirObserverKind::Entity => bevy_picking_event_path(&o.target_name)
                    .map(str::to_owned)
                    .unwrap_or_else(|| ident(&o.target_name)),
                MirObserverKind::OnAdd => f! {"Add<{}>", comp_rn_ident(&o.target_name)},
                MirObserverKind::OnRemove => f! {"Remove<{}>", comp_rn_ident(&o.target_name)}
            };
            push! {sig, "{ev_mut}{ev_param}: On<{ev_ty}>"};
        }};
        on! {once, push! {sig, "mut {}: Local<bool>", self.u.once_var}};
        on! {self.u.flags & 1 != 0, push! {sig, "mut {}: Commands", self.u.cmd_var}};

        each! {res.iter().enumerate(), (idx, p) => {
            let (i, m) = (idx as u32, self.u.res.get(&(idx as u32)).copied().unwrap_or(0));
            cases! { p.res_name.as_str();
                "FrameTime" => {
                    on! {m & 5 != 0, push! {sig, "{}: Res<Time>", self.u.time_vars.get(&(i, 0)).map_or("time", String::as_str)}};
                    on! {m & 2 != 0, push! {sig, "{}: Res<Time<Fixed>>", self.u.time_vars.get(&(i, 1)).map_or("fixed_time", String::as_str)}};
                    on! {m & 8 != 0, push! {sig, "{}: Option<Res<bevy::diagnostic::FrameCount>>", self.u.time_vars.get(&(i, 2)).map_or("frame_count", String::as_str)}};
                },
                "InputSnapshot" => {
                    on! {m & 1 != 0, push! {sig, "{}: Res<ButtonInput<KeyCode>>", self.u.input_vars.get(&(i, 0)).map_or("keys", String::as_str)}};
                    on! {m & 2 != 0, push! {sig, "{}: Res<ButtonInput<MouseButton>>", self.u.input_vars.get(&(i, 1)).map_or("mouse", String::as_str)}};
                    on! {m & 4 != 0, push! {sig, "{}: Option<Single<&Window, With<bevy::window::PrimaryWindow>>>", self.u.input_vars.get(&(i, 2)).map_or("primary_window", String::as_str)}};
                    on! {m & 8 != 0, push! {sig, "{}: Res<bevy::input::mouse::AccumulatedMouseMotion>", self.u.input_vars.get(&(i, 3)).map_or("mouse_motion", String::as_str)}};
                    on! {m & 16 != 0, push! {sig, "{}: Res<bevy::input::mouse::AccumulatedMouseScroll>", self.u.input_vars.get(&(i, 4)).map_or("mouse_scroll", String::as_str)}};
                    on! {m & 32 != 0, push! {sig, "{}: Query<&Gamepad>", self.u.input_vars.get(&(i, 5)).map_or("gamepads", String::as_str)}};
                },
                "TransformLayout" => {},
                other => {
                    self.note_n(other);
                    let ty_id = self.host_rust_ident(other);
                    let vn = self.u.res_vars.get(&i).map_or("res", String::as_str);
                    push! {sig, "{}{}{vn}: {}<{ty_id}>", iff! {p.mutable && m & 2 != 0, "mut ", ""}, iff! {m & 1 != 0, "", "_"}, iff! {p.mutable, "ResMut", "Res"}};
                },
            }
        }};
        each! {[("mut ", "ResMut<NextState<{}>>", true), ("", "Res<State<{}>>", true), ("mut ", "MessageWriter<{}>", false), ("mut ", "MessageReader<{}>", false)].into_iter().enumerate(), (idx, (mut_p, wrap, id)) => {
            let entries: Vec<_> = self.u.sets[idx].iter().cloned().collect();
            for x in entries {
                let vn = self.u.set_vars[idx].get(&x).cloned().unwrap_or_else(|| snake(&x));
                let ty_s = iff! {id, ident(&x), comp_rn_ident(&x)};
                let wrapped = if idx == 1 && self.is_substate(&x) {
                    f! {"Option<Res<State<{ty_s}>>>"}
                } else {
                    wrap.replace("{}", &ty_s)
                };
                push! {sig, "{mut_p}{vn}: {wrapped}"};
            }
        }};

        let mut complex_q = false;
        let q_inline = |u: &ProcUsage, q: &MirQueryChain| {
            let fe = u.ent_q.contains(&q.query_idx);
            let nt = q.terms.len()
                + usize::from(fe && !q.terms.iter().any(|t| t.access == MirQueryAccess::Entity));
            let native_single = is_native_single(q, self.pset.contains_key(&q.query_idx));
            (
                if native_single {
                    single_ty(q, fe)
                } else {
                    query_ty(q, fe)
                },
                nt >= 4,
            )
        };
        let mut pset_tys = Vec::new();
        for grp in &self.pset_groups {
            let mut g_tys = Vec::new();
            for &qi in grp {
                if let Some(q) = qs.iter().find(|q| q.query_idx == qi) {
                    let (qt, is_cmp) = q_inline(&self.u, q);
                    if is_cmp {
                        complex_q = true;
                    }
                    g_tys.push(qt);
                }
            }
            if g_tys.len() > 1 {
                complex_q = true;
                pset_tys.push(f! {"({})", g_tys.join(", ")});
            } else if let Some(qt) = g_tys.into_iter().next() {
                pset_tys.push(qt);
            }
        }
        if !pset_tys.is_empty() {
            if pset_tys.len() >= 2 {
                complex_q = true;
            }
            push! {sig, "mut {}: ParamSet<({})>", self.u.pset_var, pset_tys.join(", ")};
        }
        for q in qs
            .iter()
            .filter(|q| !q.is_message && !self.pset.contains_key(&q.query_idx))
        {
            let (qt, is_cmp) = q_inline(&self.u, q);
            if is_cmp {
                complex_q = true;
            }
            let qv = self.q_var(q.query_idx).to_owned();
            push! {sig, "{}{qv}: {qt}", iff! {q_mut(q), "mut ", ""}};
        }
        for (rel_name, rq_var) in &self.u.rel_queries {
            let target_comp = if rel_name == "ChildOf" {
                "Children".to_owned()
            } else {
                ident(&f! {"{rel_name}Sources"})
            };
            push! {sig, "{rq_var}: Query<&{target_comp}>"};
        }

        on! {self.u.allow_unused_assignments, w! {self, "#[allow(unused_assignments)]"}};
        on! {complex_q, w! {self, "#[allow(clippy::type_complexity)]"}};
        let inline_len: usize = fn_name.len() + sig.iter().map(|s| s.len() + 2).sum::<usize>() + 12;
        if sig.len() >= 3 || inline_len > 96 {
            w! {self, "pub fn {fn_name}("};
            for p in &sig {
                w! {self, "    {p},"};
            }
            w! {self, ") {{\n{fb}}}\n"};
        } else {
            w! {self, "pub fn {fn_name}({}) {{\n{fb}}}\n", sig.join(", ")};
        }
    }

    /// Emits small private parity helpers (`kratu_idx_*`, `kratu_div_*`, `kratu_rem_*`) only when used.
    fn emit_math_helpers(&mut self) {
        let helpers: Vec<_> = self.helpers_needed.iter().copied().collect();
        for (op, ty) in helpers {
            if op == "idx" {
                let clamp_body = if ty.starts_with('i') {
                    f! {
                        "if idx < 0 || (idx as usize) >= len {{\n        bevy::log::error!(\"array index out of bounds\");\n    }}\n    (idx.max(0) as usize).min(len - 1)"
                    }
                } else {
                    "match usize::try_from(idx) {\n        Ok(i) if i < len => i,\n        _ => {\n            bevy::log::error!(\"array index out of bounds\");\n            len - 1\n        }\n    }".to_owned()
                };
                w! {self, "#[inline]\nfn kratu_idx_{ty}(idx: {ty}, len: usize) -> usize {{\n    if len == 0 {{\n        bevy::log::error!(\"array index out of bounds\");\n        return 0;\n    }}\n    {clamp_body}\n}}\n"};
            } else if matches!(ty, "f32" | "f64") {
                w! {self, "#[inline]\nfn kratu_rem_{ty}(lhs: {ty}, rhs: {ty}) -> {ty} {{\n    if rhs == 0.0 {{ 0.0 }} else {{ lhs % rhs }}\n}}\n"};
            } else if op == "div" {
                if ty.starts_with('i') {
                    w! {self, "#[inline]\nfn kratu_div_{ty}(lhs: {ty}, rhs: {ty}) -> {ty} {{\n    if rhs == 0 {{\n        bevy::log::error!(\"integer division by zero\");\n        0\n    }} else if lhs == {ty}::MIN && rhs == -1 {{\n        bevy::log::error!(\"integer division overflow\");\n        {ty}::MIN\n    }} else {{\n        lhs.wrapping_div(rhs)\n    }}\n}}\n"};
                } else {
                    w! {self, "#[inline]\nfn kratu_div_{ty}(lhs: {ty}, rhs: {ty}) -> {ty} {{\n    if rhs == 0 {{\n        bevy::log::error!(\"integer division by zero\");\n        0\n    }} else {{\n        lhs / rhs\n    }}\n}}\n"};
                }
            } else if ty.starts_with('i') {
                w! {self, "#[inline]\nfn kratu_rem_{ty}(lhs: {ty}, rhs: {ty}) -> {ty} {{\n    if rhs == 0 {{\n        bevy::log::error!(\"integer remainder by zero\");\n        0\n    }} else if lhs == {ty}::MIN && rhs == -1 {{\n        bevy::log::error!(\"integer remainder overflow\");\n        0\n    }} else {{\n        lhs.wrapping_rem(rhs)\n    }}\n}}\n"};
            } else {
                w! {self, "#[inline]\nfn kratu_rem_{ty}(lhs: {ty}, rhs: {ty}) -> {ty} {{\n    if rhs == 0 {{\n        bevy::log::error!(\"integer remainder by zero\");\n        0\n    }} else {{\n        lhs % rhs\n    }}\n}}\n"};
            }
        }
        let ease_helpers: Vec<_> = self.ease_helpers_needed.iter().copied().collect();
        for ek in ease_helpers {
            let body = match ek {
                "cubic_in_out" => "let t = t.clamp(0.0, 1.0);\n    if t < 0.5 {\n        4.0 * t * t * t\n    } else {\n        let u = -2.0 * t + 2.0;\n        1.0 - (u * u * u) / 2.0\n    }",
                "quad_in_out" => "let t = t.clamp(0.0, 1.0);\n    if t < 0.5 {\n        2.0 * t * t\n    } else {\n        let u = -2.0 * t + 2.0;\n        1.0 - (u * u) / 2.0\n    }",
                "smoothstep" => "let t = t.clamp(0.0, 1.0);\n    ((3.0 - 2.0 * t) * t) * t",
                "elastic_out" => "let t = t.clamp(0.0, 1.0);\n    2.0_f32.powf(-10.0 * t) * ((t * 10.0 - 0.75) * (2.0 * core::f32::consts::FRAC_PI_3)).sin() + 1.0",
                "bounce_out" => "let t = t.clamp(0.0, 1.0);\n    if t < 4.0 / 11.0 {\n        (121.0 * t * t) / 16.0\n    } else if t < 8.0 / 11.0 {\n        (363.0 / 40.0 * t * t) - (99.0 / 10.0 * t) + 17.0 / 5.0\n    } else if t < 9.0 / 10.0 {\n        (4356.0 / 361.0 * t * t) - (35442.0 / 1805.0 * t) + 16061.0 / 1805.0\n    } else {\n        (54.0 / 5.0 * t * t) - (513.0 / 25.0 * t) + 268.0 / 25.0\n    }",
                "back_out" => "let t = t.clamp(0.0, 1.0);\n    let c = 1.70158_f32;\n    let u = t - 1.0;\n    1.0 + (c + 1.0) * (u * u * u) + c * (u * u)",
                "sine_in_out" => "let t = t.clamp(0.0, 1.0);\n    -((core::f32::consts::PI * t).cos() - 1.0) / 2.0",
                _ => "let t = t.clamp(0.0, 1.0);\n    (0.000_977_517_1_f32 + 1.0) - (-10.0 * t - (9.998_59_f32 - 10.0)).exp2()",
            };
            w! {self, "#[inline]\nfn kratu_ease_{ek}(t: f32) -> f32 {{\n    {body}\n}}\n"};
        }
    }

    /// Emits `<PascalModuleName>Plugin` wiring host plugins (if needed), resources,
    /// states, messages, observers, and scheduled systems (`in_set`/`before`/`after`/`run_if`).
    fn emit_plugin(&mut self) {
        let b = pascal(&self.mir.name);
        let pn = iff! {b.is_empty() || b.starts_with(|c: char| c.is_ascii_digit()), "KratuModulePlugin".into(), f! {"{b}Plugin"}};
        let has_build_stmts = !self.host_plugins.is_empty()
            || self.mir.resources.iter().any(|r| !r.is_extern)
            || !self.mir.states.is_empty()
            || self
                .mir
                .messages
                .iter()
                .any(|m| !m.is_extern && m.name != "AppExit")
            || self.mir.observers.iter().any(|o| !o.is_template)
            || self.mir.schedules.iter().any(|e| !e.is_extern_sys);
        let app_arg = iff! {has_build_stmts, "app", "_app"};
        w! {self, "pub struct {pn};\nimpl Plugin for {pn} {{\n    fn build(&self, {app_arg}: &mut App) {{"};
        for plugin in &self.host_plugins {
            w! {self, "        app.add_plugins({plugin});"};
        }
        each! {&self.mir.resources, r => on! {!r.is_extern, w! {self, "        app.init_resource::<{}>();", ident(&r.name)}}};
        each! {&self.mir.states, s => w! {self, "        app.{}::<{}>();", iff! {s.parent.is_some(), "add_sub_state", "init_state"}, ident(&s.name)}};
        each! {&self.mir.messages, m => on! {!m.is_extern && m.name != "AppExit", w! {self, "        app.add_message::<{}>();", ident(&m.name)}}};
        for (o, on) in self.mir.observers.iter().zip(&self.obs_names) {
            if !o.is_template {
                w! {self, "        app.add_observer({on});"};
            }
        }
        each! {&self.mir.schedules, e => {
            if e.is_extern_sys { w! {self, "        // extern sys {}", e.system}; continue; }
            let sched = match &e.schedule_state { Some((st, v)) if matches!(e.schedule.as_str(), "OnEnter" | "OnExit") => f! {"{}({}::{})", e.schedule, ident(st), state_var(self.mir, st, *v)}, _ => e.schedule.clone() };
            let mut cfg = self.sys_names.get(&e.system).cloned().unwrap_or_else(|| ident(&e.system));
            each! {[(&e.set_name, "in_set"), (&e.before_set, "before"), (&e.after_set, "after")], (opt, m) => on! {let Some(raw) = opt, {
                if let Some(host_path) = self.lookup_host_set_path(raw) {
                    cfg = f! {"{cfg}.{m}({host_path})"};
                } else if let Some(v) = self.sets.get(raw) {
                    cfg = f! {"{cfg}.{m}(KratuSet::{v})"};
                }
            }}};
            on! {let Some(dv) = self.dyn_sets.get(&sched_key(e)), cfg = f! {"{cfg}.{}(KratuSet::{dv})", match e.once_phase { Some(MirOncePhase::Pre) => "before", Some(MirOncePhase::Post) => "after", None => "in_set" }}};
            on! {let Some((ws, wv)) = &e.when_state, cfg = f! {"{cfg}.run_if(in_state({}::{}))", ident(ws), state_var(self.mir, ws, *wv)}};
            on! {let Some(wc) = &e.when_cond, cfg = f! {"{cfg}.run_if({})", emit_when_cond(self.mir, wc)}};
            w! {self, "        app.add_systems({sched}, {cfg});"};
        }};
        w! {self, "    }}\n}}"};
    }

    /// Allocates clean row-scoped bindings for `q` before emitting its body and pattern.
    fn push_query_binds(&mut self, q: &MirQueryChain, need_r: bool) -> Vec<String> {
        let mut pushed = Vec::new();
        let qi = q.query_idx;
        let q_var = self
            .u
            .q_binds
            .get(&qi)
            .map_or_else(String::new, |b| b.q_var.clone());
        let mut qb = QueryBindings {
            q_var,
            ..Default::default()
        };
        if need_r
            && !matches!(
                q.sink,
                MirSink::Any { .. } | MirSink::Reduce { .. } | MirSink::Single { .. }
            )
        {
            qb.cnt_var = self.u.scope.alloc_row("count", &mut pushed);
        }
        if q.is_message {
            let pref = q
                .terms
                .first()
                .and_then(|t| t.binding.as_deref())
                .unwrap_or("msg");
            qb.msg_var = self.u.scope.alloc_row(pref, &mut pushed);
            self.u.q_binds.insert(qi, qb);
            return pushed;
        }
        let ent_pref = q
            .terms
            .iter()
            .find(|t| t.access == MirQueryAccess::Entity)
            .and_then(|t| t.binding.as_deref())
            .unwrap_or("entity");
        if q.terms.iter().any(|t| t.access == MirQueryAccess::Entity)
            || matches!(q.sink, MirSink::Despawn)
            || query_uses_entity(q)
        {
            qb.ent_var = self.u.scope.alloc_row(ent_pref, &mut pushed);
        }
        for t in &q.terms {
            if let Some(ti) = t.term_idx
                && !matches!(
                    t.access,
                    MirQueryAccess::With
                        | MirQueryAccess::Without
                        | MirQueryAccess::Changed
                        | MirQueryAccess::Added
                )
            {
                let pref = match t.binding.as_deref() {
                    Some("__fsm_state") => "state".to_owned(),
                    Some(b) => b.to_owned(),
                    None => snake(&t.comp_name),
                };
                let vn = self.u.scope.alloc_row(&pref, &mut pushed);
                qb.cols.insert(ti, vn);
            }
        }
        self.u.q_binds.insert(qi, qb);
        pushed
    }

    /// Emits a `MirQueryChain` as Bevy `Query`/`ParamSet`/`MessageReader` iteration (`.par_iter_mut()`,
    /// `.get()`, `.any()`, `.count()`, or fold loop) and returns its statement/expression text.
    fn query(&mut self, q: &MirQueryChain, need_r: bool) -> String {
        let pushed = self.push_query_binds(q, need_r);
        let msg_src = if q.is_message {
            let mn = q.terms.first().map_or("", |t| t.comp_name.as_str());
            let rv = self.set_var(3, mn);
            if let Some(buf) = self.u.msg_bufs.get(mn) {
                f! {"{buf}.iter()"}
            } else {
                f! {"{rv}.read()"}
            }
        } else {
            String::new()
        };
        let p = "    ".repeat(self.ind);
        let (qv, pf) = (self.q_var(q.query_idx).to_owned(), self.u.flags);
        let rt_info = q.relation_target.as_ref().map(|rt| {
            let rq_v = self.rel_query_var(&rt.rel_name);
            let tgt_e = unp(&self.ex(&rt.target_expr)).to_owned();
            (rq_v, tgt_e)
        });
        self.u.flags = iff! {q.entity_target.is_none() && rt_info.is_none() && (q.is_message || matches!(q.sink, MirSink::Any { .. } | MirSink::Reduce { .. })), self.u.flags | 4, self.u.flags & !4};
        let et = q.entity_target.as_ref().map(|e| self.ex(e));
        let is_par_q = query_is_par_in_rust(q);
        let par_needs_fuel = is_par_q
            && (q
                .named_target
                .as_ref()
                .is_some_and(|e| expr_uses_fuel(e, &self.fuel_helpers))
                || q.filter
                    .as_ref()
                    .is_some_and(|e| expr_uses_fuel(e, &self.fuel_helpers))
                || match &q.sink {
                    MirSink::Update { body, .. } | MirSink::ForEach { body } => {
                        has_dynamic_for_or_fuel_helper(body, &self.fuel_helpers, true)
                    }
                    _ => false,
                });
        let par_row_fuel = par_needs_fuel.then(|| self.u.scope.alloc("__kratu_fuel"));
        let saved_par_fuel = is_par_q.then(|| {
            (
                mem::replace(&mut self.u.fuel_var, par_row_fuel.clone()),
                mem::replace(&mut self.u.fuel_is_ref, false),
            )
        });
        let (cond, gf) = (self.row_cond(q), iff! {q_mut(q), "get_mut", "get"});
        let src_r = iff! {q.is_message, msg_src, f! {"{qv}.iter()"}};
        let own_pset = self
            .pset
            .get(&q.query_idx)
            .copied()
            .filter(|_| !self.pset_child.contains(&q.query_idx));
        let native_single = is_native_single(q, self.pset.contains_key(&q.query_idx));
        let single_expr_query = need_r
            && own_pset.is_none()
            && match &q.sink {
                MirSink::Count => {
                    (cond.is_none() && et.is_none() && rt_info.is_none())
                        || (et.is_none()
                            && rt_info.is_none()
                            && !q.is_message
                            && !q_mut(q)
                            && !par_needs_fuel
                            && q.filter.as_ref().is_none_or(|f| !scan_expr_returns(f, false).0)
                            && q.named_target.as_ref().is_none_or(|n| !scan_expr_returns(n, false).0))
                }
                MirSink::Any { .. } => rt_info.is_none(),
                MirSink::Reduce { expr, .. } => {
                    rt_info.is_none()
                        && et.is_none()
                        && !q.is_message
                        && !q_mut(q)
                        && !scan_expr_returns(expr, false).0
                        && q.filter.as_ref().is_none_or(|f| !scan_expr_returns(f, false).0)
                        && q.named_target.as_ref().is_none_or(|n| !scan_expr_returns(n, false).0)
                }
                _ => false,
            };
        let wrap = cases! { &q.sink;
            MirSink::Count | MirSink::Any { .. } | MirSink::Reduce { .. } => !single_expr_query,
            MirSink::Single { .. } => !native_single || own_pset.is_some(),
            _ => need_r || own_pset.is_some()
        };

        let body_s = self.sub(|c| {
            let ip = iff! {wrap, f! {"{p}    "}, p.clone()};
            on! {wrap, w! {c, "{p}{{"}};
            if let Some(slot) = own_pset {
                let grp = &c.pset_groups[slot];
                if grp.len() == 1 {
                    w! {c, "{ip}let {}{qv} = {}.p{slot}();", iff! {q_mut(q), "mut ", ""}, c.u.pset_var};
                } else {
                    let lhs = j! {grp.iter(), |&qi| {
                        let m = c.qs.iter().find(|x| x.query_idx == qi).is_some_and(q_mut);
                        f! {"{}{}", iff! {m, "mut ", ""}, c.q_var(qi)}
                    }};
                    w! {c, "{ip}let ({lhs}) = {}.p{slot}();", c.u.pset_var};
                }
            }
            cases! { &q.sink;
                MirSink::Count if cond.is_none() && et.is_none() && rt_info.is_none() => {
                    if wrap {
                        w! {c, "{ip}{src_r}.count()"};
                    } else {
                        let _ = write!(c.out, "{src_r}.count()");
                    }
                },
                MirSink::Count
                    if et.is_none()
                        && rt_info.is_none()
                        && !q.is_message
                        && !q_mut(q)
                        && !par_needs_fuel
                        && q.filter.as_ref().is_none_or(|f| !scan_expr_returns(f, false).0)
                        && q.named_target.as_ref().is_none_or(|n| !scan_expr_returns(n, false).0) =>
                {
                    let pat = c.q_pat(q);
                    if let Some(cd) = &cond {
                        let mut tmp = Vec::new();
                        let acc_v = c.u.scope.alloc_row("count", &mut tmp);
                        if wrap {
                            w! {c, "{ip}{src_r}.fold(0_usize, |{acc_v}, {pat}| {acc_v} + usize::from({}))", unp(cd)};
                        } else {
                            let _ = write!(c.out, "{src_r}.fold(0_usize, |{acc_v}, {pat}| {acc_v} + usize::from({}))", unp(cd));
                        }
                        c.u.scope.release(&tmp);
                    } else if wrap {
                        w! {c, "{ip}{src_r}.count()"};
                    } else {
                        let _ = write!(c.out, "{src_r}.count()");
                    }
                },
                MirSink::Any { expr } => {
                    let (e, pat) = (unp(&c.ex(expr)).to_owned(), c.q_pat(q));
                    let pred = cond.as_ref().map_or(e.clone(), |cd| f! {"{} && {}", unp(cd), unp(&e)});
                    if let Some((rq_v, tgt_e)) = &rt_info {
                        let mut tmp = Vec::new();
                        let rel_v = c.u.scope.alloc_row("rel_src", &mut tmp);
                        let it_v = c.u.scope.alloc_row("rel_it", &mut tmp);
                        let res_v = c.u.scope.alloc_row("any_res", &mut tmp);
                        let iter_m = iff! {q_mut(q), "iter_many_mut", "iter_many"};
                        w! {c, "{ip}let mut {res_v} = false;"};
                        w! {c, "{ip}if let Ok({rel_v}) = {rq_v}.get({tgt_e}) {{"};
                        w! {c, "{ip}    let mut {it_v} = {qv}.{iter_m}({rel_v}.iter()).matched();"};
                        w! {c, "{ip}    while let Some({pat}) = {it_v}.fetch_next() {{"};
                        w! {c, "{ip}        if {pred} {{"};
                        w! {c, "{ip}            {res_v} = true;"};
                        w! {c, "{ip}            break;"};
                        w! {c, "{ip}        }}"};
                        w! {c, "{ip}    }}"};
                        w! {c, "{ip}}}"};
                        w! {c, "{ip}{res_v}"};
                        c.u.scope.release(&tmp);
                    } else {
                        let any_expr = et.as_ref().map_or_else(|| f! {"{src_r}.any(|{pat}| {pred})"}, |t| f! {"if let Ok({pat}) = {qv}.{gf}({}) {{ {pred} }} else {{ false }}", unp(t)});
                        if wrap {
                            w! {c, "{ip}{any_expr}"};
                        } else {
                            let _ = write!(c.out, "{any_expr}");
                        }
                    }
                },
                MirSink::Reduce { init, acc_name, expr } => {
                    let (iv, an) = (c.ex(init), ident(acc_name));
                    let acc = |e: &MirExpr| matches!(e, MirExpr::Local { name, .. } if name == acc_name);
                    let comm = |op: BinOp| matches!(op, BinOp::Add | BinOp::Mul | BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor);
                    let step = cases! { expr;
                        MirExpr::Binary { op, lhs, rhs, ty } if bin_aop(*op).is_some() && !matches!(op, BinOp::Div | BinOp::Rem | BinOp::Shl | BinOp::Shr) && !matches!(ty, MirType::F32 | MirType::F64) && (acc(lhs) || (comm(*op) && acc(rhs))) => f! {"{an} {} {};", bin_aop(*op).unwrap_or("+="), unp(&c.ex(iff! {acc(lhs), rhs, lhs}))},
                        MirExpr::Binary { op, lhs, rhs, ty } if bin_aop(*op).is_some() && matches!(ty, MirType::F32 | MirType::F64) && *op != BinOp::Rem && (acc(lhs) || (comm(*op) && acc(rhs))) => f! {"{an} {} {};", bin_aop(*op).unwrap_or("+="), unp(&c.ex(iff! {acc(lhs), rhs, lhs}))},
                        _ => f! {"{an} = {};", unp(&c.ex(expr))}
                    };
                    let pat = c.q_pat(q);
                    if let Some((rq_v, tgt_e)) = &rt_info {
                        let mut tmp = Vec::new();
                        let rel_v = c.u.scope.alloc_row("rel_src", &mut tmp);
                        let it_v = c.u.scope.alloc_row("rel_it", &mut tmp);
                        let iter_m = iff! {q_mut(q), "iter_many_mut", "iter_many"};
                        let guarded = cond.as_ref().map_or_else(|| step.clone(), |cd| f! {"if {} {{ {step} }}", unp(cd)});
                        w! {c, "{ip}let mut {an} = {};\n{ip}if let Ok({rel_v}) = {rq_v}.get({tgt_e}) {{\n{ip}    let mut {it_v} = {qv}.{iter_m}({rel_v}.iter()).matched();\n{ip}    while let Some({pat}) = {it_v}.fetch_next() {{\n{ip}        {guarded}\n{ip}    }}\n{ip}}}\n{ip}{an}", unp(&iv)};
                        c.u.scope.release(&tmp);
                    } else if et.is_none()
                        && !q.is_message
                        && !q_mut(q)
                        && !scan_expr_returns(expr, false).0
                        && q.filter.as_ref().is_none_or(|f| !scan_expr_returns(f, false).0)
                        && q.named_target.as_ref().is_none_or(|n| !scan_expr_returns(n, false).0)
                    {
                        let body_line = cond.as_ref().map_or_else(|| step.clone(), |cd| f! {"if {} {{ {step} }}", unp(cd)});
                        if wrap {
                            w! {c, "{ip}{src_r}.fold({}, |mut {an}, {pat}| {{\n{ip}    {body_line}\n{ip}    {an}\n{ip}}})", unp(&iv)};
                        } else {
                            let _ = write!(c.out, "{src_r}.fold({}, |mut {an}, {pat}| {{\n{ip}    {body_line}\n{ip}    {an}\n{ip}}})", unp(&iv));
                        }
                    } else {
                        let iter_src = et.as_ref().map_or_else(|| f! {"for {pat} in {}", iff! {q.is_message, src_r, f! {"&{qv}"}}}, |t| f! {"if let Ok({pat}) = {qv}.{gf}({})", unp(t)});
                        w! {c, "{ip}let mut {an} = {};\n{ip}{iter_src} {{\n{ip}    {}\n{ip}}}\n{ip}{an}", unp(&iv), cond.as_ref().map_or_else(|| step.clone(), |cd| f! {"if {} {{ {step} }}", unp(cd)})};
                    }
                },
                MirSink::Single { result_ty } if native_single => {
                    if !need_r {
                        w! {c, "{ip}let _ = {qv}.is_some();"};
                    } else {
                        let expr_s = emit_native_single_expr(q, &qv);
                        if wrap {
                            w! {c, "{ip}{expr_s}"};
                        } else {
                            let _ = write!(c.out, "{ip}{expr_s}");
                        }
                    }
                },
                MirSink::Single { result_ty } => {
                    let qi = q.query_idx;
                    for t in &q.terms {
                        if t.binding.is_some() {
                            if t.access == MirQueryAccess::Entity {
                                c.u.ent_q.insert(qi);
                            } else if let Some(ti) = t.term_idx {
                                c.u.col_reads.insert((qi, ti));
                            }
                        }
                    }
                    let some_val = emit_fallback_single_val(c, q);
                    let pat = c.q_pat(q);
                    let mut tmp = Vec::new();
                    let res_v = c.u.scope.alloc_row("single_res", &mut tmp);
                    let cnt_v = c.u.scope.alloc_row("single_cnt", &mut tmp);
                    let inner_ty = match result_ty {
                        MirType::Option(inner) => rust_ty(inner),
                        other => rust_ty(other),
                    };
                    w! {c, "{ip}let mut {res_v}: Option<{inner_ty}> = None;"};
                    w! {c, "{ip}let mut {cnt_v}: u8 = 0;"};
                    let rt_pad = iff! {rt_info.is_some(), "    ", ""};
                    if let Some((rq_v, tgt_e)) = &rt_info {
                        let rel_v = c.u.scope.alloc_row("rel_src", &mut tmp);
                        let it_v = c.u.scope.alloc_row("rel_it", &mut tmp);
                        let iter_m = iff! {q_mut(q), "iter_many_mut", "iter_many"};
                        w! {c, "{ip}if let Ok({rel_v}) = {rq_v}.get({tgt_e}) {{"};
                        w! {c, "{ip}    let mut {it_v} = {qv}.{iter_m}({rel_v}.iter()).matched();"};
                        w! {c, "{ip}    while let Some({pat}) = {it_v}.fetch_next() {{"};
                    } else {
                        w! {c, "{ip}for {pat} in &{qv} {{"};
                    }
                    let bi = if cond.is_some() { f! {"{ip}{rt_pad}        "} } else { f! {"{ip}{rt_pad}    "} };
                    if let Some(cd) = &cond {
                        w! {c, "{ip}{rt_pad}    if {} {{", unp(cd)};
                    }
                    w! {c, "{bi}{cnt_v} += 1;"};
                    w! {c, "{bi}if {cnt_v} == 1 {{"};
                    w! {c, "{bi}    {res_v} = Some({some_val});"};
                    w! {c, "{bi}}} else {{"};
                    w! {c, "{bi}    {res_v} = None;"};
                    w! {c, "{bi}    break;"};
                    w! {c, "{bi}}}"};
                    if cond.is_some() {
                        w! {c, "{ip}{rt_pad}    }}"};
                    }
                    w! {c, "{ip}{rt_pad}}}"};
                    if rt_info.is_some() {
                        w! {c, "{ip}}}"};
                    }
                    if need_r {
                        w! {c, "{ip}{res_v}"};
                    } else {
                        w! {c, "{ip}let _ = {res_v};"};
                    }
                    c.u.scope.release(&tmp);
                },
                _ => {
                    let par = et.is_none() && rt_info.is_none() && !q.is_message && q.parallel && matches!(q.sink, MirSink::Update { .. } | MirSink::Count);
                    let cnt = c.u.q_binds.get(&q.query_idx).map_or_else(String::new, |b| b.cnt_var.clone());
                    let pi = c.ind; c.ind += usize::from(wrap) + 1 + usize::from(rt_info.is_some()) + usize::from(cond.is_some());
                    let sb = c.sub(|c| {
                        on! {need_r, wi! {c, "{}", iff! {par, f! {"{cnt}.fetch_add(1, std::sync::atomic::Ordering::Relaxed);"}, f! {"{cnt} += 1;"}}}};
                        cases! { &q.sink;
                            MirSink::Update { body, .. } | MirSink::ForEach { body } => {
                                let (has_ret, needs_lbl) = iff! {par, (false, false), scan_callback_returns(body, false)};
                                let lbl = (!par && has_ret && (et.is_some() || needs_lbl))
                                    .then(|| c.u.scope.alloc("cb"));
                                let mode = if par {
                                    Some(CallbackReturn::Closure)
                                } else if let Some(ref l) = lbl {
                                    Some(CallbackReturn::BreakLabel(f! {"'{l}"}))
                                } else if et.is_none() {
                                    Some(CallbackReturn::Continue)
                                } else {
                                    None
                                };
                                let prev_cb = mem::replace(&mut c.u.cb_return, mode);
                                let prev_oa = mem::take(&mut c.u.overwritten_after);
                                let prev_cb_locals = mem::take(&mut c.u.cb_inner_locals);
                                let prev_cb_return_oa = mem::take(&mut c.u.cb_return_oa);
                                let prev_loop_oa = mem::take(&mut c.u.loop_after_oa);
                                let prev_loop_cont_oa = mem::take(&mut c.u.loop_continue_oa);
                                if matches!(
                                    c.u.cb_return,
                                    Some(CallbackReturn::Continue | CallbackReturn::BreakLabel(_))
                                ) {
                                    for cand in &prev_oa {
                                        let used_in_hdr = q.filter.as_ref().is_some_and(|f| {
                                            scan_local_use_with_mir(Some(c.mir), cand, &[], Some(f)).0
                                        }) || q.named_target.as_ref().is_some_and(|n| {
                                            scan_local_use_with_mir(Some(c.mir), cand, &[], Some(n)).0
                                        }) || q.entity_target.as_ref().is_some_and(|e| {
                                            scan_local_use_with_mir(Some(c.mir), cand, &[], Some(e)).0
                                        }) || q.relation_target.as_ref().is_some_and(|rt| {
                                            scan_local_use_with_mir(Some(c.mir), cand, &[], Some(&rt.target_expr)).0
                                        });
                                        if !used_in_hdr
                                            && !scan_local_use_full(Some(c.mir), cand, body, None).0
                                        {
                                            c.u.cb_return_oa.insert(cand.clone());
                                        }
                                    }
                                }
                                if let Some(ref l) = lbl {
                                    wi! {c, "'{l}: {{"};
                                    c.ind += 1;
                                    c.stmts(body, false);
                                    c.ind -= 1;
                                    wi! {c, "}}"};
                                    c.u.scope.release(std::slice::from_ref(l));
                                } else {
                                    c.stmts(body, false);
                                }
                                c.u.loop_continue_oa = prev_loop_cont_oa;
                                c.u.loop_after_oa = prev_loop_oa;
                                c.u.cb_return_oa = prev_cb_return_oa;
                                c.u.cb_inner_locals = prev_cb_locals;
                                c.u.overwritten_after = prev_oa;
                                c.u.cb_return = prev_cb;
                            },
                            MirSink::SpawnBatch { item, .. } => wi! {c, "{}spawn({});", c.cmd(), c.spawn(item, c.ind)},
                            MirSink::Despawn => { c.u.ent_q.insert(q.query_idx); wi! {c, "{}entity({}).try_despawn();", c.cmd(), c.ent_var(q.query_idx).to_owned()}; },
                            MirSink::Trigger { event, payload, target } => wi! {c, "{}trigger({});", c.cmd(), c.trig(event, payload, target.as_ref())},
                            MirSink::SendMsg { message, payload } => { let wv = c.set_var(2, message); wi! {c, "{wv}.write({});", unp(&c.ex_typed(payload))}; },
                            _ => {}
                        }
                    });
                    c.ind = pi;
                    let pat = c.q_pat(q);
                    on! {need_r, w! {c, "{ip}{}", iff! {par, f! {"let {cnt} = std::sync::atomic::AtomicUsize::new(0);"}, f! {"let mut {cnt}: usize = 0;"}}}};
                    if let Some((rq_v, tgt_e)) = &rt_info {
                        let mut rt_tmp = Vec::new();
                        let rel_v = c.u.scope.alloc_row("rel_src", &mut rt_tmp);
                        let it_v = c.u.scope.alloc_row("rel_it", &mut rt_tmp);
                        let iter_m = iff! {q_mut(q), "iter_many_mut", "iter_many"};
                        w! {c, "{ip}if let Ok({rel_v}) = {rq_v}.get({tgt_e}) {{"};
                        w! {c, "{ip}    let mut {it_v} = {qv}.{iter_m}({rel_v}.iter()).matched();"};
                        w! {c, "{ip}    while let Some({pat}) = {it_v}.fetch_next() {{"};
                        on! {let Some(cd) = &cond, w! {c, "{ip}        if {} {{", unp(cd)}};
                        c.out.push_str(&sb);
                        on! {cond.is_some(), w! {c, "{ip}        }}"}};
                        w! {c, "{ip}    }}"};
                        if wrap || need_r {
                            w! {c, "{ip}}}"};
                        } else {
                            let _ = write!(c.out, "{ip}}}");
                        }
                        c.u.scope.release(&rt_tmp);
                    } else {
                        let hd = if let Some(t) = &et {
                            f! {"if let Ok({pat}) = {qv}.{gf}({}) {{", unp(t)}
                        } else if par {
                            f! {"{qv}.{}().for_each(|{pat}| {{", iff! {q_mut(q), "par_iter_mut", "par_iter"}}
                        } else {
                            f! {"for {pat} in {} {{", iff! {q.is_message, src_r, iff! {q_mut(q), f! {"&mut {qv}"}, f! {"&{qv}"}}}}
                        };
                        w! {c, "{ip}{hd}"};
                        if par
                            && let Some(ref rf) = par_row_fuel
                        {
                            w! {c, "{ip}    let mut {rf}: u32 = {};", c.u.fuel_limit};
                        }
                        on! {let Some(cd) = &cond, w! {c, "{ip}    if {} {{", unp(cd)}};
                        c.out.push_str(&sb);
                        on! {cond.is_some(), w! {c, "{ip}    }}"}};
                        if wrap || need_r {
                            w! {c, "{ip}}}{}", iff! {par, ");", ""}};
                        } else {
                            let _ = write!(c.out, "{ip}}}{}", iff! {par, ");", ""});
                        }
                    }
                    on! {need_r, w! {c, "{ip}{}", iff! {par, f! {"{cnt}.load(std::sync::atomic::Ordering::Relaxed)"}, cnt}}};
                }
            }
            on! {wrap, { let _ = write!(c.out, "{p}}}"); }};
        });
        if let Some((prev_fv, prev_ref)) = saved_par_fuel {
            self.u.fuel_var = prev_fv;
            self.u.fuel_is_ref = prev_ref;
        }
        if let Some(ref rf) = par_row_fuel {
            self.u.scope.release(std::slice::from_ref(rf));
        }
        self.u.flags = (self.u.flags & !4) | (pf & 4);
        self.u.scope.release(&pushed);
        body_s
    }

    /// Builds the destructuring tuple pattern for a query loop using clean author bindings,
    /// adding `mut` only to bindings that are actually mutated and `_` for unused ones.
    fn q_pat(&self, q: &MirQueryChain) -> String {
        if q.is_message {
            if !self.u.msg_used.contains(&q.query_idx) {
                return "_".into();
            }
            return self
                .u
                .q_binds
                .get(&q.query_idx)
                .map_or_else(|| "msg".into(), |b| b.msg_var.clone());
        }
        let (mut ps, qi) = (Vec::new(), q.query_idx);
        let ent_used = self.u.ent_q.contains(&qi);
        on! {ent_used && !q.terms.iter().any(|t| t.access == MirQueryAccess::Entity), ps.push(self.ent_var(qi).to_owned())};
        each! {&q.terms, t => cases! { (t.access, t.term_idx);
            (MirQueryAccess::Entity, _) => ps.push(iff! {ent_used, self.ent_var(qi).to_owned(), "_".into()}),
            (MirQueryAccess::Read | MirQueryAccess::OptRead, Some(ti)) => {
                ps.push(iff! {self.u.col_reads.contains(&(qi, ti)), self.col_var(qi, ti).to_owned(), "_".into()});
            },
            (MirQueryAccess::Write, Some(ti)) => {
                if self.col(qi, ti, 4) || self.u.col_reads.contains(&(qi, ti)) {
                    push! {ps, "{}{}", iff! {self.col(qi, ti, 4), "mut ", ""}, self.col_var(qi, ti)};
                } else {
                    ps.push("_".into());
                }
            },
            (MirQueryAccess::OptWrite, Some(ti)) => {
                if self.col(qi, ti, 2) || self.u.col_reads.contains(&(qi, ti)) {
                    push! {ps, "{}{}", iff! {self.col(qi, ti, 2), "mut ", ""}, self.col_var(qi, ti)};
                } else {
                    ps.push("_".into());
                }
            },
            _ => {}
        }};
        tup(ps)
    }

    /// Combines `.named(...)` and `.filter(...)` predicates for a query row.
    fn row_cond(&mut self, q: &MirQueryChain) -> Option<String> {
        let mut cs = Vec::new();
        on! {let Some(nt) = &q.named_target, on! {let Some(en) = q.terms.iter().find(|t| t.comp_name == "EntityName" && t.term_idx.is_some()), {
            let ti = en.term_idx.unwrap_or(0);
            self.u.col_reads.insert((q.query_idx, ti));
            let col = self.col_var(q.query_idx, ti).to_owned();
            push! {cs, "{col}.as_str() == {}", match nt { MirExpr::Literal(MirConst::Str(s)) => f! {"{s:?}"}, _ => f! {"{}.as_str()", atom(&self.ex(nt))} }};
        }}};
        on! {let Some(flt) = &q.filter, cs.push(unp(&self.ex(flt)).to_owned())};
        (!cs.is_empty()).then(|| cs.join(" && "))
    }

    /// Emits a block of MIR statements; when `tail == true`, lowers the final `Return(Some)`
    /// as an implicit Rust block tail expression.
    fn stmts(&mut self, ss: &[MirStmt], tail: bool) {
        self.stmts_inner(ss, if tail { Some(&MirType::Unit) } else { None }, None);
    }

    /// Emits statements with optional tail-return type and optional trailing block expression
    /// (used for accurate unused/unmutated local variable analysis).
    fn stmts_inner(
        &mut self,
        ss: &[MirStmt],
        tail_ret: Option<&MirType>,
        tail_expr: Option<&MirExpr>,
    ) {
        let saved_oa = self.u.overwritten_after.clone();
        let saved_loop_oa = self.u.loop_after_oa.clone();
        let saved_loop_cont_oa = self.u.loop_continue_oa.clone();
        each! {ss.iter().enumerate(), (i, s) => {
            if let Some(rt) = tail_ret && i + 1 == ss.len() && let MirStmt::Return(Some(e)) = s {
                let exp = (*rt != MirType::Unit).then_some(rt);
                wi! {self, "{}", unp(&self.ex_typed_for(e, exp))};
                continue;
            }
            let rest = &ss[i + 1..];
            cases! { s;
                MirStmt::Let { name, ty, mutable, expr } => {
                    self.note_ty(ty);
                    let prev_oa = self.u.overwritten_after.clone();
                    if !self.u.assign_candidates.is_empty() {
                        self.u.overwritten_after = next_overwritten_after(
                            self.mir,
                            &self.u.assign_candidates,
                            &prev_oa,
                            rest,
                            tail_expr,
                            Some(name),
                            None,
                            self.u.loop_after_oa.as_ref(),
                            matches!(self.u.cb_return, None | Some(CallbackReturn::Closure)),
                            &self.u.cb_inner_locals,
                            &self.u.cb_return_oa,
                        );
                    }
                    let is_opaque_res = matches!(ty, MirType::OpaqueResource(_));
                    let rhs = if is_opaque_res {
                        match expr {
                            MirExpr::ResRead { .. } => f! {"&*{}", self.ex_m(expr, false, None)},
                            _ => unp(&self.ex(expr)).to_owned(),
                        }
                    } else {
                        match expr {
                            MirExpr::QueryExpr(q) => {
                                self.query(q, true).trim_start_matches(' ').to_owned()
                            }
                            _ => unp(&self.ex_typed_for(expr, Some(ty))).to_owned(),
                        }
                    };
                    self.u.overwritten_after = prev_oa;
                    let (is_read, _, is_mut) = scan_local_use_full(Some(self.mir), name, rest, tail_expr);
                    let mut base_name = if name.starts_with("__kratu_hoist_") || name.starts_with("__kratu_tmp_") {
                        let pref = local_hint(name, expr);
                        let clean = self.u.scope.alloc(pref);
                        self.u.local_names.insert(name.clone(), clean.clone());
                        clean
                    } else {
                        ident(name)
                    };
                    if !is_read && !is_mut && !base_name.starts_with('_') {
                        base_name = prefix_underscore(&base_name);
                    }
                    let mut_kw = iff! {*mutable && is_mut, "mut ", ""};
                    if !is_read && is_mut {
                        if *mutable {
                            wi! {self, "#[allow(unused_variables)]"};
                        }
                        self.u.allow_unused_assignments = true;
                    } else if *mutable && is_mut && initial_val_overwritten(self.mir, name, rest, tail_expr) {
                        wi! {self, "#[allow(unused_assignments)]"};
                    }
                    let ty_prefix = iff! {is_opaque_res, "&", ""};
                    wi! {self, "let {mut_kw}{base_name}: {ty_prefix}{} = {rhs};", rust_ty(ty)};
                    if matches!(self.u.cb_return, Some(CallbackReturn::Continue | CallbackReturn::BreakLabel(_))) {
                        self.u.cb_inner_locals.insert(name.clone());
                    }
                    if *mutable && self.u.assign_candidates.contains(name.as_str()) {
                        self.u.overwritten_after.insert(name.clone());
                        if let Some(ref mut loa) = self.u.loop_after_oa {
                            loa.insert(name.clone());
                        }
                        if let Some(ref mut lcoa) = self.u.loop_continue_oa {
                            lcoa.insert(name.clone());
                        }
                    } else {
                        self.u.overwritten_after.remove(name.as_str());
                        if let Some(ref mut loa) = self.u.loop_after_oa {
                            loa.remove(name.as_str());
                        }
                        if let Some(ref mut lcoa) = self.u.loop_continue_oa {
                            lcoa.remove(name.as_str());
                        }
                    }
                },
                MirStmt::LetPat { pat, ty, mutable, expr, else_body } => {
                    self.note_ty(ty);
                    let prev_oa = self.u.overwritten_after.clone();
                    if !self.u.assign_candidates.is_empty() {
                        self.u.overwritten_after = next_overwritten_after(
                            self.mir,
                            &self.u.assign_candidates,
                            &prev_oa,
                            rest,
                            tail_expr,
                            None,
                            Some(pat),
                            self.u.loop_after_oa.as_ref(),
                            matches!(self.u.cb_return, None | Some(CallbackReturn::Closure)),
                            &self.u.cb_inner_locals,
                            &self.u.cb_return_oa,
                        );
                    }
                    let rhs = match expr {
                        MirExpr::QueryExpr(q) => self.query(q, true).trim_start_matches(' ').to_owned(),
                        _ => unp(&self.ex_typed_for(expr, Some(ty))).to_owned(),
                    };
                    let mut any_write_only_mut = false;
                    let mut any_init_overwritten = false;
                    let pat_str = pat_s_with_mut(
                        self.mir,
                        pat,
                        ty,
                        &|b| scan_local_use_full(Some(self.mir), b, rest, tail_expr).0,
                        &|b| *mutable && scan_local_use_full(Some(self.mir), b, rest, tail_expr).2,
                    );
                    visit_pat_bindings(pat, &mut |b| {
                        let (r, _, m) = scan_local_use_full(Some(self.mir), b, rest, tail_expr);
                        if !r && m {
                            any_write_only_mut = true;
                        } else if *mutable && m && initial_val_overwritten(self.mir, b, rest, tail_expr) {
                            any_init_overwritten = true;
                        }
                    });
                    if any_write_only_mut {
                        if *mutable {
                            wi! {self, "#[allow(unused_variables)]"};
                        }
                        self.u.allow_unused_assignments = true;
                    } else if any_init_overwritten {
                        wi! {self, "#[allow(unused_assignments)]"};
                    }
                    if let Some(eb) = else_body {
                        if let Some(ref lcoa) = self.u.loop_continue_oa {
                            self.u.overwritten_after = lcoa.clone();
                        } else {
                            self.u.overwritten_after.clear();
                        }
                        let p = "    ".repeat(self.ind);
                        let else_s = self.sub(|c| {
                            c.ind += 1;
                            c.stmts(eb, false);
                        });
                        let rhs_wrapped = iff! {rhs.trim_end().ends_with('}'), f! {"({rhs})"}, rhs};
                        if is_mir_pat_irrefutable(pat, ty) {
                            wi! {self, "#[allow(irrefutable_let_patterns)]"};
                        }
                        wi! {self, "let {pat_str}: {} = {rhs_wrapped} else {{\n{else_s}{p}}};", rust_ty(ty)};
                    } else {
                        wi! {self, "let {pat_str}: {} = {rhs};", rust_ty(ty)};
                    }
                    self.u.overwritten_after = prev_oa;
                    if matches!(self.u.cb_return, Some(CallbackReturn::Continue | CallbackReturn::BreakLabel(_))) {
                        visit_pat_bindings(pat, &mut |b| {
                            self.u.cb_inner_locals.insert(b.to_owned());
                        });
                    }
                    if *mutable {
                        visit_pat_bindings(pat, &mut |b| {
                            if self.u.assign_candidates.contains(b) {
                                self.u.overwritten_after.insert(b.to_owned());
                                if let Some(ref mut loa) = self.u.loop_after_oa {
                                    loa.insert(b.to_owned());
                                }
                                if let Some(ref mut lcoa) = self.u.loop_continue_oa {
                                    lcoa.insert(b.to_owned());
                                }
                            } else {
                                self.u.overwritten_after.remove(b);
                                if let Some(ref mut loa) = self.u.loop_after_oa {
                                    loa.remove(b);
                                }
                                if let Some(ref mut lcoa) = self.u.loop_continue_oa {
                                    lcoa.remove(b);
                                }
                            }
                        });
                    } else {
                        remove_pat_bindings_from_set(pat, &mut self.u.overwritten_after);
                        if let Some(ref mut loa) = self.u.loop_after_oa {
                            remove_pat_bindings_from_set(pat, loa);
                        }
                        if let Some(ref mut lcoa) = self.u.loop_continue_oa {
                            remove_pat_bindings_from_set(pat, lcoa);
                        }
                    }
                },
                MirStmt::Assign { target, op, expr } => {
                    if let MirLValue::Index { index, len: 0, .. } = target {
                        let _ = self.ex(index);
                        let _ = self.ex(expr);
                        continue;
                    }
                    let tty = lv_ty(target);
                    let prev_oa = self.u.overwritten_after.clone();
                    if !self.u.assign_candidates.is_empty() {
                        self.u.overwritten_after = next_overwritten_after(
                            self.mir,
                            &self.u.assign_candidates,
                            &prev_oa,
                            rest,
                            tail_expr,
                            None,
                            None,
                            self.u.loop_after_oa.as_ref(),
                            matches!(self.u.cb_return, None | Some(CallbackReturn::Closure)),
                            &self.u.cb_inner_locals,
                            &self.u.cb_return_oa,
                        );
                        if let (MirLValue::Local { name, .. }, AssignOp::Assign) = (target, op) {
                            self.u.overwritten_after.insert(name.clone());
                        }
                    }
                    let (rhs, s) = (self.ex_typed_for(expr, Some(&tty)), AOPS.split(' ').nth(*op as usize).unwrap_or("="));
                    self.u.overwritten_after = prev_oa;
                    if let Some(name) = lv_root_local(target)
                        && is_local_assign_overwritten(
                            self.mir,
                            name,
                            rest,
                            tail_expr,
                            &self.u.overwritten_after,
                            self.u.loop_after_oa.as_ref(),
                            self.u.return_exits_scope(name),
                        )
                    {
                        self.u.allow_unused_assignments = true;
                    }
                    let sync_guard = is_sync_lvalue(self, target);
                    match self.lv(target, false) {
                        (x, None) if sync_guard && matches!(target, MirLValue::QueryCol { is_opt: false, .. }) && *op == AssignOp::Assign => {
                            let nv = self.u.scope.alloc("next");
                            if let Some(mut_handle) = x.strip_prefix('*') {
                                wi! {self, "{{ let {nv} = {}; {mut_handle}.set_if_neq({nv}); }}", unp(&rhs)};
                            } else {
                                wi! {self, "{{ let {nv} = {}; if {x} != {nv} {{ {x} = {nv}; }} }}", unp(&rhs)};
                            }
                            self.u.scope.release(std::slice::from_ref(&nv));
                        }
                        (a, Some(0 | 2 | 3)) if sync_guard && *op == AssignOp::Assign => {
                            let nv = self.u.scope.alloc("next");
                            wi! {self, "{{ let {nv} = {}.to_array(); if {a} != {nv} {{ {a} = {nv}; }} }}", atom(&rhs)};
                            self.u.scope.release(std::slice::from_ref(&nv));
                        }
                        (a, Some(tag @ (0 | 2 | 3))) if sync_guard => {
                            let nv = self.u.scope.alloc("next");
                            let vty = vec_from_array_name(tag);
                            wi! {self, "{{ let {nv} = ({vty}::from_array({a}) {} {}).to_array(); if {a} != {nv} {{ {a} = {nv}; }} }}", &s[..s.len() - 1], atom(&rhs)};
                            self.u.scope.release(std::slice::from_ref(&nv));
                        }
                        (a, Some(1)) if sync_guard => {
                            let nv = self.u.scope.alloc("next");
                            wi! {self, "{{ let {nv} = {}.map(|v| v.to_array()); if {a} != {nv} {{ {a} = {nv}; }} }}", atom(&rhs)};
                            self.u.scope.release(std::slice::from_ref(&nv));
                        }
                        (x, _) if sync_guard && matches!(op, AssignOp::DivAssign | AssignOp::RemAssign) && !is_safe_const_divisor(expr, &tty) => {
                            let nv = self.u.scope.alloc("next");
                            let hfn = self.need_math_helper(iff! {*op == AssignOp::DivAssign, "div", "rem"}, &tty);
                            wi! {self, "{{ let {nv} = {hfn}({x}, {}); if {x} != {nv} {{ {x} = {nv}; }} }}", unp(&rhs)};
                            self.u.scope.release(std::slice::from_ref(&nv));
                        }
                        (x, _) if sync_guard && matches!(op, AssignOp::ShlAssign | AssignOp::ShrAssign) => {
                            let nv = self.u.scope.alloc("next");
                            let m = iff! {*op == AssignOp::ShlAssign, "wrapping_shl", "wrapping_shr"};
                            let sh = shift_amt_expr(expr, unp(&rhs));
                            wi! {self, "{{ let {nv} = {x}.{m}({sh}); if {x} != {nv} {{ {x} = {nv}; }} }}"};
                            self.u.scope.release(std::slice::from_ref(&nv));
                        }
                        (x, _) if sync_guard && *op == AssignOp::Assign => {
                            let nv = self.u.scope.alloc("next");
                            wi! {self, "{{ let {nv} = {}; if {x} != {nv} {{ {x} = {nv}; }} }}", unp(&rhs)};
                            self.u.scope.release(std::slice::from_ref(&nv));
                        }
                        (x, _) if sync_guard => {
                            let rv = self.u.scope.alloc("rhs");
                            let nv = self.u.scope.alloc("next");
                            wi! {self, "{{ let {rv} = {}; let {nv} = {x} {} {rv}; if {x} != {nv} {{ {x} = {nv}; }} }}", unp(&rhs), &s[..s.len() - 1]};
                            self.u.scope.release(&[nv, rv]);
                        }
                        (a, Some(0 | 2 | 3)) if *op == AssignOp::Assign => wi! {self, "{a} = {}.to_array();", atom(&rhs)},
                        (a, Some(tag @ (0 | 2 | 3))) => wi! {self, "{{ let v = {}::from_array({a}) {} {}; {a} = v.to_array(); }}", vec_from_array_name(tag), &s[..s.len() - 1], atom(&rhs)},
                        (a, Some(1)) => wi! {self, "{a} = {}.map(|v| v.to_array());", atom(&rhs)},
                        (x, _) if matches!(op, AssignOp::DivAssign | AssignOp::RemAssign) && !is_safe_const_divisor(expr, &tty) => {
                            let hfn = self.need_math_helper(iff! {*op == AssignOp::DivAssign, "div", "rem"}, &tty);
                            wi! {self, "{x} = {hfn}({x}, {});", unp(&rhs)};
                        }
                        (x, _) if matches!(op, AssignOp::ShlAssign | AssignOp::ShrAssign) => {
                            let m = iff! {*op == AssignOp::ShlAssign, "wrapping_shl", "wrapping_shr"};
                            let sh = shift_amt_expr(expr, unp(&rhs));
                            wi! {self, "{x} = {x}.{m}({sh});"};
                        }
                        (x, _) if *op != AssignOp::Assign && assign_rhs_aliases_target(target, expr) => {
                            let rv = self.u.scope.alloc("rhs");
                            wi! {self, "{{ let {rv} = {}; {x} {s} {rv}; }}", unp(&rhs)};
                        }
                        (x, _) => wi! {self, "{x} {s} {};", unp(&rhs)},
                    }
                },
                MirStmt::Spawn(sp) => {
                    if spawn_descendants_have_observers(sp) {
                        let mut next_eid = 0usize;
                        self.emit_spawn_with_observers(sp, None, &mut next_eid);
                    } else {
                        let cm = self.cmd();
                        let b = self.spawn(sp, self.ind);
                        let obs_chain = self.obs_chain(&sp.observers);
                        let sp_call = iff! {b == "()", "spawn_empty()".into(), f! {"spawn({b})"}};
                        wi! {self, "{cm}{sp_call}{obs_chain};"};
                    }
                },
                MirStmt::SpawnBatch { var, start, end, inclusive, item } => {
                    let cm = self.cmd();
                    let st = unp(&self.ex(start)).to_owned();
                    let en = unp(&self.ex(end)).to_owned();
                    let var_id = ident(var);
                    let pat_var = iff! {spawn_uses_local(item, var) || var_id.starts_with('_'), var_id, prefix_underscore(&var_id)};
                    let (pre, sp) = self.emit_spawn_batch_item(item, self.ind);
                    let rng = f! {"{st}{}{en}", iff! {*inclusive, "..=", ".."}};
                    if pre.is_empty() {
                        wi! {self, "{cm}spawn_batch(({rng}).map(move |{pat_var}| {sp}));"};
                    } else {
                        wi! {self, "{{"};
                        for line in pre {
                            wi! {self, "    {line}"};
                        }
                        wi! {self, "    {cm}spawn_batch(({rng}).map(move |{pat_var}| {sp}));"};
                        wi! {self, "}}"};
                    }
                },
                MirStmt::Insert { entity, comps, observers } => {
                    let cm = self.cmd();
                    let ent = unp(&self.ex(entity)).to_owned();
                    if observers.is_empty() {
                        wi! {self, "{cm}entity({ent}).try_insert({});", tup(comps.iter().map(|x| self.comp(x)).collect())};
                    } else {
                        let ins = if comps.is_empty() {
                            String::new()
                        } else {
                            f! {" __ec.try_insert({});", tup(comps.iter().map(|x| self.comp(x)).collect())}
                        };
                        let mut obs_stmts = String::new();
                        for &idx in observers {
                            let hn = self.obs_names.get(idx as usize).map_or("missing_obs", String::as_str);
                            obs_stmts.push_str(&f! {" __ec.observe({hn});"});
                        }
                        wi! {self, "if let Ok(mut __ec) = {cm}get_entity({ent}) {{{ins}{obs_stmts} }}"};
                    }
                },
                MirStmt::Remove { entity, comps } => { let rs: Vec<_> = comps.iter().map(|x| { self.note_n(x); comp_rn_ident(x) }).collect(); wi! {self, "{}entity({}).try_remove::<{}>();", self.cmd(), unp(&self.ex(entity)), tup(rs)}; },
                MirStmt::Despawn { entity } => wi! {self, "{}entity({}).try_despawn();", self.cmd(), unp(&self.ex(entity))},
                MirStmt::SetState { state, variant } => {
                    let nv = self.set_var(0, state);
                    wi! {self, "{nv}.set_if_different({}::{});", ident(state), state_var(self.mir, state, *variant)};
                },
                MirStmt::AddRelation { rel, src, dst } => wi! {self, "{}entity({}).try_insert({}({}));", self.cmd(), unp(&self.ex(src)), ident(rel), unp(&self.ex(dst))},
                MirStmt::RemoveRelation { rel, src, dst } => {
                    let cm = self.cmd();
                    let sr = unp(&self.ex(src)).to_owned();
                    let ds = unp(&self.ex(dst)).to_owned();
                    let rt = comp_rn_ident(rel);
                    let fld = iff! {rel == "ChildOf", ".parent()", ".0"};
                    wi! {self, "{{ let (src_e, dst_e) = ({sr}, {ds}); {cm}queue(move |world: &mut World| {{ if let Ok(mut em) = world.get_entity_mut(src_e) && em.get::<{rt}>().is_some_and(|r| r{fld} == dst_e) {{ em.remove::<{rt}>(); }} }}); }}"};
                },
                MirStmt::Trigger { target, event, payload } => {
                    self.note_n(event);
                    wi! {self, "{}trigger({});", self.cmd(), self.trig(event, payload, target.as_ref())};
                },
                MirStmt::SendMsg { message, payload } => {
                    self.note_n(message);
                    let wv = self.set_var(2, message);
                    let mty = self.mir.messages.iter().find(|m| m.name == *message).map(|m| MirType::Struct { name: m.name.clone(), size: m.size, align: m.align, fields: m.fields.clone() });
                    let pl = self.ex_typed_for(payload, mty.as_ref());
                    wi! {self, "{wv}.write({});", unp(&pl)};
                },
                MirStmt::StopPropagation => {
                    let ev_v = self.ev(false);
                    wi! {self, "{ev_v}.propagate(false);"};
                },
                MirStmt::Log { level, fmt, args } => {
                    let m = ["trace", "debug", "info", "warn", "error"][(*level as usize).min(4)];
                    let js = j! {args.iter(), |a| {
                        match a.ty() {
                            MirType::InlineStr(_) => f! {"{}.as_str()", atom(&self.ex(a))},
                            MirType::Enum { .. } => f! {"({} as u8)", atom(&self.ex(a))},
                            _ => unp(&self.ex(a)).into(),
                        }
                    }};
                    wi! {self, "bevy::log::{m}!({fmt:?}{});", iff! {js.is_empty(), String::new(), f! {", {js}"}}};
                },
                MirStmt::Assert { cond, msg } => wi! {self, "if !({}) {{ bevy::log::error!(\"assertion failed: {{}}\", {msg:?}); }}", unp(&self.ex(cond))},
                MirStmt::Break => wi! {self, "break;"}, MirStmt::Continue => wi! {self, "continue;"},
                MirStmt::Return(None) => match &self.u.cb_return {
                    None | Some(CallbackReturn::Closure) => wi! {self, "return;"},
                    Some(CallbackReturn::Continue) => wi! {self, "continue;"},
                    Some(CallbackReturn::BreakLabel(lbl)) => wi! {self, "break {lbl};"},
                },
                MirStmt::Return(Some(e)) => wi! {self, "return {};", unp(&self.ex_typed_for(e, tail_ret.filter(|t| **t != MirType::Unit)))},
                MirStmt::QueryChain(q) => {
                    let prev_oa = self.u.overwritten_after.clone();
                    if !self.u.assign_candidates.is_empty() {
                        self.u.overwritten_after = next_overwritten_after(
                            self.mir,
                            &self.u.assign_candidates,
                            &prev_oa,
                            rest,
                            tail_expr,
                            q.bind_result.as_deref(),
                            None,
                            self.u.loop_after_oa.as_ref(),
                            matches!(self.u.cb_return, None | Some(CallbackReturn::Closure)),
                            &self.u.cb_inner_locals,
                            &self.u.cb_return_oa,
                        );
                    }
                    let qs = self.query(q, q.bind_result.is_some());
                    self.u.overwritten_after = prev_oa;
                    if let Some(r) = q.bind_result.as_deref() {
                        let stripped = qs.trim_start_matches(' ');
                        let (is_read, _) = scan_local_use_with_mir(Some(self.mir), r, rest, tail_expr);
                        let id = ident(r);
                        let rn = iff! {is_read || id.starts_with('_'), id, prefix_underscore(&id)};
                        wi! {self, "let {rn} = {stripped};"};
                        if matches!(self.u.cb_return, Some(CallbackReturn::Continue | CallbackReturn::BreakLabel(_))) {
                            self.u.cb_inner_locals.insert(r.to_owned());
                        }
                        self.u.overwritten_after.remove(r);
                        if let Some(ref mut loa) = self.u.loop_after_oa {
                            loa.remove(r);
                        }
                        if let Some(ref mut lcoa) = self.u.loop_continue_oa {
                            lcoa.remove(r);
                        }
                    } else {
                        self.out.push_str(&qs);
                        self.out.push('\n');
                    }
                },
                MirStmt::If { cond, then_body, else_body } => {
                    let prev_oa = self.u.overwritten_after.clone();
                    if !self.u.assign_candidates.is_empty() {
                        self.u.overwritten_after = next_overwritten_after(
                            self.mir,
                            &self.u.assign_candidates,
                            &prev_oa,
                            rest,
                            tail_expr,
                            None,
                            None,
                            self.u.loop_after_oa.as_ref(),
                            matches!(self.u.cb_return, None | Some(CallbackReturn::Closure)),
                            &self.u.cb_inner_locals,
                            &self.u.cb_return_oa,
                        );
                    }
                    let if_s = self.e_if(cond, (then_body, None), (else_body, None));
                    self.u.overwritten_after = prev_oa;
                    wi! {self, "{if_s}"};
                },
                MirStmt::Match { scrutinee, scrutinee_ty, arms } => {
                    let prev_oa = self.u.overwritten_after.clone();
                    if !self.u.assign_candidates.is_empty() {
                        self.u.overwritten_after = next_overwritten_after(
                            self.mir,
                            &self.u.assign_candidates,
                            &prev_oa,
                            rest,
                            tail_expr,
                            None,
                            None,
                            self.u.loop_after_oa.as_ref(),
                            matches!(self.u.cb_return, None | Some(CallbackReturn::Closure)),
                            &self.u.cb_inner_locals,
                            &self.u.cb_return_oa,
                        );
                    }
                    wi! {self, "match {} {{", unp(&self.ex_for(scrutinee, Some(scrutinee_ty)))};
                    let kept = reachable_match_arm_indices(self.mir, scrutinee_ty, arms.iter().map(|a| &a.0));
                    self.ind += 2;
                    each! {kept, idx => {
                        let (pat, body) = &arms[idx];
                        let p = "    ".repeat(self.ind - 1);
                        let ps = pat_s(self.mir, pat, scrutinee_ty, &|b| scan_local_use_with_mir(Some(self.mir), b, body, None).0);
                        w! {self, "{p}{ps} => {{"};
                        self.stmts(body, false);
                        w! {self, "{p}}}"};
                    }};
                    self.ind -= 2; wi! {self, "}}"};
                    self.u.overwritten_after = prev_oa;
                },
                MirStmt::ForRange { var, start, end, inclusive, static_trip_count, body } => {
                    let id = ident(var);
                    let (is_read, _) = scan_local_use_with_mir(Some(self.mir), var, body, None);
                    let fv = iff! {is_read || id.starts_with('_'), id, prefix_underscore(&id)};
                    let start_s = unp(&self.ex(start)).to_owned();
                    let end_raw = unp(&self.ex(end)).to_owned();
                    let end_s = if end_raw.trim_start().starts_with('{') {
                        f! {"({end_raw})"}
                    } else {
                        end_raw
                    };
                    wi! {self, "for {fv} in {start_s}{}{end_s} {{", iff! {*inclusive, "..=", ".."}};
                    let prev_oa = mem::take(&mut self.u.overwritten_after);
                    let prev_loop_oa = self.u.loop_after_oa.take();
                    let prev_loop_cont_oa = self.u.loop_continue_oa.take();
                    if !self.u.assign_candidates.is_empty() {
                        let mut after_loop_oa = next_overwritten_after(
                            self.mir,
                            &self.u.assign_candidates,
                            &prev_oa,
                            rest,
                            tail_expr,
                            None,
                            None,
                            prev_loop_oa.as_ref(),
                            matches!(self.u.cb_return, None | Some(CallbackReturn::Closure)),
                            &self.u.cb_inner_locals,
                            &self.u.cb_return_oa,
                        );
                        after_loop_oa.remove(var.as_str());
                        let mut body_oa = HashSet::new();
                        for cand in &after_loop_oa {
                            if !scan_local_use_full(Some(self.mir), cand, body, None).0 {
                                body_oa.insert(cand.clone());
                            }
                        }
                        self.u.loop_continue_oa = Some(body_oa.clone());
                        self.u.overwritten_after = body_oa;
                        self.u.loop_after_oa = Some(after_loop_oa);
                    }
                    self.ind += 1;
                    if static_trip_count.is_none()
                        && let Some(fuel_v) = self.u.fuel_var.clone()
                    {
                        let pfx = iff! {self.u.fuel_is_ref, "*", ""};
                        wi! {self, "if {pfx}{fuel_v} == 0 {{ bevy::log::error!(\"Kratu loop fuel exhausted\"); break; }}"};
                        wi! {self, "{pfx}{fuel_v} -= 1;"};
                        self.u.allow_unused_assignments = true;
                    }
                    self.stmts(body, false);
                    self.ind -= 1; wi! {self, "}}"};
                    self.u.loop_continue_oa = prev_loop_cont_oa;
                    self.u.loop_after_oa = prev_loop_oa;
                    self.u.overwritten_after = prev_oa;
                },
                MirStmt::DebugGizmo { .. } => {}
            }
        }};
        self.u.loop_continue_oa = saved_loop_cont_oa;
        self.u.loop_after_oa = saved_loop_oa;
        self.u.overwritten_after = saved_oa;
    }

    /// Emits a `spawn_batch` item while snapshotting any captured non-`Copy` resources, query
    /// columns, or system-param reads into `'static` `Copy`/`Clone` bindings beforehand.
    fn emit_spawn_batch_item(&mut self, item: &MirSpawn, base_ind: usize) -> (Vec<String>, String) {
        let mut cap = SpawnCaptures::default();
        collect_spawn_captures(item, &|q, t| self.col(q, t, 1), &mut cap);
        let mut pre = Vec::new();
        let mut prev_sb_exprs = HashMap::new();
        let mut added_res = Vec::new();
        let mut added_cols = Vec::new();

        for &ri in &cap.res {
            if !self.u.copied_res.contains(&ri) {
                *self.u.res.entry(ri).or_default() |= 1;
                let vn = self
                    .u
                    .res_vars
                    .get(&ri)
                    .map_or("res", String::as_str)
                    .to_owned();
                let is_clone_only = self.qs.is_empty() && false;
                let _ = is_clone_only;
                push! {pre, "let {vn} = *{vn};"};
                self.u.copied_res.insert(ri);
                added_res.push(ri);
            }
        }
        for &(qi, ti) in &cap.cols {
            self.u.col_reads.insert((qi, ti));
            if !self.u.copied_cols.contains(&(qi, ti)) {
                let vn = self.col_var(qi, ti).to_owned();
                let is_opt = self.qs.iter().find(|q| q.query_idx == qi).is_some_and(|q| {
                    q.terms.iter().any(|t| {
                        t.term_idx == Some(ti)
                            && matches!(
                                t.access,
                                MirQueryAccess::OptRead | MirQueryAccess::OptWrite
                            )
                    })
                });
                let clone_only = self.is_clone_only_col(qi, ti);
                if is_opt && !self.col(qi, ti, 1) {
                    push! {pre, "let {vn} = {vn}.as_deref().{}();", iff! {clone_only, "cloned", "copied"}};
                } else if is_opt && self.col(qi, ti, 1) {
                    let stars = "*"
                        .repeat(self.u.hoist_stars.get(&(qi, ti)).copied().unwrap_or(1) as usize);
                    if clone_only {
                        if stars.len() > 1 {
                            push! {pre, "let {vn} = ({stars}{vn}).clone();"};
                        } else {
                            push! {pre, "let {vn} = {vn}.clone();"};
                        }
                    } else {
                        push! {pre, "let {vn} = {stars}{vn};"};
                    }
                } else if clone_only {
                    push! {pre, "let {vn} = {vn}.clone();"};
                } else {
                    push! {pre, "let {vn} = *{vn};"};
                }
                self.u.copied_cols.insert((qi, ti));
                added_cols.push((qi, ti));
            }
        }
        for name in &cap.locals {
            let vn = self
                .u
                .local_names
                .get(name)
                .cloned()
                .unwrap_or_else(|| ident(name));
            push! {pre, "let {vn} = {vn}.clone();"};
        }
        for (key, e) in cap.exprs {
            // Evaluate FrameTime/InputMethod/InState/EventPayload/EventTarget before the `move` closure.
            let val_s = unp(&self.ex(e)).to_owned();
            let lv = self.u.scope.alloc("sb_cap");
            push! {pre, "let {lv} = {val_s};"};
            prev_sb_exprs.insert(key, lv);
        }
        let saved_sb = mem::replace(&mut self.u.sb_exprs, prev_sb_exprs);
        let sp = self.spawn(item, base_ind);
        self.u.sb_exprs = saved_sb;
        for ri in added_res {
            self.u.copied_res.remove(&ri);
        }
        for k in added_cols {
            self.u.copied_cols.remove(&k);
        }
        (pre, sp)
    }

    /// Formats `.observe(h1).observe(h2)` chaining for a spawn's attached template observers.
    fn obs_chain(&self, observers: &[u32]) -> String {
        let mut s = String::new();
        for &idx in observers {
            let hn = self
                .obs_names
                .get(idx as usize)
                .map_or("missing_obs", String::as_str);
            s.push_str(&f! {".observe({hn})"});
        }
        s
    }

    /// Recursively emits imperative `commands.spawn(...)[.observe(...)][.id()]` statements for a
    /// `MirSpawn` hierarchy where descendant nodes carry entity-scoped observers.
    fn emit_spawn_with_observers(
        &mut self,
        sp: &MirSpawn,
        parent_var: Option<&str>,
        next_eid: &mut usize,
    ) {
        let cm = self.cmd();
        let mut xs: Vec<_> = sp.comps.iter().map(|x| self.comp(x)).collect();
        if let Some(pv) = parent_var {
            xs.push(f! {"ChildOf({pv})"});
        }
        let bundle = tup(xs);
        let obs_chain = self.obs_chain(&sp.observers);
        let sp_call = iff! {bundle == "()", "spawn_empty()".into(), f! {"spawn({bundle})"}};
        if sp.children.is_empty() {
            wi! {self, "{cm}{sp_call}{obs_chain};"};
        } else {
            let eid = f! {"__ent_{}", *next_eid};
            *next_eid += 1;
            wi! {self, "let {eid} = {cm}{sp_call}{obs_chain}.id();"};
            for ch in &sp.children {
                self.emit_spawn_with_observers(ch, Some(&eid), next_eid);
            }
        }
    }

    /// Emits a tuple of component initializers (+ `children![...]`), wrapping across lines when rich.
    fn spawn(&mut self, sp: &MirSpawn, base_ind: usize) -> String {
        let mut xs: Vec<_> = sp.comps.iter().map(|x| self.comp(x)).collect();
        let has_ch = !sp.children.is_empty();
        if xs.len() + usize::from(has_ch) >= 3 || (has_ch && !xs.is_empty()) {
            let p = "    ".repeat(base_ind);
            let cp = "    ".repeat(base_ind + 1);
            if has_ch {
                let mut ch_lines = Vec::new();
                for ch in &sp.children {
                    ch_lines.push(self.spawn(ch, base_ind + 2));
                }
                let ch_blk =
                    f! {"children![\n{cp}    {},\n{cp}]", ch_lines.join(&f! {",\n{cp}    "})};
                xs.push(ch_blk);
            }
            return f! {"(\n{cp}{},\n{p})", xs.join(&f! {",\n{cp}"})};
        }
        on! {has_ch, push! {xs, "children![{}]", j! {sp.children.iter(), |x| self.spawn(x, base_ind + 1)}}};
        tup(xs)
    }

    /// Emits one component constructor (`Name::new`, `DespawnOnExit`, relation, enum/tag, or struct literal).
    fn comp(&mut self, sc: &MirSpawnComp) -> String {
        self.note_n(&sc.comp_name);
        on! {sc.comp_name == "EntityName", return f! {"Name::new({})", sc.field_writes.first().map_or_else(|| "\"\"".into(), |(_, e)| match e { MirExpr::Literal(MirConst::Str(s)) => f! {"{s:?}"}, _ => f! {"{}.as_str().to_owned()", atom(&self.ex(e))} })}};
        if sc.comp_name == "DespawnOnExit" {
            let fs = find_fields(self.mir, "DespawnOnExit");
            let off = |k: &str, fb: u32| fs.iter().find(|f| f.name == k).map_or(fb, |f| f.offset);
            let (so, vo, mut st, mut var) = (off("state", 0), off("variant", 4), "", 0);
            each! {&sc.field_writes, (o, e) => { on! {*o == so, on! {let MirExpr::StateHandle(s) = e, st = s.as_str()}}; on! {*o == vo, on! {let MirExpr::Literal(MirConst::U32(v)) = e, var = *v}}; }};
            return f! {"bevy::state::state_scoped::DespawnOnExit({}::{})", ident(st), state_var(self.mir, st, var)};
        }
        if sc.comp_name == "ChildOf" || self.mir.relations.iter().any(|r| r == &sc.comp_name) {
            let tgt = sc.field_writes.first().map_or_else(
                || "Entity::PLACEHOLDER".into(),
                |(_, e)| unp(&self.ex(e)).to_owned(),
            );
            return f! {"{}({tgt})", ident(&sc.comp_name)};
        }
        on! {let Some(mc) = self.mir.components.iter().find(|x| x.name == sc.comp_name), {
            on! {mc.tagged_variants.is_some(), return match sc.field_writes.first() { Some((_, e @ MirExpr::TaggedEnumLit { .. })) => self.ex(e), _ => f! {"{}::default()", ident(&sc.comp_name)} }};
            on! {mc.enum_variants.is_some(), return match sc.field_writes.first() { Some((_, MirExpr::Literal(MirConst::EnumVariant { enum_name, discriminant, ty }))) => enum_lit(enum_name, *discriminant, ty), _ => f! {"{}::default()", ident(&sc.comp_name)} }};
            on! {mc.size == 0, return ident(&sc.comp_name)};
        }};
        let db = iff! {sc.is_extern, &[][..], &sc.default_bytes[..]};
        self.st_lit(
            &sc.comp_name,
            find_fields(self.mir, &sc.comp_name),
            &sc.field_writes,
            db,
            None,
        )
    }

    /// Emits a struct literal, decoding omitted fields from `db` (`default_bytes`) or `..default()`.
    fn st_lit(
        &mut self,
        n: &str,
        fs: &[MirField],
        ws: &[(u32, MirExpr)],
        db: &[u8],
        ext: Option<String>,
    ) -> String {
        if n == "AppExit" {
            let code = ws
                .iter()
                .rfind(|(o, _)| *o == 0)
                .map_or_else(|| "0_u8".into(), |(_, e)| unp(&self.ex(e)).to_owned());
            return f! {"bevy::app::AppExit::from_code({code})"};
        }
        if n == "ChildOf" || self.mir.relations.iter().any(|r| r == n) {
            let tgt = ws.first().map_or_else(
                || "Entity::PLACEHOLDER".into(),
                |(_, e)| unp(&self.ex(e)).to_owned(),
            );
            return f! {"{}({tgt})", ident(n)};
        }
        if is_tuple_newtype_host(n) {
            return ws.iter().rfind(|(o, _)| *o == 0).map_or_else(
                || f! {"{}::default()", ident(n)},
                |(_, e)| f! {"{}({})", ident(n), unp(&self.ex(e))},
            );
        }
        on! {ws.is_empty() && ext.is_none() && db.is_empty(), return f! {"{}::default()", ident(n)}};
        let is_host =
            self.is_sync_comp(n) || self.mir.host_imports.iter().any(|h| h.canonical_name == n);
        let non_pad_sz: u32 = fs
            .iter()
            .filter(|f| !f.is_padding)
            .map(|f| f.ty.size())
            .sum();
        let (mut ps, mut nd) = (
            Vec::new(),
            (db.is_empty() && is_host)
                || (is_host && !db.is_empty() && (non_pad_sz as usize) < db.len()),
        );
        on! {let Some(v) = ext, push! {ps, "{}: {v}", ev_target_field(self.mir, n)}};
        each! {fs, f => on! {!f.is_padding, {
            if let Some((_, expr)) = ws.iter().rfind(|(o, _)| *o == f.offset) {
                let v = match (&f.ty, expr) {
                    (MirType::InlineStr(cap), MirExpr::Literal(MirConst::Str(s))) => {
                        self.istr = true;
                        iff! {s.is_empty(), f! {"InlineStr::<{cap}>::new()"}, f! {"InlineStr::<{cap}>::from_str_trunc({s:?})"}}
                    }
                    _ => self.ex_typed_for(expr, Some(&f.ty)),
                };
                push! {ps, "{}: {}", ident(&f.name), iff! {sync_vec_array(n, &f.name).is_some(), f! {"{}.to_array()", atom(&v)}, iff! {(n == "ShaderUniforms" || n == "UiShaderParams") && f.name == "params", f! {"{}.map(|v| v.to_array())", atom(&v)}, unp(&v).into()}}};
            } else if db.len() >= (f.offset + f.ty.size()) as usize {
                self.note_ty(&f.ty);
                push! {ps, "{}: {}", ident(&f.name), dec_def(self.mir, &f.ty, db, f.offset as usize)};
            } else {
                nd = true;
            }
        }}};
        if ps.is_empty() {
            f! {"{}::default()", ident(n)}
        } else {
            f! {"{} {{ {}{} }}", ident(n), ps.join(", "), iff! {nd, ", ..default()", ""}}
        }
    }

    /// Emits an event value for `commands.trigger(...)`, populating its target entity field for `EntityEvent`s.
    fn trig(&mut self, ev: &str, pl: &MirExpr, tgt: Option<&MirExpr>) -> String {
        let t = tgt.map(|x| unp(&self.ex(x)).to_owned());
        let tf = ev_target_field(self.mir, ev);
        cases! { pl;
            MirExpr::ConstructStruct { ty: MirType::Struct { fields, .. }, default_bytes: db, field_writes: fw } => self.st_lit(ev, iff! {fields.is_empty(), find_fields(self.mir, ev), fields}, fw, db, t),
            MirExpr::Literal(MirConst::Unit) => t.map_or_else(|| f! {"{}::default()", ident(ev)}, |v| f! {"{} {{ {tf}: {v} }}", ident(ev)}),
            other => { let e = unp(&self.ex(other)).to_owned(); t.map_or(e.clone(), |v| f! {"{{ let mut ev = {e}; ev.{tf} = {v}; ev }}"}) }
        }
    }

    /// Emits `expr` with untyped `f32` literals stripped of `_f32` where Rust's target type is known.
    fn ex_typed(&mut self, expr: &MirExpr) -> String {
        self.ex_typed_for(expr, None)
    }

    /// Emits `expr` with untyped `f32` literals stripped and destination `InlineStr<N>` widened.
    fn ex_typed_for(&mut self, expr: &MirExpr, expected: Option<&MirType>) -> String {
        match expr {
            MirExpr::Literal(MirConst::F32(v)) => fmt_flt_plain(*v as f64),
            _ => self.ex_for(expr, expected),
        }
    }

    /// Registers a private math parity helper (`div` or `rem`) and returns its Rust function name.
    fn need_math_helper(&mut self, op: &'static str, ty: &MirType) -> String {
        let tn = match ty {
            MirType::I8 => "i8",
            MirType::U8 => "u8",
            MirType::I16 => "i16",
            MirType::U16 => "u16",
            MirType::I32 => "i32",
            MirType::U32 => "u32",
            MirType::I64 => "i64",
            MirType::U64 => "u64",
            MirType::Usize => "usize",
            MirType::F32 => "f32",
            MirType::F64 => "f64",
            _ => "i32",
        };
        self.helpers_needed.insert((op, tn));
        f! {"kratu_{op}_{tn}"}
    }

    /// Lowers a `MirExpr`, dereferencing borrowed query/resource handles when `deref == true`.
    fn ex_m(&mut self, expr: &MirExpr, deref: bool, expected: Option<&MirType>) -> String {
        let eptr = expr as *const MirExpr as usize;
        if let Some(sub) = self.u.sb_exprs.get(&eptr) {
            return sub.clone();
        }
        cases! { expr;
            MirExpr::Literal(k) => {
                on! {matches!(k, MirConst::Str(_)), self.istr = true};
                let exp_cap = match expected { Some(MirType::InlineStr(c)) => Some(*c), _ => None };
                emit_const(k, exp_cap)
            },
            MirExpr::Local { name, ty } => {
                self.u.hf_reads.insert(name.clone());
                let vn = self
                    .u
                    .local_names
                    .get(name)
                    .cloned()
                    .unwrap_or_else(|| ident(name));
                if deref && is_clone_only_ty(ty) {
                    f! {"{vn}.clone()"}
                } else {
                    vn
                }
            },
            MirExpr::StateHandle(_) => "0_u32".into(),
            MirExpr::TaggedEnumLit { ty, variant, default_bytes, field_writes, .. } => {
                self.note_ty(ty);
                let en = match ty {
                    MirType::TaggedEnum { name, .. } | MirType::Struct { name, .. } => ident(name),
                    _ => "Default".into(),
                };
                let vn = ident(variant);
                let v_fields: &[MirField] = match ty {
                    MirType::TaggedEnum { variants, .. } => variants
                        .iter()
                        .find(|v| v.name == *variant)
                        .map_or(&[], |v| v.fields.as_slice()),
                    MirType::Struct { name, .. } => self
                        .mir
                        .components
                        .iter()
                        .find(|c| c.name == *name)
                        .and_then(|c| c.tagged_variants.as_deref())
                        .and_then(|vs| vs.iter().find(|v| v.name == *variant))
                        .map_or(&[], |v| v.fields.as_slice()),
                    _ => &[],
                };
                let real_fields: Vec<&MirField> =
                    v_fields.iter().filter(|f| !f.is_padding).collect();
                if real_fields.is_empty() {
                    f! {"{en}::{vn}"}
                } else {
                    let mut ps = Vec::new();
                    for f in &real_fields {
                        self.note_ty(&f.ty);
                        let val = if let Some((_, expr)) =
                            field_writes.iter().rfind(|(o, _)| *o == f.offset)
                        {
                            match (&f.ty, expr) {
                                (MirType::InlineStr(cap), MirExpr::Literal(MirConst::Str(s))) => {
                                    self.istr = true;
                                    iff! {s.is_empty(), f! {"InlineStr::<{cap}>::new()"}, f! {"InlineStr::<{cap}>::from_str_trunc({s:?})"}}
                                }
                                _ => unp(&self.ex_typed_for(expr, Some(&f.ty))).to_owned(),
                            }
                        } else {
                            dec_def(self.mir, &f.ty, default_bytes, f.offset as usize)
                        };
                        push! {ps, "{}: {val}", ident(&f.name)};
                    }
                    f! {"{en}::{vn} {{ {} }}", ps.join(", ")}
                }
            },
            MirExpr::FrameTimeWrappedSecs { res_idx, period } => {
                *self.u.res.entry(*res_idx).or_default() |= 4;
                let tv = self.time_var(*res_idx, 0);
                let ps = unp(&self.ex_typed(period)).to_owned();
                f! {"{{ let __p = ({ps}) as f64; if __p > 0.0 && __p.is_finite() {{ ({tv}.elapsed_secs_f64().rem_euclid(__p)) as f32 }} else {{ 0.0_f32 }} }}"}
            },
            MirExpr::QueryEntity(qi) => { self.u.ent_q.insert(*qi); self.ent_var(*qi).to_owned() },
            MirExpr::QueryColRead { query_idx: q, term_idx: t, is_opt: o, .. } => {
                let p = iff! {deref && !self.u.copied_cols.contains(&(*q, *t)), "*", ""};
                if let Some(qc) = self.qs.iter().find(|x| x.query_idx == *q && x.is_message) {
                    self.u.msg_used.insert(*q);
                    let mv = self.u.q_binds.get(&qc.query_idx).map_or("msg", |b| b.msg_var.as_str());
                    f! {"{p}{mv}"}
                } else {
                    self.u.col_reads.insert((*q, *t));
                    let vn = self.col_var(*q, *t);
                    if self.u.copied_cols.contains(&(*q, *t)) {
                        if *o && self.col(*q, *t, 1) && deref {
                            let val_expr = self.hoisted_col_val_expr(*q, *t);
                            let want_inner = expected.is_some_and(|e| !matches!(e, MirType::Option(_)));
                            iff! {want_inner, val_expr, f! {"Some({val_expr})"}}
                        } else if deref && self.is_clone_only_col(*q, *t) {
                            f! {"{vn}.clone()"}
                        } else {
                            vn.to_owned()
                        }
                    } else if *o && self.col(*q, *t, 1) {
                        if deref {
                            let val_expr = self.hoisted_col_val_expr(*q, *t);
                            let want_inner = expected.is_some_and(|e| !matches!(e, MirType::Option(_)));
                            iff! {want_inner, val_expr, f! {"Some({val_expr})"}}
                        } else {
                            vn.to_owned()
                        }
                    } else if *o && deref {
                        let clone_only = self.is_clone_only_col(*q, *t);
                        f! {"{vn}.as_deref().{}()", iff! {clone_only, "cloned", "copied"}}
                    } else {
                        iff! {
                            *o || !deref,
                            vn.to_owned(),
                            iff! {self.is_clone_only_col(*q, *t), f! {"{vn}.clone()"}, f! {"*{vn}"}}
                        }
                    }
                }
            },
            MirExpr::QueryOptIsSome { query_idx: q, term_idx: t, .. } => {
                if self.col(*q, *t, 1) {
                    "true".into()
                } else {
                    self.u.col_reads.insert((*q, *t));
                    f! {"{}.is_some()", self.col_var(*q, *t)}
                }
            },
            MirExpr::ResRead { res_idx: i, .. } => {
                *self.u.res.entry(*i).or_default() |= 1;
                let vn = self.u.res_vars.get(i).map_or("res", String::as_str);
                f! {"{}{vn}", iff! {deref && !self.u.copied_res.contains(i), "*", ""}}
            },
            MirExpr::EventPayload(_) => self.ev(deref),
            MirExpr::EventTarget => f! {"{}.event_target()", self.ev(false)},
            MirExpr::InState { state, variant } => {
                let sv = self.set_var(1, state);
                let st = ident(state);
                let vr = state_var(self.mir, state, *variant);
                if self.is_substate(state) {
                    f! {"{sv}.as_deref().is_some_and(|s| *s.get() == {st}::{vr})"}
                } else {
                    f! {"*{sv}.get() == {st}::{vr}"}
                }
            },
            MirExpr::Field { base, offset, .. } => self.f_read(base, *offset),
            MirExpr::Index { base, index, len, elem_ty, .. } => {
                if *len == 0 {
                    let _ = self.ex(index);
                    return dec_def(self.mir, elem_ty, &[], 0);
                }
                let idx = self.arr_idx(index, *len);
                if let MirExpr::Field { base: ub, offset, .. } = &**base
                    && let MirType::Struct { name, fields, .. } = ub.ty()
                    && is_shader_params_struct(&name)
                    && field_at(self.mir, &name, &fields, *offset).is_some_and(|f| f.name == "params")
                {
                    f! {"Vec4::from_array({}.params[{idx}])", self.ex_m(ub, false, None)}
                } else {
                    let idx_expr = f! {"{}[{idx}]", self.ex_m(base, false, None)};
                    if deref && is_clone_only_ty(elem_ty) {
                        f! {"{idx_expr}.clone()"}
                    } else {
                        idx_expr
                    }
                }
            },
            MirExpr::Swizzle { base, indices, .. } => {
                let (ls, b) = (['x', 'y', 'z', 'w'], self.ex(base));
                if indices.len() == 1 {
                    f! {"{}.{}", atom(&b), ls[indices[0] as usize & 3]}
                } else if is_simple_place(base) {
                    let ba = atom(&b);
                    f! {"{}::new({})", ["Vec2", "Vec3", "Vec4"][(indices.len() - 2).min(2)], j! {indices.iter(), |&i| f! {"{ba}.{}", ls[i as usize & 3]}}}
                } else {
                    f! {"{{ let v = {}; {}::new({}) }}", unp(&b), ["Vec2", "Vec3", "Vec4"][(indices.len() - 2).min(2)], j! {indices.iter(), |&i| f! {"v.{}", ls[i as usize & 3]}}}
                }
            },
            MirExpr::Unary { op, expr, .. } => {
                let ex = atom(&self.ex(expr));
                match op {
                    UnaryOp::Neg if expr.ty().is_int() => f! {"{ex}.wrapping_neg()"},
                    UnaryOp::Neg => f! {"-{ex}"},
                    _ => f! {"!{ex}"},
                }
            },
            MirExpr::Binary { op, lhs, rhs, ty } => {
                if *op == BinOp::And {
                    let mut parts = Vec::new();
                    collect_and_conjuncts(expr, &mut parts);
                    let needs_hoist = parts.iter().enumerate().any(|(i, part)| {
                        matches!(
                            part,
                            MirExpr::QueryOptIsSome { query_idx: q, term_idx: ti, .. }
                            if !self.col(*q, *ti, 1)
                                && parts[i + 1..].iter().any(|later| expr_reads_col(later, *q, *ti))
                        )
                    });
                    if needs_hoist {
                        return self.emit_and_let_chain_bool(&parts);
                    }
                }
                if matches!(op, BinOp::Eq | BinOp::Ne) && matches!(lhs.ty(), MirType::InlineStr(_)) {
                    let sym = iff! {*op == BinOp::Eq, "==", "!="};
                    let l = match &**lhs { MirExpr::Literal(MirConst::Str(s)) => f! {"{s:?}"}, _ => f! {"{}.as_str()", atom(&self.ex_m(lhs, false, None))} };
                    let r = match &**rhs { MirExpr::Literal(MirConst::Str(s)) => f! {"{s:?}"}, _ => f! {"{}.as_str()", atom(&self.ex_m(rhs, false, None))} };
                    return f! {"{l} {sym} {r}"};
                }
                if matches!(op, BinOp::Eq | BinOp::Ne) {
                    let sym = iff! {*op == BinOp::Eq, "==", "!="};
                    let lt = matches!(&**lhs, MirExpr::QueryColRead { is_opt: true, .. });
                    let rt = matches!(&**rhs, MirExpr::QueryColRead { is_opt: true, .. });
                    if lt && !rt {
                        let rty = rhs.ty();
                        let ls = self.emit_bin_operand_for(lhs, *op, bin_prec(*op), false, Some(&rty));
                        let rs = self.emit_bin_operand(rhs, *op, bin_prec(*op), true);
                        return f! {"{ls} {sym} {rs}"};
                    }
                    if rt && !lt {
                        let lty = lhs.ty();
                        let ls = self.emit_bin_operand(lhs, *op, bin_prec(*op), false);
                        let rs = self.emit_bin_operand_for(rhs, *op, bin_prec(*op), true, Some(&lty));
                        return f! {"{ls} {sym} {rs}"};
                    }
                }
                if matches!(op, BinOp::Div | BinOp::Rem) && (ty.is_int() || (*op == BinOp::Rem && ty.is_float())) && !is_safe_const_divisor(rhs, ty) {
                    let hfn = self.need_math_helper(iff! {*op == BinOp::Div, "div", "rem"}, ty);
                    return f! {"{hfn}({}, {})", unp(&self.ex(lhs)), unp(&self.ex(rhs))};
                }
                if matches!(op, BinOp::Shl | BinOp::Shr) {
                    let m = iff! {*op == BinOp::Shl, "wrapping_shl", "wrapping_shr"};
                    let ls = atom(&self.ex(lhs));
                    let rs = unp(&self.ex(rhs)).to_owned();
                    let sh = shift_amt_expr(rhs, &rs);
                    return f! {"{ls}.{m}({sh})"};
                }
                let sym = BOPS.split(' ').nth(*op as usize).unwrap_or("+");
                let prec = bin_prec(*op);
                let ls = self.emit_bin_operand(lhs, *op, prec, false);
                let rs = self.emit_bin_operand(rhs, *op, prec, true);
                f! {"{ls} {sym} {rs}"}
            },
            MirExpr::Cast { expr, from, to } => {
                if from == to {
                    self.ex(expr)
                } else if *to == MirType::Bool {
                    let zero = iff! {from.is_float(), "0.0", "0"};
                    f! {"({} != {zero})", atom(&self.ex(expr))}
                } else {
                    f! {"{} as {}", atom(&self.ex(expr)), rust_ty(to)}
                }
            },
            MirExpr::ConstructVec { ty, elems } => {
                let all_zero = elems.iter().all(|e| matches!(e, MirExpr::Literal(MirConst::F32(v)) if *v == 0.0));
                if all_zero && matches!(ty, MirType::Vec2 | MirType::Vec3 | MirType::Vec4) {
                    f! {"{}::ZERO", rust_ty(ty)}
                } else {
                    let args = j! {elems.iter(), |e| unp(&self.ex_typed(e)).to_owned()};
                    iff! {*ty == MirType::Quat, f! {"Quat::from_xyzw({args})"}, f! {"{}::new({args})", rust_ty(ty)}}
                }
            },
            MirExpr::ConstructMat { elems } => f! {"Mat4::from_cols_array(&[{}])", j! {elems.iter(), |e| unp(&self.ex_typed(e)).to_owned()}},
            MirExpr::ConstructArray { elem_ty, elems, repeat } => match repeat {
                Some(n) => f! {"[{}; {n}]", elems.first().map_or_else(|| "Default::default()".into(), |e| unp(&self.ex_typed_for(e, Some(elem_ty))).to_owned())},
                None => f! {"[{}]", j! {elems.iter(), |e| unp(&self.ex_typed_for(e, Some(elem_ty))).to_owned()}},
            },
            MirExpr::ConstructStruct { ty, default_bytes, field_writes } => {
                self.note_ty(ty);
                match ty {
                    MirType::Struct { name, fields, .. } => self.st_lit(name, iff! {fields.is_empty(), find_fields(self.mir, name), fields}, field_writes, default_bytes, None),
                    MirType::TaggedEnum { .. } => dec_def(self.mir, ty, default_bytes, 0),
                    _ => "()".into(),
                }
            },
            MirExpr::ConstructTuple { elems, .. } => {
                let exp_ts = match expected {
                    Some(MirType::Tuple(ts)) => Some(ts.as_slice()),
                    _ => None,
                };
                match elems.as_slice() {
                    [] => "()".into(),
                    [e] => f! {"({},)", unp(&self.ex_typed_for(e, exp_ts.and_then(|ts| ts.first())))},
                    _ => f! {"({})", elems.iter().enumerate().map(|(i, e)| unp(&self.ex_typed_for(e, exp_ts.and_then(|ts| ts.get(i)))).to_owned()).collect::<Vec<_>>().join(", ")},
                }
            },
            MirExpr::OptionSome { expr, inner_ty } => f! {"Some({})", unp(&self.ex_for(expr, Some(inner_ty)))},
            MirExpr::OptionNone { inner_ty } => f! {"None::<{}>", rust_ty(inner_ty)},
            MirExpr::OptionMethod { kind, expr, default, inner_ty } => match &**expr {
                MirExpr::QueryColRead { query_idx: q, term_idx: t, is_opt: true, .. } if self.col(*q, *t, 1) => cases! { kind;
                    OptionMethodKind::IsSome => "true".into(),
                    OptionMethodKind::IsNone => "false".into(),
                    OptionMethodKind::UnwrapOr => {
                        self.u.col_reads.insert((*q, *t));
                        self.hoisted_col_val_expr(*q, *t)
                    },
                },
                MirExpr::QueryColRead { query_idx: q, term_idx: t, is_opt: true, .. } => {
                    self.u.col_reads.insert((*q, *t));
                    let vn = self.col_var(*q, *t).to_owned();
                    let clone_only = self.is_clone_only_col(*q, *t);
                    if self.u.copied_cols.contains(&(*q, *t)) {
                        cases! { kind;
                            OptionMethodKind::IsSome => f! {"{vn}.is_some()"},
                            OptionMethodKind::IsNone => f! {"{vn}.is_none()"},
                            OptionMethodKind::UnwrapOr => f! {"{vn}{}.unwrap_or({})", iff! {clone_only, ".clone()", ""}, default.as_deref().map_or_else(|| "Default::default()".into(), |e| unp(&self.ex_typed_for(e, Some(inner_ty))).to_owned())},
                        }
                    } else {
                        cases! { kind;
                            OptionMethodKind::IsSome => f! {"{vn}.is_some()"},
                            OptionMethodKind::IsNone => f! {"{vn}.is_none()"},
                            OptionMethodKind::UnwrapOr => f! {"{vn}.as_deref().{}().unwrap_or({})", iff! {clone_only, "cloned", "copied"}, default.as_deref().map_or_else(|| "Default::default()".into(), |e| unp(&self.ex_typed_for(e, Some(inner_ty))).to_owned())},
                        }
                    }
                },
                _ => {
                    cases! { kind;
                        OptionMethodKind::IsSome => f! {"{}.is_some()", atom(&self.ex_m(expr, false, None))},
                        OptionMethodKind::IsNone => f! {"{}.is_none()", atom(&self.ex_m(expr, false, None))},
                        OptionMethodKind::UnwrapOr => f! {"{}.unwrap_or({})", atom(&self.ex(expr)), default.as_deref().map_or_else(|| "Default::default()".into(), |e| unp(&self.ex_typed_for(e, Some(inner_ty))).to_owned())},
                    }
                },
            },
            MirExpr::InlineStrMethod { kind, expr, .. } => f! {"{}.{}", atom(&self.ex_m(expr, false, None)), iff! {matches!(kind, InlineStrMethodKind::Len), "len", "as_str().is_empty()"}},
            MirExpr::MathIntrinsic { kind, args, ty } => self.e_intr(*kind, args, ty),
            MirExpr::ExternFnCall { path, args, param_modes, params, ret, .. } => {
                if let Some(ek) = ease_fn_key(path) && let [arg] = args.as_slice() {
                    self.ease_helpers_needed.insert(ek);
                    f! {"kratu_ease_{ek}({})", unp(&self.ex_typed(arg))}
                } else if path == "math::quat_from_euler" && let [arg] = args.as_slice() {
                    let a = self.ex(arg);
                    if is_simple_place(arg) {
                        let aa = atom(&a);
                        f! {"Quat::from_euler(EulerRot::XYZ, {aa}.x, {aa}.y, {aa}.z)"}
                    } else {
                        f! {"{{ let v = {}; Quat::from_euler(EulerRot::XYZ, v.x, v.y, v.z) }}", unp(&a)}
                    }
                } else {
                    let call_path = if let Some((ip, pp)) = self.lookup_host_paths(path) {
                        self.record_import_paths(ip, pp);
                        ip.rsplit("::").next().unwrap_or(path.as_str()).to_owned()
                    } else {
                        path.clone()
                    };
                    let mut rendered_args = Vec::with_capacity(args.len());
                    let mut writebacks: Vec<(String, &'static str, String)> = Vec::new();
                    for (idx, a) in args.iter().enumerate() {
                        let mode = param_modes.get(idx).copied().unwrap_or(ExternParamMode::Value);
                        let s = match mode {
                            ExternParamMode::Ref => match a {
                                MirExpr::ResRead { .. } => f! {"&*{}", self.ex_m(a, false, None)},
                                MirExpr::Local {
                                    ty: MirType::OpaqueResource(_),
                                    ..
                                } => unp(&self.ex(a)).to_owned(),
                                MirExpr::QueryColRead { query_idx, term_idx, is_opt: false, .. }
                                    if !self.u.copied_cols.contains(&(*query_idx, *term_idx)) =>
                                {
                                    f! {"&*{}", self.ex_m(a, false, None)}
                                }
                                _ => f! {"&{}", atom(&self.ex(a))},
                            },
                            ExternParamMode::RefMut => {
                                let mut root = a;
                                loop {
                                    match root {
                                        MirExpr::Field { base, .. }
                                        | MirExpr::Index { base, .. } => root = base,
                                        MirExpr::Swizzle { base, indices, .. }
                                            if indices.len() == 1 =>
                                        {
                                            root = base;
                                        }
                                        _ => break,
                                    }
                                }
                                match root {
                                    MirExpr::ResRead { res_idx, .. } => {
                                        *self.u.res.entry(*res_idx).or_default() |= 3;
                                    }
                                    MirExpr::QueryColRead {
                                        query_idx,
                                        term_idx,
                                        is_opt,
                                        ..
                                    } => {
                                        self.set_col(*query_idx, *term_idx, iff! {*is_opt, 2, 4});
                                    }
                                    _ => {}
                                }
                                match a {
                                    MirExpr::Swizzle { base, indices, .. }
                                        if indices.len() == 1 =>
                                    {
                                        if let Some((raw_place, _)) = self.sync_array_place(base) {
                                            f! {"&mut {raw_place}[{}]", indices[0] as usize & 3}
                                        } else {
                                            f! {"&mut {}", atom(&self.ex_m(a, false, None))}
                                        }
                                    }
                                    MirExpr::ResRead { .. } => {
                                        f! {"&mut *{}", self.ex_m(a, false, None)}
                                    }
                                    MirExpr::QueryColRead {
                                        query_idx,
                                        term_idx,
                                        is_opt: false,
                                        ..
                                    } if !self.u.copied_cols.contains(&(*query_idx, *term_idx)) => {
                                        f! {"&mut *{}", self.ex_m(a, false, None)}
                                    }
                                    _ => {
                                        if let Some((raw_place, vty)) = self.sync_array_place(a) {
                                            let tv = f! {"__v{}", writebacks.len()};
                                            writebacks.push((tv.clone(), vty, raw_place));
                                            f! {"&mut {tv}"}
                                        } else {
                                            f! {"&mut {}", atom(&self.ex_m(a, false, None))}
                                        }
                                    }
                                }
                            },
                            ExternParamMode::Value => unp(&self.ex_typed_for(a, params.get(idx))).to_owned(),
                        };
                        rendered_args.push(s);
                    }
                    let call_expr = f! {"{call_path}({})", rendered_args.join(", ")};
                    if writebacks.is_empty() {
                        call_expr
                    } else {
                        let inits = writebacks
                            .iter()
                            .map(|(tv, vty, raw)| f! {"let mut {tv} = {vty}::from_array({raw});"})
                            .collect::<Vec<_>>()
                            .join(" ");
                        let stores = writebacks
                            .iter()
                            .map(|(tv, _, raw)| f! {"{raw} = {tv}.to_array();"})
                            .collect::<Vec<_>>()
                            .join(" ");
                        if *ret == MirType::Unit {
                            f! {"{{ {inits} {call_expr}; {stores} }}"}
                        } else {
                            f! {"{{ {inits} let __r = {call_expr}; {stores} __r }}"}
                        }
                    }
                }
            },
            MirExpr::HelperFnCall { name, args, .. } => {
                let param_tys: Vec<MirType> = self.mir.helper_fns.iter().find(|h| h.name == *name).map(|h| h.params.iter().map(|(_, t)| t.clone()).collect()).unwrap_or_default();
                let mut rendered: Vec<String> = args
                    .iter()
                    .enumerate()
                    .map(|(idx, a)| unp(&self.ex_for(a, param_tys.get(idx))).to_owned())
                    .collect();
                if self.fuel_helpers.contains(name) {
                    if let Some(fv) = &self.u.fuel_var {
                        rendered.push(iff! {self.u.fuel_is_ref, f! {"&mut *{fv}"}, f! {"&mut {fv}"}});
                    } else {
                        rendered.push(f! {"&mut {}_u32", self.u.fuel_limit});
                    }
                }
                f! {"{}({})", ident(name), rendered.join(", ")}
            },
            MirExpr::InputMethod { res_idx: i, kind, code } => {
                let (bit, vkind) = match kind {
                    InputMethodKind::IsPressed | InputMethodKind::JustPressed => (1, 0),
                    InputMethodKind::MousePressed => (2, 1),
                    InputMethodKind::GamepadLeftStick
                    | InputMethodKind::GamepadRightStick
                    | InputMethodKind::GamepadLeftTrigger
                    | InputMethodKind::GamepadRightTrigger
                    | InputMethodKind::GamepadPressed
                    | InputMethodKind::GamepadJustPressed => (32, 5),
                };
                *self.u.res.entry(*i).or_default() |= bit;
                let vn = self.input_var(*i, vkind);
                cases! { kind;
                    InputMethodKind::IsPressed => f! {"{vn}.pressed({})", kratu_key_bit_to_bevy(*code).unwrap_or("KeyCode::Space")},
                    InputMethodKind::JustPressed => f! {"{vn}.just_pressed({})", kratu_key_bit_to_bevy(*code).unwrap_or("KeyCode::Space")},
                    InputMethodKind::MousePressed => f! {"{vn}.pressed({})", kratu_mouse_button_bit_to_bevy(*code).unwrap_or("MouseButton::Left")},
                    InputMethodKind::GamepadLeftStick => f! {"{vn}.iter().next().map_or(Vec2::ZERO, |g| g.left_stick())"},
                    InputMethodKind::GamepadRightStick => f! {"{vn}.iter().next().map_or(Vec2::ZERO, |g| g.right_stick())"},
                    InputMethodKind::GamepadLeftTrigger => f! {"{vn}.iter().next().and_then(|g| g.get(GamepadButton::LeftTrigger2)).unwrap_or(0.0_f32)"},
                    InputMethodKind::GamepadRightTrigger => f! {"{vn}.iter().next().and_then(|g| g.get(GamepadButton::RightTrigger2)).unwrap_or(0.0_f32)"},
                    InputMethodKind::GamepadPressed => f! {"{vn}.iter().next().is_some_and(|g| g.pressed({}))", kratu_gamepad_button_to_bevy(*code).unwrap_or("GamepadButton::South")},
                    InputMethodKind::GamepadJustPressed => f! {"{vn}.iter().next().is_some_and(|g| g.just_pressed({}))", kratu_gamepad_button_to_bevy(*code).unwrap_or("GamepadButton::South")},
                }
            },
            MirExpr::GlobalTransformMethod { expr, kind } => f! {"{}.{}", atom(&self.ex_m(expr, false, None)), ["translation()", "forward().as_vec3()", "right().as_vec3()", "up().as_vec3()"][*kind as usize]},
            MirExpr::IfExpr { cond, then_body, then_val, else_body, else_val, ty } => self.e_if_for(cond, (then_body, then_val.as_deref()), (else_body, else_val.as_deref()), expected.or(Some(ty))),
            MirExpr::MatchExpr { scrutinee, scrutinee_ty, arms, ty } => {
                let exp = expected.or(Some(ty));
                let head = f! {"match {} {{ ", unp(&self.ex_for(scrutinee, Some(scrutinee_ty)))};
                let prev = self.ind; self.ind = 0;
                let kept = reachable_match_arm_indices(self.mir, scrutinee_ty, arms.iter().map(|a| &a.0));
                let inner = self.sub(|c| each! {kept, idx => {
                    let (pat, body, val) = &arms[idx];
                    let ps = pat_s(c.mir, pat, scrutinee_ty, &|b| scan_local_use_with_mir(Some(c.mir), b, body, val.as_deref()).0);
                    let _ = write!(c.out, "{ps} => {{ ");
                    c.stmts_inner(body, None, val.as_deref());
                    on! {let Some(v) = val, {
                        let vx = unp(&c.ex_for(v, exp)).to_owned();
                        let _ = write!(c.out, "{vx}");
                    }};
                    let _ = write!(c.out, " }}, ");
                }});
                self.ind = prev; f! {"{head}{inner}}}"}
            },
            MirExpr::QueryExpr(q) => self.query(q, true),
        }
    }

    /// Emits a bounded Rust array index expression matching JIT clamping + error logging
    /// (`<0 -> 0`, `>= len -> len - 1`), eliding runtime checks for verified in-bounds constants.
    fn arr_idx(&mut self, index: &MirExpr, len: u32) -> String {
        match index {
            MirExpr::Literal(MirConst::I32(v)) if *v >= 0 && (*v as u32) < len => {
                return v.to_string();
            }
            MirExpr::Literal(MirConst::U32(v)) if *v < len => return v.to_string(),
            MirExpr::Literal(MirConst::I64(v)) if *v >= 0 && (*v as u64) < len as u64 => {
                return v.to_string();
            }
            MirExpr::Literal(MirConst::U64(v)) if *v < len as u64 => return v.to_string(),
            MirExpr::Literal(MirConst::Usize(v)) if *v < len as usize => return v.to_string(),
            _ => {}
        }
        let idx_ty = index.ty();
        let tn = match &idx_ty {
            MirType::I8 => "i8",
            MirType::U8 => "u8",
            MirType::I16 => "i16",
            MirType::U16 => "u16",
            MirType::I32 => "i32",
            MirType::U32 => "u32",
            MirType::I64 => "i64",
            MirType::U64 => "u64",
            MirType::Usize => "usize",
            _ => "usize",
        };
        self.helpers_needed.insert(("idx", tn));
        let ex = unp(&self.ex(index)).to_owned();
        f! {"kratu_idx_{tn}({ex}, {len}_usize)"}
    }

    /// Emits a binary operand, inserting parentheses when operator precedence, `as` before `<`,
    /// or block/query syntax requires it.
    fn emit_bin_operand(
        &mut self,
        expr: &MirExpr,
        parent_op: BinOp,
        parent_prec: u8,
        is_rhs: bool,
    ) -> String {
        self.emit_bin_operand_for(expr, parent_op, parent_prec, is_rhs, None)
    }

    fn emit_bin_operand_for(
        &mut self,
        expr: &MirExpr,
        parent_op: BinOp,
        parent_prec: u8,
        is_rhs: bool,
        expected: Option<&MirType>,
    ) -> String {
        match expr {
            MirExpr::Binary { op, ty, rhs, .. } => {
                let rendered = self.ex_for(expr, expected);
                if (matches!(op, BinOp::Div | BinOp::Rem)
                    && (ty.is_int() || (*op == BinOp::Rem && ty.is_float()))
                    && !is_safe_const_divisor(rhs, ty))
                    || matches!(op, BinOp::Shl | BinOp::Shr)
                {
                    return rendered;
                }
                let child_prec = bin_prec(*op);
                let need_p = child_prec < parent_prec
                    || (is_rhs && child_prec == parent_prec)
                    || rendered.trim_start().starts_with("if ");
                iff! {need_p, f! {"({rendered})"}, rendered}
            }
            MirExpr::Cast { from, to, .. }
                if from != to
                    && matches!(
                        parent_op,
                        BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne
                    ) =>
            {
                f! {"({})", unp(&self.ex_for(expr, expected))}
            }
            MirExpr::Local { .. } if matches!(parent_op, BinOp::Eq | BinOp::Ne) => {
                unp(&self.ex_m(expr, false, expected)).to_owned()
            }
            _ => {
                let rendered = unp(&self.ex_for(expr, expected)).to_owned();
                let trimmed = rendered.trim_start();
                if matches!(
                    expr,
                    MirExpr::IfExpr { .. } | MirExpr::MatchExpr { .. } | MirExpr::QueryExpr(_)
                ) || trimmed.starts_with('{')
                    || trimmed.starts_with("if ")
                {
                    f! {"({trimmed})"}
                } else {
                    rendered
                }
            }
        }
    }

    /// Evaluates a `&&` chain containing `QueryOptIsSome` whose optional column is read in a
    /// subsequent conjunct outside an `if` statement/expression (`if let ... { true } else { false }`).
    fn emit_and_let_chain_bool(&mut self, parts: &[&MirExpr]) -> String {
        let mut cs: Vec<Result<String, (u32, u32)>> = Vec::with_capacity(parts.len());
        let mut undo = Vec::new();
        for (i, &part) in parts.iter().enumerate() {
            if let MirExpr::QueryOptIsSome {
                query_idx: q,
                term_idx: ti,
                ..
            } = part
                && !self.col(*q, *ti, 1)
                && parts[i + 1..]
                    .iter()
                    .any(|later| expr_reads_col(later, *q, *ti))
            {
                let pw = self.col(*q, *ti, 2);
                let prev_read = self.u.col_reads.remove(&(*q, *ti));
                self.u.cols.entry((*q, *ti)).and_modify(|v| *v &= !2);
                self.set_col(*q, *ti, 1);
                let ow = self.is_ow(*q, *ti);
                let stars = iff! {ow && self.u.flags & 4 == 0, 2_u8, 1_u8};
                let prev_stars = self.u.hoist_stars.insert((*q, *ti), stars);
                undo.push((*q, *ti, pw, prev_stars, prev_read));
                self.u.col_reads.insert((*q, *ti));
                cs.push(Err((*q, *ti)));
            } else {
                let s = iff! {matches!(part, MirExpr::QueryOptIsSome { .. }), "true".into(), unp(&self.ex(part)).to_owned()};
                let needs_p = matches!(
                    part,
                    MirExpr::Binary { op: BinOp::Or, .. }
                        | MirExpr::IfExpr { .. }
                        | MirExpr::MatchExpr { .. }
                        | MirExpr::QueryExpr(_)
                ) || s.trim_start().starts_with('{')
                    || s.trim_start().starts_with("if ");
                cs.push(Ok(
                    iff! {parts.len() > 1 && needs_p, f! {"({})", s.trim_start()}, s},
                ));
            }
        }
        let hs: Vec<String> = cs
            .into_iter()
            .map(|item| match item {
                Ok(s) => s,
                Err((q, ti)) => {
                    let vn = self.col_var(q, ti).to_owned();
                    let ow = self.is_ow(q, ti);
                    let rf = if self.u.copied_cols.contains(&(q, ti)) {
                        iff! {self.is_clone_only_col(q, ti), "ref ", ""}
                    } else {
                        iff! {ow && self.u.flags & 4 == 0, iff! {self.col(q, ti, 2), "ref mut ", "ref "}, ""}
                    };
                    f! {"let Some({rf}{vn}) = {vn}"}
                }
            })
            .collect();
        each! {undo.iter().rev(), &(q, ti, pw, prev_stars, prev_read) => {
            self.u.cols.entry((q, ti)).and_modify(|v| *v &= !1);
            on! {pw, self.set_col(q, ti, 2)};
            if prev_read {
                self.u.col_reads.insert((q, ti));
            }
            match prev_stars {
                Some(ps) => { self.u.hoist_stars.insert((q, ti), ps); }
                None => { self.u.hoist_stars.remove(&(q, ti)); }
            }
        }};
        f! {"if {} {{ true }} else {{ false }}", hs.join(" && ")}
    }

    /// Lowers `if` / `else if` chains, hoisting `QueryOptIsSome` guards into `if let Some(...)`
    /// bindings across chained `&&` conditions and restoring prior `ProcUsage.cols` flags on exit.
    fn e_if<'b>(&mut self, cond: &'b MirExpr, t: Blk<'b>, e: Blk<'_>) -> String {
        self.e_if_for(cond, t, e, None)
    }

    /// Lowers `if` / `else if` / `{ ... }` block expressions with optional expected destination type.
    fn e_if_for<'b>(
        &mut self,
        mut cond: &'b MirExpr,
        mut t: Blk<'b>,
        e: Blk<'_>,
        expected: Option<&MirType>,
    ) -> String {
        let p = "    ".repeat(self.ind);
        if matches!(cond, MirExpr::Literal(MirConst::Bool(true))) && e.0.is_empty() && e.1.is_none()
        {
            let ts = self.blk_for(t, expected);
            return f! {"{{\n{ts}{p}}}"};
        }
        let (mut cs, mut undo) = (Vec::new(), Vec::new());
        loop {
            let mut parts = Vec::new();
            collect_and_conjuncts(cond, &mut parts);
            for part in parts {
                cases! { part;
                    MirExpr::QueryOptIsSome { query_idx: q, term_idx: ti, .. } if !self.col(*q, *ti, 1) => {
                        let pw = self.col(*q, *ti, 2);
                        let prev_read = self.u.col_reads.remove(&(*q, *ti));
                        self.u.cols.entry((*q, *ti)).and_modify(|v| *v &= !2);
                        self.set_col(*q, *ti, 1);
                        let ow = self.is_ow(*q, *ti);
                        let stars = iff! {ow && self.u.flags & 4 == 0, 2_u8, 1_u8};
                        let prev_stars = self.u.hoist_stars.insert((*q, *ti), stars);
                        undo.push((*q, *ti, pw, prev_stars, prev_read));
                        cs.push(Err((*q, *ti)));
                    },
                    _ => {
                        let s = iff! {matches!(part, MirExpr::QueryOptIsSome { .. }), "true".into(), unp(&self.ex(part)).to_owned()};
                        let needs_p = matches!(part, MirExpr::Binary { op: BinOp::Or, .. } | MirExpr::IfExpr { .. } | MirExpr::MatchExpr { .. } | MirExpr::QueryExpr(_)) || s.trim_start().starts_with('{') || s.trim_start().starts_with("if ");
                        cs.push(Ok((s, needs_p)));
                    },
                };
            }
            on! {e.0.is_empty() && e.1.is_none() && t.1.is_none(), on! {let [MirStmt::If { cond: ic, then_body: it, else_body: ie }] = t.0, on! {ie.is_empty() && !matches!(ic, MirExpr::Literal(MirConst::Bool(true))), { cond = ic; t = (it, None); continue; }}}};
            break;
        }
        let mut ts = self.blk_for(t, expected);
        let multi = cs.len() > 1;
        let mut unused_hoists = Vec::new();
        let hs: Vec<_> = cs
            .into_iter()
            .map(|c| match c {
                Ok((s, needs_p)) => iff! {multi && needs_p, f! {"({})", s.trim_start()}, s},
                Err((q, ti)) => {
                    let vn = self.col_var(q, ti).to_owned();
                    let ow = self.is_ow(q, ti);
                    let used = self.u.col_reads.contains(&(q, ti)) || self.col(q, ti, 2);
                    let rf = if self.u.copied_cols.contains(&(q, ti)) {
                        iff! {self.is_clone_only_col(q, ti), "ref ", ""}
                    } else {
                        iff! {ow && self.u.flags & 4 == 0, iff! {self.col(q, ti, 2), "ref mut ", "ref "}, ""}
                    };
                    if !used {
                        self.u.col_reads.insert((q, ti));
                        unused_hoists.push(vn.clone());
                    }
                    f! {"let Some({rf}{vn}) = {vn}"}
                }
            })
            .collect();
        if !unused_hoists.is_empty() {
            let mut prefix = String::new();
            for vn in unused_hoists {
                let _ = writeln!(prefix, "{p}    let _ = {vn};");
            }
            ts = f! {"{prefix}{ts}"};
        }
        each! {undo.iter().rev(), &(q, ti, pw, prev_stars, prev_read) => {
            self.u.cols.entry((q, ti)).and_modify(|v| *v &= !1);
            on! {pw, self.set_col(q, ti, 2)};
            if prev_read {
                self.u.col_reads.insert((q, ti));
            }
            match prev_stars {
                Some(ps) => { self.u.hoist_stars.insert((q, ti), ps); }
                None => { self.u.hoist_stars.remove(&(q, ti)); }
            }
        }};
        let es = iff! {!e.0.is_empty() || e.1.is_some(), self.blk_for(e, expected), String::new()};
        let hdr = hs.join(" && ");
        iff! {es.is_empty(), f! {"if {hdr} {{\n{ts}{p}}}"}, f! {"if {hdr} {{\n{ts}{p}}} else {{\n{es}{p}}}"}}
    }

    /// Emits an indented block with optional tail expression and optional destination type.
    fn blk_for(&mut self, b: Blk<'_>, expected: Option<&MirType>) -> String {
        self.sub(|c| {
            c.ind += 1;
            c.stmts_inner(b.0, None, b.1);
            on! {let Some(v) = b.1, wi! {c, "{}", unp(&c.ex_for(v, expected))}};
            c.ind -= 1;
        })
    }

    /// If `expr` addresses a `[f32; N]`-backed `kalpa_sync` vector field (or `ShaderUniforms.params[i]`),
    /// returns `(raw_array_place, "Vec2"|"Vec3"|"Vec4")` so `ExternParamMode::RefMut` can emit
    /// in-place swizzle indexing or writeback blocks instead of mutating a temporary `VecN::from_array` copy.
    fn sync_array_place(&mut self, expr: &MirExpr) -> Option<(String, &'static str)> {
        match expr {
            MirExpr::Field { base, offset, .. } => {
                let MirType::Struct { name, fields, .. } = base.ty() else {
                    return None;
                };
                let f = field_at(self.mir, &name, &fields, *offset)?;
                let vty = match sync_vec_array(&name, &f.name)? {
                    2 => "Vec2",
                    3 => "Vec3",
                    _ => "Vec4",
                };
                let raw = f! {"{}.{}", atom(&self.ex_m(base, false, None)), ident(&f.name)};
                Some((raw, vty))
            }
            MirExpr::Index {
                base, index, len, ..
            } if *len > 0 => {
                if let MirExpr::Field {
                    base: ub,
                    offset,
                    ..
                } = &**base
                    && let MirType::Struct { name, fields, .. } = ub.ty()
                    && is_shader_params_struct(&name)
                    && field_at(self.mir, &name, &fields, *offset).is_some_and(|f| f.name == "params")
                {
                    let idx = self.arr_idx(index, *len);
                    let raw = f! {"{}.params[{idx}]", self.ex_m(ub, false, None)};
                    Some((raw, "Vec4"))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Lowers field reads on vectors, `FrameTime`, `InputSnapshot`, `AppExit`, `EntityName`,
    /// `ChildOf`, user `relation`s, `kalpa_sync` structs, and normal POD structs.
    fn f_read(&mut self, base: &MirExpr, offset: u32) -> String {
        let bty = base.ty();
        on! {matches!(bty, MirType::Vec2 | MirType::Vec3 | MirType::Vec4 | MirType::Quat), return f! {"{}.{}", atom(&self.ex_m(base, false, None)), ["x", "y", "z", "w"][(offset as usize / 4) & 3]}};
        if let MirType::Struct { name, fields, .. } = &bty {
            cases! { name.as_str();
                "FrameTime" => on! {let MirExpr::ResRead { res_idx: i, .. } = base, {
                    *self.u.res.entry(*i).or_default() |= [1, 2, 4, 8][(offset as usize / 4).min(3)];
                    return match offset {
                        0 => f! {"{}.delta_secs()", self.time_var(*i, 0)},
                        4 => f! {"{}.timestep().as_secs_f32()", self.time_var(*i, 1)},
                        8 => f! {"{}.elapsed_secs_f64()", self.time_var(*i, 0)},
                        _ => f! {"{}.as_deref().map_or(0_u64, |f| f.0 as u64)", self.time_var(*i, 2)},
                    };
                }},
                "InputSnapshot" => {
                    if let MirExpr::ResRead { res_idx: i, .. } = base {
                        match offset {
                            72 | 80 | 88 => {
                                let (bit, vkind, pref) = match offset {
                                    72 => (4, 2, "cursor_pos"),
                                    80 => (8, 3, "cursor_delta"),
                                    _ => (16, 4, "scroll_delta"),
                                };
                                *self.u.res.entry(*i).or_default() |= bit;
                                let _ = self.input_var(*i, vkind);
                                if let Some(vn) = self.u.input_field_vars.get(&(*i, offset)) {
                                    return vn.clone();
                                }
                                let vn = self.u.scope.alloc(pref);
                                self.u.input_field_vars.insert((*i, offset), vn.clone());
                                return vn;
                            }
                            96 => {
                                *self.u.res.entry(*i).or_default() |= 32;
                                let gp = self.input_var(*i, 5);
                                return f! {"{gp}.iter().next().map_or(Vec2::ZERO, |g| g.left_stick())"};
                            }
                            104 => {
                                *self.u.res.entry(*i).or_default() |= 32;
                                let gp = self.input_var(*i, 5);
                                return f! {"{gp}.iter().next().map_or(Vec2::ZERO, |g| g.right_stick())"};
                            }
                            112 => {
                                *self.u.res.entry(*i).or_default() |= 32;
                                let gp = self.input_var(*i, 5);
                                return f! {"{gp}.iter().next().and_then(|g| g.get(GamepadButton::LeftTrigger2)).unwrap_or(0.0_f32)"};
                            }
                            116 => {
                                *self.u.res.entry(*i).or_default() |= 32;
                                let gp = self.input_var(*i, 5);
                                return f! {"{gp}.iter().next().and_then(|g| g.get(GamepadButton::RightTrigger2)).unwrap_or(0.0_f32)"};
                            }
                            120 | 124 => {
                                *self.u.res.entry(*i).or_default() |= 32;
                                let gp = self.input_var(*i, 5);
                                let m = iff! {offset == 120, "pressed", "just_pressed"};
                                return f! {"{gp}.iter().next().map_or(0_u32, |g| [GamepadButton::South, GamepadButton::East, GamepadButton::West, GamepadButton::North, GamepadButton::LeftTrigger, GamepadButton::RightTrigger, GamepadButton::DPadUp, GamepadButton::DPadDown, GamepadButton::DPadLeft, GamepadButton::DPadRight, GamepadButton::Start, GamepadButton::Select].iter().enumerate().fold(0_u32, |acc, (b, btn)| if g.{m}(*btn) {{ acc | (1_u32 << b) }} else {{ acc }}))"};
                            }
                            _ => return "Vec2::ZERO".into(),
                        }
                    }
                    return "Vec2::ZERO".into();
                },
                "AppExit" => return f! {"match {} {{ bevy::app::AppExit::Success => 0_u8, bevy::app::AppExit::Error(c) => c.get() }}", unp(&self.ex(base))},
                "EntityName" => { self.istr = true; return f! {"InlineStr::<64>::from_str_trunc({}.as_str())", atom(&self.ex_m(base, false, None))}; },
                "ChildOf" => return f! {"{}.parent()", atom(&self.ex_m(base, false, None))},
                _ if self.mir.relations.contains(name) || is_tuple_newtype_host(name) => {
                    return f! {"{}.0", atom(&self.ex_m(base, false, None))};
                },
                _ => on! {let Some(f) = field_at(self.mir, name, fields, offset), {
                    let (b, fi) = (atom(&self.ex_m(base, false, None)), ident(&f.name));
                    if bevy_picking_event_path(name).is_some() {
                        return match f.name.as_str() {
                            "position" => f! {"{b}.pointer.position"},
                            "world_pos" => f! {"{b}.hit.position.unwrap_or(Vec3::ZERO)"},
                            "button" => {
                                if matches!(name.as_str(), "pointer_press" | "pointer_release" | "pointer_click") {
                                    f! {"match {b}.button {{ bevy::picking::pointer::PointerButton::Primary => 0_u8, bevy::picking::pointer::PointerButton::Secondary => 1_u8, bevy::picking::pointer::PointerButton::Middle => 2_u8 }}"}
                                } else {
                                    "u8::MAX".into()
                                }
                            }
                            "count" => {
                                if matches!(name.as_str(), "pointer_press" | "pointer_click") {
                                    f! {"{b}.count"}
                                } else {
                                    "0_u8".into()
                                }
                            }
                            _ => f! {"{b}.{fi}"},
                        };
                    }
                    return match sync_vec_array(name, &f.name) {
                        Some(4) => f! {"Vec4::from_array({b}.{fi})"},
                        Some(3) => f! {"Vec3::from_array({b}.{fi})"},
                        Some(2) => f! {"Vec2::from_array({b}.{fi})"},
                        _ => iff! {is_shader_params_struct(name) && f.name == "params", f! {"{b}.params.map(Vec4::from_array)"}, f! {"{b}.{fi}"}},
                    };
                }},
            }
        }
        self.ex_m(base, false, None)
    }

    /// Lowers a writable `MirLValue`, returning `(rust_place_expr, sync_vec4_kind)` where
    /// `Some(0)` marks `[f32; 4]` conversion and `Some(1)` marks `[[f32; 4]; 8]` conversion.
    fn lv(&mut self, target: &MirLValue, as_base: bool) -> (String, Option<u8>) {
        cases! { target;
            MirLValue::Local { name, .. } => (self.u.local_names.get(name).cloned().unwrap_or_else(|| ident(name)), None),
            MirLValue::QueryCol { query_idx: q, term_idx: t, is_opt: o, .. } => {
                self.set_col(*q, *t, iff! {*o, 2, 4});
                self.u.col_reads.insert((*q, *t));
                let vn = self.col_var(*q, *t);
                if as_base {
                    (vn.to_owned(), None)
                } else if *o && self.col(*q, *t, 1) {
                    let stars = "*".repeat(self.u.hoist_stars.get(&(*q, *t)).copied().unwrap_or(1) as usize);
                    (f! {"{stars}{vn}"}, None)
                } else {
                    (f! {"*{vn}"}, None)
                }
            },
            MirLValue::Res { res_idx: i, .. } => {
                *self.u.res.entry(*i).or_default() |= 3;
                let vn = self.u.res_vars.get(i).map_or("res", String::as_str);
                (f! {"{}{vn}", iff! {as_base, "", "*"}}, None)
            },
            MirLValue::Field { base, offset, .. } => {
                let bty = lv_ty(base);
                if matches!(bty, MirType::Vec2 | MirType::Vec3 | MirType::Vec4 | MirType::Quat) {
                    let sync = matches!(bty, MirType::Vec2 | MirType::Vec3 | MirType::Vec4)
                        && cases! { &**base;
                            MirLValue::Field { base: b, offset, .. } => matches!(
                                lv_ty(b),
                                MirType::Struct { name, fields, .. }
                                    if field_at(self.mir, &name, &fields, *offset)
                                        .is_some_and(|f| sync_vec_array(&name, &f.name).is_some())
                            ),
                            MirLValue::Index { base: b, .. } => matches!(
                                b.as_ref(),
                                MirLValue::Field { base: ub, offset, .. }
                                    if matches!(
                                        lv_ty(ub),
                                        MirType::Struct { name, fields, .. }
                                            if is_shader_params_struct(&name)
                                                && field_at(self.mir, &name, &fields, *offset)
                                                    .is_some_and(|f| f.name == "params")
                                    )
                            ),
                            _ => false
                        };
                    let (lane, b) = ((*offset / 4) as usize & 3, self.lv(base, true).0);
                    return (iff! {sync, f! {"{b}[{lane}]"}, f! {"{b}.{}", ["x", "y", "z", "w"][lane]}}, None);
                }
                on! {let MirType::Struct { name, fields, .. } = &bty, {
                    if is_tuple_newtype_host(name) {
                        return (f! {"{}.0", self.lv(base, true).0}, None);
                    }
                    on! {let Some(f) = field_at(self.mir, name, fields, *offset), {
                        let tag = match sync_vec_array(name, &f.name) {
                            Some(4) => Some(0),
                            Some(3) => Some(2),
                            Some(2) => Some(3),
                            _ => iff! {is_shader_params_struct(name) && f.name == "params", Some(1), None},
                        };
                        return (f! {"{}.{}", self.lv(base, true).0, ident(&f.name)}, tag);
                    }};
                }};
                self.lv(base, as_base)
            },
            MirLValue::Index { base, index, len, .. } => {
                let idx = self.arr_idx(index, *len);
                on! {
                    let MirLValue::Field { base: ub, offset, .. } = base.as_ref(),
                    on! {
                        matches!(
                            lv_ty(ub),
                            MirType::Struct { name, fields, .. }
                                if is_shader_params_struct(&name)
                                    && field_at(self.mir, &name, &fields, *offset)
                                        .is_some_and(|f| f.name == "params")
                        ),
                        return (f! {"{}.params[{idx}]", self.lv(ub, true).0}, Some(0))
                    }
                };
                (f! {"{}[{idx}]", self.lv(base, true).0}, None)
            },
        }
    }

    /// Lowers Kratu math intrinsics (`mix`, `min`, `max`, `clamp`, `dot`, `cross`, `sin`, etc.)
    /// to idiomatic Rust / `glam` calls.
    fn e_intr(&mut self, k: IntrinsicKind, args: &[MirExpr], ty: &MirType) -> String {
        let a: Vec<_> = args.iter().map(|e| self.ex(e)).collect();
        let g = |i: usize| a.get(i).map_or("0.0_f32", String::as_str);
        let is_vec = matches!(ty, MirType::Vec2 | MirType::Vec3 | MirType::Vec4);
        let vec_t = args
            .get(2)
            .is_some_and(|t| matches!(t.ty(), MirType::Vec2 | MirType::Vec3 | MirType::Vec4));
        cases! { k;
            IntrinsicKind::Mix if is_vec && !vec_t => {
                f! {"{}.lerp({}, {})", atom(g(0)), unp(g(1)), unp(&self.ex_typed(args.get(2).unwrap_or(&MirExpr::Literal(MirConst::F32(0.0)))))}
            },
            IntrinsicKind::Mix => {
                let arg0 = g(0);
                if args.first().is_some_and(is_simple_place) {
                    let a0 = atom(arg0);
                    f! {"{a0} + ({} - {a0}) * {}", unp(g(1)), atom(g(2))}
                } else {
                    f! {"{{ let a = {}; a + ({} - a) * {} }}", unp(arg0), atom(g(1)), atom(g(2))}
                }
            },
            IntrinsicKind::Sqrt if is_vec => {
                let (n, cr) = match ty { MirType::Vec2 => (2, "Vec2"), MirType::Vec3 => (3, "Vec3"), _ => (4, "Vec4") };
                if args.first().is_some_and(is_simple_place) {
                    let v = atom(g(0));
                    f! {"{cr}::new({})", j! {["x", "y", "z", "w"][..n].iter(), |l| f! {"{v}.{l}.sqrt()"}}}
                } else {
                    f! {"{{ let v = {}; {cr}::new({}) }}", unp(g(0)), j! {["x", "y", "z", "w"][..n].iter(), |l| f! {"v.{l}.sqrt()"}}}
                }
            },
            IntrinsicKind::Abs if ty.is_int() => {
                iff! {ty.is_signed_int(), f! {"{}.wrapping_abs()", atom(g(0))}, g(0).to_owned()}
            },
            IntrinsicKind::Min | IntrinsicKind::Max | IntrinsicKind::Dot | IntrinsicKind::Cross => {
                let m = match k { IntrinsicKind::Min => "min", IntrinsicKind::Max => "max", IntrinsicKind::Dot => "dot", _ => "cross" };
                let arg1 = args.get(1).map_or_else(|| unp(g(1)).to_owned(), |e| unp(&self.ex_typed(e)).to_owned());
                f! {"{}.{m}({arg1})", atom(g(0))}
            },
            IntrinsicKind::Clamp => {
                let arg1 = args.get(1).map_or_else(|| unp(g(1)).to_owned(), |e| unp(&self.ex_typed(e)).to_owned());
                let arg2 = args.get(2).map_or_else(|| unp(g(2)).to_owned(), |e| unp(&self.ex_typed(e)).to_owned());
                if const_le(args.get(1), args.get(2)) {
                    f! {"{}.clamp({arg1}, {arg2})", atom(g(0))}
                } else {
                    f! {"{}.max({arg1}).min({arg2})", atom(g(0))}
                }
            },
            _ => f! {"{}.{}()", atom(g(0)), match k { IntrinsicKind::Abs => "abs", IntrinsicKind::Sqrt => "sqrt", IntrinsicKind::Sin => "sin", IntrinsicKind::Cos => "cos", IntrinsicKind::Length => "length", _ => "normalize_or_zero" }},
        }
    }
}

/// Collects user-defined local/loop/accumulator names from statements to prevent shadowing.
fn collect_reserved_stmts(ss: &[MirStmt], out: &mut HashSet<String>) {
    for s in ss {
        match s {
            MirStmt::Let { name, expr, .. } => {
                if !name.starts_with("__kratu_") {
                    out.insert(ident(name));
                }
                collect_reserved_expr(expr, out);
            }
            MirStmt::LetPat {
                pat,
                expr,
                else_body,
                ..
            } => {
                collect_reserved_pat(pat, out);
                collect_reserved_expr(expr, out);
                if let Some(eb) = else_body {
                    collect_reserved_stmts(eb, out);
                }
            }
            MirStmt::Assign { expr, .. } | MirStmt::Return(Some(expr)) => {
                collect_reserved_expr(expr, out);
            }
            MirStmt::SpawnBatch {
                var, start, end, ..
            } => {
                out.insert(ident(var));
                collect_reserved_expr(start, out);
                collect_reserved_expr(end, out);
            }
            MirStmt::ForRange {
                var,
                start,
                end,
                body,
                ..
            } => {
                out.insert(ident(var));
                collect_reserved_expr(start, out);
                collect_reserved_expr(end, out);
                collect_reserved_stmts(body, out);
            }
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_reserved_expr(cond, out);
                collect_reserved_stmts(then_body, out);
                collect_reserved_stmts(else_body, out);
            }
            MirStmt::Match {
                scrutinee, arms, ..
            } => {
                collect_reserved_expr(scrutinee, out);
                for (pat, body) in arms {
                    collect_reserved_pat(pat, out);
                    collect_reserved_stmts(body, out);
                }
            }
            MirStmt::QueryChain(q) => collect_reserved_query(q, out),
            _ => {}
        }
    }
}

/// Collects user-defined local names inside an expression.
fn collect_reserved_expr(e: &MirExpr, out: &mut HashSet<String>) {
    match e {
        MirExpr::QueryExpr(q) => collect_reserved_query(q, out),
        MirExpr::IfExpr {
            cond,
            then_body,
            then_val,
            else_body,
            else_val,
            ..
        } => {
            collect_reserved_expr(cond, out);
            collect_reserved_stmts(then_body, out);
            if let Some(v) = then_val {
                collect_reserved_expr(v, out);
            }
            collect_reserved_stmts(else_body, out);
            if let Some(v) = else_val {
                collect_reserved_expr(v, out);
            }
        }
        MirExpr::MatchExpr {
            scrutinee, arms, ..
        } => {
            collect_reserved_expr(scrutinee, out);
            for (pat, body, val) in arms {
                collect_reserved_pat(pat, out);
                collect_reserved_stmts(body, out);
                if let Some(v) = val {
                    collect_reserved_expr(v, out);
                }
            }
        }
        MirExpr::Unary { expr, .. }
        | MirExpr::Cast { expr, .. }
        | MirExpr::Field { base: expr, .. }
        | MirExpr::Swizzle { base: expr, .. }
        | MirExpr::OptionSome { expr, .. }
        | MirExpr::InlineStrMethod { expr, .. }
        | MirExpr::GlobalTransformMethod { expr, .. }
        | MirExpr::FrameTimeWrappedSecs { period: expr, .. } => collect_reserved_expr(expr, out),
        MirExpr::Binary { lhs, rhs, .. }
        | MirExpr::Index {
            base: lhs,
            index: rhs,
            ..
        } => {
            collect_reserved_expr(lhs, out);
            collect_reserved_expr(rhs, out);
        }
        MirExpr::ConstructVec { elems, .. }
        | MirExpr::ConstructMat { elems }
        | MirExpr::ConstructArray { elems, .. }
        | MirExpr::ConstructTuple { elems, .. }
        | MirExpr::MathIntrinsic { args: elems, .. }
        | MirExpr::ExternFnCall { args: elems, .. }
        | MirExpr::HelperFnCall { args: elems, .. } => {
            for a in elems {
                collect_reserved_expr(a, out);
            }
        }
        MirExpr::ConstructStruct { field_writes, .. }
        | MirExpr::TaggedEnumLit { field_writes, .. } => {
            for (_, a) in field_writes {
                collect_reserved_expr(a, out);
            }
        }
        MirExpr::OptionMethod { expr, default, .. } => {
            collect_reserved_expr(expr, out);
            if let Some(d) = default {
                collect_reserved_expr(d, out);
            }
        }
        _ => {}
    }
}

/// Collects bound pattern variable names.
fn collect_reserved_pat(pat: &MirPattern, out: &mut HashSet<String>) {
    match pat {
        MirPattern::Binding(b) => {
            out.insert(ident(b));
        }
        MirPattern::Some { binding, inner } => {
            if let Some(b) = binding {
                out.insert(ident(b));
            }
            collect_reserved_pat(inner, out);
        }
        MirPattern::Tuple(ps) => {
            for p in ps {
                collect_reserved_pat(p, out);
            }
        }
        MirPattern::VariantStruct { bindings, .. } => {
            for (_, b, ..) in bindings {
                out.insert(ident(b));
            }
        }
        _ => {}
    }
}

/// Collects user-defined local names inside a `MirQueryChain`.
fn collect_reserved_query(q: &MirQueryChain, out: &mut HashSet<String>) {
    if let Some(r) = &q.bind_result {
        out.insert(ident(r));
    }
    if let Some(flt) = &q.filter {
        collect_reserved_expr(flt, out);
    }
    if let Some(nt) = &q.named_target {
        collect_reserved_expr(nt, out);
    }
    if let Some(et) = &q.entity_target {
        collect_reserved_expr(et, out);
    }
    if let Some(rt) = &q.relation_target {
        collect_reserved_expr(&rt.target_expr, out);
    }
    match &q.sink {
        MirSink::Update { body, .. } | MirSink::ForEach { body } => {
            collect_reserved_stmts(body, out)
        }
        MirSink::Any { expr } => collect_reserved_expr(expr, out),
        MirSink::Reduce {
            init,
            acc_name,
            expr,
        } => {
            out.insert(ident(acc_name));
            collect_reserved_expr(init, out);
            collect_reserved_expr(expr, out);
        }
        MirSink::SpawnBatch { var, .. } => {
            out.insert(ident(var));
        }
        MirSink::Trigger {
            payload, target, ..
        } => {
            collect_reserved_expr(payload, out);
            if let Some(t) = target {
                collect_reserved_expr(t, out);
            }
        }
        MirSink::SendMsg { payload, .. } => collect_reserved_expr(payload, out),
        MirSink::Count | MirSink::Despawn | MirSink::Single { .. } => {}
    }
}

/// Returns `true` if `MirExpr::QueryEntity(q.query_idx)` appears inside `q`.
fn query_uses_entity(q: &MirQueryChain) -> bool {
    let qi = q.query_idx;
    q.filter.as_ref().is_some_and(|e| expr_uses_ent(e, qi))
        || match &q.sink {
            MirSink::Update { body, .. } | MirSink::ForEach { body } => stmts_use_ent(body, qi),
            MirSink::Any { expr } | MirSink::Reduce { expr, .. } => expr_uses_ent(expr, qi),
            MirSink::Trigger {
                payload, target, ..
            } => {
                expr_uses_ent(payload, qi) || target.as_ref().is_some_and(|t| expr_uses_ent(t, qi))
            }
            MirSink::SendMsg { payload, .. } => expr_uses_ent(payload, qi),
            _ => false,
        }
}

fn stmts_use_ent(ss: &[MirStmt], qi: u32) -> bool {
    ss.iter().any(|s| match s {
        MirStmt::Let { expr, .. } | MirStmt::Assign { expr, .. } | MirStmt::Return(Some(expr)) => {
            expr_uses_ent(expr, qi)
        }
        MirStmt::LetPat {
            expr, else_body, ..
        } => {
            expr_uses_ent(expr, qi) || else_body.as_deref().is_some_and(|eb| stmts_use_ent(eb, qi))
        }
        MirStmt::Insert { entity, comps, .. } => {
            expr_uses_ent(entity, qi)
                || comps
                    .iter()
                    .any(|c| c.field_writes.iter().any(|(_, e)| expr_uses_ent(e, qi)))
        }
        MirStmt::Remove { entity, .. } | MirStmt::Despawn { entity } => expr_uses_ent(entity, qi),
        MirStmt::AddRelation { src, dst, .. } => expr_uses_ent(src, qi) || expr_uses_ent(dst, qi),
        MirStmt::RemoveRelation { src, dst, .. } => {
            expr_uses_ent(src, qi) || expr_uses_ent(dst, qi)
        }
        MirStmt::Trigger {
            target, payload, ..
        } => expr_uses_ent(payload, qi) || target.as_ref().is_some_and(|t| expr_uses_ent(t, qi)),
        MirStmt::SendMsg { payload, .. } => expr_uses_ent(payload, qi),
        MirStmt::Log { args, .. } => args.iter().any(|a| expr_uses_ent(a, qi)),
        MirStmt::Assert { cond, .. } => expr_uses_ent(cond, qi),
        MirStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            expr_uses_ent(cond, qi) || stmts_use_ent(then_body, qi) || stmts_use_ent(else_body, qi)
        }
        MirStmt::Match {
            scrutinee, arms, ..
        } => expr_uses_ent(scrutinee, qi) || arms.iter().any(|(_, b)| stmts_use_ent(b, qi)),
        MirStmt::ForRange {
            start, end, body, ..
        } => expr_uses_ent(start, qi) || expr_uses_ent(end, qi) || stmts_use_ent(body, qi),
        MirStmt::Spawn(sp) => spawn_uses_ent(sp, qi),
        MirStmt::SpawnBatch {
            start, end, item, ..
        } => expr_uses_ent(start, qi) || expr_uses_ent(end, qi) || spawn_uses_ent(item, qi),
        MirStmt::QueryChain(inner) => query_expr_uses_ent(inner, qi),
        _ => false,
    })
}

fn spawn_uses_ent(sp: &MirSpawn, qi: u32) -> bool {
    sp.comps
        .iter()
        .any(|c| c.field_writes.iter().any(|(_, e)| expr_uses_ent(e, qi)))
        || sp.children.iter().any(|ch| spawn_uses_ent(ch, qi))
}

fn query_expr_uses_ent(inner: &MirQueryChain, qi: u32) -> bool {
    inner
        .named_target
        .as_ref()
        .is_some_and(|e| expr_uses_ent(e, qi))
        || inner
            .entity_target
            .as_ref()
            .is_some_and(|e| expr_uses_ent(e, qi))
        || inner
            .relation_target
            .as_ref()
            .is_some_and(|rt| expr_uses_ent(&rt.target_expr, qi))
        || inner.filter.as_ref().is_some_and(|e| expr_uses_ent(e, qi))
        || match &inner.sink {
            MirSink::Update { body, .. } | MirSink::ForEach { body } => stmts_use_ent(body, qi),
            MirSink::SpawnBatch { item, .. } => spawn_uses_ent(item, qi),
            MirSink::Trigger {
                payload, target, ..
            } => {
                expr_uses_ent(payload, qi) || target.as_ref().is_some_and(|t| expr_uses_ent(t, qi))
            }
            MirSink::SendMsg { payload, .. } | MirSink::Any { expr: payload } => {
                expr_uses_ent(payload, qi)
            }
            MirSink::Reduce { init, expr, .. } => {
                expr_uses_ent(init, qi) || expr_uses_ent(expr, qi)
            }
            _ => false,
        }
}

fn expr_uses_ent(e: &MirExpr, qi: u32) -> bool {
    match e {
        MirExpr::QueryEntity(q) => *q == qi,
        MirExpr::QueryExpr(inner) => query_expr_uses_ent(inner, qi),
        MirExpr::Unary { expr, .. }
        | MirExpr::Cast { expr, .. }
        | MirExpr::Field { base: expr, .. }
        | MirExpr::Swizzle { base: expr, .. }
        | MirExpr::OptionSome { expr, .. }
        | MirExpr::InlineStrMethod { expr, .. }
        | MirExpr::GlobalTransformMethod { expr, .. }
        | MirExpr::FrameTimeWrappedSecs { period: expr, .. } => expr_uses_ent(expr, qi),
        MirExpr::Binary { lhs, rhs, .. }
        | MirExpr::Index {
            base: lhs,
            index: rhs,
            ..
        } => expr_uses_ent(lhs, qi) || expr_uses_ent(rhs, qi),
        MirExpr::ConstructVec { elems, .. }
        | MirExpr::ConstructMat { elems }
        | MirExpr::ConstructArray { elems, .. }
        | MirExpr::ConstructTuple { elems, .. }
        | MirExpr::MathIntrinsic { args: elems, .. }
        | MirExpr::ExternFnCall { args: elems, .. }
        | MirExpr::HelperFnCall { args: elems, .. } => elems.iter().any(|a| expr_uses_ent(a, qi)),
        MirExpr::ConstructStruct { field_writes, .. }
        | MirExpr::TaggedEnumLit { field_writes, .. } => {
            field_writes.iter().any(|(_, a)| expr_uses_ent(a, qi))
        }
        MirExpr::OptionMethod { expr, default, .. } => {
            expr_uses_ent(expr, qi) || default.as_deref().is_some_and(|d| expr_uses_ent(d, qi))
        }
        MirExpr::IfExpr {
            cond,
            then_body,
            then_val,
            else_body,
            else_val,
            ..
        } => {
            expr_uses_ent(cond, qi)
                || stmts_use_ent(then_body, qi)
                || then_val.as_deref().is_some_and(|v| expr_uses_ent(v, qi))
                || stmts_use_ent(else_body, qi)
                || else_val.as_deref().is_some_and(|v| expr_uses_ent(v, qi))
        }
        MirExpr::MatchExpr {
            scrutinee, arms, ..
        } => {
            expr_uses_ent(scrutinee, qi)
                || arms.iter().any(|(_, b, v)| {
                    stmts_use_ent(b, qi) || v.as_deref().is_some_and(|x| expr_uses_ent(x, qi))
                })
        }
        _ => false,
    }
}

/// Collects fallback `default_bytes` slices for plain `struct`s referenced inside systems/components.
fn collect_struct_defs<'a>(mir: &'a MirModule) -> HashMap<&'a str, &'a [u8]> {
    fn ws<'a>(s: &'a MirStmt, m: &mut HashMap<&'a str, &'a [u8]>) {
        cases! { s;
            MirStmt::Let { expr: MirExpr::ConstructStruct { ty: MirType::Struct { name, .. }, default_bytes: db, field_writes: fw }, .. } if fw.is_empty() && !db.is_empty() => { m.entry(name.as_str()).or_insert(db); },
            MirStmt::Let { expr: MirExpr::TaggedEnumLit { ty: MirType::TaggedEnum { name, .. }, discriminant: 0, default_bytes: db, .. }, .. } if !db.is_empty() => { m.entry(name.as_str()).or_insert(db); },
            MirStmt::If { then_body, else_body, .. } => each! {then_body.iter().chain(else_body), x => ws(x, m)},
            MirStmt::Match { arms, .. } => each! {arms.iter().flat_map(|(_, b)| b), x => ws(x, m)},
            MirStmt::ForRange { body, .. } => each! {body, x => ws(x, m)},
            MirStmt::QueryChain(q) => on! {let MirSink::Update { body, .. } | MirSink::ForEach { body } = &q.sink, each! {body, x => ws(x, m)}},
            _ => {}
        }
    }
    let mut m = HashMap::new();
    each! {&mir.helper_fns, h => each! {&h.body, x => ws(x, &mut m)}};
    each! {&mir.systems, s => each! {&s.body, x => ws(x, &mut m)}};
    each! {&mir.observers, o => each! {&o.body, x => ws(x, &mut m)}};
    let mut add = |fs: &'a [MirField], db: &'a [u8]| {
        each! {fs, f => on! {!f.is_padding, match &f.ty {
            MirType::Struct { name, size, .. } if db.len() >= (f.offset + *size) as usize => {
                m.entry(name.as_str()).or_insert(&db[f.offset as usize..(f.offset + *size) as usize]);
            }
            MirType::TaggedEnum { name, size, .. }
                if db.len() >= (f.offset + *size) as usize
                    && db.get(f.offset as usize).copied() == Some(0) =>
            {
                m.entry(name.as_str()).or_insert(&db[f.offset as usize..(f.offset + *size) as usize]);
            }
            _ => {}
        }}}
    };
    each! {&mir.components, c => add(&c.fields, &c.default_bytes)};
    each! {&mir.resources, r => add(&r.fields, &r.default_bytes)};
    m
}

/// Derives a descriptive variable name for MIR-generated `__kratu_hoist_*` / `__kratu_tmp_*` locals.
fn local_hint(raw: &str, expr: &MirExpr) -> &'static str {
    if let MirExpr::Field { base, offset, .. } = expr
        && let MirType::Struct { name, .. } = base.ty()
        && name == "FrameTime"
    {
        return match offset {
            0 => "dt",
            4 => "fixed_dt",
            8 => "elapsed",
            _ => "frame",
        };
    }
    if raw.starts_with("__kratu_hoist_") {
        "cached"
    } else {
        "tmp"
    }
}

/// Returns the Rust target field name for an `EntityEvent` (`entity`, `event_target`, or `event_target_N`).
fn ev_target_field(mir: &MirModule, ev_name: &str) -> String {
    let fs = find_fields(mir, ev_name);
    let has = |n: &str| fs.iter().any(|f| !f.is_padding && f.name == n);
    if !has("entity") {
        return "entity".into();
    }
    if !has("event_target") {
        return "event_target".into();
    }
    let mut k = 2usize;
    loop {
        let cand = f! {"event_target_{k}"};
        if !has(&cand) {
            return cand;
        }
        k += 1;
    }
}

/// Guards `KratuSet` variant names against empty strings, `Self`, and leading digits.
fn safe_set_variant(s: String) -> String {
    if s.is_empty() {
        "Set".into()
    } else if s == "Self" {
        "SelfSet".into()
    } else if s.starts_with(|c: char| c.is_ascii_digit()) {
        f! {"Set{s}"}
    } else {
        s
    }
}

/// Prefixes an identifier with `_`, stripping any `r#` raw prefix so `_type` is valid Rust.
fn prefix_underscore(s: &str) -> String {
    f! {"_{}", s.strip_prefix("r#").unwrap_or(s)}
}

/// Returns `true` when `divisor` is a non-zero constant literal (and not `-1` for signed ints).
fn is_safe_const_divisor(divisor: &MirExpr, ty: &MirType) -> bool {
    match divisor {
        MirExpr::Literal(MirConst::U8(v)) => *v != 0,
        MirExpr::Literal(MirConst::U16(v)) => *v != 0,
        MirExpr::Literal(MirConst::U32(v)) => *v != 0,
        MirExpr::Literal(MirConst::U64(v)) => *v != 0,
        MirExpr::Literal(MirConst::Usize(v)) => *v != 0,
        MirExpr::Literal(MirConst::I8(v)) => *v != 0 && *v != -1,
        MirExpr::Literal(MirConst::I16(v)) => *v != 0 && *v != -1,
        MirExpr::Literal(MirConst::I32(v)) => *v != 0 && *v != -1,
        MirExpr::Literal(MirConst::I64(v)) => *v != 0 && *v != -1,
        MirExpr::Literal(MirConst::F32(v)) => *v != 0.0 && !v.is_nan() && !ty.is_int(),
        MirExpr::Literal(MirConst::F64(v)) => *v != 0.0 && !v.is_nan() && !ty.is_int(),
        _ => false,
    }
}

/// Formats a shift amount as `u32` for `.wrapping_shl` / `.wrapping_shr`.
fn shift_amt_expr(rhs: &MirExpr, rendered: &str) -> String {
    if rhs.ty() == MirType::U32 {
        rendered.to_owned()
    } else {
        f! {"{} as u32", atom(rendered)}
    }
}

/// Returns `true` if `lo` and `hi` are constant literals satisfying `lo <= hi`.
fn const_le(lo: Option<&MirExpr>, hi: Option<&MirExpr>) -> bool {
    match (lo, hi) {
        (Some(MirExpr::Literal(a)), Some(MirExpr::Literal(b))) => match (a, b) {
            (MirConst::F32(x), MirConst::F32(y)) => !x.is_nan() && !y.is_nan() && x <= y,
            (MirConst::F64(x), MirConst::F64(y)) => !x.is_nan() && !y.is_nan() && x <= y,
            (MirConst::I8(x), MirConst::I8(y)) => x <= y,
            (MirConst::I16(x), MirConst::I16(y)) => x <= y,
            (MirConst::I32(x), MirConst::I32(y)) => x <= y,
            (MirConst::I64(x), MirConst::I64(y)) => x <= y,
            (MirConst::U8(x), MirConst::U8(y)) => x <= y,
            (MirConst::U16(x), MirConst::U16(y)) => x <= y,
            (MirConst::U32(x), MirConst::U32(y)) => x <= y,
            (MirConst::U64(x), MirConst::U64(y)) => x <= y,
            (MirConst::Usize(x), MirConst::Usize(y)) => x <= y,
            (MirConst::Vec2(x), MirConst::Vec2(y)) => x[0] <= y[0] && x[1] <= y[1],
            (MirConst::Vec3(x), MirConst::Vec3(y)) => x[0] <= y[0] && x[1] <= y[1] && x[2] <= y[2],
            (MirConst::Vec4(x), MirConst::Vec4(y)) => {
                x[0] <= y[0] && x[1] <= y[1] && x[2] <= y[2] && x[3] <= y[3]
            }
            _ => false,
        },
        _ => false,
    }
}

/// Collects message types read multiple times (or inside any loop/query) in `body`.
fn collect_multi_messages(body: &[MirStmt]) -> BTreeSet<String> {
    fn walk_stmts(
        ss: &[MirStmt],
        in_loop: bool,
        counts: &mut BTreeMap<String, usize>,
        multi: &mut BTreeSet<String>,
    ) {
        for s in ss {
            match s {
                MirStmt::Let { expr, .. }
                | MirStmt::Assign { expr, .. }
                | MirStmt::Return(Some(expr))
                | MirStmt::Assert { cond: expr, .. } => walk_expr(expr, in_loop, counts, multi),
                MirStmt::LetPat {
                    expr, else_body, ..
                } => {
                    walk_expr(expr, in_loop, counts, multi);
                    if let Some(eb) = else_body {
                        walk_stmts(eb, in_loop, counts, multi);
                    }
                }
                MirStmt::Insert { entity, comps, .. } => {
                    walk_expr(entity, in_loop, counts, multi);
                    for c in comps {
                        for (_, e) in &c.field_writes {
                            walk_expr(e, in_loop, counts, multi);
                        }
                    }
                }
                MirStmt::Remove { entity, .. } | MirStmt::Despawn { entity } => {
                    walk_expr(entity, in_loop, counts, multi)
                }
                MirStmt::AddRelation { src, dst, .. }
                | MirStmt::RemoveRelation { src, dst, .. } => {
                    walk_expr(src, in_loop, counts, multi);
                    walk_expr(dst, in_loop, counts, multi);
                }
                MirStmt::Trigger {
                    target, payload, ..
                } => {
                    if let Some(t) = target {
                        walk_expr(t, in_loop, counts, multi);
                    }
                    walk_expr(payload, in_loop, counts, multi);
                }
                MirStmt::SendMsg { payload, .. } => walk_expr(payload, in_loop, counts, multi),
                MirStmt::Log { args, .. } => {
                    for a in args {
                        walk_expr(a, in_loop, counts, multi);
                    }
                }
                MirStmt::Spawn(sp) => walk_spawn(sp, in_loop, counts, multi),
                MirStmt::SpawnBatch {
                    start, end, item, ..
                } => {
                    walk_expr(start, in_loop, counts, multi);
                    walk_expr(end, in_loop, counts, multi);
                    walk_spawn(item, true, counts, multi);
                }
                MirStmt::QueryChain(q) => walk_query(q, in_loop, counts, multi),
                MirStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    walk_expr(cond, in_loop, counts, multi);
                    walk_stmts(then_body, in_loop, counts, multi);
                    walk_stmts(else_body, in_loop, counts, multi);
                }
                MirStmt::Match {
                    scrutinee, arms, ..
                } => {
                    walk_expr(scrutinee, in_loop, counts, multi);
                    for (_, b) in arms {
                        walk_stmts(b, in_loop, counts, multi);
                    }
                }
                MirStmt::ForRange {
                    start, end, body, ..
                } => {
                    walk_expr(start, in_loop, counts, multi);
                    walk_expr(end, in_loop, counts, multi);
                    walk_stmts(body, true, counts, multi);
                }
                MirStmt::Break
                | MirStmt::Continue
                | MirStmt::Return(None)
                | MirStmt::SetState { .. }
                | MirStmt::StopPropagation
                | MirStmt::DebugGizmo { .. } => {}
            }
        }
    }
    fn walk_spawn(
        sp: &MirSpawn,
        in_loop: bool,
        counts: &mut BTreeMap<String, usize>,
        multi: &mut BTreeSet<String>,
    ) {
        for c in &sp.comps {
            for (_, e) in &c.field_writes {
                walk_expr(e, in_loop, counts, multi);
            }
        }
        for ch in &sp.children {
            walk_spawn(ch, in_loop, counts, multi);
        }
    }
    fn walk_query(
        q: &MirQueryChain,
        in_loop: bool,
        counts: &mut BTreeMap<String, usize>,
        multi: &mut BTreeSet<String>,
    ) {
        if q.is_message
            && let Some(mn) = q.terms.first().map(|t| &t.comp_name)
        {
            let c = counts.entry(mn.clone()).or_insert(0);
            *c += 1;
            if in_loop || *c >= 2 {
                multi.insert(mn.clone());
            }
        }
        if let Some(nt) = &q.named_target {
            walk_expr(nt, in_loop, counts, multi);
        }
        if let Some(et) = &q.entity_target {
            walk_expr(et, in_loop, counts, multi);
        }
        if let Some(rt) = &q.relation_target {
            walk_expr(&rt.target_expr, in_loop, counts, multi);
        }
        if let Some(flt) = &q.filter {
            walk_expr(flt, true, counts, multi);
        }
        match &q.sink {
            MirSink::Update { body, .. } | MirSink::ForEach { body } => {
                walk_stmts(body, true, counts, multi)
            }
            MirSink::Any { expr } => walk_expr(expr, true, counts, multi),
            MirSink::Reduce { init, expr, .. } => {
                walk_expr(init, in_loop, counts, multi);
                walk_expr(expr, true, counts, multi);
            }
            MirSink::SpawnBatch { item, .. } => walk_spawn(item, true, counts, multi),
            MirSink::Trigger {
                payload, target, ..
            } => {
                walk_expr(payload, true, counts, multi);
                if let Some(t) = target {
                    walk_expr(t, true, counts, multi);
                }
            }
            MirSink::SendMsg { payload, .. } => walk_expr(payload, true, counts, multi),
            MirSink::Count | MirSink::Despawn | MirSink::Single { .. } => {}
        }
    }
    fn walk_expr(
        e: &MirExpr,
        in_loop: bool,
        counts: &mut BTreeMap<String, usize>,
        multi: &mut BTreeSet<String>,
    ) {
        match e {
            MirExpr::QueryExpr(q) => walk_query(q, in_loop, counts, multi),
            MirExpr::IfExpr {
                cond,
                then_body,
                then_val,
                else_body,
                else_val,
                ..
            } => {
                walk_expr(cond, in_loop, counts, multi);
                walk_stmts(then_body, in_loop, counts, multi);
                if let Some(v) = then_val {
                    walk_expr(v, in_loop, counts, multi);
                }
                walk_stmts(else_body, in_loop, counts, multi);
                if let Some(v) = else_val {
                    walk_expr(v, in_loop, counts, multi);
                }
            }
            MirExpr::MatchExpr {
                scrutinee, arms, ..
            } => {
                walk_expr(scrutinee, in_loop, counts, multi);
                for (_, b, v) in arms {
                    walk_stmts(b, in_loop, counts, multi);
                    if let Some(x) = v {
                        walk_expr(x, in_loop, counts, multi);
                    }
                }
            }
            MirExpr::Unary { expr, .. }
            | MirExpr::Cast { expr, .. }
            | MirExpr::Field { base: expr, .. }
            | MirExpr::Swizzle { base: expr, .. }
            | MirExpr::OptionSome { expr, .. }
            | MirExpr::InlineStrMethod { expr, .. }
            | MirExpr::GlobalTransformMethod { expr, .. }
            | MirExpr::FrameTimeWrappedSecs { period: expr, .. } => {
                walk_expr(expr, in_loop, counts, multi)
            }
            MirExpr::Binary { lhs, rhs, .. }
            | MirExpr::Index {
                base: lhs,
                index: rhs,
                ..
            } => {
                walk_expr(lhs, in_loop, counts, multi);
                walk_expr(rhs, in_loop, counts, multi);
            }
            MirExpr::ConstructVec { elems, .. }
            | MirExpr::ConstructMat { elems }
            | MirExpr::ConstructArray { elems, .. }
            | MirExpr::ConstructTuple { elems, .. }
            | MirExpr::MathIntrinsic { args: elems, .. }
            | MirExpr::ExternFnCall { args: elems, .. }
            | MirExpr::HelperFnCall { args: elems, .. } => {
                for a in elems {
                    walk_expr(a, in_loop, counts, multi);
                }
            }
            MirExpr::ConstructStruct { field_writes, .. }
            | MirExpr::TaggedEnumLit { field_writes, .. } => {
                for (_, a) in field_writes {
                    walk_expr(a, in_loop, counts, multi);
                }
            }
            MirExpr::OptionMethod { expr, default, .. } => {
                walk_expr(expr, in_loop, counts, multi);
                if let Some(d) = default {
                    walk_expr(d, in_loop, counts, multi);
                }
            }
            _ => {}
        }
    }
    let (mut counts, mut multi) = (BTreeMap::new(), BTreeSet::new());
    walk_stmts(body, false, &mut counts, &mut multi);
    multi
}

/// Groups an outer `ParamSet` query with any nested `needs_param_set` child queries so
/// `ParamSet` never borrows two slots (`queries.p0()`, `queries.p1()`) simultaneously.
fn build_pset_groups(
    body: &[MirStmt],
    pset: &mut HashMap<u32, usize>,
    groups: &mut Vec<Vec<u32>>,
    children: &mut HashSet<u32>,
) {
    fn collect_nested(q: &MirQueryChain, out: &mut Vec<u32>) {
        let mut add_if = |inner: &MirQueryChain| {
            if !inner.is_message && inner.needs_param_set {
                out.push(inner.query_idx);
            }
            collect_nested(inner, out);
        };
        fn scan_stmts(ss: &[MirStmt], add_if: &mut impl FnMut(&MirQueryChain)) {
            for s in ss {
                match s {
                    MirStmt::QueryChain(q) => add_if(q),
                    MirStmt::Let { expr, .. }
                    | MirStmt::Assign { expr, .. }
                    | MirStmt::Return(Some(expr))
                    | MirStmt::Assert { cond: expr, .. } => scan_expr(expr, add_if),
                    MirStmt::LetPat {
                        expr, else_body, ..
                    } => {
                        scan_expr(expr, add_if);
                        if let Some(eb) = else_body {
                            scan_stmts(eb, add_if);
                        }
                    }
                    MirStmt::If {
                        cond,
                        then_body,
                        else_body,
                    } => {
                        scan_expr(cond, add_if);
                        scan_stmts(then_body, add_if);
                        scan_stmts(else_body, add_if);
                    }
                    MirStmt::Match {
                        scrutinee, arms, ..
                    } => {
                        scan_expr(scrutinee, add_if);
                        for (_, b) in arms {
                            scan_stmts(b, add_if);
                        }
                    }
                    MirStmt::ForRange {
                        start, end, body, ..
                    } => {
                        scan_expr(start, add_if);
                        scan_expr(end, add_if);
                        scan_stmts(body, add_if);
                    }
                    _ => {}
                }
            }
        }
        fn scan_expr(e: &MirExpr, add_if: &mut impl FnMut(&MirQueryChain)) {
            match e {
                MirExpr::QueryExpr(q) => add_if(q),
                MirExpr::IfExpr {
                    cond,
                    then_body,
                    then_val,
                    else_body,
                    else_val,
                    ..
                } => {
                    scan_expr(cond, add_if);
                    scan_stmts(then_body, add_if);
                    if let Some(v) = then_val {
                        scan_expr(v, add_if);
                    }
                    scan_stmts(else_body, add_if);
                    if let Some(v) = else_val {
                        scan_expr(v, add_if);
                    }
                }
                MirExpr::MatchExpr {
                    scrutinee, arms, ..
                } => {
                    scan_expr(scrutinee, add_if);
                    for (_, b, v) in arms {
                        scan_stmts(b, add_if);
                        if let Some(x) = v {
                            scan_expr(x, add_if);
                        }
                    }
                }
                MirExpr::Unary { expr, .. }
                | MirExpr::Cast { expr, .. }
                | MirExpr::Field { base: expr, .. }
                | MirExpr::Swizzle { base: expr, .. }
                | MirExpr::OptionSome { expr, .. }
                | MirExpr::InlineStrMethod { expr, .. }
                | MirExpr::GlobalTransformMethod { expr, .. } => scan_expr(expr, add_if),
                MirExpr::Binary { lhs, rhs, .. }
                | MirExpr::Index {
                    base: lhs,
                    index: rhs,
                    ..
                } => {
                    scan_expr(lhs, add_if);
                    scan_expr(rhs, add_if);
                }
                MirExpr::ConstructVec { elems, .. }
                | MirExpr::ConstructMat { elems }
                | MirExpr::ConstructArray { elems, .. }
                | MirExpr::ConstructTuple { elems, .. }
                | MirExpr::MathIntrinsic { args: elems, .. }
                | MirExpr::ExternFnCall { args: elems, .. }
                | MirExpr::HelperFnCall { args: elems, .. } => {
                    for a in elems {
                        scan_expr(a, add_if);
                    }
                }
                MirExpr::OptionMethod { expr, default, .. } => {
                    scan_expr(expr, add_if);
                    if let Some(d) = default {
                        scan_expr(d, add_if);
                    }
                }
                _ => {}
            }
        }
        if let Some(flt) = &q.filter {
            scan_expr(flt, &mut add_if);
        }
        if let Some(nt) = &q.named_target {
            scan_expr(nt, &mut add_if);
        }
        if let Some(et) = &q.entity_target {
            scan_expr(et, &mut add_if);
        }
        if let Some(rt) = &q.relation_target {
            scan_expr(&rt.target_expr, &mut add_if);
        }
        match &q.sink {
            MirSink::Update { body, .. } | MirSink::ForEach { body } => {
                scan_stmts(body, &mut add_if)
            }
            MirSink::Any { expr } => scan_expr(expr, &mut add_if),
            MirSink::Reduce { init, expr, .. } => {
                scan_expr(init, &mut add_if);
                scan_expr(expr, &mut add_if);
            }
            _ => {}
        }
    }
    fn walk_stmts(
        ss: &[MirStmt],
        pset: &mut HashMap<u32, usize>,
        groups: &mut Vec<Vec<u32>>,
        children: &mut HashSet<u32>,
    ) {
        for s in ss {
            match s {
                MirStmt::QueryChain(q) => handle_q(q, pset, groups, children),
                MirStmt::Let { expr, .. }
                | MirStmt::Assign { expr, .. }
                | MirStmt::Return(Some(expr))
                | MirStmt::Assert { cond: expr, .. } => walk_expr(expr, pset, groups, children),
                MirStmt::LetPat {
                    expr, else_body, ..
                } => {
                    walk_expr(expr, pset, groups, children);
                    if let Some(eb) = else_body {
                        walk_stmts(eb, pset, groups, children);
                    }
                }
                MirStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    walk_expr(cond, pset, groups, children);
                    walk_stmts(then_body, pset, groups, children);
                    walk_stmts(else_body, pset, groups, children);
                }
                MirStmt::Match {
                    scrutinee, arms, ..
                } => {
                    walk_expr(scrutinee, pset, groups, children);
                    for (_, b) in arms {
                        walk_stmts(b, pset, groups, children);
                    }
                }
                MirStmt::ForRange {
                    start, end, body, ..
                } => {
                    walk_expr(start, pset, groups, children);
                    walk_expr(end, pset, groups, children);
                    walk_stmts(body, pset, groups, children);
                }
                _ => {}
            }
        }
    }
    fn walk_expr(
        e: &MirExpr,
        pset: &mut HashMap<u32, usize>,
        groups: &mut Vec<Vec<u32>>,
        children: &mut HashSet<u32>,
    ) {
        match e {
            MirExpr::QueryExpr(q) => handle_q(q, pset, groups, children),
            MirExpr::IfExpr {
                cond,
                then_body,
                then_val,
                else_body,
                else_val,
                ..
            } => {
                walk_expr(cond, pset, groups, children);
                walk_stmts(then_body, pset, groups, children);
                if let Some(v) = then_val {
                    walk_expr(v, pset, groups, children);
                }
                walk_stmts(else_body, pset, groups, children);
                if let Some(v) = else_val {
                    walk_expr(v, pset, groups, children);
                }
            }
            MirExpr::MatchExpr {
                scrutinee, arms, ..
            } => {
                walk_expr(scrutinee, pset, groups, children);
                for (_, b, v) in arms {
                    walk_stmts(b, pset, groups, children);
                    if let Some(x) = v {
                        walk_expr(x, pset, groups, children);
                    }
                }
            }
            MirExpr::Unary { expr, .. }
            | MirExpr::Cast { expr, .. }
            | MirExpr::Field { base: expr, .. }
            | MirExpr::Swizzle { base: expr, .. }
            | MirExpr::OptionSome { expr, .. }
            | MirExpr::InlineStrMethod { expr, .. }
            | MirExpr::GlobalTransformMethod { expr, .. }
            | MirExpr::FrameTimeWrappedSecs { period: expr, .. } => {
                walk_expr(expr, pset, groups, children)
            }
            MirExpr::Binary { lhs, rhs, .. }
            | MirExpr::Index {
                base: lhs,
                index: rhs,
                ..
            } => {
                walk_expr(lhs, pset, groups, children);
                walk_expr(rhs, pset, groups, children);
            }
            MirExpr::ConstructVec { elems, .. }
            | MirExpr::ConstructMat { elems }
            | MirExpr::ConstructArray { elems, .. }
            | MirExpr::ConstructTuple { elems, .. }
            | MirExpr::MathIntrinsic { args: elems, .. }
            | MirExpr::ExternFnCall { args: elems, .. }
            | MirExpr::HelperFnCall { args: elems, .. } => {
                for a in elems {
                    walk_expr(a, pset, groups, children);
                }
            }
            MirExpr::ConstructStruct { field_writes, .. }
            | MirExpr::TaggedEnumLit { field_writes, .. } => {
                for (_, a) in field_writes {
                    walk_expr(a, pset, groups, children);
                }
            }
            MirExpr::OptionMethod { expr, default, .. } => {
                walk_expr(expr, pset, groups, children);
                if let Some(d) = default {
                    walk_expr(d, pset, groups, children);
                }
            }
            _ => {}
        }
    }
    fn handle_q(
        q: &MirQueryChain,
        pset: &mut HashMap<u32, usize>,
        groups: &mut Vec<Vec<u32>>,
        children: &mut HashSet<u32>,
    ) {
        if !q.is_message && q.needs_param_set && !pset.contains_key(&q.query_idx) {
            let mut grp = vec![q.query_idx];
            collect_nested(q, &mut grp);
            let slot = groups.len();
            for (idx, &qi) in grp.iter().enumerate() {
                pset.insert(qi, slot);
                if idx > 0 {
                    children.insert(qi);
                }
            }
            groups.push(grp);
        } else {
            if let Some(flt) = &q.filter {
                walk_expr(flt, pset, groups, children);
            }
            if let Some(nt) = &q.named_target {
                walk_expr(nt, pset, groups, children);
            }
            if let Some(et) = &q.entity_target {
                walk_expr(et, pset, groups, children);
            }
            if let Some(rt) = &q.relation_target {
                walk_expr(&rt.target_expr, pset, groups, children);
            }
            match &q.sink {
                MirSink::Update { body, .. } | MirSink::ForEach { body } => {
                    walk_stmts(body, pset, groups, children)
                }
                MirSink::Any { expr } => walk_expr(expr, pset, groups, children),
                MirSink::Reduce { init, expr, .. } => {
                    walk_expr(init, pset, groups, children);
                    walk_expr(expr, pset, groups, children);
                }
                _ => {}
            }
        }
    }
    walk_stmts(body, pset, groups, children);
}

/// Flattens nested `&&` binary expressions left-to-right into individual conjuncts.
fn collect_and_conjuncts<'b>(expr: &'b MirExpr, out: &mut Vec<&'b MirExpr>) {
    if let MirExpr::Binary {
        op: BinOp::And,
        lhs,
        rhs,
        ..
    } = expr
    {
        collect_and_conjuncts(lhs, out);
        collect_and_conjuncts(rhs, out);
    } else {
        out.push(expr);
    }
}

/// Returns `true` when `e` reads query column `(query_idx, term_idx)`.
fn expr_reads_col(e: &MirExpr, query_idx: u32, term_idx: u32) -> bool {
    expr_reads_key(e, (true, query_idx, term_idx))
}

fn expr_reads_key(e: &MirExpr, key: (bool, u32, u32)) -> bool {
    match e {
        MirExpr::QueryColRead {
            query_idx,
            term_idx,
            ..
        } => key == (true, *query_idx, *term_idx),
        MirExpr::ResRead { res_idx, .. } => key == (false, *res_idx, 0),
        MirExpr::Unary { expr, .. }
        | MirExpr::Cast { expr, .. }
        | MirExpr::Field { base: expr, .. }
        | MirExpr::Swizzle { base: expr, .. }
        | MirExpr::OptionSome { expr, .. }
        | MirExpr::InlineStrMethod { expr, .. }
        | MirExpr::GlobalTransformMethod { expr, .. }
        | MirExpr::FrameTimeWrappedSecs { period: expr, .. } => expr_reads_key(expr, key),
        MirExpr::Binary { lhs, rhs, .. }
        | MirExpr::Index {
            base: lhs,
            index: rhs,
            ..
        } => expr_reads_key(lhs, key) || expr_reads_key(rhs, key),
        MirExpr::ConstructVec { elems, .. }
        | MirExpr::ConstructMat { elems }
        | MirExpr::ConstructArray { elems, .. }
        | MirExpr::ConstructTuple { elems, .. }
        | MirExpr::MathIntrinsic { args: elems, .. }
        | MirExpr::ExternFnCall { args: elems, .. }
        | MirExpr::HelperFnCall { args: elems, .. } => elems.iter().any(|a| expr_reads_key(a, key)),
        MirExpr::ConstructStruct { field_writes, .. }
        | MirExpr::TaggedEnumLit { field_writes, .. } => {
            field_writes.iter().any(|(_, a)| expr_reads_key(a, key))
        }
        MirExpr::OptionMethod { expr, default, .. } => {
            expr_reads_key(expr, key) || default.as_deref().is_some_and(|d| expr_reads_key(d, key))
        }
        MirExpr::IfExpr {
            cond,
            then_body,
            then_val,
            else_body,
            else_val,
            ..
        } => {
            expr_reads_key(cond, key)
                || stmts_read_key(then_body, key)
                || then_val.as_deref().is_some_and(|v| expr_reads_key(v, key))
                || stmts_read_key(else_body, key)
                || else_val.as_deref().is_some_and(|v| expr_reads_key(v, key))
        }
        MirExpr::MatchExpr {
            scrutinee, arms, ..
        } => {
            expr_reads_key(scrutinee, key)
                || arms.iter().any(|(_, body, val)| {
                    stmts_read_key(body, key)
                        || val.as_deref().is_some_and(|v| expr_reads_key(v, key))
                })
        }
        MirExpr::QueryExpr(q) => query_reads_key(q, key),
        _ => false,
    }
}

fn lvalue_reads_key(lv: &MirLValue, key: (bool, u32, u32)) -> bool {
    match lv {
        MirLValue::QueryCol {
            query_idx,
            term_idx,
            ..
        } => key == (true, *query_idx, *term_idx),
        MirLValue::Res { res_idx, .. } => key == (false, *res_idx, 0),
        MirLValue::Field { base, .. } => lvalue_reads_key(base, key),
        MirLValue::Index { base, index, .. } => {
            lvalue_reads_key(base, key) || expr_reads_key(index, key)
        }
        MirLValue::Local { .. } => false,
    }
}

fn spawn_reads_key(sp: &MirSpawn, key: (bool, u32, u32)) -> bool {
    sp.comps
        .iter()
        .any(|c| c.field_writes.iter().any(|(_, e)| expr_reads_key(e, key)))
        || sp.children.iter().any(|ch| spawn_reads_key(ch, key))
}

fn query_reads_key(q: &MirQueryChain, key: (bool, u32, u32)) -> bool {
    q.named_target
        .as_ref()
        .is_some_and(|e| expr_reads_key(e, key))
        || q.entity_target
            .as_ref()
            .is_some_and(|e| expr_reads_key(e, key))
        || q.relation_target
            .as_ref()
            .is_some_and(|rt| expr_reads_key(&rt.target_expr, key))
        || q.filter.as_ref().is_some_and(|e| expr_reads_key(e, key))
        || match &q.sink {
            MirSink::Update { body, .. } | MirSink::ForEach { body } => stmts_read_key(body, key),
            MirSink::SpawnBatch { item, .. } => spawn_reads_key(item, key),
            MirSink::Trigger {
                payload, target, ..
            } => {
                expr_reads_key(payload, key)
                    || target.as_ref().is_some_and(|t| expr_reads_key(t, key))
            }
            MirSink::SendMsg { payload, .. } => expr_reads_key(payload, key),
            MirSink::Reduce { init, expr, .. } => {
                expr_reads_key(init, key) || expr_reads_key(expr, key)
            }
            MirSink::Any { expr } => expr_reads_key(expr, key),
            MirSink::Despawn | MirSink::Count | MirSink::Single { .. } => false,
        }
}

fn stmts_read_key(ss: &[MirStmt], key: (bool, u32, u32)) -> bool {
    ss.iter().any(|s| match s {
        MirStmt::Let { expr, .. }
        | MirStmt::SendMsg { payload: expr, .. }
        | MirStmt::Assert { cond: expr, .. }
        | MirStmt::Return(Some(expr)) => expr_reads_key(expr, key),
        MirStmt::LetPat {
            expr, else_body, ..
        } => {
            expr_reads_key(expr, key)
                || else_body
                    .as_deref()
                    .is_some_and(|eb| stmts_read_key(eb, key))
        }
        MirStmt::Assign { target, expr, .. } => {
            lvalue_reads_key(target, key) || expr_reads_key(expr, key)
        }
        MirStmt::Spawn(sp) => spawn_reads_key(sp, key),
        MirStmt::SpawnBatch {
            start, end, item, ..
        } => expr_reads_key(start, key) || expr_reads_key(end, key) || spawn_reads_key(item, key),
        MirStmt::Insert { entity, comps, .. } => {
            expr_reads_key(entity, key)
                || comps
                    .iter()
                    .any(|c| c.field_writes.iter().any(|(_, e)| expr_reads_key(e, key)))
        }
        MirStmt::Remove { entity, .. } | MirStmt::Despawn { entity } => expr_reads_key(entity, key),
        MirStmt::AddRelation { src, dst, .. } | MirStmt::RemoveRelation { src, dst, .. } => {
            expr_reads_key(src, key) || expr_reads_key(dst, key)
        }
        MirStmt::Trigger {
            target, payload, ..
        } => {
            target.as_ref().is_some_and(|t| expr_reads_key(t, key)) || expr_reads_key(payload, key)
        }
        MirStmt::QueryChain(q) => query_reads_key(q, key),
        MirStmt::Log { args, .. } | MirStmt::DebugGizmo { args, .. } => {
            args.iter().any(|a| expr_reads_key(a, key))
        }
        MirStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            expr_reads_key(cond, key)
                || stmts_read_key(then_body, key)
                || stmts_read_key(else_body, key)
        }
        MirStmt::Match {
            scrutinee, arms, ..
        } => {
            expr_reads_key(scrutinee, key) || arms.iter().any(|(_, body)| stmts_read_key(body, key))
        }
        MirStmt::ForRange {
            start, end, body, ..
        } => expr_reads_key(start, key) || expr_reads_key(end, key) || stmts_read_key(body, key),
        MirStmt::SetState { .. }
        | MirStmt::Break
        | MirStmt::Continue
        | MirStmt::StopPropagation
        | MirStmt::Return(None) => false,
    })
}

/// Returns `true` when compound assignment `target op= expr` reads the same `QueryCol` or `Res`
/// on the RHS that `target` mutably borrows on the LHS (avoiding Rust E0502).
fn assign_rhs_aliases_target(target: &MirLValue, expr: &MirExpr) -> bool {
    fn root(lv: &MirLValue) -> Option<(bool, u32, u32)> {
        match lv {
            MirLValue::QueryCol {
                query_idx,
                term_idx,
                ..
            } => Some((true, *query_idx, *term_idx)),
            MirLValue::Res { res_idx, .. } => Some((false, *res_idx, 0)),
            MirLValue::Field { base, .. } | MirLValue::Index { base, .. } => root(base),
            MirLValue::Local { .. } => None,
        }
    }
    let Some(key) = root(target) else {
        return false;
    };
    expr_reads_key(expr, key)
}

#[derive(Copy, Clone, PartialEq, Eq)]
enum WriteFlow {
    /// Every non-diverging path overwrites `name` (without reading it first), and any diverging
    /// path diverges before reading `name`.
    OverwritesOrDiverges,
    /// Every path unconditionally executes `return` without reading `name`.
    AlwaysReturns,
    /// Every path diverges out of the innermost loop (`break` or `return`) without reading `name`.
    AlwaysBreaks,
    /// Every path diverges to the next loop iteration (`continue`) or mixes loop-jump modes without reading `name`.
    AlwaysContinues,
    /// `name` is unconditionally shadowed (`let name = ...` / `let ... name ... = ...`) in the
    /// current block without reading outer `name` first.
    Shadows,
    /// In the current block, an `else` path executes `return` without reading `name` and the
    /// fallthrough path shadows `name` (never escaping an enclosing `if`/`match` block).
    AlwaysReturnsOrShadows,
    /// In the current block, an `else` path executes `break` (or `return`) without reading `name`
    /// and the fallthrough path shadows `name`.
    AlwaysBreaksOrShadows,
    /// In the current block, an `else` path executes `continue` without reading `name` and the
    /// fallthrough path shadows `name`.
    AlwaysContinuesOrShadows,
    /// Control can fall through without reading, mutating, or completely overwriting `name`.
    FallsThroughClean,
    /// `name` may be read or partially mutated before being completely overwritten.
    MayReadInit,
}

fn pat_binds(pat: &MirPattern, target: &str) -> bool {
    match pat {
        MirPattern::Binding(b) => b == target,
        MirPattern::Some { binding, inner } => {
            binding.as_deref() == Some(target) || pat_binds(inner, target)
        }
        MirPattern::Tuple(ps) => ps.iter().any(|p| pat_binds(p, target)),
        MirPattern::VariantStruct { bindings, .. } => bindings.iter().any(|(_, b, ..)| b == target),
        _ => false,
    }
}

fn unconditional_diverge_flow(mir: &MirModule, ss: &[MirStmt]) -> Option<WriteFlow> {
    for (i, s) in ss.iter().enumerate() {
        match s {
            MirStmt::Return(_) => return Some(WriteFlow::AlwaysReturns),
            MirStmt::Break => return Some(WriteFlow::AlwaysBreaks),
            MirStmt::Continue => return Some(WriteFlow::AlwaysContinues),
            MirStmt::If {
                then_body,
                else_body,
                ..
            } => {
                if let (Some(tf), Some(ef)) = (
                    unconditional_diverge_flow(mir, then_body),
                    unconditional_diverge_flow(mir, else_body),
                ) {
                    return Some(combine_write_branches(&[tf, ef]));
                }
            }
            MirStmt::Match {
                scrutinee_ty, arms, ..
            } => {
                let kept =
                    reachable_match_arm_indices(mir, scrutinee_ty, arms.iter().map(|a| &a.0));
                if !kept.is_empty()
                    && all_cov(mir, scrutinee_ty, kept.iter().map(|&idx| &arms[idx].0))
                {
                    let mut arm_flows = Vec::with_capacity(kept.len());
                    for idx in kept {
                        if let Some(af) = unconditional_diverge_flow(mir, &arms[idx].1) {
                            arm_flows.push(af);
                        } else {
                            arm_flows.clear();
                            break;
                        }
                    }
                    if !arm_flows.is_empty() {
                        return Some(combine_write_branches(&arm_flows));
                    }
                }
            }
            MirStmt::LetPat {
                else_body: Some(eb),
                ..
            } => {
                if let (Some(ef), Some(rf)) = (
                    unconditional_diverge_flow(mir, eb),
                    unconditional_diverge_flow(mir, &ss[i + 1..]),
                ) {
                    return Some(combine_write_branches(&[ef, rf]));
                }
            }
            _ => {}
        }
    }
    None
}

fn combine_let_pat_flows(else_flow: WriteFlow, rest_flow: WriteFlow) -> WriteFlow {
    if else_flow == WriteFlow::MayReadInit || rest_flow == WriteFlow::MayReadInit {
        return WriteFlow::MayReadInit;
    }
    if matches!(
        rest_flow,
        WriteFlow::Shadows
            | WriteFlow::AlwaysReturnsOrShadows
            | WriteFlow::AlwaysBreaksOrShadows
            | WriteFlow::AlwaysContinuesOrShadows
    ) {
        return match else_flow {
            WriteFlow::OverwritesOrDiverges | WriteFlow::Shadows => rest_flow,
            WriteFlow::AlwaysReturns => match rest_flow {
                WriteFlow::Shadows => WriteFlow::AlwaysReturnsOrShadows,
                other => other,
            },
            WriteFlow::AlwaysBreaks => match rest_flow {
                WriteFlow::Shadows | WriteFlow::AlwaysReturnsOrShadows => {
                    WriteFlow::AlwaysBreaksOrShadows
                }
                other => other,
            },
            WriteFlow::AlwaysContinues => match rest_flow {
                WriteFlow::Shadows
                | WriteFlow::AlwaysReturnsOrShadows
                | WriteFlow::AlwaysBreaksOrShadows
                | WriteFlow::AlwaysContinuesOrShadows => WriteFlow::AlwaysContinuesOrShadows,
                other => other,
            },
            WriteFlow::AlwaysReturnsOrShadows
            | WriteFlow::AlwaysBreaksOrShadows
            | WriteFlow::AlwaysContinuesOrShadows
            | WriteFlow::FallsThroughClean => WriteFlow::FallsThroughClean,
            WriteFlow::MayReadInit => WriteFlow::MayReadInit,
        };
    }
    combine_write_branches(&[else_flow, rest_flow])
}

fn combine_write_branches(flows: &[WriteFlow]) -> WriteFlow {
    if flows.is_empty() {
        return WriteFlow::FallsThroughClean;
    }
    if flows.contains(&WriteFlow::MayReadInit) {
        return WriteFlow::MayReadInit;
    }
    if flows.iter().all(|&f| f == WriteFlow::AlwaysReturns) {
        return WriteFlow::AlwaysReturns;
    }
    if flows
        .iter()
        .all(|&f| matches!(f, WriteFlow::AlwaysReturns | WriteFlow::AlwaysBreaks))
    {
        return WriteFlow::AlwaysBreaks;
    }
    if flows.iter().all(|&f| {
        matches!(
            f,
            WriteFlow::AlwaysReturns | WriteFlow::AlwaysBreaks | WriteFlow::AlwaysContinues
        )
    }) {
        return WriteFlow::AlwaysContinues;
    }
    if flows.iter().all(|&f| {
        matches!(
            f,
            WriteFlow::OverwritesOrDiverges
                | WriteFlow::AlwaysReturns
                | WriteFlow::AlwaysBreaks
                | WriteFlow::AlwaysContinues
        )
    }) {
        return WriteFlow::OverwritesOrDiverges;
    }
    WriteFlow::FallsThroughClean
}

fn remove_pat_bindings_from_set(pat: &MirPattern, set: &mut HashSet<String>) {
    match pat {
        MirPattern::Binding(b) => {
            set.remove(b);
        }
        MirPattern::Some { binding, inner } => {
            if let Some(b) = binding {
                set.remove(b);
            }
            remove_pat_bindings_from_set(inner, set);
        }
        MirPattern::Tuple(ps) => {
            for p in ps {
                remove_pat_bindings_from_set(p, set);
            }
        }
        MirPattern::VariantStruct { bindings, .. } => {
            for (_, b, ..) in bindings {
                set.remove(b);
            }
        }
        _ => {}
    }
}

fn collect_assign_candidates_expr(e: &MirExpr, out: &mut BTreeSet<String>) {
    match e {
        MirExpr::QueryExpr(q) => match &q.sink {
            MirSink::Update { body, .. } | MirSink::ForEach { body } => {
                collect_assign_candidates(body, out);
            }
            MirSink::Any { expr } | MirSink::SendMsg { payload: expr, .. } => {
                collect_assign_candidates_expr(expr, out);
            }
            MirSink::Reduce { init, expr, .. } => {
                collect_assign_candidates_expr(init, out);
                collect_assign_candidates_expr(expr, out);
            }
            MirSink::Trigger {
                payload, target, ..
            } => {
                collect_assign_candidates_expr(payload, out);
                if let Some(t) = target {
                    collect_assign_candidates_expr(t, out);
                }
            }
            MirSink::Count
            | MirSink::Despawn
            | MirSink::SpawnBatch { .. }
            | MirSink::Single { .. } => {}
        },
        MirExpr::IfExpr {
            cond,
            then_body,
            then_val,
            else_body,
            else_val,
            ..
        } => {
            collect_assign_candidates_expr(cond, out);
            collect_assign_candidates(then_body, out);
            if let Some(v) = then_val {
                collect_assign_candidates_expr(v, out);
            }
            collect_assign_candidates(else_body, out);
            if let Some(v) = else_val {
                collect_assign_candidates_expr(v, out);
            }
        }
        MirExpr::MatchExpr {
            scrutinee, arms, ..
        } => {
            collect_assign_candidates_expr(scrutinee, out);
            for (_, body, val) in arms {
                collect_assign_candidates(body, out);
                if let Some(v) = val {
                    collect_assign_candidates_expr(v, out);
                }
            }
        }
        MirExpr::Unary { expr, .. }
        | MirExpr::Cast { expr, .. }
        | MirExpr::Field { base: expr, .. }
        | MirExpr::Swizzle { base: expr, .. }
        | MirExpr::OptionSome { expr, .. }
        | MirExpr::InlineStrMethod { expr, .. }
        | MirExpr::GlobalTransformMethod { expr, .. }
        | MirExpr::FrameTimeWrappedSecs { period: expr, .. } => {
            collect_assign_candidates_expr(expr, out)
        }
        MirExpr::Binary { lhs, rhs, .. }
        | MirExpr::Index {
            base: lhs,
            index: rhs,
            ..
        } => {
            collect_assign_candidates_expr(lhs, out);
            collect_assign_candidates_expr(rhs, out);
        }
        MirExpr::ConstructVec { elems, .. }
        | MirExpr::ConstructMat { elems }
        | MirExpr::ConstructArray { elems, .. }
        | MirExpr::ConstructTuple { elems, .. }
        | MirExpr::MathIntrinsic { args: elems, .. }
        | MirExpr::ExternFnCall { args: elems, .. }
        | MirExpr::HelperFnCall { args: elems, .. } => {
            for a in elems {
                collect_assign_candidates_expr(a, out);
            }
        }
        MirExpr::ConstructStruct { field_writes, .. }
        | MirExpr::TaggedEnumLit { field_writes, .. } => {
            for (_, a) in field_writes {
                collect_assign_candidates_expr(a, out);
            }
        }
        MirExpr::OptionMethod { expr, default, .. } => {
            collect_assign_candidates_expr(expr, out);
            if let Some(d) = default {
                collect_assign_candidates_expr(d, out);
            }
        }
        _ => {}
    }
}

fn collect_assign_candidates(ss: &[MirStmt], out: &mut BTreeSet<String>) {
    for s in ss {
        match s {
            MirStmt::Assign { target, expr, .. } => {
                if let Some(name) = lv_root_local(target) {
                    out.insert(name.to_owned());
                }
                if let MirLValue::Index { index, .. } = target {
                    collect_assign_candidates_expr(index, out);
                }
                collect_assign_candidates_expr(expr, out);
            }
            MirStmt::Let { expr, .. } | MirStmt::Return(Some(expr)) => {
                collect_assign_candidates_expr(expr, out)
            }
            MirStmt::LetPat {
                expr, else_body, ..
            } => {
                collect_assign_candidates_expr(expr, out);
                if let Some(eb) = else_body {
                    collect_assign_candidates(eb, out);
                }
            }
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                collect_assign_candidates_expr(cond, out);
                collect_assign_candidates(then_body, out);
                collect_assign_candidates(else_body, out);
            }
            MirStmt::Match {
                scrutinee, arms, ..
            } => {
                collect_assign_candidates_expr(scrutinee, out);
                for (_, body) in arms {
                    collect_assign_candidates(body, out);
                }
            }
            MirStmt::ForRange {
                start, end, body, ..
            } => {
                collect_assign_candidates_expr(start, out);
                collect_assign_candidates_expr(end, out);
                collect_assign_candidates(body, out);
            }
            MirStmt::QueryChain(q) => {
                if let MirSink::Update { body, .. } | MirSink::ForEach { body } = &q.sink {
                    collect_assign_candidates(body, out);
                }
            }
            _ => {}
        }
    }
}

fn visit_pat_bindings(pat: &MirPattern, f: &mut impl FnMut(&str)) {
    match pat {
        MirPattern::Binding(b) => f(b),
        MirPattern::Some { binding, inner } => {
            if let Some(b) = binding {
                f(b);
            }
            visit_pat_bindings(inner, f);
        }
        MirPattern::Tuple(ps) => {
            for p in ps {
                visit_pat_bindings(p, f);
            }
        }
        MirPattern::VariantStruct { bindings, .. } => {
            for (_, b, ..) in bindings {
                f(b);
            }
        }
        _ => {}
    }
}

#[allow(clippy::too_many_arguments)]
fn next_overwritten_after(
    mir: &MirModule,
    candidates: &BTreeSet<String>,
    prev_oa: &HashSet<String>,
    rest: &[MirStmt],
    tail_expr: Option<&MirExpr>,
    shadowed_by_let: Option<&str>,
    shadowed_by_pat: Option<&MirPattern>,
    loop_after_oa: Option<&HashSet<String>>,
    cb_return_exits_fn: bool,
    cb_inner_locals: &HashSet<String>,
    cb_return_oa: &HashSet<String>,
) -> HashSet<String> {
    let mut out = HashSet::new();
    for cand in candidates {
        if shadowed_by_let == Some(cand.as_str())
            || shadowed_by_pat.is_some_and(|p| pat_binds(p, cand))
        {
            if prev_oa.contains(cand) {
                out.insert(cand.clone());
            }
            continue;
        }
        match write_flow_stmts_tail(mir, cand, rest, tail_expr) {
            WriteFlow::OverwritesOrDiverges | WriteFlow::Shadows => {
                out.insert(cand.clone());
            }
            WriteFlow::AlwaysReturns | WriteFlow::AlwaysReturnsOrShadows
                if cb_return_exits_fn
                    || cb_inner_locals.contains(cand.as_str())
                    || cb_return_oa.contains(cand.as_str()) =>
            {
                out.insert(cand.clone());
            }
            WriteFlow::AlwaysBreaks | WriteFlow::AlwaysBreaksOrShadows
                if loop_after_oa.is_some_and(|oa| oa.contains(cand.as_str())) =>
            {
                out.insert(cand.clone());
            }
            WriteFlow::FallsThroughClean
            | WriteFlow::AlwaysContinues
            | WriteFlow::AlwaysContinuesOrShadows
                if prev_oa.contains(cand) =>
            {
                out.insert(cand.clone());
            }
            WriteFlow::FallsThroughClean
            | WriteFlow::MayReadInit
            | WriteFlow::AlwaysReturns
            | WriteFlow::AlwaysReturnsOrShadows
            | WriteFlow::AlwaysBreaks
            | WriteFlow::AlwaysBreaksOrShadows
            | WriteFlow::AlwaysContinues
            | WriteFlow::AlwaysContinuesOrShadows => {}
        }
    }
    out
}

fn is_local_assign_overwritten(
    mir: &MirModule,
    name: &str,
    rest: &[MirStmt],
    tail_expr: Option<&MirExpr>,
    overwritten_after: &HashSet<String>,
    loop_after_oa: Option<&HashSet<String>>,
    return_exits_scope: bool,
) -> bool {
    match write_flow_stmts_tail(mir, name, rest, tail_expr) {
        WriteFlow::OverwritesOrDiverges | WriteFlow::Shadows => true,
        WriteFlow::AlwaysReturns | WriteFlow::AlwaysReturnsOrShadows => return_exits_scope,
        WriteFlow::AlwaysBreaks | WriteFlow::AlwaysBreaksOrShadows => {
            loop_after_oa.is_some_and(|oa| oa.contains(name))
        }
        WriteFlow::AlwaysContinues
        | WriteFlow::AlwaysContinuesOrShadows
        | WriteFlow::FallsThroughClean => overwritten_after.contains(name),
        WriteFlow::MayReadInit => false,
    }
}

fn lv_root_local(lv: &MirLValue) -> Option<&str> {
    match lv {
        MirLValue::Local { name, .. } => Some(name.as_str()),
        MirLValue::Field { base, .. } | MirLValue::Index { base, .. } => lv_root_local(base),
        MirLValue::QueryCol { .. } | MirLValue::Res { .. } => None,
    }
}

fn lv_mentions_name(mir: &MirModule, lv: &MirLValue, target: &str) -> bool {
    match lv {
        MirLValue::Local { name, .. } => name == target,
        MirLValue::Field { base, .. } => lv_mentions_name(mir, base, target),
        MirLValue::Index { base, index, .. } => {
            lv_mentions_name(mir, base, target)
                || scan_local_use_with_mir(Some(mir), target, &[], Some(index)).0
        }
        MirLValue::QueryCol { .. } | MirLValue::Res { .. } => false,
    }
}

fn write_flow_expr(mir: &MirModule, name: &str, expr: &MirExpr) -> WriteFlow {
    let seq_exprs = |exprs: &[MirExpr]| -> WriteFlow {
        for e in exprs {
            let f = write_flow_expr(mir, name, e);
            if f != WriteFlow::FallsThroughClean {
                return f;
            }
        }
        WriteFlow::FallsThroughClean
    };
    match expr {
        MirExpr::Local { name: n, .. } => {
            if n == name {
                WriteFlow::MayReadInit
            } else {
                WriteFlow::FallsThroughClean
            }
        }
        MirExpr::IfExpr {
            cond,
            then_body,
            then_val,
            else_body,
            else_val,
            ..
        } => {
            let cf = write_flow_expr(mir, name, cond);
            if cf != WriteFlow::FallsThroughClean {
                return cf;
            }
            combine_write_branches(&[
                write_flow_stmts_tail(mir, name, then_body, then_val.as_deref()),
                write_flow_stmts_tail(mir, name, else_body, else_val.as_deref()),
            ])
        }
        MirExpr::MatchExpr {
            scrutinee,
            scrutinee_ty,
            arms,
            ..
        } => {
            let sf = write_flow_expr(mir, name, scrutinee);
            if sf != WriteFlow::FallsThroughClean {
                return sf;
            }
            let kept = reachable_match_arm_indices(mir, scrutinee_ty, arms.iter().map(|a| &a.0));
            if kept.is_empty() || !all_cov(mir, scrutinee_ty, kept.iter().map(|&idx| &arms[idx].0))
            {
                let (r, m) = scan_local_use_with_mir(Some(mir), name, &[], Some(expr));
                return if r || m {
                    WriteFlow::MayReadInit
                } else {
                    WriteFlow::FallsThroughClean
                };
            }
            let arm_flows: Vec<WriteFlow> = kept
                .into_iter()
                .map(|idx| {
                    let (pat, body, val) = &arms[idx];
                    if pat_binds(pat, name) {
                        unconditional_diverge_flow(mir, body).unwrap_or(WriteFlow::Shadows)
                    } else {
                        write_flow_stmts_tail(mir, name, body, val.as_deref())
                    }
                })
                .collect();
            combine_write_branches(&arm_flows)
        }
        MirExpr::Binary { op, lhs, rhs, .. } => {
            let lf = write_flow_expr(mir, name, lhs);
            if lf != WriteFlow::FallsThroughClean {
                return lf;
            }
            let rf = write_flow_expr(mir, name, rhs);
            if matches!(op, BinOp::And | BinOp::Or) {
                combine_write_branches(&[rf, WriteFlow::FallsThroughClean])
            } else {
                rf
            }
        }
        MirExpr::Index { base, index, .. } => {
            let bf = write_flow_expr(mir, name, base);
            if bf != WriteFlow::FallsThroughClean {
                return bf;
            }
            write_flow_expr(mir, name, index)
        }
        MirExpr::Unary { expr: inner, .. }
        | MirExpr::Cast { expr: inner, .. }
        | MirExpr::Field { base: inner, .. }
        | MirExpr::Swizzle { base: inner, .. }
        | MirExpr::OptionSome { expr: inner, .. }
        | MirExpr::InlineStrMethod { expr: inner, .. }
        | MirExpr::GlobalTransformMethod { expr: inner, .. }
        | MirExpr::FrameTimeWrappedSecs { period: inner, .. } => write_flow_expr(mir, name, inner),
        MirExpr::ConstructVec { elems, .. }
        | MirExpr::ConstructMat { elems }
        | MirExpr::ConstructArray { elems, .. }
        | MirExpr::ConstructTuple { elems, .. }
        | MirExpr::MathIntrinsic { args: elems, .. }
        | MirExpr::ExternFnCall { args: elems, .. }
        | MirExpr::HelperFnCall { args: elems, .. } => seq_exprs(elems),
        MirExpr::ConstructStruct { field_writes, .. }
        | MirExpr::TaggedEnumLit { field_writes, .. } => {
            for (_, a) in field_writes {
                let f = write_flow_expr(mir, name, a);
                if f != WriteFlow::FallsThroughClean {
                    return f;
                }
            }
            WriteFlow::FallsThroughClean
        }
        MirExpr::OptionMethod {
            expr: inner,
            default,
            ..
        } => {
            let ef = write_flow_expr(mir, name, inner);
            if ef != WriteFlow::FallsThroughClean {
                return ef;
            }
            if let Some(d) = default {
                let df = write_flow_expr(mir, name, d);
                return combine_write_branches(&[df, WriteFlow::FallsThroughClean]);
            }
            WriteFlow::FallsThroughClean
        }
        MirExpr::QueryExpr(_) => {
            let (r, m) = scan_local_use_with_mir(Some(mir), name, &[], Some(expr));
            if r || m {
                WriteFlow::MayReadInit
            } else {
                WriteFlow::FallsThroughClean
            }
        }
        _ => WriteFlow::FallsThroughClean,
    }
}

fn write_flow_stmts(mir: &MirModule, name: &str, ss: &[MirStmt]) -> WriteFlow {
    write_flow_stmts_tail(mir, name, ss, None)
}

fn write_flow_stmts_tail(
    mir: &MirModule,
    name: &str,
    ss: &[MirStmt],
    tail_expr: Option<&MirExpr>,
) -> WriteFlow {
    for (idx, s) in ss.iter().enumerate() {
        let f = match s {
            MirStmt::Assign {
                target: MirLValue::Local { name: t, .. },
                op: AssignOp::Assign,
                expr,
            } if t == name => match write_flow_expr(mir, name, expr) {
                WriteFlow::MayReadInit => WriteFlow::MayReadInit,
                WriteFlow::AlwaysReturns => WriteFlow::AlwaysReturns,
                WriteFlow::AlwaysBreaks => WriteFlow::AlwaysBreaks,
                WriteFlow::AlwaysContinues => WriteFlow::AlwaysContinues,
                WriteFlow::OverwritesOrDiverges
                | WriteFlow::Shadows
                | WriteFlow::AlwaysReturnsOrShadows
                | WriteFlow::AlwaysBreaksOrShadows
                | WriteFlow::AlwaysContinuesOrShadows
                | WriteFlow::FallsThroughClean => WriteFlow::OverwritesOrDiverges,
            },
            MirStmt::Assign { target, expr, .. } => {
                let ef = write_flow_expr(mir, name, expr);
                if ef != WriteFlow::FallsThroughClean {
                    ef
                } else if lv_mentions_name(mir, target, name) {
                    WriteFlow::MayReadInit
                } else {
                    WriteFlow::FallsThroughClean
                }
            }
            MirStmt::Let {
                name: let_name,
                expr,
                ..
            } => {
                let ef = write_flow_expr(mir, name, expr);
                if ef != WriteFlow::FallsThroughClean {
                    return ef;
                }
                if let_name == name {
                    return unconditional_diverge_flow(mir, &ss[idx + 1..])
                        .unwrap_or(WriteFlow::Shadows);
                }
                WriteFlow::FallsThroughClean
            }
            MirStmt::LetPat {
                pat,
                expr,
                else_body,
                ..
            } => {
                let ef = write_flow_expr(mir, name, expr);
                if ef != WriteFlow::FallsThroughClean {
                    return ef;
                }
                let else_flow = else_body
                    .as_deref()
                    .map_or(WriteFlow::FallsThroughClean, |eb| {
                        write_flow_stmts(mir, name, eb)
                    });
                if pat_binds(pat, name) {
                    let happy_flow = unconditional_diverge_flow(mir, &ss[idx + 1..])
                        .unwrap_or(WriteFlow::Shadows);
                    if else_body.is_none() {
                        return happy_flow;
                    }
                    return combine_let_pat_flows(else_flow, happy_flow);
                }
                if else_body.is_some() {
                    let rest_flow = write_flow_stmts_tail(mir, name, &ss[idx + 1..], tail_expr);
                    return combine_let_pat_flows(else_flow, rest_flow);
                }
                WriteFlow::FallsThroughClean
            }
            MirStmt::QueryChain(q) if q.bind_result.as_deref() == Some(name) => {
                let (r, m) =
                    scan_local_use_with_mir(Some(mir), name, core::slice::from_ref(s), None);
                if r || m {
                    return WriteFlow::MayReadInit;
                }
                return unconditional_diverge_flow(mir, &ss[idx + 1..])
                    .unwrap_or(WriteFlow::Shadows);
            }
            MirStmt::Return(opt_e) => match opt_e {
                Some(e) => match write_flow_expr(mir, name, e) {
                    WriteFlow::MayReadInit => WriteFlow::MayReadInit,
                    _ => WriteFlow::AlwaysReturns,
                },
                None => WriteFlow::AlwaysReturns,
            },
            MirStmt::Break => WriteFlow::AlwaysBreaks,
            MirStmt::Continue => WriteFlow::AlwaysContinues,
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let cf = write_flow_expr(mir, name, cond);
                if cf != WriteFlow::FallsThroughClean {
                    cf
                } else {
                    combine_write_branches(&[
                        write_flow_stmts(mir, name, then_body),
                        write_flow_stmts(mir, name, else_body),
                    ])
                }
            }
            MirStmt::Match {
                scrutinee,
                scrutinee_ty,
                arms,
            } => {
                let sf = write_flow_expr(mir, name, scrutinee);
                if sf != WriteFlow::FallsThroughClean {
                    sf
                } else {
                    let kept =
                        reachable_match_arm_indices(mir, scrutinee_ty, arms.iter().map(|a| &a.0));
                    if kept.is_empty()
                        || !all_cov(mir, scrutinee_ty, kept.iter().map(|&i| &arms[i].0))
                    {
                        let (r, m) = scan_local_use_with_mir(
                            Some(mir),
                            name,
                            core::slice::from_ref(s),
                            None,
                        );
                        if r || m {
                            WriteFlow::MayReadInit
                        } else {
                            WriteFlow::FallsThroughClean
                        }
                    } else {
                        let arm_flows: Vec<WriteFlow> = kept
                            .into_iter()
                            .map(|i| {
                                let (pat, body) = &arms[i];
                                if pat_binds(pat, name) {
                                    unconditional_diverge_flow(mir, body)
                                        .unwrap_or(WriteFlow::Shadows)
                                } else {
                                    write_flow_stmts(mir, name, body)
                                }
                            })
                            .collect();
                        combine_write_branches(&arm_flows)
                    }
                }
            }
            MirStmt::ForRange {
                var,
                start,
                end,
                body,
                ..
            } => {
                let sf = write_flow_expr(mir, name, start);
                if sf != WriteFlow::FallsThroughClean {
                    sf
                } else {
                    let ef = write_flow_expr(mir, name, end);
                    if ef != WriteFlow::FallsThroughClean {
                        ef
                    } else if var == name {
                        WriteFlow::FallsThroughClean
                    } else {
                        let (ext_read, self_read, _) =
                            scan_local_use_full(Some(mir), name, body, None);
                        if ext_read || self_read {
                            WriteFlow::MayReadInit
                        } else {
                            WriteFlow::FallsThroughClean
                        }
                    }
                }
            }
            _ => {
                let (r, m) =
                    scan_local_use_with_mir(Some(mir), name, core::slice::from_ref(s), None);
                if r || m {
                    WriteFlow::MayReadInit
                } else {
                    WriteFlow::FallsThroughClean
                }
            }
        };
        if f != WriteFlow::FallsThroughClean {
            return f;
        }
    }
    tail_expr.map_or(WriteFlow::FallsThroughClean, |te| {
        write_flow_expr(mir, name, te)
    })
}

fn initial_val_overwritten(
    mir: &MirModule,
    name: &str,
    rest: &[MirStmt],
    tail_expr: Option<&MirExpr>,
) -> bool {
    !matches!(
        write_flow_stmts_tail(mir, name, rest, tail_expr),
        WriteFlow::MayReadInit
    )
}

/// Scans `ss` (and optional trailing `tail_expr`) to determine whether local `target` is read
/// or mutated outside stripped `DebugGizmo` statements, respecting inner shadowing.
fn scan_local_use(target: &str, ss: &[MirStmt], tail_expr: Option<&MirExpr>) -> (bool, bool) {
    scan_local_use_with_mir(None, target, ss, tail_expr)
}

fn scan_local_use_with_mir(
    mir: Option<&MirModule>,
    target: &str,
    ss: &[MirStmt],
    tail_expr: Option<&MirExpr>,
) -> (bool, bool) {
    let (ext_read, self_read, mutated) = scan_local_use_full(mir, target, ss, tail_expr);
    (ext_read || self_read, mutated)
}

fn scan_local_use_full(
    mir: Option<&MirModule>,
    target: &str,
    ss: &[MirStmt],
    tail_expr: Option<&MirExpr>,
) -> (bool, bool, bool) {
    fn scan_lv(
        mir: Option<&MirModule>,
        lv: &MirLValue,
        target: &str,
        ext_read: &mut bool,
        self_read: &mut bool,
        mutated: &mut bool,
        is_compound: bool,
    ) {
        match lv {
            MirLValue::Local { name, .. } => {
                if name == target {
                    *mutated = true;
                    if is_compound {
                        *self_read = true;
                    }
                }
            }
            MirLValue::Field { base, .. } => {
                scan_lv(mir, base, target, ext_read, self_read, mutated, is_compound);
            }
            MirLValue::Index { base, index, .. } => {
                scan_expr(mir, index, target, ext_read, self_read, mutated);
                scan_lv(mir, base, target, ext_read, self_read, mutated, is_compound);
            }
            MirLValue::QueryCol { .. } | MirLValue::Res { .. } => {}
        }
    }
    fn scan_spawn(
        mir: Option<&MirModule>,
        sp: &MirSpawn,
        target: &str,
        ext_read: &mut bool,
        self_read: &mut bool,
        mutated: &mut bool,
    ) {
        for c in &sp.comps {
            for (_, e) in &c.field_writes {
                scan_expr(mir, e, target, ext_read, self_read, mutated);
            }
        }
        for ch in &sp.children {
            scan_spawn(mir, ch, target, ext_read, self_read, mutated);
        }
    }
    fn scan_query(
        mir: Option<&MirModule>,
        q: &MirQueryChain,
        target: &str,
        ext_read: &mut bool,
        self_read: &mut bool,
        mutated: &mut bool,
    ) {
        if let Some(nt) = &q.named_target {
            scan_expr(mir, nt, target, ext_read, self_read, mutated);
        }
        if let Some(et) = &q.entity_target {
            scan_expr(mir, et, target, ext_read, self_read, mutated);
        }
        if let Some(rt) = &q.relation_target {
            scan_expr(mir, &rt.target_expr, target, ext_read, self_read, mutated);
        }
        if let Some(flt) = &q.filter {
            scan_expr(mir, flt, target, ext_read, self_read, mutated);
        }
        match &q.sink {
            MirSink::Update { body, .. } | MirSink::ForEach { body } => {
                scan_stmts(mir, body, None, target, ext_read, self_read, mutated);
            }
            MirSink::Any { expr } => scan_expr(mir, expr, target, ext_read, self_read, mutated),
            MirSink::Reduce {
                init,
                acc_name,
                expr,
            } => {
                scan_expr(mir, init, target, ext_read, self_read, mutated);
                if acc_name != target {
                    scan_expr(mir, expr, target, ext_read, self_read, mutated);
                }
            }
            MirSink::SpawnBatch { var, item } => {
                if var != target {
                    scan_spawn(mir, item, target, ext_read, self_read, mutated);
                }
            }
            MirSink::Trigger {
                payload, target: t, ..
            } => {
                scan_expr(mir, payload, target, ext_read, self_read, mutated);
                if let Some(e) = t {
                    scan_expr(mir, e, target, ext_read, self_read, mutated);
                }
            }
            MirSink::SendMsg { payload, .. } => {
                scan_expr(mir, payload, target, ext_read, self_read, mutated);
            }
            MirSink::Count | MirSink::Despawn | MirSink::Single { .. } => {}
        }
    }
    fn scan_expr(
        mir: Option<&MirModule>,
        e: &MirExpr,
        target: &str,
        ext_read: &mut bool,
        self_read: &mut bool,
        mutated: &mut bool,
    ) {
        match e {
            MirExpr::Local { name, .. } => {
                if name == target {
                    *ext_read = true;
                }
            }
            MirExpr::QueryExpr(q) => scan_query(mir, q, target, ext_read, self_read, mutated),
            MirExpr::IfExpr {
                cond,
                then_body,
                then_val,
                else_body,
                else_val,
                ..
            } => {
                scan_expr(mir, cond, target, ext_read, self_read, mutated);
                scan_stmts(
                    mir,
                    then_body,
                    then_val.as_deref(),
                    target,
                    ext_read,
                    self_read,
                    mutated,
                );
                scan_stmts(
                    mir,
                    else_body,
                    else_val.as_deref(),
                    target,
                    ext_read,
                    self_read,
                    mutated,
                );
            }
            MirExpr::MatchExpr {
                scrutinee,
                scrutinee_ty,
                arms,
                ..
            } => {
                scan_expr(mir, scrutinee, target, ext_read, self_read, mutated);
                if let Some(m) = mir {
                    for idx in
                        reachable_match_arm_indices(m, scrutinee_ty, arms.iter().map(|a| &a.0))
                    {
                        let (pat, body, val) = &arms[idx];
                        if !pat_binds(pat, target) {
                            scan_stmts(
                                mir,
                                body,
                                val.as_deref(),
                                target,
                                ext_read,
                                self_read,
                                mutated,
                            );
                        }
                    }
                } else {
                    for (pat, body, val) in arms {
                        if !pat_binds(pat, target) {
                            scan_stmts(
                                mir,
                                body,
                                val.as_deref(),
                                target,
                                ext_read,
                                self_read,
                                mutated,
                            );
                        }
                    }
                }
            }
            MirExpr::Unary { expr, .. }
            | MirExpr::Cast { expr, .. }
            | MirExpr::Field { base: expr, .. }
            | MirExpr::Swizzle { base: expr, .. }
            | MirExpr::OptionSome { expr, .. }
            | MirExpr::InlineStrMethod { expr, .. }
            | MirExpr::GlobalTransformMethod { expr, .. }
            | MirExpr::FrameTimeWrappedSecs { period: expr, .. } => {
                scan_expr(mir, expr, target, ext_read, self_read, mutated)
            }
            MirExpr::Binary { lhs, rhs, .. }
            | MirExpr::Index {
                base: lhs,
                index: rhs,
                ..
            } => {
                scan_expr(mir, lhs, target, ext_read, self_read, mutated);
                scan_expr(mir, rhs, target, ext_read, self_read, mutated);
            }
            MirExpr::ConstructVec { elems, .. }
            | MirExpr::ConstructMat { elems }
            | MirExpr::ConstructArray { elems, .. }
            | MirExpr::ConstructTuple { elems, .. }
            | MirExpr::MathIntrinsic { args: elems, .. }
            | MirExpr::HelperFnCall { args: elems, .. } => {
                for a in elems {
                    scan_expr(mir, a, target, ext_read, self_read, mutated);
                }
            }
            MirExpr::ExternFnCall {
                args, param_modes, ..
            } => {
                for (idx, a) in args.iter().enumerate() {
                    if param_modes.get(idx).copied() == Some(ExternParamMode::RefMut) {
                        let mut cur = a;
                        loop {
                            match cur {
                                MirExpr::Field { base, .. } => cur = base,
                                MirExpr::Swizzle { base, indices, .. } if indices.len() == 1 => {
                                    cur = base;
                                }
                                MirExpr::Index { base, index, .. } => {
                                    scan_expr(mir, index, target, ext_read, self_read, mutated);
                                    cur = base;
                                }
                                MirExpr::Local { name, .. } if name == target => {
                                    *mutated = true;
                                    *ext_read = true;
                                    break;
                                }
                                _ => break,
                            }
                        }
                    }
                    scan_expr(mir, a, target, ext_read, self_read, mutated);
                }
            }
            MirExpr::ConstructStruct { field_writes, .. }
            | MirExpr::TaggedEnumLit { field_writes, .. } => {
                for (_, a) in field_writes {
                    scan_expr(mir, a, target, ext_read, self_read, mutated);
                }
            }
            MirExpr::OptionMethod { expr, default, .. } => {
                scan_expr(mir, expr, target, ext_read, self_read, mutated);
                if let Some(d) = default {
                    scan_expr(mir, d, target, ext_read, self_read, mutated);
                }
            }
            _ => {}
        }
    }
    fn scan_stmts(
        mir: Option<&MirModule>,
        ss: &[MirStmt],
        tail: Option<&MirExpr>,
        target: &str,
        ext_read: &mut bool,
        self_read: &mut bool,
        mutated: &mut bool,
    ) {
        for s in ss {
            match s {
                MirStmt::Let { name, expr, .. } => {
                    scan_expr(mir, expr, target, ext_read, self_read, mutated);
                    if name == target {
                        return;
                    }
                }
                MirStmt::LetPat {
                    pat,
                    expr,
                    else_body,
                    ..
                } => {
                    scan_expr(mir, expr, target, ext_read, self_read, mutated);
                    if let Some(eb) = else_body {
                        scan_stmts(mir, eb, None, target, ext_read, self_read, mutated);
                    }
                    if pat_binds(pat, target) {
                        return;
                    }
                }
                MirStmt::Assign {
                    target: lv,
                    op,
                    expr,
                } => {
                    scan_expr(mir, expr, target, ext_read, self_read, mutated);
                    scan_lv(
                        mir,
                        lv,
                        target,
                        ext_read,
                        self_read,
                        mutated,
                        *op != AssignOp::Assign,
                    );
                }
                MirStmt::Spawn(sp) => scan_spawn(mir, sp, target, ext_read, self_read, mutated),
                MirStmt::SpawnBatch {
                    var,
                    start,
                    end,
                    item,
                    ..
                } => {
                    scan_expr(mir, start, target, ext_read, self_read, mutated);
                    scan_expr(mir, end, target, ext_read, self_read, mutated);
                    if var != target {
                        scan_spawn(mir, item, target, ext_read, self_read, mutated);
                    }
                }
                MirStmt::Insert { entity, comps, .. } => {
                    scan_expr(mir, entity, target, ext_read, self_read, mutated);
                    for c in comps {
                        for (_, e) in &c.field_writes {
                            scan_expr(mir, e, target, ext_read, self_read, mutated);
                        }
                    }
                }
                MirStmt::Remove { entity, .. } | MirStmt::Despawn { entity } => {
                    scan_expr(mir, entity, target, ext_read, self_read, mutated)
                }
                MirStmt::AddRelation { src, dst, .. }
                | MirStmt::RemoveRelation { src, dst, .. } => {
                    scan_expr(mir, src, target, ext_read, self_read, mutated);
                    scan_expr(mir, dst, target, ext_read, self_read, mutated);
                }
                MirStmt::Trigger {
                    target: t, payload, ..
                } => {
                    if let Some(e) = t {
                        scan_expr(mir, e, target, ext_read, self_read, mutated);
                    }
                    scan_expr(mir, payload, target, ext_read, self_read, mutated);
                }
                MirStmt::SendMsg { payload, .. } => {
                    scan_expr(mir, payload, target, ext_read, self_read, mutated);
                }
                MirStmt::Log { args, .. } => {
                    for a in args {
                        scan_expr(mir, a, target, ext_read, self_read, mutated);
                    }
                }
                MirStmt::Assert { cond, .. } => {
                    scan_expr(mir, cond, target, ext_read, self_read, mutated);
                }
                MirStmt::Return(Some(e)) => {
                    scan_expr(mir, e, target, ext_read, self_read, mutated);
                }
                MirStmt::QueryChain(q) => {
                    scan_query(mir, q, target, ext_read, self_read, mutated);
                    if q.bind_result.as_deref() == Some(target) {
                        return;
                    }
                }
                MirStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    scan_expr(mir, cond, target, ext_read, self_read, mutated);
                    scan_stmts(mir, then_body, None, target, ext_read, self_read, mutated);
                    scan_stmts(mir, else_body, None, target, ext_read, self_read, mutated);
                }
                MirStmt::Match {
                    scrutinee,
                    scrutinee_ty,
                    arms,
                } => {
                    scan_expr(mir, scrutinee, target, ext_read, self_read, mutated);
                    if let Some(m) = mir {
                        for idx in
                            reachable_match_arm_indices(m, scrutinee_ty, arms.iter().map(|a| &a.0))
                        {
                            let (pat, body) = &arms[idx];
                            if !pat_binds(pat, target) {
                                scan_stmts(mir, body, None, target, ext_read, self_read, mutated);
                            }
                        }
                    } else {
                        for (pat, body) in arms {
                            if !pat_binds(pat, target) {
                                scan_stmts(mir, body, None, target, ext_read, self_read, mutated);
                            }
                        }
                    }
                }
                MirStmt::ForRange {
                    var,
                    start,
                    end,
                    body,
                    ..
                } => {
                    scan_expr(mir, start, target, ext_read, self_read, mutated);
                    scan_expr(mir, end, target, ext_read, self_read, mutated);
                    if var != target {
                        scan_stmts(mir, body, None, target, ext_read, self_read, mutated);
                    }
                }
                MirStmt::Break
                | MirStmt::Continue
                | MirStmt::Return(None)
                | MirStmt::SetState { .. }
                | MirStmt::StopPropagation
                | MirStmt::DebugGizmo { .. } => {}
            }
        }
        if let Some(t) = tail {
            scan_expr(mir, t, target, ext_read, self_read, mutated);
        }
    }
    let (mut ext_read, mut self_read, mut mutated) = (false, false, false);
    scan_stmts(
        mir,
        ss,
        tail_expr,
        target,
        &mut ext_read,
        &mut self_read,
        &mut mutated,
    );
    (ext_read, self_read, mutated)
}

/// Scans a query callback body for `MirStmt::Return` (stopping at nested `QueryChain`/`QueryExpr`)
/// and reports `(has_return, needs_block_label)` where `needs_block_label` is `true` if any
/// `return` occurs inside a nested `ForRange` loop.
fn scan_expr_returns(e: &MirExpr, in_loop: bool) -> (bool, bool) {
    fn or((a, b): (bool, bool), (c, d): (bool, bool)) -> (bool, bool) {
        (a || c, b || d)
    }
    match e {
        MirExpr::Unary { expr, .. }
        | MirExpr::Cast { expr, .. }
        | MirExpr::Field { base: expr, .. }
        | MirExpr::Swizzle { base: expr, .. }
        | MirExpr::OptionSome { expr, .. }
        | MirExpr::InlineStrMethod { expr, .. }
        | MirExpr::GlobalTransformMethod { expr, .. }
        | MirExpr::FrameTimeWrappedSecs { period: expr, .. } => scan_expr_returns(expr, in_loop),
        MirExpr::Binary { lhs, rhs, .. }
        | MirExpr::Index {
            base: lhs,
            index: rhs,
            ..
        } => or(
            scan_expr_returns(lhs, in_loop),
            scan_expr_returns(rhs, in_loop),
        ),
        MirExpr::ConstructVec { elems, .. }
        | MirExpr::ConstructMat { elems }
        | MirExpr::ConstructArray { elems, .. }
        | MirExpr::ConstructTuple { elems, .. }
        | MirExpr::MathIntrinsic { args: elems, .. }
        | MirExpr::ExternFnCall { args: elems, .. }
        | MirExpr::HelperFnCall { args: elems, .. } => {
            elems.iter().fold((false, false), |acc, a| {
                or(acc, scan_expr_returns(a, in_loop))
            })
        }
        MirExpr::ConstructStruct { field_writes, .. }
        | MirExpr::TaggedEnumLit { field_writes, .. } => {
            field_writes.iter().fold((false, false), |acc, (_, v)| {
                or(acc, scan_expr_returns(v, in_loop))
            })
        }
        MirExpr::OptionMethod { expr, default, .. } => or(
            scan_expr_returns(expr, in_loop),
            default
                .as_deref()
                .map_or((false, false), |d| scan_expr_returns(d, in_loop)),
        ),
        MirExpr::IfExpr {
            cond,
            then_body,
            then_val,
            else_body,
            else_val,
            ..
        } => {
            let mut r = scan_expr_returns(cond, in_loop);
            r = or(r, scan_callback_returns(then_body, in_loop));
            if let Some(v) = then_val {
                r = or(r, scan_expr_returns(v, in_loop));
            }
            r = or(r, scan_callback_returns(else_body, in_loop));
            if let Some(v) = else_val {
                r = or(r, scan_expr_returns(v, in_loop));
            }
            r
        }
        MirExpr::MatchExpr {
            scrutinee, arms, ..
        } => {
            let mut r = scan_expr_returns(scrutinee, in_loop);
            for (_, b, v) in arms {
                r = or(r, scan_callback_returns(b, in_loop));
                if let Some(x) = v {
                    r = or(r, scan_expr_returns(x, in_loop));
                }
            }
            r
        }
        MirExpr::QueryExpr(_) => (false, false),
        _ => (false, false),
    }
}

fn scan_callback_returns(ss: &[MirStmt], in_loop: bool) -> (bool, bool) {
    fn or((a, b): (bool, bool), (c, d): (bool, bool)) -> (bool, bool) {
        (a || c, b || d)
    }
    let scan_e = scan_expr_returns;
    let mut acc = (false, false);
    for s in ss {
        let cur = match s {
            MirStmt::Return(_) => (true, in_loop),
            MirStmt::Let { expr, .. }
            | MirStmt::Assign { expr, .. }
            | MirStmt::SendMsg { payload: expr, .. }
            | MirStmt::Assert { cond: expr, .. } => scan_e(expr, in_loop),
            MirStmt::LetPat {
                expr, else_body, ..
            } => {
                let mut r = scan_e(expr, in_loop);
                if let Some(eb) = else_body {
                    r = or(r, scan_callback_returns(eb, in_loop));
                }
                r
            }
            MirStmt::SpawnBatch { start, end, .. } => {
                or(scan_e(start, in_loop), scan_e(end, in_loop))
            }
            MirStmt::Insert { entity, comps, .. } => {
                let mut r = scan_e(entity, in_loop);
                for c in comps {
                    for (_, e) in &c.field_writes {
                        r = or(r, scan_e(e, in_loop));
                    }
                }
                r
            }
            MirStmt::Remove { entity, .. } | MirStmt::Despawn { entity } => scan_e(entity, in_loop),
            MirStmt::AddRelation { src, dst, .. } | MirStmt::RemoveRelation { src, dst, .. } => {
                or(scan_e(src, in_loop), scan_e(dst, in_loop))
            }
            MirStmt::Trigger {
                target, payload, ..
            } => or(
                target
                    .as_ref()
                    .map_or((false, false), |t| scan_e(t, in_loop)),
                scan_e(payload, in_loop),
            ),
            MirStmt::Log { args, .. } => args
                .iter()
                .fold((false, false), |a, x| or(a, scan_e(x, in_loop))),
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => or(
                scan_e(cond, in_loop),
                or(
                    scan_callback_returns(then_body, in_loop),
                    scan_callback_returns(else_body, in_loop),
                ),
            ),
            MirStmt::Match {
                scrutinee, arms, ..
            } => {
                let mut r = scan_e(scrutinee, in_loop);
                for (_, b) in arms {
                    r = or(r, scan_callback_returns(b, in_loop));
                }
                r
            }
            MirStmt::ForRange {
                start, end, body, ..
            } => or(
                or(scan_e(start, in_loop), scan_e(end, in_loop)),
                scan_callback_returns(body, true),
            ),
            MirStmt::QueryChain(_)
            | MirStmt::Spawn(_)
            | MirStmt::Break
            | MirStmt::Continue
            | MirStmt::SetState { .. }
            | MirStmt::StopPropagation
            | MirStmt::DebugGizmo { .. } => (false, false),
        };
        acc = or(acc, cur);
    }
    acc
}

/// Returns `true` if `sp` or any descendant attaches template observers via `observe(...)`.
fn spawn_tree_has_observers(sp: &MirSpawn) -> bool {
    !sp.observers.is_empty() || spawn_descendants_have_observers(sp)
}

/// Returns `true` if any descendant inside `sp.children` attaches template observers.
fn spawn_descendants_have_observers(sp: &MirSpawn) -> bool {
    sp.children.iter().any(spawn_tree_has_observers)
}

/// Returns `true` when any statement in `stmts` (recursing through branches/loops/queries) invokes `stop_propagation()`.
fn stmts_have_stop_prop(stmts: &[MirStmt]) -> bool {
    stmts.iter().any(|s| match s {
        MirStmt::StopPropagation => true,
        MirStmt::If {
            then_body,
            else_body,
            ..
        } => stmts_have_stop_prop(then_body) || stmts_have_stop_prop(else_body),
        MirStmt::Match { arms, .. } => arms.iter().any(|(_, b)| stmts_have_stop_prop(b)),
        MirStmt::ForRange { body, .. } => stmts_have_stop_prop(body),
        MirStmt::LetPat {
            else_body: Some(eb),
            ..
        } => stmts_have_stop_prop(eb),
        MirStmt::QueryChain(q) => match &q.sink {
            MirSink::Update { body, .. } | MirSink::ForEach { body } => stmts_have_stop_prop(body),
            _ => false,
        },
        _ => false,
    })
}

/// Returns `true` if `var` is read inside a `MirSpawn` tree.
fn spawn_uses_local(sp: &MirSpawn, var: &str) -> bool {
    let mut read = false;
    for c in &sp.comps {
        for (_, e) in &c.field_writes {
            let (r, _) = scan_local_use(var, &[], Some(e));
            read |= r;
        }
    }
    for ch in &sp.children {
        read |= spawn_uses_local(ch, var);
    }
    read
}

/// Returns `true` when `ty` maps to a non-`Copy` (`Clone`-only) Rust type in transpiled output.
fn is_clone_only_ty(ty: &MirType) -> bool {
    match ty {
        MirType::Struct { name, fields, .. } => {
            matches!(
                name.as_str(),
                "EntityName" | "ChildOf" | "AppExit" | "SurfaceAssets"
            ) || fields
                .iter()
                .any(|f| !f.is_padding && is_clone_only_ty(&f.ty))
        }
        MirType::Option(inner) | MirType::Array(inner, _) => is_clone_only_ty(inner),
        MirType::Tuple(elems) => elems.iter().any(is_clone_only_ty),
        _ => false,
    }
}

/// Outer non-`Copy` resources, query columns, `Clone`-only locals, and system-param reads captured inside `spawn_batch`.
#[derive(Default)]
struct SpawnCaptures<'a> {
    res: BTreeSet<u32>,
    cols: BTreeSet<(u32, u32)>,
    locals: BTreeSet<String>,
    exprs: Vec<(usize, &'a MirExpr)>,
}

/// Collects non-`Copy` captures inside `MirSpawn` for `'static` `spawn_batch` snapshotting.
fn collect_spawn_captures<'a>(
    sp: &'a MirSpawn,
    is_hoisted: &dyn Fn(u32, u32) -> bool,
    out: &mut SpawnCaptures<'a>,
) {
    fn add_pat_binds(pat: &MirPattern, bound: &mut HashSet<String>, added: &mut Vec<String>) {
        match pat {
            MirPattern::Binding(b) => {
                if bound.insert(b.clone()) {
                    added.push(b.clone());
                }
            }
            MirPattern::Some { binding, inner } => {
                if let Some(b) = binding
                    && bound.insert(b.clone())
                {
                    added.push(b.clone());
                }
                add_pat_binds(inner, bound, added);
            }
            MirPattern::Tuple(ps) => {
                for p in ps {
                    add_pat_binds(p, bound, added);
                }
            }
            MirPattern::VariantStruct { bindings, .. } => {
                for (_, b, ..) in bindings {
                    if bound.insert(b.clone()) {
                        added.push(b.clone());
                    }
                }
            }
            _ => {}
        }
    }
    fn walk<'a>(
        e: &'a MirExpr,
        is_hoisted: &dyn Fn(u32, u32) -> bool,
        bound: &mut HashSet<String>,
        out: &mut SpawnCaptures<'a>,
    ) {
        match e {
            MirExpr::Local { name, ty } => {
                if !bound.contains(name) && is_clone_only_ty(ty) {
                    out.locals.insert(name.clone());
                }
            }
            MirExpr::ResRead { res_idx, .. } => {
                out.res.insert(*res_idx);
            }
            MirExpr::QueryColRead {
                query_idx,
                term_idx,
                ..
            } => {
                out.cols.insert((*query_idx, *term_idx));
            }
            MirExpr::QueryOptIsSome {
                query_idx,
                term_idx,
                ..
            } => {
                if !is_hoisted(*query_idx, *term_idx) {
                    out.cols.insert((*query_idx, *term_idx));
                }
            }
            MirExpr::InputMethod { .. }
            | MirExpr::InState { .. }
            | MirExpr::EventPayload(_)
            | MirExpr::EventTarget => {
                out.exprs.push((e as *const MirExpr as usize, e));
            }
            MirExpr::Field { base, .. } => {
                if let MirExpr::ResRead { .. } = &**base
                    && matches!(base.ty(), MirType::Struct { name, .. } if matches!(name.as_str(), "FrameTime" | "InputSnapshot"))
                {
                    out.exprs.push((e as *const MirExpr as usize, e));
                } else {
                    walk(base, is_hoisted, bound, out);
                }
            }
            MirExpr::Unary { expr, .. }
            | MirExpr::Cast { expr, .. }
            | MirExpr::Swizzle { base: expr, .. }
            | MirExpr::OptionSome { expr, .. }
            | MirExpr::InlineStrMethod { expr, .. }
            | MirExpr::GlobalTransformMethod { expr, .. }
            | MirExpr::FrameTimeWrappedSecs { period: expr, .. } => {
                walk(expr, is_hoisted, bound, out)
            }
            MirExpr::Binary { lhs, rhs, .. }
            | MirExpr::Index {
                base: lhs,
                index: rhs,
                ..
            } => {
                walk(lhs, is_hoisted, bound, out);
                walk(rhs, is_hoisted, bound, out);
            }
            MirExpr::ConstructVec { elems, .. }
            | MirExpr::ConstructMat { elems }
            | MirExpr::ConstructArray { elems, .. }
            | MirExpr::ConstructTuple { elems, .. }
            | MirExpr::MathIntrinsic { args: elems, .. }
            | MirExpr::ExternFnCall { args: elems, .. }
            | MirExpr::HelperFnCall { args: elems, .. } => {
                for a in elems {
                    walk(a, is_hoisted, bound, out);
                }
            }
            MirExpr::ConstructStruct { field_writes, .. }
            | MirExpr::TaggedEnumLit { field_writes, .. } => {
                for (_, a) in field_writes {
                    walk(a, is_hoisted, bound, out);
                }
            }
            MirExpr::OptionMethod {
                kind,
                expr,
                default,
                ..
            } => {
                if matches!(kind, OptionMethodKind::IsSome | OptionMethodKind::IsNone)
                    && let MirExpr::QueryColRead {
                        query_idx,
                        term_idx,
                        is_opt: true,
                        ..
                    } = &**expr
                    && is_hoisted(*query_idx, *term_idx)
                {
                } else {
                    walk(expr, is_hoisted, bound, out);
                }
                if let Some(d) = default {
                    walk(d, is_hoisted, bound, out);
                }
            }
            MirExpr::IfExpr {
                cond,
                then_body,
                then_val,
                else_body,
                else_val,
                ..
            } => {
                walk(cond, is_hoisted, bound, out);
                let mut then_added = Vec::new();
                for s in then_body {
                    walk_stmt(s, is_hoisted, bound, &mut then_added, out);
                }
                if let Some(v) = then_val {
                    walk(v, is_hoisted, bound, out);
                }
                for n in then_added {
                    bound.remove(&n);
                }
                let mut else_added = Vec::new();
                for s in else_body {
                    walk_stmt(s, is_hoisted, bound, &mut else_added, out);
                }
                if let Some(v) = else_val {
                    walk(v, is_hoisted, bound, out);
                }
                for n in else_added {
                    bound.remove(&n);
                }
            }
            MirExpr::MatchExpr {
                scrutinee, arms, ..
            } => {
                walk(scrutinee, is_hoisted, bound, out);
                for (pat, b, v) in arms {
                    let mut added = Vec::new();
                    add_pat_binds(pat, bound, &mut added);
                    for s in b {
                        walk_stmt(s, is_hoisted, bound, &mut added, out);
                    }
                    if let Some(x) = v {
                        walk(x, is_hoisted, bound, out);
                    }
                    for n in added {
                        bound.remove(&n);
                    }
                }
            }
            _ => {}
        }
    }
    fn walk_stmt<'a>(
        s: &'a MirStmt,
        is_hoisted: &dyn Fn(u32, u32) -> bool,
        bound: &mut HashSet<String>,
        block_added: &mut Vec<String>,
        out: &mut SpawnCaptures<'a>,
    ) {
        match s {
            MirStmt::Let { name, expr, .. } => {
                walk(expr, is_hoisted, bound, out);
                if bound.insert(name.clone()) {
                    block_added.push(name.clone());
                }
            }
            MirStmt::LetPat {
                pat,
                expr,
                else_body,
                ..
            } => {
                walk(expr, is_hoisted, bound, out);
                if let Some(eb) = else_body {
                    let mut else_added = Vec::new();
                    for x in eb {
                        walk_stmt(x, is_hoisted, bound, &mut else_added, out);
                    }
                    for n in else_added {
                        bound.remove(&n);
                    }
                }
                add_pat_binds(pat, bound, block_added);
            }
            MirStmt::Assign { expr, .. } | MirStmt::Return(Some(expr)) => {
                walk(expr, is_hoisted, bound, out)
            }
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                walk(cond, is_hoisted, bound, out);
                for body in [then_body, else_body] {
                    let mut added = Vec::new();
                    for x in body {
                        walk_stmt(x, is_hoisted, bound, &mut added, out);
                    }
                    for n in added {
                        bound.remove(&n);
                    }
                }
            }
            MirStmt::Match {
                scrutinee, arms, ..
            } => {
                walk(scrutinee, is_hoisted, bound, out);
                for (pat, b) in arms {
                    let mut added = Vec::new();
                    add_pat_binds(pat, bound, &mut added);
                    for x in b {
                        walk_stmt(x, is_hoisted, bound, &mut added, out);
                    }
                    for n in added {
                        bound.remove(&n);
                    }
                }
            }
            MirStmt::ForRange {
                var,
                start,
                end,
                body,
                ..
            } => {
                walk(start, is_hoisted, bound, out);
                walk(end, is_hoisted, bound, out);
                let pushed = bound.insert(var.clone());
                let mut added = Vec::new();
                for x in body {
                    walk_stmt(x, is_hoisted, bound, &mut added, out);
                }
                for n in added {
                    bound.remove(&n);
                }
                if pushed {
                    bound.remove(var);
                }
            }
            _ => {}
        }
    }
    let mut bound = HashSet::new();
    for c in &sp.comps {
        for (_, e) in &c.field_writes {
            walk(e, is_hoisted, &mut bound, out);
        }
    }
    for ch in &sp.children {
        collect_spawn_captures(ch, is_hoisted, out);
    }
}

/// Returns `true` when `expr` is a simple lvalue-like read that can be referenced multiple times cheaply.
fn is_simple_place(expr: &MirExpr) -> bool {
    match expr {
        MirExpr::Local { .. }
        | MirExpr::QueryColRead { .. }
        | MirExpr::ResRead { .. }
        | MirExpr::EventPayload(_) => true,
        MirExpr::Field { base, .. } => is_simple_place(base),
        _ => false,
    }
}

/// Strips redundant matched outer parentheses around an expression string.
fn unp(mut s: &str) -> &str {
    while let Some(inner) = s.strip_prefix('(').and_then(|x| x.strip_suffix(')')) {
        if inner.is_empty() {
            return s;
        }
        let (mut d, mut in_str, mut esc, mut top_comma, mut ok) = (0i32, false, false, false, true);
        each! {inner.as_bytes(), &c => {
            on! {in_str, { if esc { esc = false; } else if c == b'\\' { esc = true; } else if c == b'"' { in_str = false; } continue; }};
            match c {
                b'"' => in_str = true,
                b'(' | b'[' | b'{' => d += 1,
                b')' | b']' | b'}' => { d -= 1; on! {d < 0, { ok = false; break; }}; }
                b',' if d == 0 => top_comma = true,
                _ => {}
            }
        }};
        on! {!ok || top_comma, return s};
        s = inner;
    }
    s
}

/// Returns `true` if `s` is already an atomic postfix-safe Rust expression (needs no parens before `.`, `as`, or unary).
fn is_atomic(s: &str) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    let mut depth = 0i32;
    let mut in_str = false;
    let mut esc = false;
    for &b in bytes {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'(' | b'[' | b'{' => {
                if depth == 0 && b == b'{' {
                    return false;
                }
                depth += 1;
            }
            b')' | b']' | b'}' => depth -= 1,
            b' ' | b'\t' | b'\n' | b';' | b'+' | b'-' | b'*' | b'/' | b'%' | b'=' | b'!' | b'<'
            | b'>' | b'&' | b'|' | b'^'
                if depth == 0 =>
            {
                return false;
            }
            _ => {}
        }
    }
    depth == 0
}

/// Wraps `s` in parentheses only when needed for method calls, casts, or unary operators.
fn atom(s: &str) -> String {
    let u = unp(s);
    if is_atomic(u) {
        u.to_owned()
    } else {
        f! {"({u})"}
    }
}

/// Rust binary operator precedence table (higher binds tighter).
fn bin_prec(op: BinOp) -> u8 {
    match op {
        BinOp::Or => 1,
        BinOp::And => 2,
        BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => 3,
        BinOp::BitOr => 4,
        BinOp::BitXor => 5,
        BinOp::BitAnd => 6,
        BinOp::Shl | BinOp::Shr => 7,
        BinOp::Add | BinOp::Sub => 8,
        BinOp::Mul | BinOp::Div | BinOp::Rem => 9,
    }
}

fn bin_aop(op: BinOp) -> Option<&'static str> {
    cases! { op as usize; 0..=4 => AOPS.split(' ').nth(op as usize + 1), 13..=17 => AOPS.split(' ').nth(op as usize - 7), _ => None }
}
fn is_zero_def(ty: &MirType, bs: &[u8], off: usize) -> bool {
    cases! { ty; MirType::Bool | MirType::U8 | MirType::I8 | MirType::U16 | MirType::I16 | MirType::U32 | MirType::I32 | MirType::U64 | MirType::I64 | MirType::Usize | MirType::F32 | MirType::F64 | MirType::Vec2 | MirType::Vec3 | MirType::Vec4 | MirType::InlineStr(_) => bs.get(off..off + ty.size() as usize).is_none_or(|sl| sl.iter().all(|&b| b == 0)), _ => false }
}
fn tup(mut xs: Vec<String>) -> String {
    cases! { xs.len(); 0 => "()".into(), 1 => xs.remove(0), _ => f! {"({})", xs.join(", ")} }
}
fn q_mut(q: &MirQueryChain) -> bool {
    each! {&q.terms, t => on! {matches!(t.access, MirQueryAccess::Write | MirQueryAccess::OptWrite), return q.entity_target.is_some() || !matches!(q.sink, MirSink::Count | MirSink::Any { .. } | MirSink::Reduce { .. })}};
    false
}

/// Maps a `MirQueryChain` to its inline Bevy `Query<...>` type string.
fn query_ty(q: &MirQueryChain, force_ent: bool) -> String {
    let (d, f) = query_df_parts(q, force_ent);
    match f {
        Some(flt) => f! {"Query<{d}, {flt}>"},
        None => f! {"Query<{d}>"},
    }
}

fn single_ty(q: &MirQueryChain, force_ent: bool) -> String {
    let (d, f) = query_df_parts(q, force_ent);
    match f {
        Some(flt) => f! {"Option<Single<{d}, {flt}>>"},
        None => f! {"Option<Single<{d}>>"},
    }
}

fn query_df_parts(q: &MirQueryChain, force_ent: bool) -> (String, Option<String>) {
    let (mut data, mut flts) = (Vec::new(), Vec::new());
    on! {force_ent && !q.terms.iter().any(|t| t.access == MirQueryAccess::Entity), data.push("Entity".into())};
    each! {&q.terms, t => {
        let ty = comp_rn_ident(&t.comp_name);
        cases! { t.access;
            MirQueryAccess::Entity => data.push("Entity".into()),
            MirQueryAccess::Read => push! {data, "&{ty}"},
            MirQueryAccess::Write => push! {data, "&mut {ty}"},
            MirQueryAccess::OptRead => push! {data, "Option<&{ty}>"},
            MirQueryAccess::OptWrite => push! {data, "Option<&mut {ty}>"},
            MirQueryAccess::With => push! {flts, "With<{ty}>"},
            MirQueryAccess::Without => push! {flts, "Without<{ty}>"},
            MirQueryAccess::Changed => push! {flts, "Changed<{ty}>"},
            MirQueryAccess::Added => push! {flts, "Added<{ty}>"},
        }
    }};
    let d = tup(data);
    let flt = match flts.len() {
        0 => None,
        1 => Some(flts.remove(0)),
        _ => Some(f! {"({})", flts.join(", ")}),
    };
    (d, flt)
}

fn is_native_single(q: &MirQueryChain, has_pset: bool) -> bool {
    matches!(q.sink, MirSink::Single { .. })
        && !has_pset
        && q.named_target.is_none()
        && q.entity_target.is_none()
        && q.relation_target.is_none()
        && q.filter.is_none()
}

fn emit_native_single_expr(q: &MirQueryChain, qv: &str) -> String {
    let src_terms: Vec<_> = q.terms.iter().filter(|t| t.binding.is_some()).collect();
    if src_terms.len() == 1 {
        let t = src_terms[0];
        let body = match t.access {
            MirQueryAccess::Entity => "**s".to_owned(),
            MirQueryAccess::OptRead | MirQueryAccess::OptWrite => {
                let fn_name = iff! {is_clone_only_ty(&t.ty), "cloned", "copied"};
                f! {"(**s).{fn_name}()"}
            }
            _ => {
                if is_clone_only_ty(&t.ty) {
                    "(**s).clone()".to_owned()
                } else {
                    "***s".to_owned()
                }
            }
        };
        return f! {"{qv}.as_ref().map(|s| {body})"};
    }
    let pats: Vec<String> = (0..src_terms.len()).map(|i| f! {"s{i}"}).collect();
    let elems: Vec<String> = src_terms
        .iter()
        .enumerate()
        .map(|(i, t)| match t.access {
            MirQueryAccess::Entity => pats[i].clone(),
            MirQueryAccess::OptRead | MirQueryAccess::OptWrite => {
                let fn_name = iff! {is_clone_only_ty(&t.ty), "cloned", "copied"};
                f! {"{}.{fn_name}()", pats[i]}
            }
            _ => {
                if is_clone_only_ty(&t.ty) {
                    f! {"{}.clone()", pats[i]}
                } else {
                    f! {"*{}", pats[i]}
                }
            }
        })
        .collect();
    f! {"{qv}.as_ref().map(|s| {{ let ({}) = **s; ({}) }})", pats.join(", "), elems.join(", ")}
}

fn emit_fallback_single_val(c: &TranspileCtx<'_>, q: &MirQueryChain) -> String {
    let qi = q.query_idx;
    let elems: Vec<String> = q
        .terms
        .iter()
        .filter(|t| t.binding.is_some())
        .map(|t| match t.access {
            MirQueryAccess::Entity => c.ent_var(qi).to_owned(),
            MirQueryAccess::OptRead | MirQueryAccess::OptWrite => {
                let cv = c.col_var(qi, t.term_idx.unwrap_or(0));
                let fn_name = iff! {is_clone_only_ty(&t.ty), "cloned", "copied"};
                f! {"{cv}.{fn_name}()"}
            }
            _ => {
                let cv = c.col_var(qi, t.term_idx.unwrap_or(0));
                if is_clone_only_ty(&t.ty) {
                    f! {"{cv}.clone()"}
                } else {
                    f! {"*{cv}"}
                }
            }
        })
        .collect();
    if elems.len() == 1 {
        elems.into_iter().next().unwrap_or_default()
    } else {
        f! {"({})", elems.join(", ")}
    }
}

fn query_is_par_in_rust(q: &MirQueryChain) -> bool {
    q.entity_target.is_none()
        && q.relation_target.is_none()
        && !q.is_message
        && q.parallel
        && matches!(q.sink, MirSink::Update { .. } | MirSink::Count)
}

fn compute_fuel_helpers(mir: &MirModule) -> HashSet<String> {
    let mut fuel_helpers = HashSet::new();
    loop {
        let mut changed = false;
        for hf in &mir.helper_fns {
            if !fuel_helpers.contains(&hf.name)
                && has_dynamic_for_or_fuel_helper(&hf.body, &fuel_helpers, true)
            {
                fuel_helpers.insert(hf.name.clone());
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    fuel_helpers
}

fn expr_uses_fuel(expr: &MirExpr, fuel_helpers: &HashSet<String>) -> bool {
    has_dynamic_for_or_fuel_helper(&[MirStmt::Return(Some(expr.clone()))], fuel_helpers, true)
}

fn has_dynamic_for_or_fuel_helper(
    ss: &[MirStmt],
    fuel_helpers: &HashSet<String>,
    include_seq_queries: bool,
) -> bool {
    fn in_spawn(sp: &MirSpawn, fh: &HashSet<String>, seq_q: bool) -> bool {
        sp.comps
            .iter()
            .any(|c| c.field_writes.iter().any(|(_, e)| in_expr(e, fh, seq_q)))
            || sp.children.iter().any(|ch| in_spawn(ch, fh, seq_q))
    }
    fn in_query(q: &MirQueryChain, fh: &HashSet<String>, seq_q: bool) -> bool {
        let is_par = query_is_par_in_rust(q);
        if q.entity_target
            .as_ref()
            .is_some_and(|e| in_expr(e, fh, seq_q))
            || q.relation_target
                .as_ref()
                .is_some_and(|rt| in_expr(&rt.target_expr, fh, seq_q))
        {
            return true;
        }
        if seq_q
            && !is_par
            && (q
                .named_target
                .as_ref()
                .is_some_and(|e| in_expr(e, fh, seq_q))
                || q.filter.as_ref().is_some_and(|e| in_expr(e, fh, seq_q)))
        {
            return true;
        }
        match &q.sink {
            MirSink::Update { body, .. } | MirSink::ForEach { body } => {
                seq_q && !is_par && has_dynamic_for_or_fuel_helper(body, fh, seq_q)
            }
            MirSink::Any { expr } => seq_q && in_expr(expr, fh, seq_q),
            MirSink::Reduce { init, expr, .. } => {
                in_expr(init, fh, seq_q) || (seq_q && in_expr(expr, fh, seq_q))
            }
            MirSink::SpawnBatch { item, .. } => seq_q && in_spawn(item, fh, seq_q),
            MirSink::Trigger {
                payload, target, ..
            } => {
                seq_q
                    && (in_expr(payload, fh, seq_q)
                        || target.as_ref().is_some_and(|t| in_expr(t, fh, seq_q)))
            }
            MirSink::SendMsg { payload, .. } => seq_q && in_expr(payload, fh, seq_q),
            MirSink::Count | MirSink::Single { .. } | MirSink::Despawn => false,
        }
    }
    fn in_lvalue(lv: &MirLValue, fh: &HashSet<String>, seq_q: bool) -> bool {
        match lv {
            MirLValue::Field { base, .. } => in_lvalue(base, fh, seq_q),
            MirLValue::Index { base, index, .. } => {
                in_lvalue(base, fh, seq_q) || in_expr(index, fh, seq_q)
            }
            _ => false,
        }
    }
    fn in_expr(e: &MirExpr, fh: &HashSet<String>, seq_q: bool) -> bool {
        match e {
            MirExpr::HelperFnCall { name, args, .. } => {
                fh.contains(name) || args.iter().any(|a| in_expr(a, fh, seq_q))
            }
            MirExpr::IfExpr {
                cond,
                then_body,
                then_val,
                else_body,
                else_val,
                ..
            } => {
                in_expr(cond, fh, seq_q)
                    || has_dynamic_for_or_fuel_helper(then_body, fh, seq_q)
                    || then_val.as_deref().is_some_and(|v| in_expr(v, fh, seq_q))
                    || has_dynamic_for_or_fuel_helper(else_body, fh, seq_q)
                    || else_val.as_deref().is_some_and(|v| in_expr(v, fh, seq_q))
            }
            MirExpr::MatchExpr {
                scrutinee, arms, ..
            } => {
                in_expr(scrutinee, fh, seq_q)
                    || arms.iter().any(|(_, b, v)| {
                        has_dynamic_for_or_fuel_helper(b, fh, seq_q)
                            || v.as_deref().is_some_and(|x| in_expr(x, fh, seq_q))
                    })
            }
            MirExpr::Unary { expr, .. }
            | MirExpr::Cast { expr, .. }
            | MirExpr::Field { base: expr, .. }
            | MirExpr::Swizzle { base: expr, .. }
            | MirExpr::OptionSome { expr, .. }
            | MirExpr::InlineStrMethod { expr, .. }
            | MirExpr::GlobalTransformMethod { expr, .. }
            | MirExpr::FrameTimeWrappedSecs { period: expr, .. } => in_expr(expr, fh, seq_q),
            MirExpr::Binary { lhs, rhs, .. }
            | MirExpr::Index {
                base: lhs,
                index: rhs,
                ..
            } => in_expr(lhs, fh, seq_q) || in_expr(rhs, fh, seq_q),
            MirExpr::ConstructVec { elems, .. }
            | MirExpr::ConstructMat { elems }
            | MirExpr::ConstructArray { elems, .. }
            | MirExpr::ConstructTuple { elems, .. }
            | MirExpr::MathIntrinsic { args: elems, .. }
            | MirExpr::ExternFnCall { args: elems, .. } => {
                elems.iter().any(|a| in_expr(a, fh, seq_q))
            }
            MirExpr::ConstructStruct { field_writes, .. }
            | MirExpr::TaggedEnumLit { field_writes, .. } => {
                field_writes.iter().any(|(_, v)| in_expr(v, fh, seq_q))
            }
            MirExpr::OptionMethod { expr, default, .. } => {
                in_expr(expr, fh, seq_q)
                    || default.as_deref().is_some_and(|d| in_expr(d, fh, seq_q))
            }
            MirExpr::QueryExpr(q) => in_query(q, fh, seq_q),
            _ => false,
        }
    }
    ss.iter().any(|s| match s {
        MirStmt::ForRange {
            static_trip_count: None,
            ..
        } => true,
        MirStmt::ForRange {
            start, end, body, ..
        } => {
            in_expr(start, fuel_helpers, include_seq_queries)
                || in_expr(end, fuel_helpers, include_seq_queries)
                || has_dynamic_for_or_fuel_helper(body, fuel_helpers, include_seq_queries)
        }
        MirStmt::If {
            cond,
            then_body,
            else_body,
        } => {
            in_expr(cond, fuel_helpers, include_seq_queries)
                || has_dynamic_for_or_fuel_helper(then_body, fuel_helpers, include_seq_queries)
                || has_dynamic_for_or_fuel_helper(else_body, fuel_helpers, include_seq_queries)
        }
        MirStmt::Match {
            scrutinee, arms, ..
        } => {
            in_expr(scrutinee, fuel_helpers, include_seq_queries)
                || arms.iter().any(|(_, b)| {
                    has_dynamic_for_or_fuel_helper(b, fuel_helpers, include_seq_queries)
                })
        }
        MirStmt::Let { expr, .. } | MirStmt::Return(Some(expr)) => {
            in_expr(expr, fuel_helpers, include_seq_queries)
        }
        MirStmt::Assign { target, expr, .. } => {
            in_lvalue(target, fuel_helpers, include_seq_queries)
                || in_expr(expr, fuel_helpers, include_seq_queries)
        }
        MirStmt::LetPat {
            expr, else_body, ..
        } => {
            in_expr(expr, fuel_helpers, include_seq_queries)
                || else_body.as_deref().is_some_and(|b| {
                    has_dynamic_for_or_fuel_helper(b, fuel_helpers, include_seq_queries)
                })
        }
        MirStmt::QueryChain(q) => in_query(q, fuel_helpers, include_seq_queries),
        MirStmt::Spawn(sp) => in_spawn(sp, fuel_helpers, include_seq_queries),
        MirStmt::SpawnBatch {
            start, end, item, ..
        } => {
            in_expr(start, fuel_helpers, include_seq_queries)
                || in_expr(end, fuel_helpers, include_seq_queries)
                || in_spawn(item, fuel_helpers, include_seq_queries)
        }
        MirStmt::Insert { entity, comps, .. } => {
            in_expr(entity, fuel_helpers, include_seq_queries)
                || comps.iter().any(|c| {
                    c.field_writes
                        .iter()
                        .any(|(_, e)| in_expr(e, fuel_helpers, include_seq_queries))
                })
        }
        MirStmt::Remove { entity, .. } | MirStmt::Despawn { entity } => {
            in_expr(entity, fuel_helpers, include_seq_queries)
        }
        MirStmt::AddRelation { src, dst, .. } | MirStmt::RemoveRelation { src, dst, .. } => {
            in_expr(src, fuel_helpers, include_seq_queries)
                || in_expr(dst, fuel_helpers, include_seq_queries)
        }
        MirStmt::Trigger {
            payload, target, ..
        } => {
            in_expr(payload, fuel_helpers, include_seq_queries)
                || target
                    .as_ref()
                    .is_some_and(|t| in_expr(t, fuel_helpers, include_seq_queries))
        }
        MirStmt::SendMsg { payload, .. } => in_expr(payload, fuel_helpers, include_seq_queries),
        MirStmt::Log { args, .. } => args
            .iter()
            .any(|a| in_expr(a, fuel_helpers, include_seq_queries)),
        MirStmt::Assert { cond, .. } => in_expr(cond, fuel_helpers, include_seq_queries),
        MirStmt::SetState { .. }
        | MirStmt::Break
        | MirStmt::Continue
        | MirStmt::Return(None)
        | MirStmt::StopPropagation
        | MirStmt::DebugGizmo { .. } => false,
    })
}

fn is_sync_lvalue(ctx: &TranspileCtx<'_>, target: &MirLValue) -> bool {
    match target {
        MirLValue::QueryCol { ty, .. } => match ty {
            MirType::Struct { name, .. }
            | MirType::Enum { name, .. }
            | MirType::TaggedEnum { name, .. } => ctx.is_sync_comp(name),
            _ => false,
        },
        MirLValue::Field { base, .. } | MirLValue::Index { base, .. } => is_sync_lvalue(ctx, base),
        MirLValue::Local { .. } | MirLValue::Res { .. } => false,
    }
}

fn kratu_gamepad_button_to_bevy(bit: u32) -> Option<&'static str> {
    const BTNS: [&str; 12] = [
        "GamepadButton::South",
        "GamepadButton::East",
        "GamepadButton::West",
        "GamepadButton::North",
        "GamepadButton::LeftTrigger",
        "GamepadButton::RightTrigger",
        "GamepadButton::DPadUp",
        "GamepadButton::DPadDown",
        "GamepadButton::DPadLeft",
        "GamepadButton::DPadRight",
        "GamepadButton::Start",
        "GamepadButton::Select",
    ];
    BTNS.get(bit as usize).copied()
}

fn tagged_enum_info<'a>(
    mir: &'a MirModule,
    sty: &'a MirType,
) -> Option<(&'a str, &'a [MirEnumVariant])> {
    match sty {
        MirType::TaggedEnum { name, variants, .. } => Some((name.as_str(), variants.as_slice())),
        MirType::Struct { name, .. } => mir
            .components
            .iter()
            .find(|c| c.name == *name)
            .and_then(|c| c.tagged_variants.as_deref())
            .map(|vs| (name.as_str(), vs)),
        _ => None,
    }
}

fn enum_info<'a>(mir: &'a MirModule, sty: &'a MirType) -> Option<(&'a str, &'a [(String, u8)])> {
    match sty {
        MirType::Enum { name, variants } => Some((name.as_str(), variants.as_slice())),
        MirType::Struct { name, .. } => mir
            .components
            .iter()
            .find(|c| c.name == *name)
            .and_then(|c| c.enum_variants.as_deref())
            .map(|vs| (name.as_str(), vs)),
        _ => None,
    }
}
fn is_mir_pat_irrefutable(pat: &MirPattern, ty: &MirType) -> bool {
    match pat {
        MirPattern::Wildcard | MirPattern::Binding(_) => true,
        MirPattern::Tuple(elems) => match ty {
            MirType::Unit => elems.is_empty(),
            MirType::Tuple(elem_tys) => {
                elems.len() == elem_tys.len()
                    && elems
                        .iter()
                        .zip(elem_tys)
                        .all(|(p, t)| is_mir_pat_irrefutable(p, t))
            }
            _ => false,
        },
        MirPattern::VariantStruct { .. } => {
            matches!(ty, MirType::TaggedEnum { variants, .. } if variants.len() == 1)
        }
        _ => false,
    }
}

impl crate::mir::EnumVariantLookup for MirModule {
    fn enum_variants<'a>(&'a self, ty: &'a MirType) -> Option<&'a [(String, u8)]> {
        enum_info(self, ty).map(|(_, vs)| vs)
    }
}

fn all_cov<'a>(
    mir: &MirModule,
    sty: &MirType,
    pats: impl Iterator<Item = &'a MirPattern> + Clone,
) -> bool {
    crate::mir::all_cov_with(sty, pats, mir)
}

fn reachable_match_arm_indices<'a>(
    mir: &MirModule,
    scrutinee_ty: &MirType,
    pats: impl Iterator<Item = &'a MirPattern>,
) -> Vec<usize> {
    crate::mir::reachable_match_arm_indices_with(scrutinee_ty, pats, mir)
}
fn lv_ty(l: &MirLValue) -> MirType {
    cases! { l; MirLValue::Local { ty, .. } | MirLValue::QueryCol { ty, .. } | MirLValue::Res { ty, .. } | MirLValue::Field { ty, .. } => ty.clone(), MirLValue::Index { elem_ty, .. } => elem_ty.clone() }
}
fn sync_vec_array(s: &str, f: &str) -> Option<u8> {
    cases! { (s, f);
        ("SurfaceParams", "base_color" | "emissive")
        | ("MeshSource", "dims")
        | ("LightParams", "color")
        | ("CameraParams", "clear_color")
        | ("PostProcessParams", "fog_color")
        | ("BodyCollider", "dims")
        | ("SpriteParams", "color" | "rect")
        | ("WorldText", "color")
        | ("AmbientParams", "color")
        | ("UiGradientStop" | "UiShadowSpec" | "UiShadow" | "UiTextParams" | "UiShaderParams"
            | "UiThemeToken" | "UiColorSwatch", "color")
        | ("UiStyle", "bg_color" | "border_color" | "border_radius" | "outline_color")
        | ("UiBorderPerSide", "top" | "right" | "bottom" | "left")
        | ("UiGradient", "start_color" | "end_color")
        | ("UiImageParams", "tint" | "slice_border")
        | ("UiColorSlider", "base_color") => Some(4),
        ("ExternalForce", "force")
        | ("ExternalImpulse", "impulse")
        | ("RayProbe", "origin_offset" | "dir")
        | ("RayProbeHit", "normal")
        | ("CollisionHit" | "CollisionEnded", "normal")
        | ("PointerEventPayload", "world_pos") => Some(3),
        ("SurfaceParams", "uv_scale" | "uv_offset")
        | ("SpriteParams", "custom_size")
        | ("PointerEventPayload", "position")
        | ("PanOrbitParams", "orbit_sensitivity")
        | ("UiGradient", "center")
        | ("UiComputed", "size" | "content_size")
        | ("UiCursorRel", "normalized") => Some(2),
        _ => None,
    }
}

fn vec_from_array_name(tag: u8) -> &'static str {
    match tag {
        3 => "Vec2",
        2 => "Vec3",
        _ => "Vec4",
    }
}

fn ease_fn_key(path: &str) -> Option<&'static str> {
    Some(match path {
        "ease::cubic_in_out" => "cubic_in_out",
        "ease::quad_in_out" => "quad_in_out",
        "ease::smoothstep" => "smoothstep",
        "ease::elastic_out" => "elastic_out",
        "ease::bounce_out" => "bounce_out",
        "ease::back_out" => "back_out",
        "ease::sine_in_out" => "sine_in_out",
        "ease::expo_out" => "expo_out",
        _ => return None,
    })
}
fn bevy_picking_event_path(name: &str) -> Option<&'static str> {
    Some(match name {
        "pointer_press" => "bevy::picking::events::PointerPress",
        "pointer_release" => "bevy::picking::events::PointerRelease",
        "pointer_click" => "bevy::picking::events::PointerClick",
        "pointer_over" => "bevy::picking::events::PointerOver",
        "pointer_out" => "bevy::picking::events::PointerOut",
        _ => return None,
    })
}
fn is_shader_params_struct(name: &str) -> bool {
    matches!(name, "ShaderUniforms" | "UiShaderParams")
}
fn is_tuple_newtype_host(name: &str) -> bool {
    matches!(
        name,
        "LinearVelocity" | "AngularVelocity" | "ConstantForce" | "GravityScale" | "Dominance"
    )
}
fn pat_s(mir: &MirModule, pat: &MirPattern, sty: &MirType, used: &dyn Fn(&str) -> bool) -> String {
    pat_s_with_mut(mir, pat, sty, used, &|_| false)
}
fn pat_s_with_mut(
    mir: &MirModule,
    pat: &MirPattern,
    sty: &MirType,
    used: &dyn Fn(&str) -> bool,
    is_mut: &dyn Fn(&str) -> bool,
) -> String {
    cases! { pat;
        MirPattern::Wildcard => "_".into(),
        MirPattern::Binding(b) => {
            let id = ident(b);
            let m = is_mut(b);
            if !used(b) && !m && !id.starts_with('_') {
                prefix_underscore(&id)
            } else if m {
                f! {"mut {id}"}
            } else {
                id
            }
        },
        MirPattern::Int(v) => v.to_string(),
        MirPattern::Bool(b) => b.to_string(),
        MirPattern::VariantStruct { discriminant, bindings } => {
            if let Some((en, vs)) = tagged_enum_info(mir, sty)
                && let Some(v) = vs.iter().find(|v| v.discriminant == *discriminant)
            {
                let en_id = ident(en);
                let vn_id = ident(&v.name);
                let real_fields: Vec<&MirField> =
                    v.fields.iter().filter(|f| !f.is_padding).collect();
                if real_fields.is_empty() {
                    f! {"{en_id}::{vn_id}"}
                } else {
                    let mut bound_parts = Vec::new();
                    let mut any_omitted = false;
                    for rf in &real_fields {
                        if let Some((_, bind_name, _, _)) =
                            bindings.iter().find(|(fnm, ..)| fnm == &rf.name)
                        {
                            let bid = ident(bind_name);
                            let m = is_mut(bind_name);
                            let r = if !used(bind_name) && !m && !bid.starts_with('_') {
                                prefix_underscore(&bid)
                            } else if m {
                                f! {"mut {bid}"}
                            } else {
                                bid
                            };
                            let fn_id = ident(&rf.name);
                            if r == fn_id {
                                bound_parts.push(r);
                            } else {
                                bound_parts.push(f! {"{fn_id}: {r}"});
                            }
                        } else {
                            any_omitted = true;
                        }
                    }
                    if any_omitted {
                        if bound_parts.is_empty() {
                            f! {"{en_id}::{vn_id} {{ .. }}"}
                        } else {
                            f! {"{en_id}::{vn_id} {{ {}, .. }}", bound_parts.join(", ")}
                        }
                    } else {
                        f! {"{en_id}::{vn_id} {{ {} }}", bound_parts.join(", ")}
                    }
                }
            } else {
                "_".into()
            }
        },
        MirPattern::None => "None".into(),
        MirPattern::Some { binding, inner } => {
            let inner_sty = if let MirType::Option(t) = sty { t } else { sty };
            let inner_s = binding.as_ref().map_or_else(
                || pat_s_with_mut(mir, inner, inner_sty, used, is_mut),
                |b| {
                    let id = ident(b);
                    let m = is_mut(b);
                    if !used(b) && !m && !id.starts_with('_') {
                        prefix_underscore(&id)
                    } else if m {
                        f! {"mut {id}"}
                    } else {
                        id
                    }
                },
            );
            f! {"Some({inner_s})"}
        },
        MirPattern::Tuple(pats) => {
            let elem_tys = match sty { MirType::Tuple(ts) => ts.as_slice(), _ => &[] };
            let inner: Vec<String> = pats.iter().enumerate().map(|(i, p)| {
                let ety = elem_tys.get(i).unwrap_or(&MirType::Unit);
                pat_s_with_mut(mir, p, ety, used, is_mut)
            }).collect();
            match inner.as_slice() {
                [] => "()".into(),
                [s] => f! {"({s},)"},
                _ => f! {"({})", inner.join(", ")},
            }
        },
        MirPattern::EnumVariant(d) => enum_info(mir, sty).and_then(|(name, variants)| variants.iter().find(|(_, vd)| vd == d).map(|(vn, _)| f! {"{}::{}", ident(name), ident(vn)})).unwrap_or_else(|| "_".into()),
    }
}
fn enum_lit(en: &str, disc: u8, ty: &MirType) -> String {
    cases! { ty; MirType::Enum { variants, .. } => variants.iter().find(|(_, d)| *d == disc).map_or_else(|| f! {"{}::default()", ident(en)}, |(vn, _)| f! {"{}::{}", ident(en), ident(vn)}), _ => f! {"{}::default()", ident(en)} }
}
fn fmt_signed_min_or(v: i128, bits: u32, rt: &str) -> String {
    match (bits, v) {
        (8, v) if v == i128::from(i8::MIN) => "i8::MIN".into(),
        (16, v) if v == i128::from(i16::MIN) => "i16::MIN".into(),
        (32, v) if v == i128::from(i32::MIN) => "i32::MIN".into(),
        (64, v) if v == i128::from(i64::MIN) => "i64::MIN".into(),
        _ => f! {"{v}_{rt}"},
    }
}
fn emit_const(c: &MirConst, expected_str_cap: Option<u32>) -> String {
    let fv = |ct: &str, xs: &[f32]| f! {"{ct}({})", j! {xs.iter(), |v| fmt_flt_plain(*v as f64)}};
    cases! { c;
        MirConst::Unit => "()".into(), MirConst::Bool(b) => b.to_string(),
        MirConst::U8(v) => f! {"{v}_u8"}, MirConst::I8(v) => iff! {*v == i8::MIN, "i8::MIN".into(), f! {"{v}_i8"}},
        MirConst::U16(v) => f! {"{v}_u16"}, MirConst::I16(v) => iff! {*v == i16::MIN, "i16::MIN".into(), f! {"{v}_i16"}},
        MirConst::U32(v) => f! {"{v}_u32"}, MirConst::I32(v) => iff! {*v == i32::MIN, "i32::MIN".into(), f! {"{v}_i32"}},
        MirConst::U64(v) => f! {"{v}_u64"}, MirConst::I64(v) => iff! {*v == i64::MIN, "i64::MIN".into(), f! {"{v}_i64"}},
        MirConst::Usize(v) => f! {"{v}_usize"}, MirConst::F32(v) => fmt_flt(*v as f64, true), MirConst::F64(v) => fmt_flt(*v, false),
        MirConst::Vec2(v) => iff! {v.iter().all(|&x| x == 0.0), "Vec2::ZERO".into(), fv("Vec2::new", v)},
        MirConst::Vec3(v) => iff! {v.iter().all(|&x| x == 0.0), "Vec3::ZERO".into(), fv("Vec3::new", v)},
        MirConst::Vec4(v) => iff! {v.iter().all(|&x| x == 0.0), "Vec4::ZERO".into(), fv("Vec4::new", v)},
        MirConst::Quat(v) => iff! {*v == [0.0, 0.0, 0.0, 1.0], "Quat::IDENTITY".into(), fv("Quat::from_xyzw", v)},
        MirConst::Mat4(a) => f! {"Mat4::from_cols_array(&[{}])", fv("", a).trim_matches(&['(', ')'][..])},
        MirConst::Str(s) => {
            let cap = expected_str_cap.unwrap_or_else(|| crate::mir::align_up(s.len().max(4) as u32, 4));
            iff! {s.is_empty(), f! {"InlineStr::<{cap}>::new()"}, f! {"InlineStr::<{cap}>::from_str_trunc({s:?})"}}
        },
        MirConst::EntityPlaceholder => "Entity::PLACEHOLDER".into(),
        MirConst::EnumVariant { enum_name, discriminant, ty } => enum_lit(enum_name, *discriminant, ty),
    }
}
fn sched_key(e: &MirScheduleEntry) -> String {
    cases! { &e.schedule_state; Some((st, v)) => f! {"{}_{}_{}", e.schedule, st, v}, None => e.schedule.clone() }
}
fn state_var(mir: &MirModule, state: &str, var: u32) -> String {
    each! {&mir.states, s => on! {s.name == state, return s.variants.get(var as usize).map_or_else(|| "Default".into(), |v| ident(v))}};
    "Default".into()
}
fn emit_when_cond(mir: &MirModule, cond: &MirWhenCond) -> String {
    match cond {
        MirWhenCond::InState { state, variant } => {
            f! {"in_state({}::{})", ident(state), state_var(mir, state, *variant)}
        }
        MirWhenCond::Not(inner) => f! {"not({})", emit_when_cond(mir, inner)},
        MirWhenCond::And(lhs, rhs) => {
            f! {"{}.and_then({})", emit_when_cond(mir, lhs), emit_when_cond(mir, rhs)}
        }
        MirWhenCond::Or(lhs, rhs) => {
            f! {"{}.or_else({})", emit_when_cond(mir, lhs), emit_when_cond(mir, rhs)}
        }
    }
}
fn comp_rn_ident(name: &str) -> String {
    match name {
        "EntityName" => "Name".into(),
        "AppExit" => "bevy::app::AppExit".into(),
        _ => ident(name),
    }
}
fn pascal(s: &str) -> String {
    let mut o = String::new();
    each! {s.split(|c: char| !c.is_ascii_alphanumeric()), p => on! {let Some(f) = p.chars().next(), { o.push(f.to_ascii_uppercase()); o.push_str(&p[f.len_utf8()..]); }}};
    o
}
fn snake(s: &str) -> String {
    let mut o = String::new();
    let mut prev_low_or_dig = false;
    for ch in s.chars() {
        if !ch.is_ascii_alphanumeric() {
            if !o.is_empty() && !o.ends_with('_') {
                o.push('_');
            }
            prev_low_or_dig = false;
        } else if ch.is_ascii_uppercase() {
            if prev_low_or_dig && !o.ends_with('_') {
                o.push('_');
            }
            o.push(ch.to_ascii_lowercase());
            prev_low_or_dig = false;
        } else {
            o.push(ch);
            prev_low_or_dig = true;
        }
    }
    if o.is_empty() { "item".into() } else { o }
}
fn ident(s: &str) -> String {
    if matches!(s, "self" | "Self" | "super" | "crate") {
        f! {"_kratu_{s}"}
    } else if KW.split(' ').any(|k| k == s) {
        f! {"r#{s}"}
    } else {
        s.into()
    }
}
fn sanitize_var(s: &str) -> String {
    let clean = s.trim_start_matches('_');
    let base = if clean.is_empty() { "var" } else { clean };
    ident(base)
}
fn rust_ty(ty: &MirType) -> String {
    cases! { ty;
        MirType::Vec2 => "Vec2".into(),
        MirType::Vec3 => "Vec3".into(),
        MirType::Vec4 => "Vec4".into(),
        MirType::Quat => "Quat".into(),
        MirType::Mat4 => "Mat4".into(),
        MirType::InlineStr(n) => f! {"InlineStr<{n}>"},
        MirType::Array(i, n) => f! {"[{}; {n}]", rust_ty(i)},
        MirType::Struct { name, .. } => comp_rn_ident(name),
        MirType::Enum { name, .. } | MirType::TaggedEnum { name, .. } => ident(name),
        MirType::OpaqueResource(name) => ident(name),
        MirType::Option(i) => f! {"Option<{}>", rust_ty(i)},
        MirType::Tuple(ts) => match ts.as_slice() {
            [] => "()".into(),
            [t] => f! {"({},)", rust_ty(t)},
            _ => f! {"({})", ts.iter().map(rust_ty).collect::<Vec<_>>().join(", ")},
        },
        _ => ty.canonical_name()
    }
}
fn fmt_flt(v: f64, is32: bool) -> String {
    let p = iff! {is32, "f32", "f64"};
    on! {v.is_nan(), return f! {"{p}::NAN"}};
    on! {v.is_infinite(), return f! {"{p}::{}", iff! {v.is_sign_positive(), "INFINITY", "NEG_INFINITY"}}};
    let s = iff! {is32, f! {"{}", v as f32}, f! {"{v}"}};
    iff! {s.contains(['.', 'e', 'E']), f! {"{s}_{p}"}, f! {"{s}.0_{p}"}}
}
fn fmt_flt_plain(v: f64) -> String {
    on! {v.is_nan(), return "f32::NAN".into()};
    on! {v.is_infinite(), return f! {"f32::{}", iff! {v.is_sign_positive(), "INFINITY", "NEG_INFINITY"}}};
    let s = f! {"{}", v as f32};
    iff! {s.contains(['.', 'e', 'E']), s, f! {"{s}.0"}}
}
/// Decodes a POD `default_bytes` slice at `off` back into an idiomatic Rust initializer expression.
fn dec_def(mir: &MirModule, ty: &MirType, b: &[u8], off: usize) -> String {
    let le = |o: usize, n: usize| b.get(o..o + n);
    let rf32 = |o: usize| le(o, 4).map_or(0.0, |s| f32::from_le_bytes([s[0], s[1], s[2], s[3]]));
    let dv = |o: usize, n: usize| j! {0..n, |i| fmt_flt_plain(rf32(o + i * 4) as f64)};
    let has = off + ty.size() as usize <= b.len();
    cases! { ty;
        MirType::Unit => "()".into(),
        MirType::Bool => iff! {has, (b[off] != 0).to_string(), "false".into()},
        MirType::U8 | MirType::I8 | MirType::U16 | MirType::I16 | MirType::U32 | MirType::I32 | MirType::U64 | MirType::I64 => { let (n, sig, rt) = (ty.size() as usize, ty.is_signed_int(), rust_ty(ty)); let v = le(off, n).map_or(0_i128, |sl| { let mut buf = [iff! {sig && sl.last().is_some_and(|&x| x >= 128), 0xff, 0}; 16]; buf[..n].copy_from_slice(sl); i128::from_le_bytes(buf) }); iff! {sig, fmt_signed_min_or(v, (n * 8) as u32, &rt), f! {"{}_{rt}", v as u128}} },
        MirType::Usize => "0_usize".into(),
        MirType::F32 => fmt_flt_plain(iff! {has, rf32(off) as f64, 0.0}),
        MirType::F64 => fmt_flt(iff! {has, le(off, 8).and_then(|s| <[u8; 8]>::try_from(s).ok()).map_or(0.0, f64::from_le_bytes), 0.0}, false),
        MirType::Vec2 | MirType::Vec3 | MirType::Vec4 | MirType::Quat => {
            let (n, c, z) = match ty {
                MirType::Vec2 => (2, "Vec2::new", "Vec2::ZERO"),
                MirType::Vec3 => (3, "Vec3::new", "Vec3::ZERO"),
                MirType::Vec4 => (4, "Vec4::new", "Vec4::ZERO"),
                _ => (4, "Quat::from_xyzw", "Quat::IDENTITY"),
            };
            let is_zero_vec = matches!(ty, MirType::Vec2 | MirType::Vec3 | MirType::Vec4)
                && (0..n).all(|i| rf32(off + i * 4) == 0.0);
            let is_id_quat = matches!(ty, MirType::Quat)
                && [0.0, 0.0, 0.0, 1.0]
                    .iter()
                    .enumerate()
                    .all(|(i, &e)| rf32(off + i * 4) == e);
            if !has || is_zero_vec || is_id_quat {
                z.into()
            } else {
                f! {"{c}({})", dv(off, n)}
            }
        },
        MirType::Mat4 => iff! {has, f! {"Mat4::from_cols_array(&[{}])", dv(off, 16)}, "Mat4::IDENTITY".into()},
        MirType::Entity => "Entity::PLACEHOLDER".into(),
        MirType::InlineStr(cap) if has => { let len = le(off, 4).and_then(|s| <[u8; 4]>::try_from(s).ok()).map_or(0, u32::from_le_bytes).min(*cap) as usize; let s = core::str::from_utf8(le(off + 4, len).unwrap_or(&[])).unwrap_or(""); iff! {s.is_empty(), f! {"InlineStr::<{cap}>::new()"}, f! {"InlineStr::<{cap}>::from_str_trunc({s:?})"}} },
        MirType::InlineStr(cap) => f! {"InlineStr::<{cap}>::new()"},
        MirType::Array(e, n) => {
            if !has && *n > 4 {
                return f! {"[{}; {n}]", dec_def(mir, e, &[], 0)};
            }
            let vs: Vec<_> = (0..*n as usize)
                .map(|i| dec_def(mir, e, b, off + i * e.size() as usize))
                .collect();
            match vs.first() {
                Some(v0) if *n > 4 && vs.windows(2).all(|w| w[0] == w[1]) => f! {"[{v0}; {n}]"},
                _ if *n > 16 => {
                    let def = dec_def(mir, e, &[], 0);
                    let mut sets = String::new();
                    for (i, v) in vs.iter().enumerate() {
                        if *v != def {
                            let _ = write!(sets, "__arr[{i}] = {v}; ");
                        }
                    }
                    f! {"{{ let mut __arr = [{def}; {n}]; {sets}__arr }}"}
                }
                _ => f! {"[{}]", vs.join(", ")},
            }
        },
        MirType::Struct { name, fields, size, .. } if has => {
            let fs = iff! {fields.is_empty(), find_fields(mir, name), fields};
            let rendered = j! {fs.iter().filter(|f| !f.is_padding), |f| f! {"{}: {}", ident(&f.name), dec_def(mir, &f.ty, b, off + f.offset as usize)}};
            if rendered.is_empty() {
                f! {"{}::default()", ident(name)}
            } else {
                let is_host = mir.host_imports.iter().any(|h| h.canonical_name == *name);
                let non_pad_sz: u32 = fs.iter().filter(|f| !f.is_padding).map(|f| f.ty.size()).sum();
                let needs_def = is_host && (*size > non_pad_sz || fs.iter().any(|f| f.is_padding));
                f! {"{} {{ {}{} }}", ident(name), rendered, iff! {needs_def, ", ..Default::default()", ""}}
            }
        },
        MirType::Struct { name, .. } | MirType::Enum { name, .. } if !has => f! {"{}::default()", ident(name)},
        MirType::Enum { name, variants } => variants.iter().find(|(_, d)| *d == b[off]).map_or_else(|| f! {"{}::default()", ident(name)}, |(v, _)| f! {"{}::{}", ident(name), ident(v)}),
        MirType::TaggedEnum { name, variants, .. } if has => {
            if let Some(v) = variants.iter().find(|v| v.discriminant == b[off]) {
                let real_fields: Vec<&MirField> = v.fields.iter().filter(|f| !f.is_padding).collect();
                if real_fields.is_empty() {
                    f! {"{}::{}", ident(name), ident(&v.name)}
                } else {
                    f! {"{}::{} {{ {} }}", ident(name), ident(&v.name), j! {real_fields.into_iter(), |f| f! {"{}: {}", ident(&f.name), dec_def(mir, &f.ty, b, off + f.offset as usize)}}}
                }
            } else {
                f! {"{}::default()", ident(name)}
            }
        },
        MirType::TaggedEnum { name, .. } => f! {"{}::default()", ident(name)},
        MirType::Option(inner) if has => cases! { MirType::option_niche_layout(inner); OptionLayout::EntityNiche => "None".into(), OptionLayout::BoolNiche => match b[off] { 0 => "Some(false)".into(), 1 => "Some(true)".into(), _ => "None".into() }, OptionLayout::EnumNiche | OptionLayout::TaggedEnumNiche { .. } => iff! {b[off] == 255, "None".into(), f! {"Some({})", dec_def(mir, inner, b, off)}}, OptionLayout::PodTag { value_offset, .. } => iff! {b[off] == 0, "None".into(), f! {"Some({})", dec_def(mir, inner, b, off + value_offset as usize)}} },
        _ => "None".into(),
    }
}
fn field_at<'a>(m: &'a MirModule, n: &str, fs: &'a [MirField], off: u32) -> Option<&'a MirField> {
    each! {iff! {fs.is_empty(), find_fields(m, n), fs}, f => on! {!f.is_padding && f.offset == off, return Some(f)}};
    None
}
fn find_fields<'a>(mir: &'a MirModule, n: &str) -> &'a [MirField] {
    each! {&mir.components, c => on! {c.name == n, return &c.fields}};
    each! {&mir.resources, r => on! {r.name == n, return &r.fields}};
    each! {&mir.events, e => on! {e.name == n, return &e.fields}};
    each! {&mir.messages, m => on! {m.name == n, return &m.fields}};
    each! {&mir.structs, st => on! {let MirType::Struct { name, fields, .. } = st, on! {name == n, return fields}}};
    &[]
}

/// Merges `Default` into an existing `#[derive(...)]` attribute line when present.
fn merge_derive_default(hdr: &str) -> String {
    let mut merged = false;
    let mut out = Vec::new();
    for line in hdr.lines() {
        if !merged
            && line.starts_with("#[derive(")
            && let Some(prefix) = line.strip_suffix(")]")
        {
            out.push(f! {"{prefix}, Default)]"});
            merged = true;
        } else {
            out.push(line.to_owned());
        }
    }
    if merged {
        out.join("\n")
    } else {
        f! {"{hdr}\n#[derive(Default)]"}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{HostSchema, analyze, parse};

    fn transpile_ok(src: &str) -> String {
        let parsed = parse(src);
        assert!(
            parsed.diagnostics.is_empty(),
            "parse: {:?}",
            parsed.diagnostics
        );
        let mir = analyze(&parsed, &HostSchema::standard()).expect("sema");
        transpile_rust(&mir).expect("transpile")
    }

    #[test]
    fn p0_blocks_keywords_substates_hoist_inlinestr_helpers_and_ops() {
        let src = r#"
module test::all_p0;
extern resource InputSnapshot;
extern component EntityName, Transform;
extern message AppExit;

enum Mode { A, B }
struct Self { gen: f32 = 1.0, do: i32 = 2, pub: u32 = 3, unsafe: bool = false }
component type { v: f32 = 1.0 }
component User require(type) { e: Entity, v: f32 = 0.0 }
component OptC { v: f32 = 1.0 }
component Tag { v: f32 = 1.0 }
resource Cfg { val: f32 = 2.0, s: InlineStr<16> = "hi" }
entity event Coll { entity: u32 = 1, event_target: u32 = 2 }
state ModeState { @default Off, On }
substate Phase of ModeState::On { @default Ready, Go }
relation Follow;

fn calc(tmp: f32, unused: u32) -> vec3 {
    let v = vec3(sin(tmp));
    v + vec3(tmp, 0.0, 0.0)
}

sys check_all(cfg: &mut Cfg, inp: &InputSnapshot) {
    let blk = { let a = 1; a + 2 };
    let cnt = query(t: &Tag).count() + 1;
    let fcnt = query(t: &Tag).filter(|c| c.t.v > 0.0).count();
    let ex = AppExit { code: 1_u8 };
    send(ex);
    spawn_batch(0_u32..4_u32, |i| {
        User { v: cfg.val + (i as f32) }
    });
    cfg.val += 1.0;

    if in_state(Phase::Ready) {
        info!("s={} len={}", Mode::A, "hello".len());
    }
    let _b: bool = (1 != 0);
    let _u: i32 = abs(-1_i32);
    let _m = mix(vec3(0.0), vec3(1.0), vec3(0.5));
    let _sn = sin(if true { 1.0 } else { 2.0 });
    let _min = -2147483648;
    let _cp = inp.cursor_pos + inp.cursor_delta + inp.scroll_delta;

    query(o: ?&mut OptC, u: &mut User, tf: &mut Transform).for_each(|c| {
        c.tf.translation += c.tf.rotation * vec3(1.0, 0.0, 0.0);
        if (c.u.v > 0.0 || c.o.is_some()) && c.o.is_some() {
            let _ok = c.o.is_some();
        } else {
            let _after = c.o.is_some();
        }
        let _copy = c.o;
        if (c.u.v as u32) < 5_u32 {
            remove_relation<Follow>(c.u.e, c.u.e);
        }
        let mut unmut = 1;
        let _r = unmut + blk + (cnt as i32) + (fcnt as i32) + (_min - _min);
    });
}

on Coll(ev, tgt: Entity) {
    let _x = ev.entity + ev.event_target;
    let _t = tgt;
}

schedule Update {
    set DynUpdate { check_all }
    set Self { check_all }
}
schedule FixedUpdate {
    set DynFixedUpdate { check_all }
    once check_all,
}
"#;
        let rust = transpile_ok(src);
        assert!(rust.contains("pub struct _kratu_Self"));
        assert!(rust.contains("pub r#gen: f32"));
        assert!(rust.contains("pub r#do: i32"));
        assert!(rust.contains("pub r#pub: u32"));
        assert!(rust.contains("pub r#unsafe: bool"));
        assert!(rust.contains("#[require(r#type)]"));
        assert!(rust.contains("SelfSet"));
        assert!(rust.contains("Option<Res<State<Phase>>>"));
        assert!(rust.contains(".as_deref().is_some_and(|s| *s.get() == Phase::Ready)"));
        assert!(
            rust.contains("InlineStr::<16>::from_str_trunc(\"hi\")"),
            "{rust}"
        );
        assert!(
            rust.contains("InlineStr::<8>::from_str_trunc(\"hello\")") && rust.contains(".len"),
            "{rust}"
        );
        assert!(rust.contains("(Mode::A as u8)"));
        assert!(rust.contains("bevy::app::AppExit::from_code(1_u8)"));
        assert!(rust.contains("event_target_2: Entity"));
        assert!(rust.contains("o.as_deref().copied()"));
        assert!(rust.contains("1_i32 != 0"), "{rust}");
        assert!(rust.contains("cursor_position"));
        assert!(rust.contains("AccumulatedMouseMotion"));
        assert!(rust.contains("AccumulatedMouseScroll"));
        assert!(rust.contains("PrimaryWindow"));
        assert!(rust.contains("i32::MIN"));
        assert!(rust.contains("(u.v as u32) < 5_u32"));
        assert!(rust.contains("let blk: i32 = {\n"), "{rust}");
    }

    #[test]
    fn p1_p2_semantics_messages_and_unused_cleanup() {
        let src = r#"
module test::p1_p2;
message Ping { v: i32 = 1 }
resource Arr { xs: [i32; 3] = [10, 20, 30] }
tag Tag;

sys check(d: &Arr) {
    let idx: i32 = -1;
    let a = d.xs[idx];
    let z: i32 = 0;
    let _q = a / z;
    let _r = a % z;
    let _fr = 5.0 % 0.0;
    let _sh = 1 << 32;
    let _cl = clamp(5.0, 10.0, 2.0);
    for i in 0..3 {
        let unused_gizmo = 42;
        debug::gizmo_sphere(vec3(unused_gizmo as f32), 1.0, vec4(1.0));
    }
    spawn { Tag };
    messages<Ping>().for_each(|m| { info!("p"); });
    let _c2 = messages<Ping>().count();
}
schedule Update { check }
"#;
        let rust = transpile_ok(src);
        assert!(rust.contains("kratu_idx_i32(idx, 3_usize)"));
        assert!(rust.contains("kratu_div_i32("));
        assert!(rust.contains("kratu_rem_i32("));
        assert!(rust.contains("kratu_rem_f32("));
        assert!(rust.contains(".wrapping_shl("));
        assert!(rust.contains(".max(10.0).min(2.0)"));
        assert!(rust.contains("for _i in 0_i32..3_i32"));
        assert!(
            rust.contains("let _tmp: f32 = unused_gizmo as f32;"),
            "{rust}"
        );
        assert!(rust.contains(".read().cloned().collect()"));
        assert!(rust.contains("for _ in "));
    }

    #[test]
    fn callback_early_return_and_mir_edge_casts() {
        let src = r#"
module test::cb_return;
component Tag { v: f32 = 0.0, keep: i32 = 0 }
component TagB { v: f32 = 0.0, keep: i32 = 0 }
resource Out { sum: f32 = 0.0 }

sys tick(out: &mut Out) {
    query(t: &mut Tag).update(|c| {
        if c.t.keep < 10 {
            return;
        }
        c.t.v += 1.0;
    });
    query(e: Entity, t: &mut Tag).for_each(|c| {
        for i in 0..3 {
            if i == 1 {
                return;
            }
        }
        c.t.v += 2.0;
        query(u: &TagB).entity(c.e).for_each(|d| {
            if d.u.keep == 0 {
                return;
            }
            c.t.v += d.u.v;
        });
    });
    out.sum = query(t: &Tag).reduce(0.0, |acc, c| acc + c.t.v);
}
schedule Update { tick }
"#;
        let rust = transpile_ok(src);
        assert!(rust.contains("continue;"), "{rust}");
        assert!(rust.contains("break 'cb"), "{rust}");

        let mir = MirModule {
            name: "test::mir_edges".into(),
            systems: vec![MirSystem {
                name: "f".into(),
                is_par: false,
                fuel_limit: None,
                params: vec![],
                queries: vec![],
                body: vec![
                    MirStmt::Let {
                        name: "b".into(),
                        ty: MirType::Bool,
                        mutable: false,
                        expr: MirExpr::Cast {
                            expr: Box::new(MirExpr::Literal(MirConst::I32(1))),
                            from: MirType::I32,
                            to: MirType::Bool,
                        },
                    },
                    MirStmt::Let {
                        name: "u".into(),
                        ty: MirType::U32,
                        mutable: false,
                        expr: MirExpr::MathIntrinsic {
                            kind: IntrinsicKind::Abs,
                            args: vec![MirExpr::Literal(MirConst::U32(1))],
                            ty: MirType::U32,
                        },
                    },
                ],
            }],
            ..Default::default()
        };
        let mir_rust = transpile_rust(&mir).expect("transpile mir");
        assert!(mir_rust.contains("1_i32 != 0"), "{mir_rust}");
        assert!(!mir_rust.contains(".abs()"), "{mir_rust}");
    }

    #[test]
    fn p2_fuel_guards_table_imports_opaque_gamepad_wrapped_sync_tagged_rel() {
        use crate::mir::{
            ExternParamMode, HostItemKind, InputMethodKind, MirComponent, MirEnumVariant, MirField,
            MirHostImport, MirQueryAccess, MirQueryChain, MirQueryTerm, MirRelationTarget,
            MirResParam, MirResource, MirScheduleEntry, MirSink,
        };
        let f32_field = |name: &str, offset: u32| MirField {
            name: name.into(),
            ty: MirType::F32,
            offset,
            size: 4,
            align: 4,
            type_hash: 0,
            type_tag: 0,
            is_padding: false,
        };

        let tagged_ty = MirType::TaggedEnum {
            name: "HitKind".into(),
            size: 16,
            align: 4,
            variants: vec![
                MirEnumVariant {
                    name: "Miss".into(),
                    discriminant: 0,
                    payload_offset: 0,
                    fields: vec![],
                },
                MirEnumVariant {
                    name: "Hit".into(),
                    discriminant: 1,
                    payload_offset: 4,
                    fields: vec![f32_field("dist", 4)],
                },
            ],
        };
        let surf_ty = MirType::Struct {
            name: "SurfaceParams".into(),
            size: 64,
            align: 4,
            fields: vec![f32_field("roughness", 20)],
        };
        let mut mir = MirModule {
            name: "demo::p2_all".into(),
            enums: vec![tagged_ty.clone()],
            relations: vec!["Follow".into()],
            components: vec![MirComponent {
                name: "SurfaceParams".into(),
                size: 64,
                align: 4,
                flags: 0,
                schema_hash: 0,
                is_extern: true,
                immutable: false,
                fields: vec![f32_field("roughness", 20)],
                required_comps: vec![],
                default_bytes: vec![0; 64],
                enum_variants: None,
                tagged_variants: None,
            }],
            resources: vec![
                MirResource {
                    name: "SpatialWorld".into(),
                    size: 0,
                    align: 1,
                    schema_hash: 0,
                    is_extern: true,
                    is_opaque: true,
                    readonly: false,
                    fields: vec![],
                    default_bytes: vec![],
                },
                MirResource {
                    name: "FrameTime".into(),
                    size: 24,
                    align: 8,
                    schema_hash: 0,
                    is_extern: true,
                    is_opaque: false,
                    readonly: true,
                    fields: vec![],
                    default_bytes: vec![0; 24],
                },
                MirResource {
                    name: "InputSnapshot".into(),
                    size: 128,
                    align: 8,
                    schema_hash: 0,
                    is_extern: true,
                    is_opaque: false,
                    readonly: true,
                    fields: vec![],
                    default_bytes: vec![0; 128],
                },
            ],
            host_imports: vec![
                MirHostImport {
                    canonical_name: "SurfaceParams".into(),
                    kind: HostItemKind::Component,
                    rust_import_path: "kalpa_sync::SurfaceParams".into(),
                    rust_plugin_path: Some("kalpa_sync::KalpaSyncPlugin".into()),
                    is_sync_component: true,
                },
                MirHostImport {
                    canonical_name: "SpatialWorld".into(),
                    kind: HostItemKind::OpaqueResource,
                    rust_import_path: "spatial::SpatialWorld".into(),
                    rust_plugin_path: None,
                    is_sync_component: false,
                },
                MirHostImport {
                    canonical_name: "spatial::step".into(),
                    kind: HostItemKind::ExternFn,
                    rust_import_path: "spatial::step".into(),
                    rust_plugin_path: None,
                    is_sync_component: false,
                },
            ],
            systems: vec![MirSystem {
                name: "tick".into(),
                is_par: false,
                fuel_limit: Some(512),
                params: vec![
                    MirResParam {
                        name: "world".into(),
                        res_name: "SpatialWorld".into(),
                        mutable: true,
                        is_extern: true,
                        is_opaque: true,
                        size: 0,
                        align: 1,
                        fields: vec![],
                    },
                    MirResParam {
                        name: "time".into(),
                        res_name: "FrameTime".into(),
                        mutable: false,
                        is_extern: true,
                        is_opaque: false,
                        size: 24,
                        align: 8,
                        fields: vec![],
                    },
                    MirResParam {
                        name: "inp".into(),
                        res_name: "InputSnapshot".into(),
                        mutable: false,
                        is_extern: true,
                        is_opaque: false,
                        size: 128,
                        align: 8,
                        fields: vec![],
                    },
                ],
                queries: vec![
                    MirQueryChain {
                        query_idx: 0,
                        terms: vec![
                            MirQueryTerm {
                                term_idx: None,
                                col_idx: None,
                                comp_name: "Entity".into(),
                                is_extern: true,
                                is_relation: false,
                                access: MirQueryAccess::Entity,
                                binding: Some("e".into()),
                                ty: MirType::Entity,
                                sparse: false,
                                lazy_mut: false,
                            },
                            MirQueryTerm {
                                term_idx: Some(0),
                                col_idx: Some(0),
                                comp_name: "SurfaceParams".into(),
                                is_extern: true,
                                is_relation: false,
                                access: MirQueryAccess::Write,
                                binding: Some("s".into()),
                                ty: surf_ty.clone(),
                                sparse: false,
                                lazy_mut: false,
                            },
                        ],
                        filter: None,
                        named_target: None,
                        entity_target: None,
                        relation_target: None,
                        probe_label: None,
                        parallel: false,
                        is_message: false,
                        needs_param_set: false,
                        bind_result: None,
                        sink: MirSink::ForEach { body: vec![] },
                    },
                    MirQueryChain {
                        query_idx: 1,
                        terms: vec![MirQueryTerm {
                            term_idx: Some(0),
                            col_idx: Some(0),
                            comp_name: "SurfaceParams".into(),
                            is_extern: true,
                            is_relation: false,
                            access: MirQueryAccess::Write,
                            binding: Some("cs".into()),
                            ty: surf_ty.clone(),
                            sparse: false,
                            lazy_mut: false,
                        }],
                        filter: None,
                        named_target: None,
                        entity_target: None,
                        relation_target: Some(MirRelationTarget {
                            rel_name: "Follow".into(),
                            is_builtin_child_of: false,
                            target_expr: MirExpr::Literal(MirConst::U64(0)),
                        }),
                        probe_label: None,
                        parallel: false,
                        is_message: false,
                        needs_param_set: false,
                        bind_result: None,
                        sink: MirSink::ForEach { body: vec![] },
                    },
                ],
                body: vec![
                    MirStmt::QueryChain(Box::new(MirQueryChain {
                        query_idx: 0,
                        terms: vec![
                            MirQueryTerm {
                                term_idx: None,
                                col_idx: None,
                                comp_name: "Entity".into(),
                                is_extern: true,
                                is_relation: false,
                                access: MirQueryAccess::Entity,
                                binding: Some("e".into()),
                                ty: MirType::Entity,
                                sparse: false,
                                lazy_mut: false,
                            },
                            MirQueryTerm {
                                term_idx: Some(0),
                                col_idx: Some(0),
                                comp_name: "SurfaceParams".into(),
                                is_extern: true,
                                is_relation: false,
                                access: MirQueryAccess::Write,
                                binding: Some("s".into()),
                                ty: surf_ty.clone(),
                                sparse: false,
                                lazy_mut: false,
                            },
                        ],
                        filter: None,
                        named_target: None,
                        entity_target: None,
                        relation_target: None,
                        probe_label: None,
                        parallel: false,
                        is_message: false,
                        needs_param_set: false,
                        bind_result: None,
                        sink: MirSink::ForEach {
                            body: vec![
                                MirStmt::Let {
                                    name: "lim".into(),
                                    ty: MirType::I32,
                                    mutable: false,
                                    expr: MirExpr::Literal(MirConst::I32(3)),
                                },
                                MirStmt::ForRange {
                                    var: "i".into(),
                                    start: MirExpr::Literal(MirConst::I32(0)),
                                    end: MirExpr::Local {
                                        name: "lim".into(),
                                        ty: MirType::I32,
                                    },
                                    inclusive: false,
                                    static_trip_count: None,
                                    body: vec![],
                                },
                                MirStmt::ForRange {
                                    var: "k".into(),
                                    start: MirExpr::Literal(MirConst::I32(0)),
                                    end: MirExpr::Literal(MirConst::I32(4)),
                                    inclusive: false,
                                    static_trip_count: Some(4),
                                    body: vec![],
                                },
                                MirStmt::Assign {
                                    target: MirLValue::Field {
                                        base: Box::new(MirLValue::QueryCol {
                                            query_idx: 0,
                                            term_idx: 0,
                                            col_idx: 0,
                                            is_opt: false,
                                            sparse: false,
                                            ty: surf_ty.clone(),
                                        }),
                                        offset: 20,
                                        ty: MirType::F32,
                                    },
                                    op: AssignOp::Assign,
                                    expr: MirExpr::FrameTimeWrappedSecs {
                                        res_idx: 1,
                                        period: Box::new(MirExpr::Literal(MirConst::F32(2.0))),
                                    },
                                },
                            ],
                        },
                    })),
                    MirStmt::QueryChain(Box::new(MirQueryChain {
                        query_idx: 1,
                        terms: vec![MirQueryTerm {
                            term_idx: Some(0),
                            col_idx: Some(0),
                            comp_name: "SurfaceParams".into(),
                            is_extern: true,
                            is_relation: false,
                            access: MirQueryAccess::Write,
                            binding: Some("cs".into()),
                            ty: surf_ty.clone(),
                            sparse: false,
                            lazy_mut: false,
                        }],
                        filter: None,
                        named_target: None,
                        entity_target: None,
                        relation_target: Some(MirRelationTarget {
                            rel_name: "Follow".into(),
                            is_builtin_child_of: false,
                            target_expr: MirExpr::Literal(MirConst::U64(0)),
                        }),
                        probe_label: None,
                        parallel: false,
                        is_message: false,
                        needs_param_set: false,
                        bind_result: None,
                        sink: MirSink::ForEach {
                            body: vec![MirStmt::Assign {
                                target: MirLValue::QueryCol {
                                    query_idx: 1,
                                    term_idx: 0,
                                    col_idx: 0,
                                    is_opt: false,
                                    sparse: false,
                                    ty: surf_ty.clone(),
                                },
                                op: AssignOp::Assign,
                                expr: MirExpr::ConstructStruct {
                                    ty: surf_ty,
                                    default_bytes: vec![0; 64],
                                    field_writes: vec![],
                                },
                            }],
                        },
                    })),
                    MirStmt::Let {
                        name: "_ext".into(),
                        ty: MirType::Unit,
                        mutable: false,
                        expr: MirExpr::ExternFnCall {
                            path: "spatial::step".into(),
                            symbol: "kalpa_test_spatial_step".into(),
                            params: vec![MirType::OpaqueResource("SpatialWorld".into())],
                            param_modes: vec![ExternParamMode::RefMut],
                            ret: MirType::Unit,
                            args: vec![MirExpr::ResRead {
                                res_idx: 0,
                                ty: MirType::OpaqueResource("SpatialWorld".into()),
                            }],
                        },
                    },
                    MirStmt::Let {
                        name: "hk".into(),
                        ty: tagged_ty.clone(),
                        mutable: false,
                        expr: MirExpr::TaggedEnumLit {
                            ty: tagged_ty.clone(),
                            variant: "Hit".into(),
                            discriminant: 1,
                            size: 16,
                            default_bytes: Vec::new(),
                            field_writes: vec![(4, MirExpr::Literal(MirConst::F32(1.5)))],
                        },
                    },
                    MirStmt::Match {
                        scrutinee: MirExpr::Local {
                            name: "hk".into(),
                            ty: tagged_ty.clone(),
                        },
                        scrutinee_ty: tagged_ty,
                        arms: vec![
                            (
                                MirPattern::VariantStruct {
                                    discriminant: 1,
                                    bindings: vec![("dist".into(), "dist".into(), 4, MirType::F32)],
                                },
                                vec![MirStmt::Log {
                                    level: 2,
                                    fmt: "d={}".into(),
                                    args: vec![MirExpr::Local {
                                        name: "dist".into(),
                                        ty: MirType::F32,
                                    }],
                                }],
                            ),
                            (MirPattern::Wildcard, vec![]),
                        ],
                    },
                    MirStmt::Let {
                        name: "_gp".into(),
                        ty: MirType::Bool,
                        mutable: false,
                        expr: MirExpr::InputMethod {
                            res_idx: 2,
                            kind: InputMethodKind::GamepadJustPressed,
                            code: 0,
                        },
                    },
                ],
            }],
            schedules: vec![MirScheduleEntry {
                system: "tick".into(),
                schedule: "Update".into(),
                set_name: None,
                before_set: None,
                after_set: None,
                schedule_state: None,
                when_state: None,
                when_cond: None,
                once_phase: None,
                is_extern_sys: false,
            }],
            ..Default::default()
        };
        crate::mir::passes::run_passes(&mut mir).expect("mir passes");
        let rust = transpile_rust(&mir).expect("transpile p2_all");
        assert!(
            rust.contains("use kalpa_sync::{KalpaSyncPlugin, SurfaceParams};"),
            "{rust}"
        );
        assert!(
            rust.contains("use spatial::{SpatialWorld, step};"),
            "{rust}"
        );
        assert!(rust.contains("app.add_plugins(KalpaSyncPlugin);"), "{rust}");
        assert!(rust.contains("mut world: ResMut<SpatialWorld>"), "{rust}");
        assert!(rust.contains("step(&mut *world)"), "{rust}");
        assert!(rust.contains("gamepads: Query<&Gamepad>"), "{rust}");
        assert!(rust.contains("elapsed_secs_f64().rem_euclid("), "{rust}");
        assert!(rust.contains("let mut kratu_fuel: u32 = 512;"), "{rust}");
        assert!(rust.contains("Kratu loop fuel exhausted"), "{rust}");
        assert!(rust.contains("#[repr(C, u8)]"), "{rust}");
        assert!(rust.contains("HitKind::Hit { dist }"), "{rust}");
        assert!(rust.contains("Query<&FollowSources>"), "{rust}");
        assert!(
            rust.contains(".iter_many_mut(") && rust.contains(".fetch_next()"),
            "{rust}"
        );
        assert!(rust.contains(".set_if_neq("), "{rust}");
        assert!(rust.contains("if s.roughness != "), "{rust}");
    }

    #[test]
    fn transpiles_ease_sync_imports_picking_uishader_params_avian_and_propagate() {
        let schema = crate::HostSchema::from_manifest_json(include_str!(
            "../../../../.kalpa/schema_manifest.json"
        ))
        .expect("valid schema_manifest.json");
        let src = r#"
module test::six_fixes;
use kalpa::prelude;

extern component UiShaderParams;
extern struct UiGradientStop, UiShadowSpec, UiSliceHandle;
extern opaque resource UiPool;
extern message PlaySound;
extern entity event pointer_click, pointer_over;
extern set avian::PhysicsSystems;
extern fn ease::cubic_in_out(t: f32) -> f32;
extern fn ease::expo_out(t: f32) -> f32;
extern fn ui_pool::alloc_gradient_stops(pool: &mut UiPool) -> UiSliceHandle;
extern fn ui_pool::push_gradient_stop(pool: &mut UiPool, h: UiSliceHandle, stop: UiGradientStop);
extern fn ui_pool::push_shadow(pool: &mut UiPool, h: UiSliceHandle, spec: UiShadowSpec);

entity event CascadePulse {
    hop: u32,
}

on on_click(ev: pointer_click, _target: Entity) {
    let _pos = ev.position;
    let _wp = ev.world_pos;
    if ev.button == 0_u8 && ev.count > 0_u8 {
        send(PlaySound { path: "audio/click.ogg", volume: 0.5, speed: 1.0, spatial: 0_u8 });
    }
    stop_propagation();
}

on on_over(ev: pointer_over, _target: Entity) {
    let _pos = ev.position;
}

on on_cascade(ev: CascadePulse, _target: Entity) {
    let _h = ev.hop;
    stop_propagation();
}

sys drive(pool: &mut UiPool) {
    let h = ui_pool::alloc_gradient_stops(pool);
    ui_pool::push_gradient_stop(pool, h, UiGradientStop { color: vec4(1.0, 0.0, 0.0, 1.0), point: 0.0, hint: 0.5 });
    ui_pool::push_shadow(pool, h, UiShadowSpec { color: vec4(0.0, 0.0, 0.0, 0.5) });
    let _a = ease::cubic_in_out(0.5);
    let _b = ease::expo_out(0.5);
    query(sh: &mut UiShaderParams).update(|(sh)| {
        sh.params[0].x = 1.0;
    });
}

schedule FixedUpdate {
    drive before(avian::PhysicsSystems),
}
"#;
        let parsed = crate::parse(src);
        assert!(parsed.diagnostics.is_empty(), "{:?}", parsed.diagnostics);
        let mir = crate::analyze(&parsed, &schema).expect("analyze");
        let rust = transpile_rust(&mir).expect("transpile");
        assert!(rust.contains("fn kratu_ease_cubic_in_out("), "{rust}");
        assert!(rust.contains("fn kratu_ease_expo_out("), "{rust}");
        assert!(rust.contains("PlaySound"), "{rust}");
        assert!(rust.contains("UiGradientStop"), "{rust}");
        assert!(rust.contains("UiShadowSpec"), "{rust}");
        assert!(
            rust.contains("On<bevy::picking::events::PointerClick>"),
            "{rust}"
        );
        assert!(
            rust.contains("On<bevy::picking::events::PointerOver>"),
            "{rust}"
        );
        assert!(rust.contains("ev.pointer.position"), "{rust}");
        assert!(
            rust.contains("ev.hit.position.unwrap_or(Vec3::ZERO)"),
            "{rust}"
        );
        assert!(rust.contains("PointerButton::Primary"), "{rust}");
        assert!(rust.contains("sh.params[0][0]"), "{rust}");
        assert!(
            rust.contains(".before(avian3d::prelude::PhysicsSystems::StepSimulation)"),
            "{rust}"
        );
        assert!(
            rust.contains("#[entity_event(propagate, auto_propagate)]\npub struct CascadePulse"),
            "{rust}"
        );
    }
}
