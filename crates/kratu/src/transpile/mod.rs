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

use crate::backend_types::KratuError;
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

const SYNC: &str = "CameraParams,LightParams,MeshSource,ShaderUniforms,SurfaceAssets,SurfaceParams";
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
    sync: BTreeSet<&'static str>,
    istr: bool,
    helpers_needed: BTreeSet<(&'static str, &'static str)>,
    sets: BTreeMap<String, String>,
    dyn_sets: BTreeMap<String, String>,
    once: HashSet<String>,
    sys_names: HashMap<String, String>,
    obs_names: Vec<String>,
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
        out: String::with_capacity(4096),
        ind: 0,
        qs: &[],
        pset: HashMap::new(),
        pset_groups: Vec::new(),
        pset_child: HashSet::new(),
        sync: BTreeSet::new(),
        istr: false,
        helpers_needed: BTreeSet::new(),
        sets: BTreeMap::new(),
        dyn_sets: BTreeMap::new(),
        once: HashSet::new(),
        sys_names: HashMap::new(),
        obs_names: Vec::new(),
        u: ProcUsage::default(),
    };
    c.emit_all();
    let mut h = String::from(
        "#![forbid(unsafe_code)]\n#![allow(dead_code, missing_docs)]\nuse bevy::prelude::*;\n",
    );
    on! {c.istr, h.push_str("use kalpa_abi::InlineStr;\n")};
    on! {!c.sync.is_empty(), { let _ = writeln!(h, "use kalpa_sync::{{KalpaSyncPlugin, {}}};", j!(c.sync.iter().copied(), |x| x)); }};
    h.push('\n');
    h.push_str(&c.out);
    Ok(h)
}

impl<'a> TranspileCtx<'a> {
    /// Captures everything written to `self.out` during `f(self)` into a separate `String`.
    fn sub(&mut self, f: impl FnOnce(&mut Self)) -> String {
        let o = mem::take(&mut self.out);
        f(self);
        mem::replace(&mut self.out, o)
    }
    /// Records a `kalpa_sync` rendering-sync component name if `n` matches one of the 6 sync types.
    fn note_n(&mut self, n: &str) {
        on! {let Some(s) = SYNC.split(',').find(|&x| x == n), self.sync.insert(s)};
    }
    /// Recursively notes `InlineStr` and `kalpa_sync` imports required by `ty`.
    fn note_ty(&mut self, ty: &MirType) {
        cases! { ty; MirType::InlineStr(_) => self.istr = true, MirType::Array(i, _) | MirType::Option(i) => self.note_ty(i), MirType::Struct { name, fields, .. } => { self.note_n(name); each! {fields, f => on! {!f.is_padding, self.note_ty(&f.ty)}}; }, _ => {} }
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
    /// (`0`: keys, `1`: mouse, `2`: windows, `3`: motion_msgs, `4`: motion_cursor, `5`: wheel_msgs, `6`: wheel_cursor).
    fn input_var(&mut self, idx: u32, kind: u8) -> String {
        if let Some(v) = self.u.input_vars.get(&(idx, kind)) {
            return v.clone();
        }
        let pref = match kind {
            0 => "keys",
            1 => "mouse",
            2 => "windows",
            3 => "motion_msgs",
            4 => "motion_cursor",
            5 => "wheel_msgs",
            _ => "wheel_cursor",
        };
        let v = self.u.scope.alloc(pref);
        self.u.input_vars.insert((idx, kind), v.clone());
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
    /// Emits comma-separated expressions with outer redundant parentheses stripped.
    fn exs(&mut self, es: &[MirExpr]) -> String {
        j! {es.iter(), |e| unp(&self.ex(e)).to_owned()}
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
            let base = match o.kind {
                MirObserverKind::Global | MirObserverKind::Entity => {
                    f! {"on_{}", snake(&o.target_name)}
                }
                MirObserverKind::OnAdd => f! {"on_add_{}", snake(&o.target_name)},
                MirObserverKind::OnRemove => f! {"on_remove_{}", snake(&o.target_name)},
            };
            self.obs_names.push(alloc_mod(&base));
        }
    }

    /// Emits the entire module body (types, `KratuSet`, helpers, systems, observers, `Plugin`).
    fn emit_all(&mut self) {
        self.init_module_names();
        let sdefs = collect_struct_defs(self.mir);
        each! { &self.mir.schedules, e => {
            each! {[&e.set_name, &e.before_set, &e.after_set].into_iter().flatten(), raw => on! {!self.sets.contains_key(raw), {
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
        each! { &self.mir.structs, st => on! {let MirType::Struct { name, fields, .. } = st, self.pod("#[repr(C)]\n#[derive(Copy, Clone, Debug, PartialEq)]", name, fields, sdefs.get(name.as_str()).copied().unwrap_or(&[]))} };
        each! { &self.mir.enums, en => on! {let MirType::Enum { name, variants } = en, self.enm("#[repr(u8)]\n#[derive(Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]", name, variants, 0)} };
        each! { &self.mir.components, mc => on! {!mc.is_extern, {
            let st = iff! {mc.flags & 1 == 0, "summary_tick", "storage = \"SparseSet\""};
            let rqs: Vec<_> = mc.required_comps.iter().map(|r| { self.note_n(r); comp_rn_ident(r) }).collect();
            let rq = iff! {rqs.is_empty(), String::new(), f! {"\n#[require({})]", rqs.join(", ")}};
            if let Some(vs) = &mc.enum_variants { let h = f! {"#[repr(u8)]\n#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]\n#[component({st})]{rq}"}; self.enm(&h, &mc.name, vs, mc.default_bytes.first().copied().unwrap_or(0)); }
            else if mc.size == 0 { w! {self, "#[derive(Component, Copy, Clone, Debug, Default, PartialEq, Eq)]\n#[component({st})]{rq}\npub struct {};\n", ident(&mc.name)}; }
            else { let h = f! {"#[derive(Component, Copy, Clone, Debug, PartialEq)]\n#[component({st})]{rq}"}; self.pod(&h, &mc.name, &mc.fields, &mc.default_bytes); }
        }}};
        each! { &self.mir.states, s => {
            let h = match &s.parent { Some((p, pv)) => f! {"#[derive(SubStates, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]\n#[source({} = {}::{})]", ident(p), ident(p), state_var(self.mir, p, *pv)}, None => "#[derive(States, Copy, Clone, Debug, Default, PartialEq, Eq, Hash)]".into() };
            self.enm(&h, &s.name, &s.variants.iter().enumerate().map(|(i, v)| (v.clone(), i as u8)).collect::<Vec<_>>(), s.default_variant as u8);
        }};
        each! { &self.mir.relations, rel => { let r = ident(rel); let rs = ident(&f! {"{rel}Sources"}); w! {self, "#[derive(Component, Copy, Clone, Debug, PartialEq, Eq)]\n#[relationship(relationship_target = {rs})]\npub struct {r}(pub Entity);\n#[derive(Component, Debug, Default)]\n#[relationship_target(relationship = {r})]\npub struct {rs}(Vec<Entity>);\n"}; }};
        each! { &self.mir.resources, r => on! {!r.is_extern, self.pod("#[derive(Resource, Copy, Clone, Debug, PartialEq)]", &r.name, &r.fields, &r.default_bytes)} };
        each! { &self.mir.events, ev => on! {!ev.is_extern, self.pod(&f! {"#[derive({}, Copy, Clone, Debug, PartialEq)]", iff!{ev.is_entity_event, "EntityEvent", "Event"}}, &ev.name, &ev.fields, &ev.default_bytes)} };
        each! { &self.mir.messages, m => on! {!m.is_extern && m.name != "AppExit", self.pod("#[derive(Message, Copy, Clone, Debug, PartialEq)]", &m.name, &m.fields, &m.default_bytes)} };
        on! {!self.sets.is_empty() || !self.dyn_sets.is_empty(), { w! {self, "#[derive(SystemSet, Copy, Clone, Debug, PartialEq, Eq, Hash)]\npub enum KratuSet {{"}; each! {self.sets.values().chain(self.dyn_sets.values()).cloned().collect::<Vec<_>>(), v => w! {self, "    {v},"}}; w! {self, "}}\n"}; }};
        each! { &self.mir.helper_fns, hf => {
            each! {&hf.params, (_, t) => self.note_ty(t)}; self.note_ty(&hf.ret);
            (self.qs, self.pset, self.pset_groups, self.pset_child, self.ind) = (&[], HashMap::new(), Vec::new(), HashSet::new(), 1);
            let mut scope = NameScope::from_proc(&[], &[], &hf.body, None);
            each! {&hf.params, (pn, _) => { scope.reserved.insert(ident(pn)); }};
            self.u = ProcUsage { scope, ..Default::default() };
            let ret_ty = (hf.ret != MirType::Unit).then_some(&hf.ret);
            let hb = self.sub(|c| c.stmts_inner(&hf.body, ret_ty, None));
            let params_s = j! {hf.params.iter(), |(n, t)| {
                let id = ident(n);
                let pn = iff! {self.u.hf_reads.contains(n) || id.starts_with('_'), id, prefix_underscore(&id)};
                f! {"{pn}: {}", rust_ty(t)}
            }};
            w! {self, "pub fn {}({params_s}){} {{\n{hb}}}\n", ident(&hf.name), iff! {hf.ret == MirType::Unit, String::new(), f! {" -> {}", rust_ty(&hf.ret)}}};
        }};
        each! { &self.mir.systems, s => {
            let fn_name = self.sys_names.get(&s.name).cloned().unwrap_or_else(|| ident(&s.name));
            self.emit_proc(&fn_name, &s.name, (&s.params, &s.queries, &s.body, None));
        }};
        for idx in 0..self.mir.observers.len() {
            let o = &self.mir.observers[idx];
            let fn_name = self
                .obs_names
                .get(idx)
                .cloned()
                .unwrap_or_else(|| ident(&o.name));
            self.note_n(&o.target_name);
            self.emit_proc(&fn_name, &o.name, (&o.params, &o.queries, &o.body, Some(o)));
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
        u.scope = scope;
        self.u = u;
    }

    /// Emits one Bevy system or observer with human-readable signatures and inline `Query` types.
    fn emit_proc(&mut self, fn_name: &str, raw_name: &str, (res, qs, body, obs): ProcIn<'a>) {
        (self.qs, self.ind) = (qs, 1);
        self.pset.clear();
        self.pset_groups.clear();
        self.pset_child.clear();
        each! {qs, q => on! {!q.is_message, { each! {&q.terms, t => self.note_n(&t.comp_name)}; }}};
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

        let body_s = self.sub(|c| {
            on! {once, w! {c, "    if *{} {{\n        return;\n    }}\n    *{} = true;", c.u.once_var, c.u.once_var}};
            c.stmts(body, false);
        });
        let mut prelude = String::new();
        for (&(res_idx, off), vn) in &self.u.input_field_vars.clone() {
            match off {
                72 => {
                    let wv = self.input_var(res_idx, 2);
                    let _ = writeln!(
                        prelude,
                        "    let {vn}: Vec2 = {wv}.iter().find_map(Window::cursor_position).unwrap_or(Vec2::ZERO);"
                    );
                }
                80 => {
                    let mv = self.input_var(res_idx, 3);
                    let mc = self.input_var(res_idx, 4);
                    let _ = writeln!(
                        prelude,
                        "    let {vn}: Vec2 = {mv}.map_or(Vec2::ZERO, |msgs| {mc}.read(&msgs).fold(Vec2::ZERO, |acc, ev| acc + ev.delta));"
                    );
                }
                _ => {
                    let wv = self.input_var(res_idx, 5);
                    let wc = self.input_var(res_idx, 6);
                    let _ = writeln!(
                        prelude,
                        "    let {vn}: Vec2 = {wv}.map_or(Vec2::ZERO, |msgs| {wc}.read(&msgs).fold(Vec2::ZERO, |acc, ev| acc + Vec2::new(ev.x, ev.y)));"
                    );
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
            let ev_param = iff! {self.u.flags & 2 != 0, self.u.ev_var.as_str(), "_trigger"};
            let ev_ty = cases! { o.kind;
                MirObserverKind::Global | MirObserverKind::Entity => ident(&o.target_name),
                MirObserverKind::OnAdd => f! {"Add<{}>", comp_rn_ident(&o.target_name)},
                MirObserverKind::OnRemove => f! {"Remove<{}>", comp_rn_ident(&o.target_name)}
            };
            push! {sig, "{ev_param}: On<{ev_ty}>"};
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
                    on! {m & 4 != 0, push! {sig, "{}: Query<&Window>", self.u.input_vars.get(&(i, 2)).map_or("windows", String::as_str)}};
                    on! {m & 8 != 0, {
                        push! {sig, "{}: Option<Res<bevy::ecs::message::Messages<bevy::input::mouse::MouseMotion>>>", self.u.input_vars.get(&(i, 3)).map_or("motion_msgs", String::as_str)};
                        push! {sig, "mut {}: Local<bevy::ecs::message::MessageCursor<bevy::input::mouse::MouseMotion>>", self.u.input_vars.get(&(i, 4)).map_or("motion_cursor", String::as_str)};
                    }};
                    on! {m & 16 != 0, {
                        push! {sig, "{}: Option<Res<bevy::ecs::message::Messages<bevy::input::mouse::MouseWheel>>>", self.u.input_vars.get(&(i, 5)).map_or("wheel_msgs", String::as_str)};
                        push! {sig, "mut {}: Local<bevy::ecs::message::MessageCursor<bevy::input::mouse::MouseWheel>>", self.u.input_vars.get(&(i, 6)).map_or("wheel_cursor", String::as_str)};
                    }};
                },
                "TransformLayout" => {},
                other => {
                    let vn = self.u.res_vars.get(&i).map_or("res", String::as_str);
                    push! {sig, "{}{}{vn}: {}<{}>", iff! {p.mutable && m & 2 != 0, "mut ", ""}, iff! {m & 1 != 0, "", "_"}, iff! {p.mutable, "ResMut", "Res"}, ident(other)};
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
            (query_ty(q, fe), nt >= 4)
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

    /// Emits small private arithmetic parity helpers (`kratu_div_*`, `kratu_rem_*`) only when used.
    fn emit_math_helpers(&mut self) {
        let helpers: Vec<_> = self.helpers_needed.iter().copied().collect();
        for (op, ty) in helpers {
            if matches!(ty, "f32" | "f64") {
                w! {self, "#[inline]\nfn kratu_rem_{ty}(lhs: {ty}, rhs: {ty}) -> {ty} {{\n    if rhs == 0.0 {{ 0.0 }} else {{ lhs % rhs }}\n}}\n"};
            } else if op == "div" {
                let expr = iff! {ty.starts_with('i'), "lhs.wrapping_div(rhs)", "lhs / rhs"};
                w! {self, "#[inline]\nfn kratu_div_{ty}(lhs: {ty}, rhs: {ty}) -> {ty} {{\n    if rhs == 0 {{ 0 }} else {{ {expr} }}\n}}\n"};
            } else {
                let expr = iff! {ty.starts_with('i'), "lhs.wrapping_rem(rhs)", "lhs % rhs"};
                w! {self, "#[inline]\nfn kratu_rem_{ty}(lhs: {ty}, rhs: {ty}) -> {ty} {{\n    if rhs == 0 {{ 0 }} else {{ {expr} }}\n}}\n"};
            }
        }
    }

    /// Emits `<PascalModuleName>Plugin` wiring `KalpaSyncPlugin` (if needed), resources,
    /// states, messages, observers, and scheduled systems (`in_set`/`before`/`after`/`run_if`).
    fn emit_plugin(&mut self) {
        let b = pascal(&self.mir.name);
        let pn = iff! {b.is_empty() || b.starts_with(|c: char| c.is_ascii_digit()), "KratuModulePlugin".into(), f! {"{b}Plugin"}};
        w! {self, "pub struct {pn};\nimpl Plugin for {pn} {{\n    fn build(&self, app: &mut App) {{"};
        on! {!self.sync.is_empty(), w! {self, "        app.add_plugins(KalpaSyncPlugin);"}};
        each! {&self.mir.resources, r => on! {!r.is_extern, w! {self, "        app.init_resource::<{}>();", ident(&r.name)}}};
        each! {&self.mir.states, s => w! {self, "        app.{}::<{}>();", iff! {s.parent.is_some(), "add_sub_state", "init_state"}, ident(&s.name)}};
        each! {&self.mir.messages, m => on! {!m.is_extern && m.name != "AppExit", w! {self, "        app.add_message::<{}>();", ident(&m.name)}}};
        each! {&self.obs_names, on => w! {self, "        app.add_observer({on});"}};
        each! {&self.mir.schedules, e => {
            if e.is_extern_sys { w! {self, "        // extern sys {}", e.system}; continue; }
            let sched = match &e.schedule_state { Some((st, v)) if matches!(e.schedule.as_str(), "OnEnter" | "OnExit") => f! {"{}({}::{})", e.schedule, ident(st), state_var(self.mir, st, *v)}, _ => e.schedule.clone() };
            let mut cfg = self.sys_names.get(&e.system).cloned().unwrap_or_else(|| ident(&e.system));
            each! {[(&e.set_name, "in_set"), (&e.before_set, "before"), (&e.after_set, "after")], (opt, m) => on! {let Some(raw) = opt, on! {let Some(v) = self.sets.get(raw), cfg = f! {"{cfg}.{m}(KratuSet::{v})"}}}};
            on! {let Some(dv) = self.dyn_sets.get(&sched_key(e)), cfg = f! {"{cfg}.{}(KratuSet::{dv})", match e.once_phase { Some(MirOncePhase::Pre) => "before", Some(MirOncePhase::Post) => "after", None => "in_set" }}};
            on! {let Some((ws, wv)) = &e.when_state, cfg = f! {"{cfg}.run_if(in_state({}::{}))", ident(ws), state_var(self.mir, ws, *wv)}};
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
        if need_r && !matches!(q.sink, MirSink::Any { .. } | MirSink::Reduce { .. }) {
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
        self.u.flags = iff! {q.entity_target.is_none() && (q.is_message || matches!(q.sink, MirSink::Any { .. } | MirSink::Reduce { .. })), self.u.flags | 4, self.u.flags & !4};
        let et = q.entity_target.as_ref().map(|e| self.ex(e));
        let (cond, gf) = (self.row_cond(q), iff! {q_mut(q), "get_mut", "get"});
        let src_r = iff! {q.is_message, msg_src, f! {"{qv}.iter()"}};
        let own_pset = self
            .pset
            .get(&q.query_idx)
            .copied()
            .filter(|_| !self.pset_child.contains(&q.query_idx));
        let wrap = cases! { &q.sink; MirSink::Count | MirSink::Any { .. } | MirSink::Reduce { .. } => true, _ => need_r || own_pset.is_some() };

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
                MirSink::Count if cond.is_none() && et.is_none() => w! {c, "{ip}{src_r}.count()"},
                MirSink::Any { expr } => {
                    let (e, pat) = (unp(&c.ex(expr)).to_owned(), c.q_pat(q));
                    let pred = cond.as_ref().map_or(e.clone(), |cd| f! {"{} && {}", unp(cd), unp(&e)});
                    w! {c, "{ip}{}", et.as_ref().map_or_else(|| f! {"{src_r}.any(|{pat}| {pred})"}, |t| f! {"if let Ok({pat}) = {qv}.{gf}({}) {{ {pred} }} else {{ false }}", unp(t)})};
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
                    let iter_src = et.as_ref().map_or_else(|| f! {"for {pat} in {}", iff! {q.is_message, src_r, f! {"&{qv}"}}}, |t| f! {"if let Ok({pat}) = {qv}.{gf}({})", unp(t)});
                    w! {c, "{ip}let mut {an} = {};\n{ip}{iter_src} {{\n{ip}    {}\n{ip}}}\n{ip}{an}", unp(&iv), cond.as_ref().map_or_else(|| step.clone(), |cd| f! {"if {} {{ {step} }}", unp(cd)})};
                },
                _ => {
                    let par = et.is_none() && !q.is_message && q.parallel && matches!(q.sink, MirSink::Update { .. } | MirSink::Count);
                    let cnt = c.u.q_binds.get(&q.query_idx).map_or_else(String::new, |b| b.cnt_var.clone());
                    let pi = c.ind; c.ind += usize::from(wrap) + 1 + usize::from(cond.is_some());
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
                    let hd = if let Some(t) = &et {
                        f! {"if let Ok({pat}) = {qv}.{gf}({}) {{", unp(t)}
                    } else if par {
                        f! {"{qv}.{}().for_each(|{pat}| {{", iff! {q_mut(q), "par_iter_mut", "par_iter"}}
                    } else {
                        f! {"for {pat} in {} {{", iff! {q.is_message, src_r, iff! {q_mut(q), f! {"&mut {qv}"}, f! {"&{qv}"}}}}
                    };
                    w! {c, "{ip}{hd}"};
                    on! {let Some(cd) = &cond, w! {c, "{ip}    if {} {{", unp(cd)}};
                    c.out.push_str(&sb);
                    on! {cond.is_some(), w! {c, "{ip}    }}"}};
                    if wrap || need_r {
                        w! {c, "{ip}}}{}", iff! {par, ");", ""}};
                    } else {
                        let _ = write!(c.out, "{ip}}}{}", iff! {par, ");", ""});
                    }
                    on! {need_r, w! {c, "{ip}{}", iff! {par, f! {"{cnt}.load(std::sync::atomic::Ordering::Relaxed)"}, cnt}}};
                }
            }
            on! {wrap, { let _ = write!(c.out, "{p}}}"); }};
        });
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
                    let rhs = match expr {
                        MirExpr::QueryExpr(q) => self.query(q, true).trim_start_matches(' ').to_owned(),
                        _ => unp(&self.ex_typed_for(expr, Some(ty))).to_owned(),
                    };
                    let (is_read, is_mut) = scan_local_use(name, rest, tail_expr);
                    let mut base_name = if name.starts_with("__kratu_hoist_") || name.starts_with("__kratu_tmp_") {
                        let pref = local_hint(name, expr);
                        let clean = self.u.scope.alloc(pref);
                        self.u.local_names.insert(name.clone(), clean.clone());
                        clean
                    } else {
                        ident(name)
                    };
                    if !is_read && !base_name.starts_with('_') {
                        base_name = prefix_underscore(&base_name);
                    }
                    let mut_kw = iff! {*mutable && is_mut, "mut ", ""};
                    wi! {self, "let {mut_kw}{base_name}: {} = {rhs};", rust_ty(ty)};
                },
                MirStmt::Assign { target, op, expr } => {
                    if let MirLValue::Index { index, len: 0, .. } = target {
                        let _ = self.ex(index);
                        let _ = self.ex(expr);
                        continue;
                    }
                    let tty = lv_ty(target);
                    let (rhs, s) = (self.ex_typed_for(expr, Some(&tty)), AOPS.split(' ').nth(*op as usize).unwrap_or("="));
                    match self.lv(target, false) {
                        (a, Some(0)) if *op == AssignOp::Assign => wi! {self, "{a} = {}.to_array();", atom(&rhs)},
                        (a, Some(0)) => wi! {self, "{{ let v = Vec4::from_array({a}) {} {}; {a} = v.to_array(); }}", &s[..s.len() - 1], atom(&rhs)},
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
                    let cm = self.cmd();
                    let b = self.spawn(sp, self.ind);
                    wi! {self, "{cm}{};", iff! {b == "()", "spawn_empty()".into(), f! {"spawn({b})"}}};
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
                MirStmt::Insert { entity, comps } => wi! {self, "{}entity({}).try_insert({});", self.cmd(), unp(&self.ex(entity)), tup(comps.iter().map(|x| self.comp(x)).collect())},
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
                MirStmt::Trigger { target, event, payload } => wi! {self, "{}trigger({});", self.cmd(), self.trig(event, payload, target.as_ref())},
                MirStmt::SendMsg { message, payload } => {
                    let wv = self.set_var(2, message);
                    let mty = self.mir.messages.iter().find(|m| m.name == *message).map(|m| MirType::Struct { name: m.name.clone(), size: m.size, align: m.align, fields: m.fields.clone() });
                    let pl = self.ex_typed_for(payload, mty.as_ref());
                    wi! {self, "{wv}.write({});", unp(&pl)};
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
                    let qs = self.query(q, q.bind_result.is_some());
                    if let Some(r) = q.bind_result.as_deref() {
                        let stripped = qs.trim_start_matches(' ');
                        let (is_read, _) = scan_local_use(r, rest, tail_expr);
                        let id = ident(r);
                        let rn = iff! {is_read || id.starts_with('_'), id, prefix_underscore(&id)};
                        wi! {self, "let {rn} = {stripped};"};
                    } else {
                        self.out.push_str(&qs);
                        self.out.push('\n');
                    }
                },
                MirStmt::If { cond, then_body, else_body } => wi! {self, "{}", self.e_if(cond, (then_body, None), (else_body, None))},
                MirStmt::Match { scrutinee, scrutinee_ty, arms } => {
                    wi! {self, "match {} {{", unp(&self.ex(scrutinee))};
                    let skip = iff! {matches!(arms.last(), Some((MirPattern::Wildcard, b)) if b.is_empty()) && all_cov(self.mir, scrutinee_ty, arms.iter().take(arms.len() - 1).map(|a| &a.0)), arms.len() - 1, arms.len()};
                    self.ind += 2;
                    each! {&arms[..skip], (pat, body) => { let p = "    ".repeat(self.ind - 1); w! {self, "{p}{} => {{", pat_s(self.mir, pat, scrutinee_ty)}; self.stmts(body, false); w! {self, "{p}}}"}; }};
                    self.ind -= 2; wi! {self, "}}"};
                },
                MirStmt::ForRange { var, start, end, inclusive, body } => {
                    let id = ident(var);
                    let (is_read, _) = scan_local_use(var, body, None);
                    let fv = iff! {is_read || id.starts_with('_'), id, prefix_underscore(&id)};
                    wi! {self, "for {fv} in {}{}{} {{", unp(&self.ex(start)), iff! {*inclusive, "..=", ".."}, unp(&self.ex(end))};
                    self.ind += 1; self.stmts(body, false); self.ind -= 1; wi! {self, "}}"};
                },
                MirStmt::DebugGizmo { .. } => {}
            }
        }};
    }

    /// Emits a `spawn_batch` item while snapshotting any captured non-`Copy` resources, query
    /// columns, or system-param reads into `'static` `Copy`/`Clone` bindings beforehand.
    fn emit_spawn_batch_item(&mut self, item: &MirSpawn, base_ind: usize) -> (Vec<String>, String) {
        let mut cap = SpawnCaptures::default();
        collect_spawn_captures(item, &mut cap);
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
                let comp_name = self
                    .qs
                    .iter()
                    .find(|q| q.query_idx == qi)
                    .and_then(|q| {
                        q.terms
                            .iter()
                            .find(|t| t.term_idx == Some(ti))
                            .map(|t| t.comp_name.as_str())
                    })
                    .unwrap_or("");
                let clone_only = matches!(comp_name, "EntityName" | "SurfaceAssets");
                if is_opt && !self.col(qi, ti, 1) {
                    push! {pre, "let {vn} = {vn}.as_deref().{}();", iff! {clone_only, "cloned", "copied"}};
                } else if clone_only {
                    push! {pre, "let {vn} = {vn}.clone();"};
                } else if is_opt && self.col(qi, ti, 1) {
                    let stars = "*"
                        .repeat(self.u.hoist_stars.get(&(qi, ti)).copied().unwrap_or(1) as usize);
                    push! {pre, "let {vn} = {stars}{vn};"};
                } else {
                    push! {pre, "let {vn} = *{vn};"};
                }
                self.u.copied_cols.insert((qi, ti));
                added_cols.push((qi, ti));
            }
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
        on! {sc.comp_name == "EntityName", return f! {"Name::new({})", sc.field_writes.first().map_or_else(|| "\"\"".into(), |(_, e)| match e { MirExpr::Literal(MirConst::Str(s)) => f! {"{s:?}"}, _ => f! {"{}.as_str()", atom(&self.ex(e))} })}};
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
        on! {ws.is_empty() && ext.is_none() && db.is_empty(), return f! {"{}::default()", ident(n)}};
        let (mut ps, mut nd) = (Vec::new(), db.is_empty() && SYNC.split(',').any(|x| x == n));
        on! {let Some(v) = ext, push! {ps, "{}: {v}", ev_target_field(self.mir, n)}};
        each! {fs, f => on! {!f.is_padding, {
            self.note_ty(&f.ty);
            if let Some((_, expr)) = ws.iter().rfind(|(o, _)| *o == f.offset) {
                let v = match (&f.ty, expr) {
                    (MirType::InlineStr(cap), MirExpr::Literal(MirConst::Str(s))) => {
                        self.istr = true;
                        iff! {s.is_empty(), f! {"InlineStr::<{cap}>::new()"}, f! {"InlineStr::<{cap}>::from_str_trunc({s:?})"}}
                    }
                    _ => self.ex_typed_for(expr, Some(&f.ty)),
                };
                push! {ps, "{}: {}", ident(&f.name), iff! {sync_v4(n, &f.name), f! {"{}.to_array()", atom(&v)}, iff! {n == "ShaderUniforms" && f.name == "params", f! {"{}.map(|v| v.to_array())", atom(&v)}, unp(&v).into()}}};
            } else if db.len() >= (f.offset + f.ty.size()) as usize {
                push! {ps, "{}: {}", ident(&f.name), dec_def(self.mir, &f.ty, db, f.offset as usize)};
            } else {
                nd = true;
            }
        }}};
        f! {"{} {{ {}{} }}", ident(n), ps.join(", "), iff! {nd, ", ..default()", ""}}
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
            MirExpr::Local { name, .. } => {
                self.u.hf_reads.insert(name.clone());
                self.u.local_names.get(name).cloned().unwrap_or_else(|| ident(name))
            },
            MirExpr::StateHandle(_) => "0_u32".into(),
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
                        vn.to_owned()
                    } else if *o && self.col(*q, *t, 1) {
                        let stars = iff! {deref, "*".repeat(self.u.hoist_stars.get(&(*q, *t)).copied().unwrap_or(1) as usize), String::new()};
                        f! {"{stars}{vn}"}
                    } else if *o && deref {
                        let clone_only = self.qs.iter().find(|x| x.query_idx == *q).and_then(|x| x.terms.iter().find(|m| m.term_idx == Some(*t))).is_some_and(|m| matches!(m.comp_name.as_str(), "EntityName" | "SurfaceAssets"));
                        f! {"{vn}.as_deref().{}()", iff! {clone_only, "cloned", "copied"}}
                    } else {
                        iff! {*o || !deref, vn.to_owned(), f! {"*{vn}"}}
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
                if let MirExpr::Field { base: ub, offset: 0, .. } = &**base
                    && matches!(ub.ty(), MirType::Struct { name, .. } if name == "ShaderUniforms")
                {
                    f! {"Vec4::from_array({}.params[{idx}])", self.ex_m(ub, false, None)}
                } else {
                    f! {"{}[{idx}]", self.ex_m(base, false, None)}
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
                if matches!(op, BinOp::Eq | BinOp::Ne) && matches!(lhs.ty(), MirType::InlineStr(_)) {
                    let sym = iff! {*op == BinOp::Eq, "==", "!="};
                    let l = match &**lhs { MirExpr::Literal(MirConst::Str(s)) => f! {"{s:?}"}, _ => f! {"{}.as_str()", atom(&self.ex_m(lhs, false, None))} };
                    let r = match &**rhs { MirExpr::Literal(MirConst::Str(s)) => f! {"{s:?}"}, _ => f! {"{}.as_str()", atom(&self.ex_m(rhs, false, None))} };
                    return f! {"{l} {sym} {r}"};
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
            MirExpr::ConstructStruct { ty, default_bytes, field_writes } => match ty { MirType::Struct { name, fields, .. } => self.st_lit(name, iff! {fields.is_empty(), find_fields(self.mir, name), fields}, field_writes, default_bytes, None), _ => "()".into() },
            MirExpr::OptionSome { expr, inner_ty } => f! {"Some({})", unp(&self.ex_for(expr, Some(inner_ty)))},
            MirExpr::OptionNone { inner_ty } => f! {"None::<{}>", rust_ty(inner_ty)},
            MirExpr::OptionMethod { kind, expr, default, inner_ty } => match &**expr {
                MirExpr::QueryColRead { query_idx: q, term_idx: t, is_opt: true, .. } if self.col(*q, *t, 1) => cases! { kind;
                    OptionMethodKind::IsSome => "true".into(),
                    OptionMethodKind::IsNone => "false".into(),
                    OptionMethodKind::UnwrapOr => {
                        self.u.col_reads.insert((*q, *t));
                        f! {"{}{}", "*".repeat(self.u.hoist_stars.get(&(*q, *t)).copied().unwrap_or(1) as usize), self.col_var(*q, *t)}
                    },
                },
                MirExpr::QueryColRead { query_idx: q, term_idx: t, is_opt: true, .. } => {
                    self.u.col_reads.insert((*q, *t));
                    let vn = self.col_var(*q, *t).to_owned();
                    let clone_only = self.qs.iter().find(|x| x.query_idx == *q).and_then(|x| x.terms.iter().find(|m| m.term_idx == Some(*t))).is_some_and(|m| matches!(m.comp_name.as_str(), "EntityName" | "SurfaceAssets"));
                    cases! { kind;
                        OptionMethodKind::IsSome => f! {"{vn}.is_some()"},
                        OptionMethodKind::IsNone => f! {"{vn}.is_none()"},
                        OptionMethodKind::UnwrapOr => f! {"{vn}.as_deref().{}().unwrap_or({})", iff! {clone_only, "cloned", "copied"}, default.as_deref().map_or_else(|| "Default::default()".into(), |e| unp(&self.ex_typed_for(e, Some(inner_ty))).to_owned())},
                    }
                },
                _ => {
                    let x = self.ex(expr);
                    cases! { kind;
                        OptionMethodKind::IsSome => f! {"{}.is_some()", atom(&x)},
                        OptionMethodKind::IsNone => f! {"{}.is_none()", atom(&x)},
                        OptionMethodKind::UnwrapOr => f! {"{}.unwrap_or({})", atom(&x), default.as_deref().map_or_else(|| "Default::default()".into(), |e| unp(&self.ex_typed_for(e, Some(inner_ty))).to_owned())},
                    }
                },
            },
            MirExpr::InlineStrMethod { kind, expr, .. } => { self.istr = true; f! {"{}.{}", atom(&self.ex_m(expr, false, None)), iff! {matches!(kind, InlineStrMethodKind::Len), "len", "as_str().is_empty()"}} },
            MirExpr::MathIntrinsic { kind, args, ty } => self.e_intr(*kind, args, ty),
            MirExpr::ExternFnCall { path, args, .. } => {
                if path == "math::quat_from_euler" && let [arg] = args.as_slice() {
                    let a = self.ex(arg);
                    if is_simple_place(arg) {
                        let aa = atom(&a);
                        f! {"Quat::from_euler(EulerRot::XYZ, {aa}.x, {aa}.y, {aa}.z)"}
                    } else {
                        f! {"{{ let v = {}; Quat::from_euler(EulerRot::XYZ, v.x, v.y, v.z) }}", unp(&a)}
                    }
                } else {
                    f! {"{path}({})", self.exs(args)}
                }
            },
            MirExpr::HelperFnCall { name, args, .. } => {
                let param_tys: Vec<MirType> = self.mir.helper_fns.iter().find(|h| h.name == *name).map(|h| h.params.iter().map(|(_, t)| t.clone()).collect()).unwrap_or_default();
                let rendered = j! {args.iter().enumerate(), |(idx, a)| unp(&self.ex_for(a, param_tys.get(idx))).to_owned()};
                f! {"{}({rendered})", ident(name)}
            },
            MirExpr::InputMethod { res_idx: i, kind, code } => {
                *self.u.res.entry(*i).or_default() |= iff! {matches!(kind, InputMethodKind::MousePressed), 2, 1};
                let vn = self.input_var(*i, u8::from(matches!(kind, InputMethodKind::MousePressed)));
                cases! { kind;
                    InputMethodKind::IsPressed => f! {"{vn}.pressed({})", kratu_key_bit_to_bevy(*code).unwrap_or("KeyCode::Space")},
                    InputMethodKind::JustPressed => f! {"{vn}.just_pressed({})", kratu_key_bit_to_bevy(*code).unwrap_or("KeyCode::Space")},
                    InputMethodKind::MousePressed => f! {"{vn}.pressed({})", kratu_mouse_button_bit_to_bevy(*code).unwrap_or("MouseButton::Left")},
                }
            },
            MirExpr::GlobalTransformMethod { expr, kind } => f! {"{}.{}", atom(&self.ex_m(expr, false, None)), ["translation()", "forward().as_vec3()", "right().as_vec3()", "up().as_vec3()"][*kind as usize]},
            MirExpr::IfExpr { cond, then_body, then_val, else_body, else_val, ty } => self.e_if_for(cond, (then_body, then_val.as_deref()), (else_body, else_val.as_deref()), expected.or(Some(ty))),
            MirExpr::MatchExpr { scrutinee, scrutinee_ty, arms, ty } => {
                let exp = expected.or(Some(ty));
                let head = f! {"match {} {{ ", unp(&self.ex(scrutinee))};
                let prev = self.ind; self.ind = 0;
                let skip = iff! {matches!(arms.last(), Some((MirPattern::Wildcard, b, None)) if b.is_empty()) && all_cov(self.mir, scrutinee_ty, arms.iter().take(arms.len() - 1).map(|a| &a.0)), arms.len() - 1, arms.len()};
                let inner = self.sub(|c| each! {&arms[..skip], (pat, body, val) => {
                    let _ = write!(c.out, "{} => {{ ", pat_s(c.mir, pat, scrutinee_ty));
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

    /// Emits a bounded Rust array index expression matching JIT clamping (`<0 -> 0`, `>= len -> len - 1`).
    fn arr_idx(&mut self, index: &MirExpr, len: u32) -> String {
        let idx_ty = index.ty();
        let ex = atom(&self.ex(index));
        let max_i = len.saturating_sub(1);
        if idx_ty.is_signed_int() {
            f! {"({ex}.max(0) as usize).min({max_i})"}
        } else if idx_ty == MirType::U64 {
            f! {"({ex}.min({max_i}_u64) as usize)"}
        } else if idx_ty == MirType::Usize {
            f! {"{ex}.min({max_i})"}
        } else {
            f! {"({ex} as usize).min({max_i})"}
        }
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
        match expr {
            MirExpr::Binary { op, ty, rhs, .. } => {
                let rendered = self.ex(expr);
                if (matches!(op, BinOp::Div | BinOp::Rem)
                    && (ty.is_int() || (*op == BinOp::Rem && ty.is_float()))
                    && !is_safe_const_divisor(rhs, ty))
                    || matches!(op, BinOp::Shl | BinOp::Shr)
                {
                    return rendered;
                }
                let child_prec = bin_prec(*op);
                let need_p = child_prec < parent_prec || (is_rhs && child_prec == parent_prec);
                iff! {need_p, f! {"({rendered})"}, rendered}
            }
            MirExpr::Cast { from, to, .. }
                if from != to
                    && matches!(
                        parent_op,
                        BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne
                    ) =>
            {
                f! {"({})", unp(&self.ex(expr))}
            }
            _ => {
                let rendered = unp(&self.ex(expr)).to_owned();
                let trimmed = rendered.trim_start();
                if matches!(
                    expr,
                    MirExpr::IfExpr { .. } | MirExpr::MatchExpr { .. } | MirExpr::QueryExpr(_)
                ) || trimmed.starts_with('{')
                {
                    f! {"({trimmed})"}
                } else {
                    rendered
                }
            }
        }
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
            cases! { cond;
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
                    let s = iff! {matches!(cond, MirExpr::QueryOptIsSome { .. }), "true".into(), unp(&self.ex(cond)).to_owned()};
                    let needs_p = matches!(cond, MirExpr::Binary { op: BinOp::Or, .. } | MirExpr::IfExpr { .. } | MirExpr::MatchExpr { .. } | MirExpr::QueryExpr(_)) || s.trim_start().starts_with('{');
                    cs.push(Ok((s, needs_p)));
                },
            };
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
                    let rf = iff! {ow, iff! {self.u.flags & 4 == 0 && self.col(q, ti, 2), "ref mut ", "ref "}, ""};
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
                        let (bit, kind_a, kind_b, pref) = match offset {
                            72 => (4, 2, 2, "cursor_pos"),
                            80 => (8, 3, 4, "cursor_delta"),
                            88 => (16, 5, 6, "scroll_delta"),
                            _ => return "Vec2::ZERO".into(),
                        };
                        *self.u.res.entry(*i).or_default() |= bit;
                        let _ = self.input_var(*i, kind_a);
                        let _ = self.input_var(*i, kind_b);
                        if let Some(vn) = self.u.input_field_vars.get(&(*i, offset)) {
                            return vn.clone();
                        }
                        let vn = self.u.scope.alloc(pref);
                        self.u.input_field_vars.insert((*i, offset), vn.clone());
                        return vn;
                    }
                    return "Vec2::ZERO".into();
                },
                "AppExit" => return f! {"match {} {{ bevy::app::AppExit::Success => 0_u8, bevy::app::AppExit::Error(c) => c.get() }}", unp(&self.ex(base))},
                "EntityName" => { self.istr = true; return f! {"InlineStr::<64>::from_str_trunc({}.as_str())", atom(&self.ex_m(base, false, None))}; },
                "ChildOf" => return f! {"{}.parent()", atom(&self.ex_m(base, false, None))},
                _ if self.mir.relations.contains(name) => return f! {"{}.0", atom(&self.ex_m(base, false, None))},
                _ => on! {let Some(f) = field_at(self.mir, name, fields, offset), {
                    let (b, fi) = (atom(&self.ex_m(base, false, None)), ident(&f.name));
                    return iff! {sync_v4(name, &f.name), f! {"Vec4::from_array({b}.{fi})"}, iff! {name == "ShaderUniforms" && f.name == "params", f! {"{b}.params.map(Vec4::from_array)"}, f! {"{b}.{fi}"}}};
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
                    let sync = matches!(bty, MirType::Vec4) && cases! { &**base; MirLValue::Field { base: b, .. } => matches!(lv_ty(b), MirType::Struct { name, .. } if matches!(name.as_str(), "SurfaceParams" | "MeshSource" | "LightParams" | "CameraParams")), MirLValue::Index { base: b, .. } => matches!(b.as_ref(), MirLValue::Field { base: ub, .. } if matches!(lv_ty(ub), MirType::Struct { name, .. } if name == "ShaderUniforms")), _ => false };
                    let (lane, b) = ((*offset / 4) as usize & 3, self.lv(base, true).0);
                    return (iff! {sync, f! {"{b}[{lane}]"}, f! {"{b}.{}", ["x", "y", "z", "w"][lane]}}, None);
                }
                on! {let MirType::Struct { name, fields, .. } = &bty, on! {let Some(f) = field_at(self.mir, name, fields, *offset), return (f! {"{}.{}", self.lv(base, true).0, ident(&f.name)}, iff! {sync_v4(name, &f.name), Some(0), iff! {name == "ShaderUniforms" && f.name == "params", Some(1), None}})}};
                self.lv(base, as_base)
            },
            MirLValue::Index { base, index, len, .. } => {
                let idx = self.arr_idx(index, *len);
                on! {let MirLValue::Field { base: ub, offset: 0, .. } = base.as_ref(), on! {matches!(lv_ty(ub), MirType::Struct { name, .. } if name == "ShaderUniforms"), return (f! {"{}.params[{idx}]", self.lv(ub, true).0}, Some(0))}};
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
        | MirExpr::GlobalTransformMethod { expr, .. } => collect_reserved_expr(expr, out),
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
        | MirExpr::MathIntrinsic { args: elems, .. }
        | MirExpr::ExternFnCall { args: elems, .. }
        | MirExpr::HelperFnCall { args: elems, .. } => {
            for a in elems {
                collect_reserved_expr(a, out);
            }
        }
        MirExpr::ConstructStruct { field_writes, .. } => {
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
    if let MirPattern::Some { binding, inner } = pat {
        if let Some(b) = binding {
            out.insert(ident(b));
        }
        collect_reserved_pat(inner, out);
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
        MirSink::Count | MirSink::Despawn => {}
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
        MirStmt::Insert { entity, comps } => {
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
        MirStmt::QueryChain(inner) => {
            inner
                .entity_target
                .as_ref()
                .is_some_and(|e| expr_uses_ent(e, qi))
                || inner.filter.as_ref().is_some_and(|e| expr_uses_ent(e, qi))
                || match &inner.sink {
                    MirSink::Update { body, .. } | MirSink::ForEach { body } => {
                        stmts_use_ent(body, qi)
                    }
                    MirSink::Any { expr } | MirSink::Reduce { expr, .. } => expr_uses_ent(expr, qi),
                    _ => false,
                }
        }
        _ => false,
    })
}

fn expr_uses_ent(e: &MirExpr, qi: u32) -> bool {
    match e {
        MirExpr::QueryEntity(q) => *q == qi,
        MirExpr::Unary { expr, .. }
        | MirExpr::Cast { expr, .. }
        | MirExpr::Field { base: expr, .. }
        | MirExpr::Swizzle { base: expr, .. }
        | MirExpr::OptionSome { expr, .. }
        | MirExpr::InlineStrMethod { expr, .. }
        | MirExpr::GlobalTransformMethod { expr, .. } => expr_uses_ent(expr, qi),
        MirExpr::Binary { lhs, rhs, .. }
        | MirExpr::Index {
            base: lhs,
            index: rhs,
            ..
        } => expr_uses_ent(lhs, qi) || expr_uses_ent(rhs, qi),
        MirExpr::ConstructVec { elems, .. }
        | MirExpr::ConstructMat { elems }
        | MirExpr::ConstructArray { elems, .. }
        | MirExpr::MathIntrinsic { args: elems, .. }
        | MirExpr::ExternFnCall { args: elems, .. }
        | MirExpr::HelperFnCall { args: elems, .. } => elems.iter().any(|a| expr_uses_ent(a, qi)),
        MirExpr::ConstructStruct { field_writes, .. } => {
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
    let mut add = |fs: &'a [MirField], db: &'a [u8]| each! {fs, f => on! {!f.is_padding, on! {let MirType::Struct { name, size, .. } = &f.ty, on! {db.len() >= (f.offset + *size) as usize, m.entry(name.as_str()).or_insert(&db[f.offset as usize..(f.offset + *size) as usize])}}}};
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
                MirStmt::Insert { entity, comps } => {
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
            MirSink::Count | MirSink::Despawn => {}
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
            | MirExpr::GlobalTransformMethod { expr, .. } => {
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
            | MirExpr::MathIntrinsic { args: elems, .. }
            | MirExpr::ExternFnCall { args: elems, .. }
            | MirExpr::HelperFnCall { args: elems, .. } => {
                for a in elems {
                    walk_expr(a, in_loop, counts, multi);
                }
            }
            MirExpr::ConstructStruct { field_writes, .. } => {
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
            | MirExpr::GlobalTransformMethod { expr, .. } => {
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
    fn expr_reads(e: &MirExpr, key: (bool, u32, u32)) -> bool {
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
            | MirExpr::GlobalTransformMethod { expr, .. } => expr_reads(expr, key),
            MirExpr::Binary { lhs, rhs, .. }
            | MirExpr::Index {
                base: lhs,
                index: rhs,
                ..
            } => expr_reads(lhs, key) || expr_reads(rhs, key),
            MirExpr::ConstructVec { elems, .. }
            | MirExpr::ConstructMat { elems }
            | MirExpr::ConstructArray { elems, .. }
            | MirExpr::MathIntrinsic { args: elems, .. }
            | MirExpr::ExternFnCall { args: elems, .. }
            | MirExpr::HelperFnCall { args: elems, .. } => elems.iter().any(|a| expr_reads(a, key)),
            MirExpr::ConstructStruct { field_writes, .. } => {
                field_writes.iter().any(|(_, a)| expr_reads(a, key))
            }
            MirExpr::OptionMethod { expr, default, .. } => {
                expr_reads(expr, key) || default.as_deref().is_some_and(|d| expr_reads(d, key))
            }
            MirExpr::IfExpr {
                cond,
                then_val,
                else_val,
                ..
            } => {
                expr_reads(cond, key)
                    || then_val.as_deref().is_some_and(|v| expr_reads(v, key))
                    || else_val.as_deref().is_some_and(|v| expr_reads(v, key))
            }
            _ => false,
        }
    }
    expr_reads(expr, key)
}

/// Scans `ss` (and optional trailing `tail_expr`) to determine whether local `target` is read
/// or mutated outside stripped `DebugGizmo` statements, respecting inner shadowing.
fn scan_local_use(target: &str, ss: &[MirStmt], tail_expr: Option<&MirExpr>) -> (bool, bool) {
    fn pat_binds(pat: &MirPattern, target: &str) -> bool {
        match pat {
            MirPattern::Some { binding, inner } => {
                binding.as_deref() == Some(target) || pat_binds(inner, target)
            }
            _ => false,
        }
    }
    fn scan_lv(lv: &MirLValue, target: &str, read: &mut bool, mutated: &mut bool, is_write: bool) {
        match lv {
            MirLValue::Local { name, .. } => {
                if name == target {
                    if is_write {
                        *mutated = true;
                    } else {
                        *read = true;
                    }
                }
            }
            MirLValue::Field { base, .. } => scan_lv(base, target, read, mutated, is_write),
            MirLValue::Index { base, index, .. } => {
                scan_expr(index, target, read, mutated);
                scan_lv(base, target, read, mutated, is_write);
            }
            MirLValue::QueryCol { .. } | MirLValue::Res { .. } => {}
        }
    }
    fn scan_spawn(sp: &MirSpawn, target: &str, read: &mut bool, mutated: &mut bool) {
        for c in &sp.comps {
            for (_, e) in &c.field_writes {
                scan_expr(e, target, read, mutated);
            }
        }
        for ch in &sp.children {
            scan_spawn(ch, target, read, mutated);
        }
    }
    fn scan_query(q: &MirQueryChain, target: &str, read: &mut bool, mutated: &mut bool) {
        if let Some(nt) = &q.named_target {
            scan_expr(nt, target, read, mutated);
        }
        if let Some(et) = &q.entity_target {
            scan_expr(et, target, read, mutated);
        }
        if let Some(flt) = &q.filter {
            scan_expr(flt, target, read, mutated);
        }
        match &q.sink {
            MirSink::Update { body, .. } | MirSink::ForEach { body } => {
                scan_stmts(body, None, target, read, mutated);
            }
            MirSink::Any { expr } => scan_expr(expr, target, read, mutated),
            MirSink::Reduce {
                init,
                acc_name,
                expr,
            } => {
                scan_expr(init, target, read, mutated);
                if acc_name != target {
                    scan_expr(expr, target, read, mutated);
                }
            }
            MirSink::SpawnBatch { var, item } => {
                if var != target {
                    scan_spawn(item, target, read, mutated);
                }
            }
            MirSink::Trigger {
                payload, target: t, ..
            } => {
                scan_expr(payload, target, read, mutated);
                if let Some(e) = t {
                    scan_expr(e, target, read, mutated);
                }
            }
            MirSink::SendMsg { payload, .. } => scan_expr(payload, target, read, mutated),
            MirSink::Count | MirSink::Despawn => {}
        }
    }
    fn scan_expr(e: &MirExpr, target: &str, read: &mut bool, mutated: &mut bool) {
        match e {
            MirExpr::Local { name, .. } => {
                if name == target {
                    *read = true;
                }
            }
            MirExpr::QueryExpr(q) => scan_query(q, target, read, mutated),
            MirExpr::IfExpr {
                cond,
                then_body,
                then_val,
                else_body,
                else_val,
                ..
            } => {
                scan_expr(cond, target, read, mutated);
                scan_stmts(then_body, then_val.as_deref(), target, read, mutated);
                scan_stmts(else_body, else_val.as_deref(), target, read, mutated);
            }
            MirExpr::MatchExpr {
                scrutinee, arms, ..
            } => {
                scan_expr(scrutinee, target, read, mutated);
                for (pat, body, val) in arms {
                    if !pat_binds(pat, target) {
                        scan_stmts(body, val.as_deref(), target, read, mutated);
                    }
                }
            }
            MirExpr::Unary { expr, .. }
            | MirExpr::Cast { expr, .. }
            | MirExpr::Field { base: expr, .. }
            | MirExpr::Swizzle { base: expr, .. }
            | MirExpr::OptionSome { expr, .. }
            | MirExpr::InlineStrMethod { expr, .. }
            | MirExpr::GlobalTransformMethod { expr, .. } => scan_expr(expr, target, read, mutated),
            MirExpr::Binary { lhs, rhs, .. }
            | MirExpr::Index {
                base: lhs,
                index: rhs,
                ..
            } => {
                scan_expr(lhs, target, read, mutated);
                scan_expr(rhs, target, read, mutated);
            }
            MirExpr::ConstructVec { elems, .. }
            | MirExpr::ConstructMat { elems }
            | MirExpr::ConstructArray { elems, .. }
            | MirExpr::MathIntrinsic { args: elems, .. }
            | MirExpr::ExternFnCall { args: elems, .. }
            | MirExpr::HelperFnCall { args: elems, .. } => {
                for a in elems {
                    scan_expr(a, target, read, mutated);
                }
            }
            MirExpr::ConstructStruct { field_writes, .. } => {
                for (_, a) in field_writes {
                    scan_expr(a, target, read, mutated);
                }
            }
            MirExpr::OptionMethod { expr, default, .. } => {
                scan_expr(expr, target, read, mutated);
                if let Some(d) = default {
                    scan_expr(d, target, read, mutated);
                }
            }
            _ => {}
        }
    }
    fn scan_stmts(
        ss: &[MirStmt],
        tail: Option<&MirExpr>,
        target: &str,
        read: &mut bool,
        mutated: &mut bool,
    ) {
        for s in ss {
            match s {
                MirStmt::Let { name, expr, .. } => {
                    scan_expr(expr, target, read, mutated);
                    if name == target {
                        return;
                    }
                }
                MirStmt::Assign {
                    target: lv,
                    op,
                    expr,
                } => {
                    scan_expr(expr, target, read, mutated);
                    if *op != AssignOp::Assign {
                        scan_lv(lv, target, read, mutated, false);
                    }
                    scan_lv(lv, target, read, mutated, true);
                }
                MirStmt::Spawn(sp) => scan_spawn(sp, target, read, mutated),
                MirStmt::SpawnBatch {
                    var,
                    start,
                    end,
                    item,
                    ..
                } => {
                    scan_expr(start, target, read, mutated);
                    scan_expr(end, target, read, mutated);
                    if var != target {
                        scan_spawn(item, target, read, mutated);
                    }
                }
                MirStmt::Insert { entity, comps } => {
                    scan_expr(entity, target, read, mutated);
                    for c in comps {
                        for (_, e) in &c.field_writes {
                            scan_expr(e, target, read, mutated);
                        }
                    }
                }
                MirStmt::Remove { entity, .. } | MirStmt::Despawn { entity } => {
                    scan_expr(entity, target, read, mutated)
                }
                MirStmt::AddRelation { src, dst, .. }
                | MirStmt::RemoveRelation { src, dst, .. } => {
                    scan_expr(src, target, read, mutated);
                    scan_expr(dst, target, read, mutated);
                }
                MirStmt::Trigger {
                    target: t, payload, ..
                } => {
                    if let Some(e) = t {
                        scan_expr(e, target, read, mutated);
                    }
                    scan_expr(payload, target, read, mutated);
                }
                MirStmt::SendMsg { payload, .. } => scan_expr(payload, target, read, mutated),
                MirStmt::Log { args, .. } => {
                    for a in args {
                        scan_expr(a, target, read, mutated);
                    }
                }
                MirStmt::Assert { cond, .. } => scan_expr(cond, target, read, mutated),
                MirStmt::Return(Some(e)) => scan_expr(e, target, read, mutated),
                MirStmt::QueryChain(q) => {
                    scan_query(q, target, read, mutated);
                    if q.bind_result.as_deref() == Some(target) {
                        return;
                    }
                }
                MirStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    scan_expr(cond, target, read, mutated);
                    scan_stmts(then_body, None, target, read, mutated);
                    scan_stmts(else_body, None, target, read, mutated);
                }
                MirStmt::Match {
                    scrutinee, arms, ..
                } => {
                    scan_expr(scrutinee, target, read, mutated);
                    for (pat, body) in arms {
                        if !pat_binds(pat, target) {
                            scan_stmts(body, None, target, read, mutated);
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
                    scan_expr(start, target, read, mutated);
                    scan_expr(end, target, read, mutated);
                    if var != target {
                        scan_stmts(body, None, target, read, mutated);
                    }
                }
                MirStmt::Break
                | MirStmt::Continue
                | MirStmt::Return(None)
                | MirStmt::SetState { .. }
                | MirStmt::DebugGizmo { .. } => {}
            }
        }
        if let Some(t) = tail {
            scan_expr(t, target, read, mutated);
        }
    }
    let (mut read, mut mutated) = (false, false);
    scan_stmts(ss, tail_expr, target, &mut read, &mut mutated);
    (read, mutated)
}

/// Scans a query callback body for `MirStmt::Return` (stopping at nested `QueryChain`/`QueryExpr`)
/// and reports `(has_return, needs_block_label)` where `needs_block_label` is `true` if any
/// `return` occurs inside a nested `ForRange` loop.
fn scan_callback_returns(ss: &[MirStmt], in_loop: bool) -> (bool, bool) {
    fn or((a, b): (bool, bool), (c, d): (bool, bool)) -> (bool, bool) {
        (a || c, b || d)
    }
    fn scan_e(e: &MirExpr, in_loop: bool) -> (bool, bool) {
        match e {
            MirExpr::Unary { expr, .. }
            | MirExpr::Cast { expr, .. }
            | MirExpr::Field { base: expr, .. }
            | MirExpr::Swizzle { base: expr, .. }
            | MirExpr::OptionSome { expr, .. }
            | MirExpr::InlineStrMethod { expr, .. }
            | MirExpr::GlobalTransformMethod { expr, .. } => scan_e(expr, in_loop),
            MirExpr::Binary { lhs, rhs, .. }
            | MirExpr::Index {
                base: lhs,
                index: rhs,
                ..
            } => or(scan_e(lhs, in_loop), scan_e(rhs, in_loop)),
            MirExpr::ConstructVec { elems, .. }
            | MirExpr::ConstructMat { elems }
            | MirExpr::ConstructArray { elems, .. }
            | MirExpr::MathIntrinsic { args: elems, .. }
            | MirExpr::ExternFnCall { args: elems, .. }
            | MirExpr::HelperFnCall { args: elems, .. } => elems
                .iter()
                .fold((false, false), |acc, a| or(acc, scan_e(a, in_loop))),
            MirExpr::ConstructStruct { field_writes, .. } => field_writes
                .iter()
                .fold((false, false), |acc, (_, v)| or(acc, scan_e(v, in_loop))),
            MirExpr::OptionMethod { expr, default, .. } => or(
                scan_e(expr, in_loop),
                default
                    .as_deref()
                    .map_or((false, false), |d| scan_e(d, in_loop)),
            ),
            MirExpr::IfExpr {
                cond,
                then_body,
                then_val,
                else_body,
                else_val,
                ..
            } => {
                let mut r = scan_e(cond, in_loop);
                r = or(r, scan_callback_returns(then_body, in_loop));
                if let Some(v) = then_val {
                    r = or(r, scan_e(v, in_loop));
                }
                r = or(r, scan_callback_returns(else_body, in_loop));
                if let Some(v) = else_val {
                    r = or(r, scan_e(v, in_loop));
                }
                r
            }
            MirExpr::MatchExpr {
                scrutinee, arms, ..
            } => {
                let mut r = scan_e(scrutinee, in_loop);
                for (_, b, v) in arms {
                    r = or(r, scan_callback_returns(b, in_loop));
                    if let Some(x) = v {
                        r = or(r, scan_e(x, in_loop));
                    }
                }
                r
            }
            MirExpr::QueryExpr(_) => (false, false),
            _ => (false, false),
        }
    }
    let mut acc = (false, false);
    for s in ss {
        let cur = match s {
            MirStmt::Return(_) => (true, in_loop),
            MirStmt::Let { expr, .. }
            | MirStmt::Assign { expr, .. }
            | MirStmt::SendMsg { payload: expr, .. }
            | MirStmt::Assert { cond: expr, .. } => scan_e(expr, in_loop),
            MirStmt::SpawnBatch { start, end, .. } => {
                or(scan_e(start, in_loop), scan_e(end, in_loop))
            }
            MirStmt::Insert { entity, comps } => {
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
            | MirStmt::DebugGizmo { .. } => (false, false),
        };
        acc = or(acc, cur);
    }
    acc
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

/// Outer non-`Copy` resources, query columns, and system-param reads captured inside `spawn_batch`.
#[derive(Default)]
struct SpawnCaptures<'a> {
    res: BTreeSet<u32>,
    cols: BTreeSet<(u32, u32)>,
    exprs: Vec<(usize, &'a MirExpr)>,
}

/// Collects non-`Copy` captures inside `MirSpawn` for `'static` `spawn_batch` snapshotting.
fn collect_spawn_captures<'a>(sp: &'a MirSpawn, out: &mut SpawnCaptures<'a>) {
    fn walk<'a>(e: &'a MirExpr, out: &mut SpawnCaptures<'a>) {
        match e {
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
                    walk(base, out);
                }
            }
            MirExpr::Unary { expr, .. }
            | MirExpr::Cast { expr, .. }
            | MirExpr::Swizzle { base: expr, .. }
            | MirExpr::OptionSome { expr, .. }
            | MirExpr::InlineStrMethod { expr, .. }
            | MirExpr::GlobalTransformMethod { expr, .. } => walk(expr, out),
            MirExpr::Binary { lhs, rhs, .. }
            | MirExpr::Index {
                base: lhs,
                index: rhs,
                ..
            } => {
                walk(lhs, out);
                walk(rhs, out);
            }
            MirExpr::ConstructVec { elems, .. }
            | MirExpr::ConstructMat { elems }
            | MirExpr::ConstructArray { elems, .. }
            | MirExpr::MathIntrinsic { args: elems, .. }
            | MirExpr::ExternFnCall { args: elems, .. }
            | MirExpr::HelperFnCall { args: elems, .. } => {
                for a in elems {
                    walk(a, out);
                }
            }
            MirExpr::ConstructStruct { field_writes, .. } => {
                for (_, a) in field_writes {
                    walk(a, out);
                }
            }
            MirExpr::OptionMethod { expr, default, .. } => {
                walk(expr, out);
                if let Some(d) = default {
                    walk(d, out);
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
                walk(cond, out);
                for s in then_body.iter().chain(else_body.iter()) {
                    walk_stmt(s, out);
                }
                if let Some(v) = then_val {
                    walk(v, out);
                }
                if let Some(v) = else_val {
                    walk(v, out);
                }
            }
            MirExpr::MatchExpr {
                scrutinee, arms, ..
            } => {
                walk(scrutinee, out);
                for (_, b, v) in arms {
                    for s in b {
                        walk_stmt(s, out);
                    }
                    if let Some(x) = v {
                        walk(x, out);
                    }
                }
            }
            _ => {}
        }
    }
    fn walk_stmt<'a>(s: &'a MirStmt, out: &mut SpawnCaptures<'a>) {
        match s {
            MirStmt::Let { expr, .. }
            | MirStmt::Assign { expr, .. }
            | MirStmt::Return(Some(expr)) => walk(expr, out),
            MirStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                walk(cond, out);
                for x in then_body.iter().chain(else_body.iter()) {
                    walk_stmt(x, out);
                }
            }
            MirStmt::Match {
                scrutinee, arms, ..
            } => {
                walk(scrutinee, out);
                for (_, b) in arms {
                    for x in b {
                        walk_stmt(x, out);
                    }
                }
            }
            MirStmt::ForRange {
                start, end, body, ..
            } => {
                walk(start, out);
                walk(end, out);
                for x in body {
                    walk_stmt(x, out);
                }
            }
            _ => {}
        }
    }
    for c in &sp.comps {
        for (_, e) in &c.field_writes {
            walk(e, out);
        }
    }
    for ch in &sp.children {
        collect_spawn_captures(ch, out);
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
        let mut d = 1i32;
        each! {inner.as_bytes(), &c => { d += i32::from(c == b'(') - i32::from(c == b')'); on! {d <= 0, return s}; }};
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
    cases! { flts.len(); 0 => f! {"Query<{d}>"}, 1 => f! {"Query<{d}, {}>", flts[0]}, _ => f! {"Query<{d}, ({})>", flts.join(", ")} }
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
fn all_cov<'a>(
    mir: &MirModule,
    sty: &MirType,
    pats: impl Iterator<Item = &'a MirPattern> + Clone,
) -> bool {
    enum_info(mir, sty).is_some_and(|(_, variants)| {
        variants.iter().all(|(_, d)| {
            pats.clone()
                .any(|p| matches!(p, MirPattern::EnumVariant(x) if x == d))
        })
    })
}
fn lv_ty(l: &MirLValue) -> MirType {
    cases! { l; MirLValue::Local { ty, .. } | MirLValue::QueryCol { ty, .. } | MirLValue::Res { ty, .. } | MirLValue::Field { ty, .. } => ty.clone(), MirLValue::Index { elem_ty, .. } => elem_ty.clone() }
}
fn sync_v4(s: &str, f: &str) -> bool {
    cases! { (s, f); ("SurfaceParams", "base_color" | "emissive") | ("MeshSource", "dims") | ("LightParams", "color") | ("CameraParams", "clear_color") => true, _ => false }
}
fn pat_s(mir: &MirModule, pat: &MirPattern, sty: &MirType) -> String {
    cases! { pat;
        MirPattern::Wildcard => "_".into(), MirPattern::Int(v) => v.to_string(), MirPattern::Bool(b) => b.to_string(), MirPattern::None => "None".into(),
        MirPattern::Some { binding, inner } => f! {"Some({})", binding.as_ref().map_or_else(|| pat_s(mir, inner, sty), |b| ident(b))},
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
    cases! { ty; MirType::Vec2 => "Vec2".into(), MirType::Vec3 => "Vec3".into(), MirType::Vec4 => "Vec4".into(), MirType::Quat => "Quat".into(), MirType::Mat4 => "Mat4".into(), MirType::InlineStr(n) => f! {"InlineStr<{n}>"}, MirType::Array(i, n) => f! {"[{}; {n}]", rust_ty(i)}, MirType::Struct { name, .. } => comp_rn_ident(name), MirType::Enum { name, .. } => ident(name), MirType::Option(i) => f! {"Option<{}>", rust_ty(i)}, _ => ty.canonical_name() }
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
        MirType::Array(e, n) => { let vs: Vec<_> = (0..*n as usize).map(|i| dec_def(mir, e, b, off + i * e.size() as usize)).collect(); match vs.first() { Some(v0) if *n > 4 && vs.windows(2).all(|w| w[0] == w[1]) => f! {"[{v0}; {n}]"}, _ => f! {"[{}]", vs.join(", ")} } },
        MirType::Struct { name, fields, .. } if has => f! {"{} {{ {} }}", ident(name), j! {iff! {fields.is_empty(), find_fields(mir, name), fields}.iter().filter(|f| !f.is_padding), |f| f! {"{}: {}", ident(&f.name), dec_def(mir, &f.ty, b, off + f.offset as usize)}}},
        MirType::Struct { name, .. } | MirType::Enum { name, .. } if !has => f! {"{}::default()", ident(name)},
        MirType::Enum { name, variants } => variants.iter().find(|(_, d)| *d == b[off]).map_or_else(|| f! {"{}::default()", ident(name)}, |(v, _)| f! {"{}::{}", ident(name), ident(v)}),
        MirType::Option(inner) if has => cases! { MirType::option_niche_layout(inner); OptionLayout::EntityNiche => "None".into(), OptionLayout::BoolNiche => match b[off] { 0 => "Some(false)".into(), 1 => "Some(true)".into(), _ => "None".into() }, OptionLayout::EnumNiche => iff! {b[off] == 255, "None".into(), f! {"Some({})", dec_def(mir, inner, b, off)}}, OptionLayout::PodTag { value_offset, .. } => iff! {b[off] == 0, "None".into(), f! {"Some({})", dec_def(mir, inner, b, off + value_offset as usize)}} },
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
        assert!(rust.contains("Window::cursor_position"));
        assert!(rust.contains("MouseMotion"));
        assert!(rust.contains("MouseWheel"));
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
        assert!(rust.contains("(idx.max(0) as usize).min(2)"));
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
}
