# Kratu Compiler Deep Dive: From `.kratu` to Cranelift JIT & Standalone Bevy Rust

This guide walks through the entire `crates/kratu` compiler (`#![forbid(unsafe_code)]`, **zero `bevy*` dependencies**) from raw UTF-8 text to both execution targets:

1. **`kratu::compile_jit`** — In-memory `cranelift-jit` machine code running inside `kalpa_runtime` (`KalpaPlugin`) via the frozen 13-slot ABI.
2. **`kratu::transpile_rust`** — Standalone, `#![forbid(unsafe_code)]` Bevy `0.20.1` Rust `Plugin` source with **zero `kalpa_runtime`** and **zero `CmdBuf`** dependencies.

To keep everything concrete, we trace a classic orbit-cube blueprint (`sandbox::cube`, preserved in [`crates/kratu/tests/common/mod.rs`](../crates/kratu/tests/common/mod.rs) and mirrored by [`examples/sandbox/assets/scripts/features/01_ecs_queries.kratu`](../examples/sandbox/assets/scripts/features/01_ecs_queries.kratu)) from characters on disk all the way to Cranelift CLIF IR and generated Bevy Rust.

---

## Compiler Pipeline Overview

```text
  .kratu source (&str, e.g. features/01_ecs_queries.kratu)
     │
     ▼ 1. kratu::parse(source)                      [syntax/{lexer,parser}.rs]
  ParseOutput (lossless rowan GreenNode + syntax Diagnostics)
     │   • preserves all whitespace, nested /* */, and @meta(...) verbatim
     │   • 13-tier Pratt expression precedence + E0205 guard on while/loop
     │
     ▼ 2. kratu::analyze(&parsed, &host_schema)     [sema/ + mir/{lower,passes}.rs]
  MirModule (type-checked, #[repr(C)] POD layouts solved, 4 ECS passes applied)
     │   • Pass 1: Chunk-loop fusion, ResRead hoisting, Auto-@par (FOR_EACH_PAR)
     │   • Pass 2: Selective Changed<T> dirty column mask (0..=62) + lazy entity_get
     │   • Pass 3: Static FilteredAccessSet / ParamSet inference & ?&T hoisting
     │   • Pass 4: SpawnBatch coalescing & 1-based TempSlot hierarchy indexing
     │
     ├───────────────────────────────────────┐
     ▼ 3a. kratu::compile_jit(&mir, syms)    ▼ 3b. kratu::transpile_rust(&mir)
  CompiledKratuModule (in-RAM machine code)  Standalone Bevy 0.20.1 Rust Plugin
   • 100% zero-heap, zero-trap, fuel-bounded  • #[component(summary_tick)] / #[require]
   • Two-step ModuleDesc Slot 0 registration  • Query / par_iter_mut / Local<bool> once
   • Slot 2 ChunkView push + 16B CmdBuf       • use kalpa_sync::{KalpaSyncPlugin, ...}
```

---

## Concrete Blueprint: `sandbox::cube`

Here are the key excerpts from the `sandbox::cube` blueprint that exercise every major compiler subsystem:

```kratu
@meta(title: "Kalpa Live Cube Sandbox", color: "#38bdf8")
module sandbox::cube;

extern resource FrameTime;
extern component Transform, SurfaceParams, SurfaceAssets, MeshSource, LightParams, EntityName;
extern fn math::quat_from_euler(v: vec3) -> quat;

const COLOR_CYAN: vec4 = vec4(0.18, 0.76, 1.0, 1.0);
const COLOR_MAGENTA: vec4 = vec4(0.96, 0.34, 0.74, 1.0);

tag Cube, Frozen, Pillar;

component CubeMotion require(Transform) {
    euler: vec3 = vec3(0.0, 0.0, 0.0),
    active: bool = true,
}

resource SandboxConfig {
    orbit_speed: f32 = 1.4,
    pulse_amp: f32 = 0.28,
}

fn pulse_01(t: f32, freq: f32) -> f32 {
    0.5 + 0.5 * sin(t * freq)
}

sys setup_scene {
    spawn {
        EntityName("hero_cube"),
        Cube,
        CubeMotion {},
        Transform { translation: vec3(0.0, 1.35, 0.0) },
        MeshSource { kind: 0, dims: vec4(1.0, 1.0, 1.0, 0.0) },
        SurfaceParams { base_color: COLOR_CYAN, metallic: 0.35, roughness: 0.25 },
        SurfaceAssets { frag_shader: "shaders/hologram.wesl" },
        children [
            spawn {
                EntityName("orbit_light"),
                Transform { translation: vec3(1.8, 1.5, 1.8) },
                LightParams { color: vec4(1.0, 0.96, 0.9, 1.0), intensity: 1200000.0, range: 20.0, shadows_enabled: 1 },
            },
        ],
    };

    spawn_batch(0..12, |i| {
        Pillar,
        Transform { translation: vec3((i as f32 - 5.5) * 1.4, 0.5, -4.0) },
        MeshSource { kind: 0, dims: vec4(0.5, 1.0, 0.5, 0.0) },
        SurfaceParams { base_color: vec4(0.25, 0.3, 0.4, 1.0), roughness: 0.6 },
    });
}

@par
sys orbit_cubes(time: &FrameTime, cfg: &SandboxConfig) {
    let t = time.elapsed as f32;
    let dt = time.fixed_dt;
    let speed = cfg.orbit_speed;
    let amp = cfg.pulse_amp;

    query(m: &mut CubeMotion, tf: &mut Transform, surf: &mut SurfaceParams)
        .with<Cube>()
        .without<Frozen>()
        .filter(|c| c.m.active)
        .probe("active_cubes")
        .update(|c| {
            c.tf.translation = vec3(cos(t * speed) * 0.75, 1.35 + sin(t * 2.6) * amp, sin(t * speed) * 0.75);
            c.m.euler += vec3(0.65, 1.35, 0.35) * dt;
            c.tf.rotation = math::quat_from_euler(c.m.euler);
            c.surf.base_color = mix(COLOR_CYAN, COLOR_MAGENTA, pulse_01(t, 1.8));
            debug::gizmo_sphere(c.tf.translation, 0.08, COLOR_CYAN);
        });
}

schedule Startup { setup_scene }
schedule FixedUpdate {
    set Motion { orbit_cubes }
    once verify_scene,
}
```

---

## 1. Lexer & Lossless `rowan` CST (`syntax/`)

### Intent

Tokenize and parse `.kratu` without losing a single byte—so `@meta(...)` visual attributes, comments, whitespace, and exact UTF-8 byte spans survive intact for `Diagnostic::render`, visual graph tools, and `kratu-lsp`.

### How It Delivers

1. **Lexer ([`crates/kratu/src/syntax/lexer.rs`](../crates/kratu/src/syntax/lexer.rs)):**
   - `logos` (`RawTok`) matches whitespace, `//` line comments, 38 hard keywords (`KwModule`..`KwLoop`), identifiers, and longest-match punctuation (`..=`, `..`, `::`, `=>`, `->`, `<<=`, etc.).
   - Three stateful scanners handle edge cases:
     - **Nested `/* ... */`:** Tracks depth so `/* a /* b */ c */` becomes one `BlockComment` token (`E0001` if unclosed).
     - **Strings:** Validates escapes (`\"`, `\\`, `\n`, `\r`, `\t`, `\0`, `\'`).
     - **Numbers:** Distinguishes `0..12` (`IntLit("0")`, `DotDot`, `IntLit("12")`) from floats (`1.35`), rejects bare `1.` (`E0001`), and splits underscore suffixes like `0x10_f32` cleanly without confusing `_f32` for hex digits.
2. **Lossless Parser ([`crates/kratu/src/syntax/parser.rs`](../crates/kratu/src/syntax/parser.rs)):**
   - Recursive-descent declarations + **13-tier Pratt expression parser** (`allow_struct_lit: bool` distinguishes `if flag { ... }` from `Transform { ... }`).
   - Emits a `rowan::GreenNode` preserving every trivia token (`parse(src).root().unwrap().text() == src`).
   - Never panics or stalls on syntax errors: wraps unexpected tokens in `SyntaxKind::Error` and immediately emits `E0205` if a user writes forbidden `while` or `loop`.

### Concrete Output on `sandbox::cube`

```text
SourceFile
  ├─ Attr ("@meta(title: \"Kalpa Live Cube Sandbox\", color: \"#38bdf8\")")
  ├─ KwModule + Path("sandbox::cube") + Semi
  ├─ ExternDecl ("extern resource FrameTime;")
  ├─ CompDecl ("component CubeMotion require(Transform) { ... }")
  ├─ SysDecl ("setup_scene") -> SpawnStmt (SpawnBody + ChildrenBlock) + SpawnBatchStmt
  └─ SysDecl ("orbit_cubes") -> ChainExpr (QuerySrc + ChainOp(With) + ChainOp(Without) + ChainOp(Filter) + ChainOp(Probe) + ChainOp(Update))
```

---

## 2. Five-Pass Semantic Analysis & POD Layout Solver (`sema/`)

### Intent

Prove termination, type safety, `#[repr(C)]` POD binary compatibility with Bevy, and ECS borrow disjointness *before* emitting any IR or machine code.

### Constraints & Order of Operations

[`crates/kratu/src/sema/mod.rs`](../crates/kratu/src/sema/mod.rs) executes five linear passes against `HostSchema`:

1. **Module & Script-Size Lint:** Binds the module name and emits `W0101` if the file exceeds the soft script-size lint threshold.
2. **Pass 1 (`collect_pass_1`):** Collects shallow declarations (`use`, `extern`, `tag`, `relation`, `enum`, `state`/`substate`, `fsm` headers, `sys` names).
3. **Pass 2 (`collect_pass_2`):** Dependency-ordered POD layout & constant solving (`const` → `struct` → `component`/`resource`/`event`/`message` → `require(...)` → helper `fn` signatures).
   - **Layout solver ([`layout.rs`](../crates/kratu/src/sema/layout.rs)):** Places fields in declaration order using C alignment (`align_up(offset, field.align)`), inserting explicit zeroed `_kalpa_pad_N` fields and computing canonical 64-bit FNV-1a `schema_hash` (which ignores `@meta` and padding).
   - **`CubeMotion` solved layout:** `euler: vec3` (`12 B`, align `4`, offset `0`) + `active: bool` (`1 B`, align `1`, offset `12`) + `_kalpa_pad_0: [u8; 3]` (`3 B`, offset `13..16`) → **`16 B` total, align `4`** (with `default_bytes` storing `[0..12 = 0.0, 12 = 1, 13..16 = 0]`).
   - **Partial literal safety (`default_bytes`):** `Transform { translation: vec3(0.0, 1.35, 0.0) }` copies `HostTypeSchema::default_bytes` first (so `rotation = quat::IDENTITY` and `scale = (1, 1, 1)`!) and overwrites only `translation`.
4. **Pass 3 (`check_fn_recursion`):** 3-color DFS over helper `fn` call graph rejects recursion (`E0206`).
5. **Pass 4 (`check::check_bodies`):** Type-checks expressions, verifies `extern fn` signatures (`E0401`), enforces `readonly` host types (`FrameTime`, `GlobalTransform`, `ChildOf`, `relation` → `E0302`), checks fluent chains & Auto-`@par` rules (`E0202`, 63-column limit `E0203`), and verifies disjointness of nested `.entity(id)` queries (`E0201`).
6. **Pass 5 (`emit_unused_warnings`):** Emits `W0102` for unused locals, declarations, or unscheduled systems.

### Outcomes

If any error occurs, `analyze` returns `Err(Vec<Diagnostic>)` (rendered cleanly via `Diagnostic::render` without crashing or swapping the live module). If zero errors occur, `sema` hands its span-keyed side tables to `mir::lower::lower_module`.

---

## 3. MIR Lowering & The 4 Zero-Magic ECS Passes (`mir/`)

### Intent

Turn the validated CST into a backend-agnostic `MirModule` (`mir/types.rs`) and apply four deterministic ECS optimizations with **no hidden data-layout splitting**.

### Concrete Lowering & Pass Transformations on `sandbox::cube`

1. **`mir::lower` ([`crates/kratu/src/mir/lower.rs`](../crates/kratu/src/mir/lower.rs)):**
   - Lowers `setup_scene`'s nested `spawn { ..., children [ spawn { ... } ] }` into `MirStmt::Spawn(MirSpawn)` with `children: [MirSpawn]` and each component carrying `default_bytes` + `(byte_offset, MirExpr)` field writes.
   - Lowers `spawn_batch(0..12, |i| ...)` into `MirStmt::SpawnBatch`.
   - Lowers `orbit_cubes`'s `.with<Cube>().without<Frozen>().filter(...).probe("active_cubes").update(...)` into a single `MirQueryChain` (`terms = [CubeMotion(Write), Transform(Write), SurfaceParams(Write), Cube(With), Frozen(Without)]`).
2. **Release Stripper (only under `BuildProfile::Release` / `transpile_rust`):**
   - Strips `.probe("active_cubes")` (`probe_label = None`) and `debug::gizmo_sphere(...)` (`MirStmt::DebugGizmo`).
3. **Pass 1 — Chunk-Loop Fusion, Invariant Hoisting & Auto-`@par` ([`crates/kratu/src/mir/passes.rs`](../crates/kratu/src/mir/passes.rs)):**
   - Re-indexes `col_idx` (`0 = m`, `1 = tf`, `2 = surf`; `With`/`Without` have `col_idx = None`) and verifies `col_count <= 63`.
   - Hoists any immutable `ResRead` / `Field(ResRead)` (`<= 16 B`) referenced inside `.filter`/`.update` out before the query.
   - Confirms `orbit_cubes`'s query has zero `&mut Res`, zero `CmdBuf` commands, zero messages, and zero nested queries → sets **`parallel = true`** (`FOR_EACH_PAR`).
4. **Pass 2 — Selective `Changed<T>` Dirty Mask & Lazy `entity_get`:**
   - Scans `MirLValue::QueryCol` writes inside `.update`: `c.tf` (`col 1`), `c.m` (`col 0`), and `c.surf` (`col 2`) are all assigned → `selective_dirty_cols = [0, 1, 2]`. If an `if` branch skipped writing `c.surf`, `changed_ticks` would not be stamped on skipped rows.
5. **Pass 3 — Static `FilteredAccessSet` / `ParamSet` Inference & `?&T` Hoisting:**
   - Checks pairwise top-level queries in each system for Bevy-style archetype disjointness (`needs_param_set = true` if conflicting) and validates nested `.entity(id)` disjointness. `sandbox::cube` has no conflicts (`needs_param_set = false`).
6. **Pass 4 — `SpawnBatch` Coalescing & 1-Based `TempSlot` Indexing:**
   - Coalesces any child-free `for i in 0..N { spawn { ... }; }` loop into `MirStmt::SpawnBatch`.
   - Walks `setup_scene`'s `MirSpawn` tree pre-order and assigns **`temp_slot = Some(1)`** to `"hero_cube"` because it has `children [...]`, while `"orbit_light"` gets `temp_slot = None` and `parent` resolved from slot `1` (`ENTITY_REF_TEMP`).

---

## 4A. Cranelift JIT Backend (`crates/kratu/src/jit/`)

### Intent

Compile `MirModule` straight into executable RAM in `< 15 ms` with **zero heap allocation**, **zero hardware traps (`SIGILL`/`SIGFPE`)**, **zero `libc` symbols**, and **fuel-bounded loops**.

### How It Delivers (Tracing `sandbox::cube` Into Cranelift)

1. **Static Data & Two-Step Registration ([`data.rs`](../crates/kratu/src/jit/data.rs)):**
   - Emits `__kalpa_rt` (`104 B` ABI slots `0..=12` + `host_ctx` + `mod_ctx` + `handles[0..N]`), `__kalpa_comps`, `__kalpa_defaults` (holding `CubeMotion`'s `16 B` default + `Transform`'s `48 B` identity, etc.), `__kalpa_sys`, and `__kalpa_strs`.
   - `kalpa_module_init(api, load_ctx, host_ctx, mod_ctx)` copies the 13 host ABI pointers into `__kalpa_rt`, calls Slot 0 first on local types (`Cube`, `Frozen`, `Pillar`, `CubeMotion`, `SandboxConfig`), resolves external & local handles via Slot 1 (`Transform`, `SurfaceParams`, `FrameTime`, `CubeMotion`, ...) into `__kalpa_rt.handles[]`, patches `__kalpa_qterms`/`__kalpa_res` relocations, and calls Slot 0 a second time on runnable systems (`setup_scene`, `orbit_cubes`, `verify_scene`).
2. **16 B `CmdBuf` & `TempSlot` Codegen (`setup_scene` in [`cmd.rs`](../crates/kratu/src/jit/cmd.rs)):**
   - `setup_scene` opens a standalone command scope, allocating a 24 B stack `CmdBuf` leased via Slot 6 (`cmd_flush_or_grow`).
   - Emits `CmdOpcode::Spawn` for `"hero_cube"` (`temp_slot = 1`, `parent = ENTITY_REF_ROOT`), copying each component's `default_bytes` from `__kalpa_defaults` and patching specified fields (`Transform.translation`, `SurfaceParams.base_color`, etc.) directly into 16 B-aligned slab offsets.
   - Emits child `CmdOpcode::Spawn` for `"orbit_light"` with `flags = ENTITY_REF_TEMP` and `parent_ref = 1`.
   - Emits one `CmdOpcode::SpawnBatch` for the 12 `Pillar` entities, running a `loop_fuel`-guarded counted loop (`0..12`) that writes contiguous `count * size_of::<T>()` component columns (never padded per element!).
3. **Unified Slot 2 Push & Direct-Linked Leaves (`orbit_cubes` in [`emit.rs`](../crates/kratu/src/jit/emit.rs), [`expr.rs`](../crates/kratu/src/jit/expr.rs)):**
   - `orbit_cubes` packs hoisted `t`, `dt`, `speed`, `amp` into a stack `user_data` struct and calls Slot 2 `for_each_chunk(sys_ctx, query_idx = 0, FOR_EACH_PAR, chunk_cb, &user_data)`.
   - Inside `chunk_cb(chunk: *const ChunkView, user_data) -> u64`:

```text
; Conceptual annotated CLIF structure for orbit_cubes's ChunkCallbackFn
function %__kalpa_chunk_cb_orbit_cubes(i64 %chunk_ptr, i64 %ud_ptr) -> i64 {
    ; 1. Load ChunkView.len (+32), ChunkView.cols (+16), this_run_tick (+48)
    ; 2. Read ColView[0..=2] base pointers (`m`, `tf`, `surf`) and changed_ticks ptrs
    ; 3. Initialize `dirty_mask = 0` (u64 Variable) and row loop `i = 0..len`
    ; 4. Per row:
    ;      - Guard `c.m.active == 1` (from `.filter(|c| c.m.active)`)
    ;      - If active:
    ;          • Compute cos/sin via direct-linked `host_cosf` / `host_sinf` (0 libc)
    ;          • Write scalar f32 lanes of `tf.translation` (at Transform.translation_offset)
    ;          • Call direct-linked `host_quat_from_euler(ex, ey, ez, &tmp_quat)`
    ;          • Store `surf.base_color` (`mix` lowered to `a + (b - a) * t`)
    ;          • Emit `CmdOpcode::DebugGizmo` (`GIZMO_KIND_SPHERE`) into `chunk.cmd_buf`
    ;          • Stamp `changed_ticks[i] = this_run_tick` and OR `(1 << 0) | (1 << 1) | (1 << 2)`
    ; 5. Return `dirty_mask` (bits 0..=2) so host bumps `Column::get_summary_tick()` once/chunk!
}
```

### Zero-Trap, Zero-Heap & Scalar-to-SIMD Design

- **Zero heap:** Slots `7..=9` (`ModHeap`) and Slot `10` are never called; `warn!` / `info!` format into a `512 B` (`JIT_STACK_LOG_CAP`) stack buffer and truncate on UTF-8 boundaries before calling Slot 12.
- **Zero traps:** Integer `/` and `%` guard `divisor == 0` (Slot 12 error + `0`) and `MIN / -1`; array indexing `arr[i]` guards `i >= len`; float-to-int casts use `fcvt_to_{s,u}int_sat`; every `for` loop decrements register-held `loop_fuel` (`JIT_LOOP_FUEL = 65_536`).
- **Scalar IR & Future SIMD Vectorization:** The current JIT backend lowers `vec2`/`vec3`/`vec4`/`quat` to clean scalar `f32` IR plus direct-linked host math leaves (`host_sinf`, `host_cosf`, `host_quat_from_euler`, planned via `LeafCallConv::plan`). Upgrading hot vector loops to `f32x4` SIMD (loading/storing `12 B vec3` strictly as `8 B + 4 B`) and inline minimax `sin`/`cos` is gated on Criterion profiling evidence.

---

## 4B. Standalone Bevy `0.20.1` Rust Transpiler (`crates/kratu/src/transpile/`)

### Intent

Graduate any proven `.kratu` script into production Rust with **zero `kalpa_runtime`**, **zero Cranelift**, **zero `CmdBuf`**, and **zero string-templated `MaterialExtension` code**.

### How It Delivers (Actual Output Pattern for `sandbox::cube`)

[`crates/kratu/src/transpile/mod.rs`](../crates/kratu/src/transpile/mod.rs) walks `MirModule` directly (after `ReleaseStripper` removes `.probe(...)` and `debug::gizmo_*`) and emits:

```rust,ignore
#![forbid(unsafe_code)]
#![allow(dead_code, missing_docs, non_snake_case, unused_parens)]
use bevy::prelude::*;
// Emitted ONLY when rendering sync components are referenced:
use kalpa_sync::{KalpaSyncPlugin, LightParams, MeshSource, SurfaceAssets, SurfaceParams};

pub const COLOR_CYAN: Vec4 = Vec4::new(0.18, 0.76, 1.0, 1.0);
pub const COLOR_MAGENTA: Vec4 = Vec4::new(0.96, 0.34, 0.74, 1.0);

#[derive(Component, Copy, Clone, Debug, Default)]
#[component(summary_tick)]
pub struct Cube;
// (`Frozen` and `Pillar` emitted identically)

#[derive(Component, Copy, Clone, Debug)]
#[component(summary_tick)]
#[require(Transform)]
pub struct CubeMotion {
    pub euler: Vec3,
    pub active: bool,
}
impl Default for CubeMotion {
    fn default() -> Self {
        Self { euler: Vec3::ZERO, active: true }
    }
}

#[derive(Resource, Copy, Clone, Debug)]
pub struct SandboxConfig {
    pub orbit_speed: f32,
    pub pulse_amp: f32,
}
// + `impl Default for SandboxConfig`

#[derive(SystemSet, Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum KratuSet {
    Motion,
    DynFixedUpdate,
}

pub fn setup_scene(mut commands: Commands) {
    commands.spawn((
        Name::new("hero_cube"),
        Cube,
        CubeMotion::default(),
        Transform { translation: Vec3::new(0.0, 1.35, 0.0), ..Default::default() },
        MeshSource { kind: 0, dims: [1.0, 1.0, 1.0, 0.0], ..Default::default() },
        SurfaceParams { base_color: COLOR_CYAN.to_array(), metallic: 0.35, roughness: 0.25, ..Default::default() },
        SurfaceAssets { frag_shader: InlineStr::from_str_trunc("shaders/hologram.wesl"), ..Default::default() },
        children![(
            Name::new("orbit_light"),
            Transform { translation: Vec3::new(1.8, 1.5, 1.8), ..Default::default() },
            LightParams { color: [1.0, 0.96, 0.9, 1.0], intensity: 1200000.0, range: 20.0, shadows_enabled: 1, ..Default::default() },
        )],
    ));
    commands.spawn_batch((0..12).map(|i| (
        Pillar,
        Transform { translation: Vec3::new(((i as f32) - 5.5) * 1.4, 0.5, -4.0), ..Default::default() },
        MeshSource { kind: 0, dims: [0.5, 1.0, 0.5, 0.0], ..Default::default() },
        SurfaceParams { base_color: [0.25, 0.3, 0.4, 1.0], roughness: 0.6, ..Default::default() },
    )));
}

pub fn orbit_cubes(
    __kratu_time_0: Res<Time>,
    __kratu_fixed_time_0: Res<Time<Fixed>>,
    __kratu_res_1: Res<SandboxConfig>,
    mut __kratu_q0: Query<(&mut CubeMotion, &mut Transform, &mut SurfaceParams), (With<Cube>, Without<Frozen>)>,
) {
    // Hoisted invariants + `par_iter_mut()` (`@par`) + selective change-detection guards
    // (`.probe("active_cubes")` and `debug::gizmo_sphere(...)` compiled out completely!)
    __kratu_q0.par_iter_mut().for_each(|(mut __kratu_col_0, mut __kratu_col_1, mut __kratu_col_2)| {
        if __kratu_col_0.active {
            // mutates __kratu_col_1 (Transform), __kratu_col_0 (CubeMotion), __kratu_col_2 (SurfaceParams)
        }
    });
}

pub fn verify_scene(
    mut __kratu_once_done: Local<bool>,
    mut __kratu_q0: Query<(Entity, &mut Transform), With<Cube>>,
) {
    if *__kratu_once_done {
        return;
    }
    *__kratu_once_done = true;
    // `bevy::log::warn!` / `bevy::log::error!("assertion failed: ...")` / `bevy::log::info!`
}

pub struct SandboxCubePlugin;
impl Plugin for SandboxCubePlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(KalpaSyncPlugin);
        app.init_resource::<SandboxConfig>();
        app.add_systems(Startup, setup_scene);
        app.add_systems(FixedUpdate, orbit_cubes.in_set(KratuSet::Motion).in_set(KratuSet::DynFixedUpdate));
        app.add_systems(FixedUpdate, verify_scene.after(KratuSet::DynFixedUpdate));
    }
}
```

*(Note: For pure-ECS scripts like the combat arena script [`examples/sandbox/tests/fixtures/arena.kratu`](../examples/sandbox/tests/fixtures/arena.kratu) that do not touch rendering components, `transpile_rust` emits **zero** `kalpa_sync` or `kalpa_abi` imports—pure Bevy `0.20.1` only!)*

### Standalone CLI (`kratu-transpile`)

`crates/kratu` ships a standalone CLI binary (`kratu-transpile`) with **zero `bevy*` dependencies** for compiling `.kratu` scripts into standalone Bevy `0.20.1` Rust files directly from the command line or CI.

```bash
# Transpile a script to a Rust file
cargo run -p kratu --bin kratu-transpile -- examples/sandbox/assets/scripts/features/01_ecs_queries.kratu -o generated/ecs_queries.rs

# Build a standalone release binary (target/release/kratu-transpile)
cargo build --release -p kratu --bin kratu-transpile

# Print generated Rust to stdout, or read from stdin (`-`)
kratu-transpile examples/sandbox/tests/fixtures/arena.kratu
cat script.kratu | kratu-transpile -

# Batch-transpile multiple files or a directory into an output directory
kratu-transpile --out-dir generated/ examples/sandbox/assets/scripts/

# Type-check and verify transpilation in CI without writing files
kratu-transpile --check --deny-warnings examples/sandbox/assets/scripts/features/
```

**Usage:** `kratu-transpile [OPTIONS] <INPUT>...` (each `<INPUT>` is a `.kratu` file, `-` for stdin, or a directory when `--out-dir` or `--check` is given).

| Flag | Description |
|---|---|
| `-o, --output <PATH>` | Write generated Rust to `<PATH>` (creating parent directories). Cannot be combined with multiple inputs or `--out-dir`. |
| `--out-dir <DIR>` | Transpile one or more `.kratu` files (or `*.kratu` files in directory inputs) to `<DIR>/<stem>.rs`. |
| `--check` | Run parse, semantic analysis, and transpilation without writing output files. |
| `--deny-warnings` | Treat parse/semantic warnings as fatal errors (exit `1`). |
| `-q, --quiet` | Suppress warning output on stderr (errors are still printed). |
| `--manifest <PATH>` | Load `HostSchema` from a `.kalpa/schema_manifest.json` file (default: auto-discover by walking upward from input/CWD, falling back to `HostSchema::standard()`). |
| `--no-std-schema` | Use an empty `HostSchema::default()` instead of discovered/standard `HostSchema`. |
| `--no-fmt` | Skip formatting generated Rust output with `rustfmt --edition 2024`. |
| `-h, --help` | Print usage, flags, and examples to stdout and exit `0`. |
| `-V, --version` | Print `kratu-transpile <version>` to stdout and exit `0`. |

**Exit codes:** `0` on success, `1` on parse/sema/transpile/I/O error (or warnings with `--deny-warnings`), `2` on CLI usage error.

### Verification of JIT vs. Transpiled Parity

[`examples/sandbox/build.rs`](../examples/sandbox/build.rs) runs `kratu::transpile_rust` at build time across the 28 canonical examples and 3 fixtures (`arena.kratu`, `hologram_field.kratu`, `semantics_matrix.kratu`), and [`examples/sandbox/tests/parity.rs`](../examples/sandbox/tests/parity.rs) / [`examples/sandbox/tests/ui_parity.rs`](../examples/sandbox/tests/ui_parity.rs) step paired Bevy apps side by side—one running `KalpaPlugin` + `cranelift-jit`, the other running the transpiled Rust `Plugin`—asserting identical entity transforms, state transitions, sparse components, observers, messages, UI layouts, and resource values.
