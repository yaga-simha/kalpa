# Kratu Language Specification (Kratu v0.2 / `kalpa` v0.1.0)

> **Target Runtime & ABI:** Bevy `0.20.1` (`bevy_ecs`, `bevy_app`, `bevy_state`, `bevy_pbr`, `bevy_shader` / WESL) · `kalpa_abi` ABI `0.1.0` (`0x0001_0000`, permanently frozen **13** `KalpaHostApi` slots `0..=12`) · Rust Edition `2024` (MSRV `1.97`).
>
> **Companion Documents:** [`SPEC.md`](SPEC.md) · [`ARCHITECTURE.md`](ARCHITECTURE.md) · [`CONTRACTS.md`](CONTRACTS.md) · [`DECISIONS.md`](DECISIONS.md) · [`SWARM_BRIEF.md`](SWARM_BRIEF.md).

**Kratu** (`.kratu`) is a statically typed, zero-allocation, guaranteed-terminating, strictly declarative Entity-Component-System (ECS) scripting language designed specifically for live-authoring Bevy `0.20.1` worlds inside **Kalpa** (`KalpaPlugin`). Kratu v0.2 is strictly additive over v0.1: all existing v0.1 syntax remains valid with identical semantics. Scripts are intentionally concise (**`> 300` lines** triggers advisory `W0101`, with `<= 1000` lines as the hard readability ceiling): heavy engines (physics, networking, spatial grids, audio DSP) and specialized math/RNG stay in native Bevy Rust or pure-function Rust helper `.cdylib`s bound via `extern fn`.

From a single `.kratu` source file, `crates/kratu` (`#![forbid(unsafe_code)]`, **zero `bevy*` dependencies**) compiles to **two** targets with semantic/behavioral parity:

1. **Live Runtime Target (`kratu::compile_jit` — In-Memory `cranelift-jit`):** Compiles MIR directly into RAM in **`< 15 ms`** with 100% zero-heap execution, zero `libc` symbols (mechanical sandbox), unified Slot 2 push iteration (`for_each_chunk`), compile-before-swap safety, and in-place `SystemEntryFn` hot-swaps when schedule topology is unchanged. *(Slice 2 emits clean trap-free scalar `f32` IR + direct-linked pure host/helper leaf symbols; Slice 4 upgrades hot vector ops to profiler-verified Cranelift `f32x4` SIMD, with inline minimax `sin`/`cos` gated on profiler evidence.)*
2. **Graduation Target (`kratu::transpile_rust` — Standalone Native Bevy `0.20.1` Rust):** Emits 100% standalone, `#![forbid(unsafe_code)]`, idiomatic Bevy `0.20.1` Rust `Plugin` code (`#[component(summary_tick)]`, `Query`, `ParamSet`, `par_iter_mut`, `Res<Time>`, `ButtonInput`, `Name`, `Transform`/`GlobalTransform`, `DespawnOnExit`, `EntityEvent`/`On<E>`, `MessageReader`/`MessageWriter`, `States`/`SubStates`, `commands.spawn` + `children!`, `commands.spawn_batch`, `try_insert`/`try_remove`, `bevy::log::*`, plus a clean `use kalpa_sync::{...};` import from the tiny ~200-LOC UI-free `crates/kalpa_sync` crate ONLY when rendering sync components are used) with **zero `CmdBuf`, zero string-templated shader boilerplate, zero Cranelift in shipping binaries (`kratu-jit` off by default), and zero `kalpa_runtime` dependency**.

---

## 1. Quick Mental Model & Core Design Philosophy

If you already know Rust or Bevy, think of **Kratu** as **Bevy `0.20.1`'s ECS ontology distilled into a `<1000`-line live-scriptable declarative DSL**: instead of writing derive boilerplate, system traits, `ParamSet` indices, parallel chunk iterators, change-tick bookkeeping, or `Commands` buffering by hand, you declare your POD schemas, states, declarative spawn templates, and fused fluent query pipelines—and `crates/kratu` proves termination and access soundness statically while emitting optimal `cranelift-jit` code live and idiomatic native Bevy Rust on graduation.

### The 6 Design Pillars

| Pillar | What Problem It Solves | How Kratu Solves It |
|---|---|---|
| **1. Zero-Allocation POD Data & Zero-`DROP_PAGES` Persistence** | Heap types (`Vec`, `String`, `Box`) inside ECS components require host-resident foreign destructors (`DROP_PAGES`) across hot-reloads and cause FFI aliasing UB. | All ECS state is pure POD `#[repr(C)]` (`InlineStr<N>`, `[T; N]`, POD `struct`/`enum`/`Option<T>`) with explicit `_kalpa_pad_N` fields and `HostTypeSchema::default_bytes`. Entities and POD components survive module unloads/reloads untouched in Bevy's `World`. |
| **2. Guaranteed Termination & `SystemParam`-Aligned Scope** | Infinite loops or opaque helper-hidden queries can freeze a live running game or break 1-to-1 Bevy `SystemParam` / Rust transpilation. | Unbounded `while`, `loop`, and recursion are statically banned (`E0205`, `E0206`). Every iteration is a fused ECS/message chain or compile-time bounded `spawn_batch(0..N, ...)` / `for i in 0..N`. Queries, resources, and commands live directly inside `sys`/`on`/`once`. |
| **3. Cache-Line & Bevy `0.20.1` Tick Sympathy** | Mixing 792 B asset paths into hot PBR loops thrashes L1 caches; naive `&mut T` dirties Bevy change ticks on untouched rows; skipping `Column::summary_tick` breaks downstream `Changed<T>` queries. | Hot/cold components stay explicit (`48 B SurfaceParams` + optional `128 B ShaderUniforms` + cold `792 B SurfaceAssets`); host `ComputeTaskPool` pushes `64 B ChunkView` slices; selective `Changed<T>` writes dirty ticks only on mutated rows and returns a `u64` dirty-column bitmask to bump `Column::summary_tick` once per chunk. |
| **4. Nine Irreducible Bevy/ECS Primitives** | Overlapping DSL abstractions cause language sprawl and leaky abstractions when graduating scripts to Rust. | Every construct maps 1-to-1 to a native Bevy `0.20.1` primitive (`Component`/`require`/`tag`, `Resource`, `States`/`SubStates` + `fsm` sugar, `Relationship`, `Event`/`Observer` vs `Messages<M>`, `Query`/declarative `spawn`, `System`/`Schedule`/`OncePre`/`OncePost`, `extern`, `@meta`/observability). |
| **5. Sub-15 ms Safe Live Authoring** | Slow compile cycles and crashing assertions kill live game iteration. | `cranelift-jit` compiles `<1000`-line scripts straight to RAM in `<15 ms`, compiles-before-swap (rolling back cleanly on errors), swaps `SystemEntryFn` in-place when topology is unchanged, and runs `once` diagnostic scripts with non-crashing `assert!` on permanent `OncePre`/`OncePost` anchors. |
| **6. Visual-First Lossless CST & Zero-Overhead Graduation** | External visual editors drift when backed by lossy ASTs; prototypes get thrown away when graduating to production Rust. | `logos` + `rowan` lossless CST preserves every comment, whitespace span, and `@meta(k: v, ...)` attribute verbatim (zero runtime bytes, zero schema-hash impact); `kratu::transpile_rust` graduates scripts into standalone idiomatic Bevy `0.20.1` Rust `Plugin`s. |

### Side-by-Side: Kratu (v0.1/v0.2) vs. Generated Standalone Bevy `0.20.1` Rust

Below is a **complete, valid Kratu module** (showing v0.1 compatibility; v0.2 adds `use kalpa::prelude;`, `prefab`, `single(...)`, `|(a, b)|` destructuring, `@immutable`, composable `when`, and self-contained `fsm` hooks) alongside the idiomatic standalone Bevy `0.20.1` Rust `Plugin` produced by `kratu::transpile_rust` (zero `CmdBuf`, zero `kalpa_runtime` imports):

```kratu
@meta(title: "Orbital Cube", color: "#38bdf8")
module demo::orbit;

extern resource FrameTime;
extern component Transform, SurfaceParams, SurfaceAssets, MeshSource, EntityName;
extern fn math::quat_from_euler(v: vec3) -> quat;

const COLOR_A: vec4 = vec4(0.18, 0.76, 1.0, 1.0);
const COLOR_B: vec4 = vec4(0.95, 0.35, 0.72, 1.0);

tag Cube, Frozen;

component CubeMotion require(Transform) {
    euler: vec3 = vec3(0.0, 0.0, 0.0),
    active: bool = true,
}

resource OrbitConfig {
    speed: f32 = 1.4,
}

sys spawn_hero {
    spawn {
        EntityName("hero_cube"),
        Cube,
        CubeMotion {},
        Transform { translation: vec3(0.0, 1.35, 0.0) },
        MeshSource { kind: 1, dims: vec4(0.5, 0.5, 0.5, 0.0) },
        SurfaceParams { base_color: COLOR_A, metallic: 0.35, roughness: 0.25 },
        SurfaceAssets { frag_shader: "shaders/hologram.wesl" },
    };
}

sys orbit_cubes(time: &FrameTime, cfg: &OrbitConfig) {
    let t = time.elapsed as f32;
    let dt = time.fixed_dt;
    let speed = cfg.speed;

    query(m: &mut CubeMotion, tf: &mut Transform, surf: &mut SurfaceParams)
        .with<Cube>()
        .without<Frozen>()
        .filter(|c| c.m.active)
        .probe("active_cubes")
        .update(|c| {
            c.tf.translation = vec3(cos(t * speed) * 0.75, 1.35 + sin(t * 2.6) * 0.28, sin(t * speed) * 0.75);
            c.m.euler += vec3(0.65, 1.35, 0.35) * dt;
            c.tf.rotation = math::quat_from_euler(c.m.euler);
            c.surf.base_color = mix(COLOR_A, COLOR_B, 0.5 + 0.5 * sin(t * 1.8));
        });
}

// Schedules are declared separately from systems — easy to chain, reuse, or order with external systems!
schedule Startup { spawn_hero }
schedule FixedUpdate { orbit_cubes }
```

In standalone Bevy `0.20.1` Rust (`kratu::transpile_rust`), those 43 lines graduate directly to:

```rust,ignore
#![forbid(unsafe_code)]
use bevy::prelude::*;
// Imported from the shared ~200-LOC `#![forbid(unsafe_code)]` `crates/kalpa_sync` crate ONLY
// when rendering sync components are used — ZERO string-templated shader code & ZERO `kalpa_runtime` dep!
use kalpa_sync::{KalpaSyncPlugin, MeshSource, SurfaceAssets, SurfaceParams};

pub const COLOR_A: Vec4 = Vec4::new(0.18, 0.76, 1.0, 1.0);
pub const COLOR_B: Vec4 = Vec4::new(0.95, 0.35, 0.72, 1.0);

#[derive(Component, Copy, Clone, Debug, Default)]
pub struct Cube;

#[derive(Component, Copy, Clone, Debug, Default)]
pub struct Frozen;

#[derive(Component, Copy, Clone, Debug)]
#[component(summary_tick)]
#[require(Transform)]
pub struct CubeMotion {
    pub euler: Vec3,
    pub active: bool,
}
impl Default for CubeMotion {
    fn default() -> Self { Self { euler: Vec3::ZERO, active: true } }
}

#[derive(Resource, Copy, Clone, Debug)]
pub struct OrbitConfig { pub speed: f32 }
impl Default for OrbitConfig { fn default() -> Self { Self { speed: 1.4 } } }

pub fn spawn_hero(mut commands: Commands) {
    commands.spawn((
        Name::new("hero_cube"),
        Cube,
        CubeMotion::default(),
        Transform { translation: Vec3::new(0.0, 1.35, 0.0), ..default() },
        MeshSource { kind: 1, dims: [0.5, 0.5, 0.5, 0.0], ..default() },
        SurfaceParams { base_color: COLOR_A.to_array(), metallic: 0.35, roughness: 0.25, ..default() },
        SurfaceAssets { frag_shader: "shaders/hologram.wesl".into(), ..default() },
    ));
}

pub fn orbit_cubes(
    time: Res<Time>,
    fixed_time: Res<Time<Fixed>>,
    cfg: Res<OrbitConfig>,
    mut q: Query<(&mut CubeMotion, &mut Transform, &mut SurfaceParams), (With<Cube>, Without<Frozen>)>,
) {
    let t = time.elapsed_secs();
    let dt = fixed_time.delta_secs();
    let speed = cfg.speed;
    // `.probe("active_cubes")` is compiled out completely in transpiled / release builds!
    q.par_iter_mut().for_each(|(mut m, mut tf, mut surf)| {
        if m.active {
            tf.translation = Vec3::new((t * speed).cos() * 0.75, 1.35 + (t * 2.6).sin() * 0.28, (t * speed).sin() * 0.75);
            m.euler += Vec3::new(0.65, 1.35, 0.35) * dt;
            tf.rotation = Quat::from_euler(EulerRot::XYZ, m.euler.x, m.euler.y, m.euler.z);
            surf.base_color = COLOR_A.lerp(COLOR_B, 0.5 + 0.5 * (t * 1.8).sin()).to_array();
        }
    });
}

pub struct DemoOrbitPlugin;
impl Plugin for DemoOrbitPlugin {
    fn build(&self, app: &mut App) {
        app.add_plugins(KalpaSyncPlugin)
           .init_resource::<OrbitConfig>()
           .add_systems(Startup, spawn_hero)
           .add_systems(FixedUpdate, orbit_cubes);
    }
}
```

---

## 2. Master Glossary & Kratu <-> Bevy `0.20.1` Rosetta Stone

Every language construct, attribute, keyword, and host type maps 1-to-1 across the **13-slot Kalpa ABI** (`cranelift-jit`) and **Standalone Bevy `0.20.1` Rust**.

### 2.1 Top-Level Declarations (The 9 Irreducible Primitives + Module Plumbing)

| Construct | Plain-English Meaning | JIT / 13-Slot ABI Mapping | Standalone Bevy `0.20.1` Rust | Visual Graph Projection |
|---|---|---|---|---|
| `module a::b;` | Declares module namespace (`1` `.kratu` file = `1` Bevy `Plugin` + `1` `KalpaModuleAsset` node). | `ModuleDesc` (Slot 0) + canonical `"a::b::Item"` `schema_hash` | `pub struct ABPlugin; impl Plugin` | Root Canvas / Module Header |
| `use a::b;` / `use kalpa::prelude;` | Imports another `.kratu` module as a native Bevy asset DAG dependency, or virtually imports all standard `HostSchema::standard()` host bindings (`kalpa::prelude`, skipped by `UseScanner`). | `KalpaModuleAsset` dependency edge (atomic cascade reload); `kalpa::prelude` injects host schema without asset edge | `use crate::a::b::*;` (`kalpa::prelude` lowers to `use bevy::prelude::*;` + used `kalpa_sync`/`kalpa_abi` items) | Cross-Module Dependency Edge |
| `extern component/resource/event/message/sys/set` | Binds a host-provided or external ECS type, system, or `SystemSet` (`Transform`, `host::physics_step`, `host::PhysicsSet`). | Slot 1 `resolve_handle` / external `SystemSet` ordering label + `HostTypeSchema` | Direct native Bevy / host `use` | External Boundary Port |
| `extern fn p::f(...) -> T;` | Binds a pure host `glam` helper or Rust helper `.cdylib` function. | Direct-linked leaf symbol (`JITBuilder::symbol`) or zero-atomic Slot 11 | Direct Rust function call | External Function Port |
| `const NAME: T = expr;` | Compile-time constant scalar, vector, `InlineStr`, or POD aggregate. | Inlined constant pool in Cranelift IR | `pub const NAME: T = ...;` | Constant Badge |
| `struct Name { ... }` | `#[repr(C)]` pure POD helper aggregate used inside components/events/locals. | Solved `#[repr(C)]` layout with explicit `_kalpa_pad_N` | `#[repr(C)] #[derive(Copy, Clone, Debug)] struct Name` | Embedded Data Record |
| `enum Name { A, B }` | Pure POD `#[repr(u8)]` unit enum (up to `256` variants). | `u8` tag (`1 B / 1 B`) | `#[repr(u8)] #[derive(Copy, Clone, Eq, PartialEq)] enum Name` | Discrete Tag Type |
| `component Name [require(...)] { ... }` | Pure POD ECS component (dense table by default, or `@sparse`; optionally `@immutable`). Explicit hot/cold separation. | `64 B ComponentDesc` (`default_bytes`, `required_comps` via `register_required_dynamic_with`) + `40 B FieldDesc` | `#[derive(Component)]` + `#[require(...)]` (+ `#[component(immutable)]`) | Schema Node (columns + count) |
| `tag A, B;` | Zero-byte marker component(s). | `ComponentDesc { size: 0, align: 1 }` | `#[derive(Component)] struct A;` | Tag Chip |
| `resource Name { ... }` | Global singleton POD resource initialized from `default_bytes` (auto-migrated field-wise on reload!). | `ComponentDesc` (`flags = 2`, `default_bytes`) + Slot 4 `res_ptr` (`ResourceAccessDesc`) | `#[derive(Resource)]` + `app.init_resource::<Name>()` | Global State Pill |
| `state Name { ... }` / `substate Sub of S::V { ... }` | World lifecycle state machine (`OnEnter`/`OnExit`, `in_state`, `set_state`, `DespawnOnExit`). | `StateDesc` + host `DynamicStates` (`StateTransition`) + `SystemDesc.{schedule_state_*, when_state_*}` + `KalpaDespawnOnExit` | `#[derive(States)]` / `#[derive(SubStates)]` + `DespawnOnExit` | Nested Phase Swimlanes |
| `fsm Name ... for entity query(...) { ... }` | Per-entity behavior state machine sugar over a POD `#[repr(u8)] enum` component + single explicit header query, with optional variant `{ on_enter, tick, on_exit }` hooks. | Desugars to `#[repr(u8)]` `ComponentDesc` + 1 fused fluent transition `sys` | `#[derive(Component)] enum` + transition system `update_<snake_name>` | Entity State-Transition Diagram |
| `prefab Name(params...) { ... }` | Compile-time parameterized entity bundle template expanded via `..Name(args...)` in `spawn` / `spawn_batch`. | Expanded hygienically at compile time into `MirSpawn` / `CmdOpcode::Spawn` / `CmdOpcode::SpawnBatch` (0 ABI cost) | Expanded inline into `commands.spawn((..., children![...]))` / `commands.spawn_batch(...)` | Reusable Entity Template |
| `relation Name;` | Immutable source-side POD entity relationship (`Mutability = Immutable`, plus built-in `ChildOf` / `children [...]`). | `ComponentDesc` (`flags = 16`, 8 B `EntityBits`) + `CmdOpcode::AddRelation`/`RemoveRelation` + Slot 5 `entity_get` | Paired `#[derive(Component)] #[relationship(...)]` + `#[relationship_target(...)]` / `ChildOf` + `children![]` | Directed Entity Edges |
| `event Name` / `entity event Name` / `on ...` | Immediate fire-and-observe notification (global `event`, targeted `entity event`, or `on add<C>` / `on remove<C>`). | `ObserverDesc` (`OBS_FLAG_*`, Slot 0) + `CmdOpcode::Trigger` (re-entrant `MAX_OBSERVER_DEPTH = 16`) | `#[derive(Event)]` / `#[derive(EntityEvent)]` + `On<E>` / `On<Add<C>>` / `On<Remove<C>>` | Immediate Signal Wire |
| `message Name { ... }` / `messages<M>()` | Frame-buffered double-buffered message stream (persisted cursors across reloads). | `CmdOpcode::SendMsg` (`apply_deferred`) + `QUERY_KIND_MESSAGE` over host `DynamicMessageQueue` (`ChunkView`) | `#[derive(Message)]` + `MessageReader<M>` / `MessageWriter<M>` | Buffered Stream Pipe |
| `sys name(r: &R, m: &mut M) { ... }` | Reusable, schedule-independent ECS system with explicit header resource parameters. | Compiled `SystemEntryFn` + `QueryDesc`/`ResourceAccessDesc` metadata | `pub fn name(r: Res<R>, mut m: ResMut<M>, ...)` | Reusable Operation Node (with Resource Ports) |
| `schedule Sched [when ...] { set / chain / once ... }` | Decoupled schedule DAG wiring local & external systems (`Startup`, `PreUpdate`, `Update`, `FixedUpdate`, `PostUpdate`, `Last`, `OnEnter(S::V)`, `OnExit(S::V)`) with composable boolean `when` guards (`!`, `&&`, `\|\|`, `()`). | Emits `128 B SystemDesc` entries (`SYS_FLAG_PARALLEL` / `SYS_FLAG_ONCE_PRE` / `SYS_FLAG_ONCE_POST` + `when_state` or `when_guard_*` wrapper) into `ModuleDesc` | `app.add_systems(Sched, (...).chain().in_set(...).run_if(...))` | Schedule DAG / Swimlane |
| `fn name(...) -> T { ... }` | Pure non-recursive module-local helper function (no queries/commands). | Private Cranelift internal function (inlined/direct-called) | `fn name(...) -> T` | Helper Sub-Node |

### 2.2 Complete Attributes Table (`@...`)

| Attribute | Valid Targets | Arguments | Meaning & Compiler Effect |
|---|---|---|---|
| `@meta(k: v, ...)` | `module`, any top-level item, `field`, `state`/`substate`/`fsm` variants | Comma-separated `ident: MetaVal` literal/array pairs (e.g. `@meta(pos: [40, 40], color: "#38bdf8")` — runtime expressions forbidden!) | Preserved verbatim in lossless `rowan` CST for external visual tools. **Zero runtime bytes, zero effect on `schema_hash` or JIT codegen** (stripped or emitted as doc comments in Rust). |
| `@default` | Variant inside `state`, `substate`, or `fsm` | None | Marks the default initial variant (at most one per declaration, `E0109`; if omitted, the first variant is default). |
| `@immutable` | `component` | None (`E0002` on non-`component` or with arguments) | Marks the component read-only for queries (`E0302` on `&mut`, `?&mut`, `Option<&mut T>`), while allowing `spawn` and `insert`; transpiles to `#[component(immutable)]`. |
| `@sparse` | `component` | None | Selects sparse-set ECS storage (`ComponentDesc.flags |= 1`, `COL_FLAG_SPARSE`, Bevy `#[component(storage = "SparseSet")]`). Use for transient markers/states added (`insert`) and removed (`remove`) frequently. |
| `@no_pad` | `component`, `struct` | None | Forbids compiler-inserted `_kalpa_pad_N` bytes (`E0104_PADDING_HAZARD`). Forces explicit field packing (largest-alignment fields first). |
| `@par` | `sys` | None | Explicit parallel execution assertion: fails compilation (`E0202`) if the system's queries/resources/sinks cannot safely run in parallel across `ComputeTaskPool`. |
| `@fuel(N)` | `sys`, `on`, `fsm` | Positive integer literal (`N >= 1`) | Overrides the default `65_536` loop-fuel ceiling for both compile-time constant `for` trip verification (`E0205`) and runtime Cranelift JIT fuel counters. |

> **Intentional Scope Cuts & Deferred Features:** While Kratu v0.2 adds virtual `use kalpa::prelude;` and compile-time `prefab` templates with zero ABI churn, the following remain intentionally omitted/deferred: magic `@cold`/`@soa` splitting before Slice-4 profiling, per-system `Local<T>`, `@template`/`observe(...)` dynamic per-entity observer templates (`OBS_FLAG_TEMPLATE` & `CmdOpcode::Observe` remain reserved on the wire), custom `schedule Name in Parent ...;` declarations, `|` `Or` query filters (e.g., `.with<A | B>()`), `on insert<C>` / `on despawn<C>` observers, and reverse `.children()` / `.related<Rel>()` traversal.

### 2.3 Complete Keywords & Built-In Identifiers Index

* **38 Hard Keywords** (reserved everywhere except member-access `.ident` where unambiguous):
  `module`, `use`, `extern`, `const`, `struct`, `enum`, `component`, `tag`, `resource`, `state`, `substate`, `fsm`, `relation`, `event`, `message`, `schedule`, `sys`, `on`, `fn`, `let`, `mut`, `if`, `else`, `for`, `in`, `match`, `return`, `break`, `continue`, `as`, `true`, `false`, `spawn`, `spawn_batch`, `set_state`, `once`, `while`, `loop`.
  *(Note: `while` and `loop` are reserved as hard keywords specifically so `crates/kratu` emits crisp, dedicated `E0205_UNBOUNDED_LOOP_FORBIDDEN` diagnostics instead of opaque syntax errors; `break;` and `continue;` are permitted only inside bounded `for i in start..end` loops.)*
* **33 Contextual Keywords** (recognized in specific syntactic positions; legal as ordinary field/variable identifiers elsewhere):
  `prefab`, `single`, `Option`, `on_enter`, `tick`, `on_exit`, `require`, `of`, `entity`, `transition`, `when`, `do`, `set`, `chain`, `before`, `after`, `pre`, `post`, `children`, `in_state`, `query`, `messages`, `insert`, `remove`, `despawn`, `add`, `add_relation`, `remove_relation`, `trigger`, `send`, `Entity`, `Some`, `None`.
* **Built-In Host Namespaces & Enums (Always in Scope):** `debug` (`debug::gizmo_line`, `debug::gizmo_sphere`, `debug::gizmo_aabb`), `Key` (`Key::{A..Z, Digit0..Digit9, Up, ArrowUp, Down, ArrowDown, Left, ArrowLeft, Right, ArrowRight, Space, Enter, Escape, Backspace, Tab, ShiftLeft, ShiftRight, ControlLeft, ControlRight, AltLeft, AltRight, SuperLeft, SuperRight, F1..F12, Minus, Equal, BracketLeft, BracketRight, Backslash, Semicolon, Quote, Backquote, Comma, Period, Slash, Delete, Home, End, PageUp, PageDown, CapsLock}`), `MouseButton` (`MouseButton::{Left, Right, Middle, Back, Forward}`).
* **6 Built-In Macro-Style Statements:** `trace!`, `debug!`, `info!`, `warn!`, `error!`, `assert!`.

---

## 3. Lexical Rules, Operators, POD Type System & Layout Solver

### 3.1 Lexical Rules & Exact Pratt Operator Precedence

* **Whitespace & Comments:** `[ \t\r\n]+` whitespace, `//...` line comments, and `/* ... */` block comments with **arbitrary nesting depth**. All whitespace and comments are attached as trivia tokens in the lossless `rowan` CST.
* **Identifiers:** `[a-zA-Z_][a-zA-Z0-9_]*`.
* **Integer Literals (`IntLit`):** Decimal (`42`, `1_000_u32`, `16u32`), hexadecimal (`0xFF_u8`, `0xffu32`), binary (`0b1010_u32`, `0b1010u32`), and octal (`0o755_u32`, `0o755u32`) — lowercase prefixes `0x`/`0b`/`0o` only. Optional integer type suffix (`u8`, `u16`, `u32`, `u64`, `i8`, `i16`, `i32`, `i64`, `usize`) or float suffix on decimal ints (`f32`, `f64`) may be `_`-prefixed (`_u32`) or bare (`u32`). In hex literals `a-f`/`A-F` are hex digits (`0x10f32` is a valid hex integer, whereas `0x10_f32` is rejected with `E0001`). Unsuffixed integers adapt bidirectionally via union-find `IntVar` inference, falling back when unconstrained to `i64` (if `> u32::MAX` or `< i32::MIN`), `u32` (for array index expressions when `prefer_u32` and `!requires_signed`), else `i32`.
* **Float Literals (`FloatLit`):** Require at least one digit after `.` (`1.0`, `0.25_f32`, `0.5f32`, `3.14159_f64`) or an exponent (`1e-3`, `2.5e4_f32`, `2.5e4f32`). Bare `1.` is invalid so range syntax `0..16` always lexes cleanly as `IntLit("0")`, `DotDot`, `IntLit("16")`. Unsuffixed floats default to `f32`.
* **String Literals (`StringLit`):** `"..."` supporting escapes `\"`, `\\`, `\n`, `\r`, `\t`, `\0`, `\'`. Directly initializes `InlineStr<N>` (compile-time UTF-8 byte-length check `len <= N`, `E0111`) or passes as `StrView` to log macros, `assert!`, `.named("...")`, `.probe("...")`, and `@meta(...)`.
* **Punctuation Tokens:** `..=`, `..`, `::`, `=>`, `->`, `<=`, `>=`, `==`, `!=`, `&&`, `||`, `+=`, `-=`, `*=`, `/=`, `%=`, `&=`, `|=`, `^=`, `<<=`, `>>=`, `<<`, `>>`, `{`, `}`, `(`, `)`, `[`, `]`, `;`, `,`, `.`, `:`, `=`, `<`, `>`, `+`, `-`, `*`, `/`, `%`, `!`, `&`, `|`, `^`, `~`, `@`, `?`.

#### Exact Pratt Operator Precedence (Lowest = 1, Highest = 13)

*(Note: `..` / `..=` range bounds in `spawn_batch` and `for` statements and `&` / `&mut` borrows in `SysParam` / `QueryTerm` are strictly syntactic productions in `§8` — NEVER Pratt expression operators, avoiding range/borrow parser collisions!)*

| Tier | Operators | Associativity | Notes |
|---|---|---|---|
| 1 | `=`, `+=`, `-=`, `*=`, `/=`, `%=`, `&=`, `\|=`, `^=`, `<<=`, `>>=` | Right | Assignment / compound assignment statements (never return a value) |
| 2 | `\|\|` | Left | Short-circuit logical OR (`bool`) |
| 3 | `&&` | Left | Short-circuit logical AND (`bool`) |
| 4 | `==`, `!=`, `<`, `<=`, `>`, `>=` | Left | Comparisons (`bool`; `==`/`!=` work on scalars, vectors, enums, `Entity`, `InlineStr<N>`) |
| 5 | `\|` | Left | Bitwise OR (integers) |
| 6 | `^` | Left | Bitwise XOR (integers) |
| 7 | `&` | Left | Bitwise AND (integers) |
| 8 | `<<`, `>>` | Left | Bit shifts (masked by bit width; zero UB) |
| 9 | `+`, `-` | Left | Arithmetic + component-wise `vec2`/`vec3`/`vec4` add/sub |
| 10 | `*`, `/`, `%` | Left | Scalar mul/div/rem (**guarded against div-by-zero & `MIN / -1` in JIT** — zero hardware traps!); `vec * scalar`, `quat * quat`, `quat * vec3`, `mat4 * vec4` |
| 11 | `as Type` | Left | Explicit scalar conversion (`i32 as f32`, `f64 as f32`, `u32 as u8`, etc.) |
| 12 | `-`, `!`, `~` | Right (Prefix) | Unary neg (signed/float/vec), logical NOT (`bool`), bitwise NOT (integers) |
| 13 | `.field`, `.swizzle`, `.method()`, `()`, `<T>()`, `[i]`, `S { ... }` | Left (Postfix) | Highest binding power (`-v.x` parses as `-(v.x)`) |

### 3.2 Complete POD Type System (`glam`-Aligned on 64-Bit Targets)

#### A. Primitive Scalars (`kalpa_abi::FieldDesc::{type_tag, type_hash}`)

Every field descriptor (`40 B FieldDesc`) carries both a distinct `type_tag` (`0..=21`) AND a 64-bit FNV-1a `type_hash` of its canonical recursive Kratu type signature (preventing collisions across distinct structs, arrays, enums, or signedness):

| Kratu Type | Size / Align | `FieldDesc` Tag | Wire / Rust Mapping & Notes |
|---|---|---|---|
| `bool` | `1 B / 1 B` | `0` (`Bool`) | Always `u8` (`0` or `1`) across C ABI (`kalpa_abi`); `bool` in transpiled Rust |
| `u8`, `i8` | `1 B / 1 B` | `1` (`U8`), `2` (`I8`) | 8-bit unsigned / signed integer |
| `u16`, `i16` | `2 B / 2 B` | `3` (`U16`), `4` (`I16`) | 16-bit unsigned / signed integer |
| `u32`, `i32` | `4 B / 4 B` | `5` (`U32`), `6` (`I32`) | Default unsuffixed `IntLit` is `i32` |
| `u64`, `i64` | `8 B / 8 B` | `7` (`U64`), `8` (`I64`) | 64-bit unsigned / signed integer (use in stored POD instead of `usize`) |
| `f32`, `f64` | `4 B / 4 B`, `8 B / 8 B` | `9` (`F32`), `10` (`F64`) | Default unsuffixed `FloatLit` is `f32` |
| `()` | `0 B / 1 B` | — | Unit type (valid as return/statement type, not stored component field) |

#### B. `glam`-Aligned Vectors, Quaternions & Matrices

| Kratu Type | Size / Align | `FieldDesc` Tag | Constructors, Constants & Swizzles |
|---|---|---|---|
| `vec2` | `8 B / 4 B` | `11` (`Vec2`) | `vec2(x, y)`, splat `vec2(s)`, `vec2::ZERO`, `ONE`, `X`, `Y`; `.x`/`.y` (1–4 lane swizzles) |
| `vec3` | `12 B / 4 B` | `12` (`Vec3`) | `vec3(x, y, z)`, splat `vec3(s)`, `vec3(v2, z)`, `vec3::ZERO`, `ONE`, `X`, `Y`, `Z`, `UP`; `.x`/`.y`/`.z` swizzles |
| `vec4` | `16 B / 16 B` | `13` (`Vec4`) | `vec4(x, y, z, w)`, splat `vec4(s)`, `vec4(v3, w)`, `vec4::ZERO`, `ONE`, `X`, `Y`, `Z`, `W`; `.x`/`.y`/`.z`/`.w` & `.r`/`.g`/`.b`/`.a` swizzles |
| `quat` | `16 B / 16 B` | `14` (`Quat`) | `quat(x, y, z, w)`, `quat::IDENTITY`; supports `q1 * q2`, `q * vec3`, `.x`/`.y`/`.z`/`.w` |
| `mat4` | `64 B / 16 B` | `15` (`Mat4`) | `mat4::IDENTITY`, `mat4 * vec4`, `mat4 * mat4` (column-major `[vec4; 4]`) |

#### C. Handles, Strings, Fixed Arrays & POD Aggregates

| Kratu Type | Size / Align | `FieldDesc` Tag | Semantics & Constraints |
|---|---|---|---|
| `Entity` | `8 B / 8 B` | `16` (`Entity`) | Exact `kalpa_abi::EntityBits(u64)` (`Entity::to_bits()`, `0 = invalid` where `Entity::try_from_bits(0).is_none()`). Supports `==`, `!=`, and log formatting (`{}`). |
| `InlineStr<N>` | `4 + N B / 4 B` | `17` (`InlineStr`) | `#[repr(C)] { len: u32, bytes: [u8; N] }`. **`N` MUST be a multiple of 4 (`E0104`)**. Init/assign directly from `"text"` (`E0111` if UTF-8 bytes `> N`). Methods: `.len() -> u32`, `.is_empty() -> bool`, `==`, `!=`. |
| `[T; N]` | `size(T) * N / align(T)` | `18` (`Array`) | Fixed-size inline POD array (`N` compile-time `IntLit` or `const` `Path`, capped at `MAX_ARRAY_LEN = 65_536`, `E0104`). Construct via `[a, b, c]`, repeat `[val; N]`, or sparse init `[0: expr, 1: expr, ..]` / `[..]` (target `[T; N]` must be known from context `E0102`; `..` must be last `E0002`; trailing `, ..` required for indexed init `E0002`; mixing positional and `idx: val` rejected `E0002`; index must be non-negative const int `< N` with no duplicates `E0102`; omitted lanes fill from `default_const_val_for_type` — `quat::IDENTITY`, `None` for `Option<T>`, `struct_defaults`, or zero — and lower to `ConstructArray` for `[..]`/`N <= 16` or temp local fill + indexed `Assign` for `N > 16`). Index `arr[i]` uses **trap-free bounds guarding** in JIT (`i >= N` logs Slot 12 `error!` + clamps, never emitting CPU trap instructions!). |
| `(T0, T1, ...)` | Transient local tuple | — | Ordered local tuple value (`let pair = (1, 2.0);`), `fn` parameter/return, `single(...)` multi-term return, and exhaustive `match` / `let` / `if let` destructuring. **Banned in stored POD schemas** (`component`, `resource`, `struct`, `event`, `message`, and `prefab` params -> `E0103`). |
| `struct S { ... }` | Solved `#[repr(C)]` | `19` (`Struct`) | Pure POD user aggregate with explicit `_kalpa_pad_N`. |
| `enum E { ... }` / `fsm` | `1 B` (unit) or `#[repr(C, u8)]` tagged union | `20` (`Enum`) | Unit variants (`#[repr(u8)]`) or pure-POD struct variant payloads `Variant { field: Type, ... }` (`#[repr(C, u8)]`: `u8` tag at `0`, payload aligned to `align_up(1, max_align)`). Max `255` variants in `Option<E>`, `256` otherwise; construct via `E::Variant { ... }`, destructure in `match`/`if let`. |
| `extern opaque resource R;` | Host-borrowed handle (0 B Wire) | — | Non-POD host singleton resource borrowed in `sys`/`on`/`fsm` headers (`w: &R` / `w: &mut R`) and passed via `&w` / `&mut w` (or directly) to `extern fn` reference parameters; copies/fields/POD storage rejected (`E0103`). |
| `Option<T>` | `8 B` (`Entity`), `1 B` (`bool`/`enum`), or `PodOption<T>` | `21` (`Option`) | **Kratu POD ABI convention:** inside Kratu JIT, `Option<Entity>` is `8 B / 8 B` using `EntityBits(0)` (`0_u64`) as the `None` sentinel (consistent with `CONTRACTS.md §1.2`; note Rust itself does not guarantee a C-ABI niche layout for `Option<Entity>`), `Option<bool>` is `1 B` (`0=false, 1=true, 2=None`), `Option<Enum>` is `1 B` (`255=None` for `<= 255` variants), and aggregates (`vec*`, `f32`, `struct`) use `#[repr(C)] PodOption<T> { is_some: u8, _pad, value: T }`. In `transpile_rust` (zero FFI crossing), `Option<Entity>`/`Option<bool>`/`Option<Enum>` lower directly to native Rust `Option<T>`, and aggregates use `PodOption<T>`. Methods: `.is_some()`, `.is_none()`, `.unwrap_or(default)`. |

#### D. Built-In Host Components, Messages & Resources (`HostSchema` — `CONTRACTS.md §2.2`)

Import all **11 components**, **3 resources**, **1 message**, and **1 extern fn** at once via `use kalpa::prelude;`, or selectively via `extern component ...;` / `extern resource ...;` / `extern message ...;` / `extern fn ...;` (default `HostSchema::standard()` contains 0 events):

| Built-In Host Type | Kind | Layout (Size / Align) | Key Fields & `HostTypeSchema::default_bytes` | Transpiled Bevy `0.20.1` Target |
|---|---|---|---|---|
| `Transform` | Component (Direct!) | `48 B / 16 B` (`#[repr(Rust)]`, runtime `offset_of!`) | `translation: vec3`, `rotation: quat`, `scale: vec3` (`Transform::IDENTITY`: scale = `1.0`, rot = `IDENTITY`) | Native `bevy::prelude::Transform` |
| `GlobalTransform` | Component (Read-Only!) | `64 B / 16 B` (`readonly: true` wrapping `Affine3A`) | Methods: `.translation() -> vec3`, `.forward() -> vec3` (`-Z`), `.right() -> vec3` (`+X`), `.up() -> vec3` (`+Y`) (`&mut` rejected via `E0302`) | Native `bevy::prelude::GlobalTransform` |
| `SurfaceParams` | Component (Hot) | `48 B / 4 B` (1 cache line) | `base_color: vec4 = [1,1,1,1]`, `emissive: vec4 = [0,0,0,0]`, `metallic: f32 = 0.0`, `roughness: f32 = 0.5`, `unlit: u8 = 0`, `alpha_mode: u8 = 0`, `cull_mode: u8 = 0`, `shader_defs: u32 = 0` | Shared `kalpa_sync::SurfaceParams` |
| `ShaderUniforms` | Component (Hot Opt) | `128 B / 4 B` (2 cache lines) | `params: [vec4; 8]` (all zero default; maps to `@binding(100) kalpa_params`) | Shared `kalpa_sync::ShaderUniforms` |
| `SurfaceAssets` | Component (Cold) | `792 B / 4 B` | `vert_shader: InlineStr<128>`, `frag_shader: InlineStr<128>`, `tex_paths: [InlineStr<128>; 4]` | Shared `kalpa_sync::SurfaceAssets` |
| `MeshSource` | Component (Cold) | `152 B / 4 B` | `kind: u8` (`0=Cuboid, 1=Sphere, 2=Plane, 3=Cylinder, 4=Asset`), `dims: vec4`, `path: InlineStr<128>` | Shared `kalpa_sync::MeshSource` |
| `LightParams` | Component | `28 B / 4 B` | `color: vec4`, `intensity: f32`, `range: f32`, `shadows_enabled: u8`, `kind: u8` (`0=Point, 1=Directional`) | Shared `kalpa_sync::LightParams` |
| `CameraParams` | Component | `32 B / 4 B` | `clear_color: vec4`, `fov_deg: f32`, `near: f32`, `far: f32`, `active: u8` | Shared `kalpa_sync::CameraParams` |
| `EntityName` | Component (Bi-Synced!) | `68 B / 4 B` | Tuple wrapper `EntityName("hero_cube")` (`InlineStr<64>`) synced bidirectionally with native `bevy::prelude::Name`; filtered via `.named("hero_cube")` | Native `bevy::prelude::Name` |
| `DespawnOnExit` | Spawn Helper (Built-In) | `8 B / 4 B` (`KalpaDespawnOnExit`) | `DespawnOnExit(State::Variant)` inside `spawn { ... }` / `insert(...)` auto-despawns via `KalpaStateTransition` when leaving `State::Variant` | Native `bevy::state::state_scoped::DespawnOnExit<S>` |
| `ChildOf` | Relation (Immutable!) | `8 B / 8 B` (`readonly: true`) | `parent: Entity` (`Mutability = Immutable`; attached via `children [...]` or `add_relation<ChildOf>`) | Native `bevy::prelude::ChildOf` |
| `AppExit` | Message (Built-In) | `1 B / 1 B` | `AppExit { code: 0 }` (`0 = AppExit::Success`, `1..=255 = AppExit::Error(NonZero<u8>)`) emitted via `send(AppExit { code: 0 });` | Native `bevy::app::AppExit` |
| `FrameTime` | Resource (Read-Only) | `24 B / 8 B` | `dt: f32`, `fixed_dt: f32`, `elapsed: f64`, `frame: u64`; method `.wrapped_secs(period: f32) -> f32` (contextually updated in `First` from `Time<Virtual>` AND `FixedFirst` from `Time<Fixed>`!) | Native `Res<Time>` & `Res<Time<Fixed>>` |
| `InputSnapshot` | Resource (Read-Only) | `128 B / 8 B` | Methods: `.is_pressed(Key::*) -> bool`, `.just_pressed(Key::*) -> bool`, `.mouse_pressed(MouseButton::*) -> bool`, `.gamepad_left_stick() -> vec2`, `.gamepad_right_stick() -> vec2`, `.gamepad_left_trigger() -> f32`, `.gamepad_right_trigger() -> f32`, `.gamepad_pressed(GamepadButton::*) -> bool`, `.gamepad_just_pressed(GamepadButton::*) -> bool`; fields `cursor_pos: vec2`, `cursor_delta: vec2`, `scroll_delta: vec2` | Native `Res<ButtonInput<KeyCode>>` + `Gamepad` |
| `TransformLayout` | Resource (Read-Only) | `24 B / 4 B` | Runtime offsets for helper DLLs (`size`, `align`, `translation_offset`, `rotation_offset`, `scale_offset`) | Host-only (JIT uses `HostSchema` directly) |

#### E. Banned Wire & Stored Types (`E0103` With Fix-Its)

* **Forbidden in stored POD fields (`component`, `resource`, `struct`, `event`, `message`):** `usize`/`isize` (use `u32` or `u64`; `usize` is permitted *only* on local counts returned by `.update()`/`.spawn()`/`.despawn()`/`.count()`), `String`/`str` (use `InlineStr<N>`), `Vec`/`Box`/`HashMap` (move stateful scratch into a native Rust helper DLL backed by `ModHeap` via `extern fn`), `char` (use `u8` or `u32`), references `&T`/`&mut T`, and closures.

### 3.3 Minimal Math & Curve Builtins (Zero Stdlib Bloat)

Kratu provides **only 12 built-in pure math intrinsics** plus 8 direct-linked `ease::*` easing curves `(f32) -> f32` (`ease::{cubic_in_out, quad_in_out, smoothstep, elastic_out, bounce_out, back_out, sine_in_out, expo_out}`) — bind other specialized math via `extern fn`:

| Intrinsic | Accepted Types | Return Type | Slice 2 JIT Lowering | Slice 4 JIT Upgrade |
|---|---|---|---|---|
| `abs(x)` | `i32`, `i64`, `f32`, `f64`, `vec2..4` | Same as `x` | Inline Cranelift `fabs`/`iabs` | `f32x4` SIMD `fabs` |
| `min(a, b)`, `max(a, b)` | Numeric / `vec2..4` | Same as `a` | Inline Cranelift `fmin`/`fmax`/`smin`/`umin` | `f32x4` SIMD `fmin`/`fmax` |
| `clamp(x, lo, hi)` | Numeric / `vec2..4` | Same as `x` | `min(max(x, lo), hi)` | `f32x4` SIMD |
| `mix(a, b, t)` | `f32`, `f64`, `vec2..4` (`t`: scalar) | Same as `a` | `a + (b - a) * t` | `f32x4` SIMD FMA/mul-add |
| `sqrt(x)` | `f32`, `f64`, `vec2..4` | Same as `x` | Inline Cranelift `sqrt` | `f32x4` SIMD `sqrt` |
| `sin(x)`, `cos(x)` | `f32`, `f64` | Same as `x` | Direct-linked host Rust leaf symbol (`host_sinf`/`host_cosf`, zero `libc`) | Profiler-gated inline minimax Cranelift IR (built ONLY if Criterion shows leaf call exceeds `1.15×`) |
| `dot(a, b)` | `vec2`, `vec3`, `vec4` | `f32` | Scalar dot sum | `f32x4` SIMD horizontal dot |
| `cross(a, b)` | `vec3` | `vec3` | Scalar cross product | `f32x4` SIMD shuffle-mul-sub |
| `length(v)` | `vec2`, `vec3`, `vec4` | `f32` | `sqrt(dot(v, v))` | `f32x4` SIMD |
| `normalize(v)` | `vec2`, `vec3`, `vec4` | Same as `v` | `v / max(length(v), 1e-6)` (NaN-safe!) | `f32x4` SIMD |

### 3.4 Bidirectional Type Inference, Explicit `as` Casts & `HostTypeSchema::default_bytes`

1. **Bidirectional Inference & Union-Find `IntVar` Solver:** Expected types flow top-down and unify via a union-find `IntVar` solver across `let x [: T] = e`, `const C: T = e`, field defaults, struct/component/array literals, assignment RHS and compound assignments (`+=`/`-=`/etc.), `for start..end` / `0..=end` bounds, `spawn_batch` (`u32`), `if`/`else` and `match` arms, `return`, math intrinsics (`min`/`max`/`clamp`), and function/intrinsic call arguments. Unary `-` marks `requires_signed` (`E0102` if resolved to unsigned `u8..u64`), and out-of-range integer literals emit `E0102`. Unconstrained integer literals fall back to `i64` (if `> u32::MAX` or `< i32::MIN`), `u32` (for array index expressions when `prefer_u32` and `!requires_signed`), else `i32`; unsuffixed floats default to `f32`.
2. **No Implicit Narrowing or Int<->Float Coercion:** Use explicit `expr as Type` (`i as f32`, `time.elapsed as f32`, `hp as u32`). Float-to-integer casts use saturating conversions (zero Cranelift/UB traps on `NaN` or out-of-range floats).
3. **Partial Struct Literals (`HostTypeSchema::default_bytes`):** Whenever a `spawn { ... }` or struct literal omits fields — e.g. `Transform { translation: vec3(0.0, 1.35, 0.0) }` or `SurfaceParams { base_color: COLOR_A }` — `kratu` **NEVER zero-fills** omitted bytes!
   - For Kratu-defined types, omitted fields copy their declared field default (or type zero/identity default if none declared).
   - For `extern component`/`resource` types, `kratu` copies the host-supplied `HostTypeSchema::default_bytes` image first (guaranteeing `Transform::IDENTITY` has `scale = (1, 1, 1)` and unit `rotation = quat::IDENTITY`, and `SurfaceParams` has `roughness = 0.5`, `base_color = [1, 1, 1, 1]`) and then overwrites only the explicitly specified fields.
   - In `kratu::transpile_rust`, partial literals emit clean Rust `..default()` syntax.

### 3.5 Explicit-Padding POD Layout Solver & `schema_hash`

1. **Deterministic Layout Solving (`crates/kratu/src/sema/`):** Every Kratu `component`, `resource`, `struct`, `event`, and `message` is laid out in declaration order using standard C alignment (`#[repr(C)]`), inserting explicit zero-initialized `_kalpa_pad_N: [u8; K]` fields for any alignment or tail gap so `size == sum(fields)`. Attaching `@no_pad` rejects any layout needing `_kalpa_pad_N` (`E0104`).
2. **64-Bit `schema_hash` (FNV-1a) & Resource-Scoped Field-Wise POD Migration (`ModLifecycleFlush`):** Computed over `(canonical_name, size, align, flags, [(field_name, type_hash, offset, size)])`.
   - Unchanged `schema_hash` across hot-reload → **0-copy reuse** of all live entities and existing `IsResource` singleton in Bevy's `World`.
   - Changed **`resource` singleton** `schema_hash` → **automatic field-wise POD migration** (~30 LOC at `ModLifecycleFlush`): `kalpa_runtime` initializes a new buffer from `ComponentDesc.default_bytes` and `memcpy`s every field whose `(name, type_hash, size)` matches between old and new `FieldDesc[]` (`old_offset -> new_offset`), preserving live-tuned sliders/knobs with zero archetype or observer side effects!
   - Changed **`component`** `schema_hash` → returns `ModLoadError::SchemaMismatch` cleanly (because Bevy `ComponentDescriptor` layouts are immutable once registered, avoiding ~1000 LOC of multi-archetype re-ID surgery and accidental `Add`/`Remove` observer triggers; resolved cleanly on explicit `R` soft-reset).
   - Changing `@meta(...)`, comments, or system bodies **never** changes `schema_hash`.

---

## 4. ECS Data Model & The 9 Irreducible Primitives

### 4.1 Modules, `kalpa::prelude`, Asset DAG Imports (`use`), `extern` & `App`/`SubApp` Boundary

```kratu
@meta(title: "Cube Sandbox", color: "#38bdf8")
module demo::cube;

use kalpa::prelude;
use demo::lighting;
extern fn math::quat_from_euler(v: vec3) -> quat; // optional explicit extern coexists idempotently
```

* **Virtual Host Prelude (`use kalpa::prelude;`):** Imports every item from `HostSchema::standard()` at once (**11 components**: `Transform`, `GlobalTransform`, `SurfaceParams`, `ShaderUniforms`, `SurfaceAssets`, `MeshSource`, `LightParams`, `CameraParams`, `EntityName`, `DespawnOnExit`, `ChildOf`; **3 resources**: `FrameTime`, `InputSnapshot`, `TransformLayout`; **1 message**: `AppExit`; **1 extern fn**: `math::quat_from_euler(vec3) -> quat`).
  - **Idempotence & Coexistence:** Duplicate `use kalpa::prelude;` imports are allowed, and `use kalpa::prelude;` coexists in either order with explicit `extern` declarations for standard host items (`E0303` only on duplicate explicit `extern` or colliding local declaration; `E0101` on wrong `extern` kind; `E0401` on signature mismatch).
  - **Asset & Transpile Handling:** `UseScanner` in `kalpa_runtime` explicitly skips `"kalpa::prelude"` so Bevy `AssetServer` never treats it as a `.kratu` file dependency; it is excluded from `MirModule::imports`, and `transpile_rust` emits `use bevy::prelude::*;` plus only the actually referenced `kalpa_sync` / `kalpa_abi` items (never emitting `use kalpa::prelude;`).
* **One File = One Plugin = One Asset Node:** `use demo::lighting;` registers a native Bevy `AssetServer` dependency inside `KalpaModuleAsset`. Editing `lighting.kratu` triggers an atomic cascade reload at `ModLifecycleFlush`.
* **Exposed from Bevy `App` (Declaratively):** `component`/`require`, `tag`, `resource`, `state`/`substate`, `fsm`, `prefab`, `relation`, `event`/`entity event`/`on`, `message`, pure `sys` declarations, decoupled `schedule` wiring (`set`/`chain`/`before`/`after`/`when`/`once` over Bevy's standard schedules + `OnEnter`/`OnExit`, including ordering against `extern sys`/`extern set` and imported module systems), and emitting `AppExit`.
* **Strictly Excluded (Native Rust Host Only):** `App::new`, `App::run`, custom runners, windowing, `NonSend`, `bevy_feathers` UI construction (starter UI lives in the host game app like `examples/sandbox`), and **Bevy `SubApp` / `Extract` (`RenderApp`)**.

### 4.2 Components (`component`, `require`, `@immutable`, `@sparse`), Tags (`tag`), Structs & Enums

* **Syntax:** `[@immutable] [@sparse] [@no_pad] component Name [require(Dep1, Dep2)] { field: Type [= default], ... }` · `tag A, B;`
* **`@immutable` Components:** Valid only on `component` declarations with no arguments (`E0002` otherwise). Rejects `&mut`, `?&mut`, and `Option<&mut T>` query access statically (`E0302`), while permitting `spawn`, `insert`, `remove`, `&T`, `?&T`, `Option<&T>`, and `single(&T)`. Transpiles directly to Bevy `#[component(immutable)]` alongside `#[component(summary_tick)]` or `#[component(storage = "SparseSet")]`.
* **Explicit Hot/Cold Philosophy:** Keep hot per-frame fields in a compact component (`<= 64 B`, emitting `W0104` if a dense component exceeds 64 B) and place cold metadata/paths in a companion component linked via `require(...)`:

```kratu
tag Cube, Frozen;

enum Team { Neutral = 0, Player = 1, Enemy = 2 }

component CubeMotion require(Transform) {
    euler: vec3 = vec3(0.0, 0.0, 0.0),
    active: bool = true,
}

component CubeMeta {
    team: Team = Team::Neutral,
    label: InlineStr<32> = "cube",
}
```

### 4.3 Resources (`resource`) & Built-In Host Resources

* **Syntax:** `resource Name { field: Type [= default], ... }` (every field must have a default or zeroable POD type so Bevy's `init_resource` works seamlessly).
* **Explicit Header Declaration (`sys` / `on` / `fsm`):** Resources are NEVER grabbed invisibly inside a procedure body — declare every singleton resource dependency explicitly in the procedure signature as `name: &Res` (read-only) or `name: &mut Res` (mutable), exactly like Rust/Bevy `SystemParam`s:
  ```kratu
  sys toggle_pause(input: &InputSnapshot) { ... }
  sys apply_scores(score: &mut MatchScore) { ... }
  on Damaged(ev, target: Entity, score: &mut ArenaScore) { ... }
  ```
  - Parameter `i` maps **1-to-1** to `SystemDesc.resources[i]` (`ResourceAccessDesc`, Slot 4 `res_idx = i`), rejecting `&mut` borrows on read-only host resources (`FrameTime`, `InputSnapshot`, `TransformLayout` -> `E0302`) and duplicate conflicting borrows (`&R` + `&mut R` -> `E0201`) directly at the signature!
  - Systems needing zero resources omit the parameter list cleanly (`sys setup_scene { ... }`).
* **Reload Reuse:** On hot-reload with unchanged `schema_hash`, `kalpa_runtime` reuses the existing `world.resource_entities().get(component_id)` singleton rather than resetting live state.

### 4.4 World States (`state`/`substate`) & Per-Entity `fsm` Sugar

#### A. World Lifecycle States (`state` / `substate` → Bevy `States` / `SubStates`)
```kratu
@meta(pos: [40, 40])
state GameMode {
    @default Loading,
    Playing,
    Paused,
}

substate PlayPhase of GameMode::Playing {
    @default Exploring,
    Combat,
}

sys enter_combat {
    info!("Entering combat phase");
}

sys toggle_pause(input: &InputSnapshot) {
    if input.just_pressed(Key::Escape) {
        set_state(GameMode::Paused);
    }
}

schedule OnEnter(PlayPhase::Combat) { enter_combat }
schedule Update when in_state(GameMode::Playing) { toggle_pause }
```
* **JIT Lowering (`DynamicStates` + `KalpaDespawnOnExit`) & Non-Looping `set_state`:** Registers `StateDesc` via Slot 0, routes `schedule OnEnter(S::V)` / `OnExit(S::V)` via dedicated `SystemDesc.{schedule_state_handle, schedule_state_variant}` (distinct from `SystemDesc.{when_state_handle, when_state_variant}`), executes transitions inside `kalpa_runtime`'s non-generic `DynamicStates` (`StateTransition` schedule), lowers `set_state(S::V);` to `CmdOpcode::SetState` (`flags = 0` → `set_if_different`, avoiding redundant `OnExit`/`DespawnOnExit`/`OnEnter` re-entry loops), and lowers `DespawnOnExit(S::V)` to the `8 B` host POD component `KalpaDespawnOnExit { state, variant }`.
* **Rust Transpile:** Emits `#[derive(States, Default, Debug, Clone, PartialEq, Eq, Hash)]` / `#[derive(SubStates, ...)]`, `next_state.set_if_different(S::V)`, `bevy::state::state_scoped::DespawnOnExit(S::V)`, `in_state(...)`, `OnEnter(...)`, `OnExit(...)`.

#### B. Per-Entity Behavior State Machines (`fsm` Sugar — Single Explicit Header Query & Variant Hooks)
```kratu
@meta(pos: [420, 40], visual: "state_diagram")
fsm AiState(time: &FrameTime) for entity require(Transform)
    query(tf: &mut Transform, target: &TargetPos, rel: ?&TargetOf, cd: ?&Cooldown)
{
    @default @meta(pos: [0, 0])   Idle {
        on_enter { info!("Entered Idle"); }
    }
    @meta(pos: [220, 0])          Chase {
        tick |(tf, target, _, _)| {
            let dir = normalize(target.pos - tf.translation);
            tf.translation += dir * 4.0 * time.fixed_dt;
        }
    }
    @meta(pos: [440, 0])          Attack {
        on_exit |c| { info!("Leaving Attack on {}", c.entity); }
    }

    transition Idle -> Chase
        when |(tf, target, _, _)| length(target.pos - tf.translation) < 10.0;

    transition Chase -> Attack
        when |(tf, target, _, _)| length(target.pos - tf.translation) < 2.0
        do |c| {
            if let Some(r) = c.rel {
                trigger(r.target, Damaged { amount: 15.0 });
            }
        };

    transition Attack -> Idle
        when |c| if let Some(timer) = c.cd { timer.remaining <= 0.0 } else { true };
}
```
* **Zero-Magic Single-Query Desugaring:**
  1. Declaring one explicit `query(...)` on the `fsm` header makes archetype requirements 100% transparent (`&T` required across all states vs. explicit `?&T` / `Option<&T>` / `?&mut T` / `Option<&mut T>` for transient per-state components like `Cooldown`), eliminating hidden optional-widening passes and silent archetype-exclusion bugs!
  2. `when`, `do`, and variant hooks (`on_enter`, `tick`, `on_exit`) share that exact typed header query scope (accepting `|c|` cursors, `|(a, b)|` / `|(tf)|` tuple destructuring, `|_|`, `||`, or omitted-pipe `{ ... }` blocks on variant hooks; arity excludes the implicit `__fsm_state` column, with duplicate hooks emitting `E0303` and unknown hook names emitting `E0002`). Commas are optional between hooks and after `{ ... }` variants.
  3. **Exact Per-Tick Execution Order:** Each tick runs `cur.tick` -> transition `when` guards -> on the first matching transition: `old.on_exit` -> `*__fsm_state = new` -> `do` -> `new.on_enter`.
     - `@default` variant's `on_enter` does **not** run when the entity is first `spawn`ed (only on transitions into it).
     - The target variant's `tick` defers to the next tick after transition; self-transitions (`A -> A`) run at most once per tick (`on_exit` -> assign -> `do` -> `on_enter`); transition-less variants with `tick` still execute every tick.
     - `return;` inside any hook (`on_enter`/`tick`/`on_exit`/`do`) is isolated via `ForRange(0..1)` + `__fsm_ret_N` so remaining transitions and subsequent entities still run.
  4. Desugars directly into a POD `#[repr(u8)] enum AiState` component + one fused transition `sys AiState` (`update_<snake_name>` in `transpile_rust`) with `match *c.__fsm_state { ... }`. (An `fsm` without entity columns omits `query(...)` and writes plain `when bool_expr` over header `&Res` parameters.)

### 4.5 Immutable Relationships (`relation` & Built-In `ChildOf` / `children [...]`)

* **Syntax & Immutability (`E0302`):** `relation TargetOf;` defines a source-side POD relationship component (`8 B` `EntityBits` with `.target: Entity` field accessor) alongside built-in `ChildOf` (`.parent: Entity`). Matching Bevy `0.20.1`'s `Component<Mutability = Immutable>`, **`&mut R` and `?&mut R` are statically rejected (`E0302`)** on `ChildOf` and all Kratu `relation`s so Bevy's `RelationshipTarget` / `Children` hooks can never be bypassed!
* **Mutations & Paired Rust Output:** Mutate relationships exclusively via `add_relation<TargetOf>(src, dst);`, `remove_relation<TargetOf>(src, dst);`, or `children [...]` in `spawn`. `kratu::transpile_rust` emits **both** `#[derive(Component, Copy, Clone, Debug)] #[relationship(relationship_target = TargetOfSources)] pub struct TargetOf(pub Entity);` and the required paired `#[derive(Component, Debug, Default)] #[relationship_target(relationship = TargetOf)] pub struct TargetOfSources(Vec<Entity>);`.
* **Safe Nested Target Lookup (Slot 5 `entity_get`):** Inside an outer query closure, read-only single-entity lookups `query(t_tf: &Transform).entity(c.rel.target)` are permitted **only** when every inner `&T` column is statically disjoint from the enclosing query's `&mut` writes (`E0201`, preventing concurrent `@par` data races and uncompilable Rust borrows!).

### 4.6 Global `event` vs. Targeted `entity event`, Lifecycle Observers & Buffered `message`

* **Global `event` vs. Targeted `entity event` (Bevy `0.20.1` `Event` vs. `EntityEvent` Parity):**
  ```kratu
  event RoundStarted { wave: u32 }            // Global Event -> 1-arg trigger(RoundStarted { ... })
  entity event Damaged { amount: f32 }        // EntityEvent  -> 2-arg trigger(target, Damaged { ... })

  on RoundStarted(ev) {
      info!("Wave {} started", ev.wave);
  }

  on Damaged(ev, target: Entity) {
      query(hp: &mut Health)
          .entity(target)
          .update(|c| { c.hp.current = max(0.0, c.hp.current - ev.amount); });
  }

  // Component lifecycle observers (`OBS_FLAG_ON_ADD` / `OBS_FLAG_ON_REMOVE` -> Bevy `On<Add<C>>` / `On<Remove<C>>`):
  on add<Frozen>(target: Entity) {
      info!("Entity {} frozen", target);
  }
  on remove<Shield>(target: Entity) {
      info!("Shield broke on {}", target);
  }
  ```
  - **Static Arity & Target Enforcement (`E0403`):** Global `event` requires 1-arg `trigger(Ev { ... })` and `on Ev(ev)`; `entity event` requires 2-arg `trigger(target, Ev { ... })` and `on Ev(ev, target: Entity)`.
  - **Re-Entrant Observer Replay & Infinite-Cycle Guard (`MAX_OBSERVER_DEPTH = 16`):** Observers (`Add<C>`, `Remove<C>`, `Event`, `EntityEvent`) triggered synchronously during `CmdBuf` replay write into a fresh nested `CmdBuf` slab per invocation and drain inside a bounded re-entrant flush loop capped at `MAX_OBSERVER_DEPTH = 16` (`depth > 16` logs Slot 12 `error!` and halts further nested replay cleanly without stack overflow).
  - **Bevy `0.20.1` Rust Transpile:** Global `event` emits `#[derive(Event, Copy, Clone, Debug)]` (`|ev: On<RoundStarted>, ...|`). `entity event` emits `#[derive(EntityEvent, Copy, Clone, Debug)]` with an injected `#[event_target] pub __kratu_target: Entity` field, lowering `trigger(t, Damaged { amount: 15.0 })` to `commands.trigger(Damaged { __kratu_target: t, amount: 15.0 })` and `on Damaged(ev, target: Entity)` to `|ev: On<Damaged>, ...| { let target = ev.event_target(); ... }`.
* **Frame-Buffered Messages (`message` + `.send()` / `send(...)` + `messages<M>()`):**
  ```kratu
  message ScoreDelta { points: i32 }

  sys apply_scores(score: &mut MatchScore) {
      let delta = messages<ScoreDelta>().reduce(0, |acc, m| acc + m.points);
      if delta != 0 {
          score.total += delta;
      }
  }
  schedule FixedUpdate { apply_scores }
  ```
  - **Same-Frame `chain` Parity & Cursor Persistence:** Dynamic Kalpa systems report `System::has_deferred() -> true` and replay `CmdBuf` (including `CmdOpcode::SendMsg` into `DynamicMessageQueue`) inside Bevy's `System::apply_deferred` hook so `chain` boundaries flush messages within the same frame identically to native `MessageWriter`. Read cursors persist across hot-reloads keyed by `(module_name, system_name, message_schema_hash)`. Sending and reading the *same* `message M` within a single `sys` body is statically rejected (`E0201`) to prevent intra-system buffering skew.
  - **Rust Transpile:** Lowers directly to native Bevy `0.20.1` `MessageWriter<ScoreDelta>` and `MessageReader<ScoreDelta>` (`app.add_message::<ScoreDelta>()`).

---

## 5. Declarative Spawning, Fluent Chains, Systems & Concurrency

### 5.1 Hard Termination & `SystemParam`-Aligned Scope Rules

1. **Zero Unbounded Loops & Per-Invocation Loop Fuel (`E0205`):** `while` and `loop` are banned statically. All iteration is either:
   - A fused ECS `query(...)` / `messages<M>()` fluent chain,
   - A declarative `spawn_batch(0..N, |i| ...)` batch, or
   - A bounded `for i in start..end` / `for i in start..=end` loop checked statically when bounds are compile-time constants (`static_trip_count`, nested product `<= 65_536` or `@fuel(N)` override -> `E0205` at compile time!) and guarded in JIT by a **per-invocation register-held `loop_fuel: u32` counter** (`65_536` default or `@fuel(N)`) decremented on every `for` back-edge across *all* nesting depths (`fuel == 0` logs Slot 12 `error!` and `break`s — preventing runtime freezes with zero hardware traps!).
2. **Zero Recursion (`E0206`) & Zero Hardware Traps:** `kratu::analyze` rejects any direct or mutual cycle in the `fn` call graph statically, and `crates/kratu/src/jit` emits **zero Cranelift `trap`/`trapz`/`trapnz` or unguarded `sdiv`/`udiv`/`srem`/`urem` instructions** (`divisor == 0 -> error! + 0`; `MIN / -1 -> wrapping MIN`; `arr[i]` out-of-bounds -> `error! + clamp`). Every Kratu script is guaranteed to terminate without ever killing the host game process via `SIGILL`/`SIGFPE`/`SIGTRAP`.
3. **`SystemParam`-Aligned Scope (`E0204`) & Dynamic Archetype Mutations (`insert`/`remove`/`despawn`):** Singleton resources (`name: &Res` / `name: &mut Res`) are declared explicitly in the `sys`/`on`/`fsm` header, and `query(...)`, `messages<M>()`, `spawn`, `spawn_batch`, `insert(e, { ... })`, `remove<A, B>(e)`, `despawn(e)`, `set_state`, `trigger`, and `send` may ONLY appear inside those ECS blocks (or `.update`/`.for_each` closures)—never hidden inside helper `fn`s. In `kratu::transpile_rust`, `insert`, `remove`, and `despawn` lower to non-panicking `EntityCommands::try_insert`, `try_remove`, and `try_despawn`.

### 5.2 Declarative Standalone Spawning (`spawn`, `spawn_batch`, & `prefab` Templates)

Solves empty-world bootstrapping cleanly outside queries while remaining **100% declarative** and visualizable as a scene template:

```kratu
prefab Orbiter(pos: vec3, col: vec4) {
    Transform { translation: pos },
    MeshSource { kind: 1, dims: vec4(0.5, 0.5, 0.5, 0.0) },
    SurfaceParams { base_color: col, metallic: 0.35, roughness: 0.25 },
}

sys setup_scene {
    // Declarative entity + ..Prefab() spread + nested ChildOf hierarchy (16B CmdOpcode::Spawn + TempSlot):
    spawn {
        EntityName("hero_cube"),
        Cube,
        CubeMotion {},
        ..Orbiter(vec3(0.0, 1.35, 0.0), COLOR_A),
        SurfaceAssets { frag_shader: "shaders/hologram.wesl" },
        children [
            spawn {
                EntityName("orbit_light"),
                Transform { translation: vec3(2.0, 2.0, 2.0) },
                LightParams { intensity: 1500000.0, range: 25.0, shadows_enabled: 1 },
            },
        ],
    };

    // Bounded declarative batch spawn (CmdOpcode::SpawnBatch / commands.spawn_batch):
    let count: u32 = 16;
    spawn_batch(0..count, |i| {
        ..Orbiter(vec3(i as f32 * 1.2, 0.5, -3.0), vec4(0.8, 0.4, 0.9, 1.0)),
        SurfaceParams { roughness: 0.4 }, // field override preserves base_color from Orbiter!
    });
}

schedule Startup { setup_scene }
```

* **Compile-Time `prefab` Templates (`prefab Name(params...) { ... }` + `..Name(args...)`):**
  - Parameterized entity bundle templates checked in pure-`fn` context (`query`/`single`/`in_state` forbidden, `E0204`), with POD-only parameters (`()`/`usize`/`String`/tuple rejected, `E0103`).
  - Supports multiple `..Spread()` compositions, field shorthand (`{ translation }`), component and individual-field overrides, sparse-array lane merging (`merge_sparse_array_override` preserves prior lanes), `children [...]` append/override, `DespawnOnExit`, `fsm::Var`, and nested spreads.
  - Statically rejects duplicate direct component in the same `prefab` (`E0303`), cyclic spread expansion (`E0206`), `prefab` with transitive `children` inside `spawn_batch` (`E0201`), readonly host components (`E0302`), and `..Name(...)` outside spawn bodies (`E0002`). Unused `prefab`s are exempt from `W0102` (checked for naming by `W0201`).
  - **Zero-Overhead Expansion:** Expands purely at compile time in MIR into `MirSpawn` / `CmdOpcode::Spawn` / `CmdOpcode::SpawnBatch` (0 ABI churn), and expands inline in `transpile_rust` directly into `commands.spawn((..., children![...]))` / `commands.spawn_batch(...)` (no generated `impl Bundle` helper structs and no `bsn!`).
* **JIT Wire Contract (`CONTRACTS.md §1.6`):**
  - `spawn { ... children [...] }` allocates a 1-based `temp_slot` in the replay `temp_entities` table for the parent, and sets `parent_ref = temp_slot`, `CmdHeader.flags = ENTITY_REF_TEMP` on each child `CmdOpcode::Spawn` (zero entity allocation during worker execution!).
  - `spawn_batch(0..N, |i| ...)` emits a single 16 B-aligned `CmdOpcode::SpawnBatch` where each component column has contiguous `count * stride` bytes with `stride == exact size_of::<T>()` (padded to 16 B only at the end of the whole component array), replayed in one archetype move via `EntityWorldMut::insert_by_ids`.
* **Rust Transpile:** Emits `commands.spawn((..., children![...]))` and `commands.spawn_batch((0..16).map(|i| (...)))`.

### 5.3 Complete Fused Fluent-Chain Pipeline Semantics & `single(...)`

Every `query(...)` / `messages<M>()` chain has **4 strict ordered stages**: `Source -> Filters -> Row Tap -> Exactly ONE Terminal Sink` (while `single(...)` returns `Option<...>` directly after optional filter/tap stages):

| Stage | Syntax | Meaning & Return Type |
|---|---|---|
| **1. Source** | `query(a: &T, b: &mut U, opt: ?&V, opt2: Option<&mut W>, e: Entity)` | Dense/sparse archetype query (`e: Entity` binds `EntityBits`; `?&V` / `Option<&V>` / `?&mut V` / `Option<&mut V>` binds optional column) |
| **1. Source** | `single(a: &T, opt: ?&V, e: Entity)` | Singleton read-only query (`&mut` forbidden `E0302`; 0 terms forbidden `E0002`; sinks & `.entity(...)` forbidden `E0207`; pure `fn` forbidden `E0204`; nesting inside `query`/`fsm` forbidden `E0201`). Returns `Option<T>` (1 term) or `Option<(T0, T1, ...)>` (>=2 terms) directly: `Some(...)` iff exactly 1 row matches, else `None` (0 or >=2 matches, zero panic; JIT/Wasm `MirSink::Single` sets `CHUNK_STOP` on 2nd match). Transpiles to `Option<Single<...>>` (or 2-match break `Query<...>` fallback with `ParamSet`/`.named()`/`.filter()`). |
| **1. Source** | `messages<M>()` | Frame-buffered message stream (`QUERY_KIND_MESSAGE` over `DynamicMessageQueue` / `MessageReader<M>`) |
| **2. Archetype / Tick Filters** | `.with<T>()`, `.without<T>()`, `.changed<T>()`, `.added<T>()` | Compile-time `QueryTermDesc` filter flags (`TERM_FILTER_*` / Bevy `With`, `Without`, `Changed`, `Added`). *(Note: `|` `Or` filters such as `.with<A \| B>()` are deferred.)* |
| **2. Target / Name Filter** | `.entity(e_expr)` | O(1) single-entity lookup (Slot 5 `entity_get` / `q.get(e)`): fetches `is_mut = 0` for guards and calls `is_mut = 1` lazily on write so selective `Changed<T>` holds! Nested `.entity(id)` inside an outer closure permits only shared `&T` either disjoint from outer `&mut` columns or proven statically disjoint via complementary `.with<X>()` / `.without<X>()` filters (`E0201`) |
| **2. Target-Side Traversal** | `.related_from<Rel>(e_expr)`, `.children_of(e_expr)` | Iterates only entities holding `Rel(e_expr)` (or `ChildOf(e_expr)`). Mutually exclusive with `.entity(...)` (`E0207`) and requires `Rel` to be a declared `relation` (or `ChildOf`) with `e_expr: Entity`. |
| **2. Target / Name Filter** | `.named("hero_cube")` | Archetype + `Name` equality filter matching 0, 1, or N entities (`&EntityName` in JIT synced with `bevy::prelude::Name` in Rust) |
| **3. Row Predicate & Dev Tap** | `.filter(\|c\| bool_expr)` / `.filter(\|(a, b)\| bool_expr)`, `.probe("label")` | Row-level guard (also gates selective `Changed<T>` marking!) and dev-only telemetry tap (stripped in release/transpile) |
| **4. Terminal Sink** | `.update(\|c\| { ... })` / `.update(\|(a, b)\| { ... }) -> usize` | Mutates matched rows (may also emit deferred `insert`/`remove`/`despawn`/`send`/`trigger`/`add_relation` commands); returns matched row count |
| **4. Terminal Sink** | `.for_each(\|c\| { ... })` / `.for_each(\|(a, b)\| { ... }) -> usize` | Read-only row pass (for shared `&T` / `Entity` queries emitting deferred commands, logs, or gizmos in a single scan); returns matched row count |
| **4. Terminal Sink** | `.spawn(\|c\| { ... }) -> usize` | Auto-coalesces spawned bundles into `CmdOpcode::SpawnBatch` / `commands.spawn_batch`; returns spawned count |
| **4. Terminal Sink** | `.despawn() -> usize` | Emits `CmdOpcode::Despawn` (`ENTITY_REF_EXISTING` / `try_despawn`) for each matched entity; returns despawned count |
| **4. Terminal Sink** | `.trigger(\|c\| Ev { ... }) -> usize` | Emits immediate global `CmdOpcode::Trigger`; returns triggered count |
| **4. Terminal Sink** | `.send(\|c\| Msg { ... }) -> usize` | Emits `CmdOpcode::SendMsg`; returns sent count |
| **4. Terminal Sink** | `.reduce(init, \|acc, c\| expr)` / `.reduce(init, \|acc, (a, b)\| expr) -> T` | Deterministic sequential reduction over matched rows; returns final accumulator `T` |
| **4. Terminal Sink** | `.count() -> usize` | Counts rows matching filters + `.filter(...)` |
| **4. Terminal Sink** | `.any(\|c\| bool_expr) -> bool` | Returns `true` if any matched row satisfies `bool_expr` |

* **Destructured Query Closures & Legacy `|c|` Compatibility:** Query and `fsm` closures accept positional tuple destructuring `|(a, b)|`, 1-element `|(tf)|` / `|(tf,)|`, wildcards `|(_, b)|`, `|acc, (a, b)|` in `.reduce(...)`, `|_|`, and `||` (plus omitted-pipe `{ ... }` on `fsm` variant hooks), while keeping legacy cursor closures `|c|` (`c.tf`) 100% valid. Empty `|()|`, arity mismatches, and duplicate bindings (`|(x, x)|`, `|acc, (acc,)|`) are rejected (`E0102`). In `transpile_rust`, closures emit idiomatic Rust patterns (`|mut tf|` or `|(mut a, b)|`, using `_` for unused terms).
* **Strict Single-Sink Rule (`E0207`):** Chaining two terminal sinks (e.g. `.update(...).despawn()`) is a compile error, and chaining any sink or `.entity(...)` onto `single(...)` is rejected (`E0207`). Emit deferred commands (`send(...)`, `despawn(e)`, `insert(e, { ... })`) directly inside `.update` / `.for_each` to run in one single table scan!
* **Optional Term Syntax & Branch Narrowing (`?&T` / `Option<&T>`):** Write either **`?&T`** / **`?&mut T`** or **`Option<&T>`** / **`Option<&mut T>`** in `query(...)` and `single(...)` — bare `?T` or `Option<T>` without `&` is a syntax error (`E0002`). Optional columns support `.is_some()`, `.is_none()`, `.unwrap_or(def)` (for POD values), and branch narrowing (`if let Some(x) = c.opt`, `if let Some(x) = opt`, `if c.opt.is_some()`, `if (c.opt.is_some())`, and `&&`-chained `.is_some()` guards). Un-narrowed field reads emit `E0106`, un-narrowed `&mut` writes emit `E0201`, and writes to `?&T` (even narrowed) emit `E0302`. `.is_some()` lowers to `MirExpr::QueryOptIsSome` in JIT/Wasm and `if let Some(ref [mut] opt) = opt` in `transpile_rust`.

### 5.4 `?T` Hoisting & Selective `Changed<T>` Marking (`Column::summary_tick`)

1. **Chunk-Level `?T` Hoisting:** For `?&T` / `?&mut T` columns, `ColView.ptr` is null when the archetype lacks `T` and non-null for the entire chunk when present. Pass 3 hoists the null check **outside** the inner row loop (zero per-entity null checks!).
2. **Selective `Changed<T>` + `u64` Dirty-Column Bitmask (`HAS_SUMMARY_TICK` Safe):**
   - All mutable columns are requested untracked (`COL_FLAG_WRITE | COL_FLAG_UNTRACKED`).
   - Pass 2 analyzes `.update(|c| { ... })` so only rows where a write actually executes stamp `*col.changed_ticks.add(row) = chunk.this_run_tick` and set bit `col_idx` in a register-held `u64` `dirty_mask` (in transpiled Rust, assignments stay inside `if` guards before dereferencing `Mut<T>` so untouched rows never trigger `DerefMut`).
   - `ChunkCallbackFn` returns `dirty_mask: u64` once per chunk across unified **Slot 2 `for_each_chunk`** (`FOR_EACH_PAR` or `FOR_EACH_SEQ`; bit `63` `CHUNK_STOP` signals `.any()` early exit without losing dirty bits `0..=62`!). Because Bevy `0.20.1` sets `HAS_SUMMARY_TICK = false` by default and forbids summary ticks on `SparseSet` components, `kalpa_runtime` enables `summary_tick = true` on dense Kratu components (`#[component(summary_tick)]` in Rust transpile, omitted on `@sparse`) and bumps `Column::get_summary_tick()` **only when `Some(atomic_tick)`**. On single-entity `.entity(target)` chains (Slot 5 `entity_get`), `kratu-jit` fetches `is_mut = 0` for reads/guards and calls `entity_get(..., is_mut = 1)` lazily inside actual write branches so selective `Changed<T>` holds identically there too!

### 5.5 Static `FilteredAccessSet`, Safe Auto-`@par` & Automatic `ParamSet`

* **Static Conflict & Nested `.entity(id)` Checking (`E0201`):** Within a single `query(...)` — or between an enclosing query's `&mut` writes and a nested read-only `query(...).entity(id)`'s `&` reads — any overlap is statically rejected (`E0201`) unless outer and inner queries prove static archetype disjointness via complementary `.with<X>()` and `.without<X>()` filters (outer has `With<X>` / required `&X` and inner has `Without<X>`, or vice versa), preventing concurrent `@par` data races in JIT and borrow conflicts in Rust. Across sequential queries in one system, two queries are statically disjoint if one has `.with<X>()` and the other has `.without<X>()` (`.changed<X>()` / `.added<X>()` do NOT prove archetype disjointness).
* **Automatic `ParamSet`:** Overlapping *sequential* queries inside the same `sys` run sequentially via `for_each_chunk(..., FOR_EACH_SEQ, ...)` in JIT and automatically pack into `mut pset: ParamSet<(Query<...>, Query<...>)>` in `kratu::transpile_rust`.
* **Safe Auto-`@par` vs. Deterministic Command Chains:**
  - **Auto-`@par`** activates automatically ONLY on single-query `.update(...)` (whose body emits zero ECS entity commands or messages; dev-only `.probe(...)` and `debug::gizmo_*` remain 100% parallel-safe since they write to worker-local `CmdBuf` in JIT dev mode and strip completely in Rust transpile), `.count()`, and `.any(...)` chains without mutable resource writes — lowering cleanly to Slot 2 `for_each_chunk(..., FOR_EACH_PAR, ...)` in JIT and `q.par_iter_mut()` / `q.par_iter()` in Rust.
  - Chains that emit ECS commands or messages (`.for_each`, `.send`, `.trigger`, `.despawn`, `.spawn`, `.reduce`, or `.update` blocks calling `insert`/`remove`/`despawn`/`add_relation`/`remove_relation`/`send`/`trigger`) execute **sequentially by default** (`FOR_EACH_SEQ`) for deterministic entity/message order and direct `&mut Commands` / `&mut MessageWriter<M>` borrow-checking. If `@par` is explicitly attached to an entity-command-emitting system (without `send`/`.send`), Rust transpile lowers commands via `ParallelCommands` (`par_commands.command_scope(...)`), while `@par` + `send`/`.send` is rejected with `E0202`.

### 5.6 Decoupled Systems (`sys`), `schedule` Blocks (`set`/`chain`), External Ordering & `OncePre`/`OncePost`

Systems (`sys`) and schedules (`schedule`) are **completely decoupled** — just like Bevy `fn` systems and `app.add_systems(...)`:
- A `sys` declares **only** its name, explicit `&Res`/`&mut Res` parameters, and body (making it reusable across schedules, chains, or downstream importing modules!).
- A `schedule` block wires local `sys`s, `fsm` transition passes, imported module systems (`use`), and host-provided `extern sys` / `extern set` into Bevy's standard schedules (`Startup`, `PreUpdate`, `Update`, `FixedUpdate`, `PostUpdate`, `Last`, `OnEnter(S::V)`, or `OnExit(S::V)`):

```kratu
extern sys host::physics_step;
extern set host::PhysicsSet;

// Systems are pure, reusable declarations:
sys orbit_cubes(time: &FrameTime, cfg: &SandboxConfig) { ... }
sys clamp_bounds { ... }
sys verify_scene { ... }
sys pre_reset { ... }

// Schedule blocks own all DAG ordering, chaining, state gating, and one-shot anchors:
schedule FixedUpdate when in_state(GameMode::Playing) {
    chain Motion after(host::PhysicsSet) {
        host::physics_step,   // seamlessly chain with external systems!
        orbit_cubes,
        clamp_bounds,
    }
    once verify_scene,        // Permanent `OncePost` anchor (default; zero schedule rebuild!)
    once(pre) pre_reset,      // Permanent `OncePre` anchor (runs before KalpaDynamicSet!)
}
```

* **`set` vs. `chain` & Composable `when` Guards:**
  - `set Name [before/after/when] { a, b }` groups entries into a Bevy `SystemSet` running in parallel whenever `FilteredAccessSet` permits.
  - `chain Name [before/after/when] { a, b, c }` runs entries in strict sequential order (`(a, b, c).chain().in_set(Name)` in Rust; `after_set` links in `SystemDesc`).
  - `when ExprNoStruct` on `schedule`, `set`, `chain`, or system entry recursively accepts `in_state(State::Variant)`, `!`, `&&`, `||`, and `()` (other expressions emit `E0102`; unknown states/variants emit `E0101`). Nested `schedule`/`set`/`chain` `when` conditions compose with `&&`, while `once` entries ignore inherited `when` (placing `when` directly on `once` emits `E0208`). A single positive `in_state(S::V)` on a non-`OnEnter`/`OnExit` schedule uses the host `SystemDesc` fast-path (`when_state`); compound expressions and `OnEnter`/`OnExit` `when` guards emit a `when_guard_*` JIT wrapper over Slot 4 `DynamicStates` (zero ABI churn) and lower in `transpile_rust` to `.run_if(...)` using `not(...)`, `.and_then(...)`, and `.or_else(...)`.
* **Fast-Path In-Place Hot-Swap:** At `ModLifecycleFlush` (after `Last`), if a reloaded `.kratu` file preserves its scheduled system names, schedule topology, and `FilteredAccessSet`s, `kalpa_runtime` swaps `SystemEntryFn` pointers **in-place** with **zero Bevy `Schedule` rebuild** (`<15 ms` live edit!).
* **Dual Permanent `OncePre` / `OncePost` Anchors (`once` / `once(pre)`):**
  - Scheduling ANY `sys` with `once name` (or `once(post) name`) enqueues it on `OncePhase::Post` (`SYS_FLAG_ONCE_POST`); `once(pre) name` enqueues it on `OncePhase::Pre` (`SYS_FLAG_ONCE_PRE`).
  - Zero schedule rebuilds — executes once and auto-evicts at `ModLifecycleFlush`. You can test any system once or promote a diagnostic `sys` to persistent execution by simply adding/removing `once` inside the `schedule` block! Placing `once` inside a `chain` or with arbitrary mid-schedule `before`/`after` targets emits `E0208`.
* **Default `fsm` Placement:** An `fsm` explicitly named in a `schedule` block (e.g., `AiState` inside `chain CombatTick`) runs at that exact position; if omitted from all `schedule` blocks, it defaults to `FixedUpdate`.
* **Unscheduled Systems:** A `sys` never referenced in any `schedule` block emits a gentle `W0102` warning (unless imported and scheduled by another `.kratu` module via `use`).

---

## 6. Control Flow, Observability & The 4 Zero-Magic ECS Passes

### 6.1 Control Flow & Pure Helper Functions (`fn`)

* **Supported Statements & Expressions:**
  - `let x = expr;`, `let mut x: T = expr;`, `let (a, b) = pair_expr;` (irrefutable tuple destructuring)
  - `let <Pat> = <Expr> else <Block>;` (refutable `let` requires `else` with a diverging body — `return`/`break`/`continue`, `E0102`; omitting `else` on a refutable pattern emits `E0102`)
  - `insert(entity_expr, { CompA { ... }, TagB });`, `remove<CompA, TagB>(entity_expr);`, `despawn(entity_expr);`
  - `if cond { ... } else if cond2 { ... } else { ... }`
  - `if let Some(v) = opt_expr { ... } else { ... }` (and `if opt_expr.is_some()` / `&&`-chained narrowing guards)
  - `match expr { Pat => expr_or_block, _ => fallback }` (exhaustive matrix over `enum`, `Option<T>`, `bool`, tuples, or integer literals with `_` fallback, `E0112`; requires no trailing `;` when used as a statement)
  - Bounded `for i in 0..N { ... }` and `for i in 0..=N { ... }` (guarded across arbitrary nesting depth by a single per-invocation `loop_fuel: u32 = 65_536` counter)
  - `return [expr];`
  - **Struct-Literal Disambiguation (`ExprNoStruct`):** Bare struct literals (`Foo { x: 1 }`) are forbidden at the top level of `if`/`match`/`for`/`when` headers so `if flag { ... }` is never ambiguous (wrap in `(Foo { x: 1 })` if ever needed).
* **Module-Local `fn`:**
  ```kratu
  fn smooth_pulse(t: f32, freq: f32) -> f32 {
      0.5 + 0.5 * sin(t * freq)
  }
  ```
  Must be pure and non-recursive (`E0206` on cycles, `E0204` if attempting `query`/`spawn`/`insert`/`remove`/`set_state`).

### 6.2 Observability & Visual Metadata Rules

| Construct | Dev / Live JIT (`BuildProfile::Dev`) | Release / Standalone Rust Transpile |
|---|---|---|
| `@meta(k: v, ...)` | Preserved verbatim in lossless `rowan` CST for external visual editors (restricted to `MetaVal` literals/arrays) | Zero runtime bytes; stripped or emitted as doc comments |
| `.probe("tag")` | Emits stage row counter + timing into `tracing` / dev counters | **Compiled out completely (zero cost)** |
| `debug::gizmo_line(a, b, col)` / `gizmo_sphere(p, r, col)` / `gizmo_aabb(min, max, col)` | Emits 48 B `CmdOpcode::DebugGizmo` rendered via host Bevy `Gizmos` | **Compiled out completely (zero cost)** |
| `trace!`/`debug!`/`info!`/`warn!`/`error!("fmt {}", arg)` | Formats into `<= 512 B` (`#[repr(C, align(16))]`) Darwin-safe stack scratch (truncating cleanly at `512 B` — **zero `ModHeap` allocation in Kratu JIT!**) → Slot 12 → top-level Bevy `tracing` (stdout + file + `LogRingBuffer`) | Emits native `bevy::log::*!` |
| `assert!(cond, "msg")` | Logs structured `error!` (with module/system tag) **without crashing the live game** | Emits `debug_assert!` (or stripped in release) |

### 6.3 The 4 Zero-Magic ECS-Native MIR Optimization Passes (Plus Slice-4 Profiler Gates)

`crates/kratu/src/mir/` lowers fluent chains into SSA CFG MIR (`CONTRACTS.md §3.2`) and executes **4 transparent, zero-magic ECS passes** in fixed order:

1. **Pass 1 — Chunk-Loop Fusion, Loop-Invariant Hoisting & Unified Slot 2 Push:** Fuses every fluent stage (`with`/`without`/`changed`/`added`/`filter`/`probe`/`<sink>`) into a single contiguous `noalias` slice loop over `64 B ChunkView`, hoisting header resource reads (`&Res` via Slot 4) and invariant expressions outside the row loop and dispatching via Slot 2 `for_each_chunk` (`FOR_EACH_PAR` across `ComputeTaskPool` or `FOR_EACH_SEQ`, using `CHUNK_STOP` bit `63` for `.any()` early exit).
   - **Slice 2 Codegen:** Emits clean 100% zero-heap, trap-free scalar `f32` Cranelift IR + direct-linked pure host/helper leaf symbols (`sinf`/`cosf`/`quat_from_euler`, zero `libc`).
   - **Slice 4 Profiler-Verified Upgrade (`12 B vec3` Memory-Safe):** Upgrades hot vector ops to explicit Cranelift **`f32x4` SIMD** IR verified by Criterion (`≤ 1.15×` native `par_iter_mut`), restricting full 16 B `f32x4` loads/stores to 16 B-aligned `vec4`/`quat`/`mat4` and loading/storing **`12 B` `vec3` strictly as `8 B` + `4 B`** (zero page-fault overreads, zero adjacent-field clobbers). Inline minimax `sin`/`cos` IR is introduced *only* if Criterion/Instruments proves direct-linked Rust `f32::sin`/`cos` leaf calls exceed the `≤ 1.15×` budget.
2. **Pass 2 — Automatic Selective `Changed<T>` Marking + `u64` Dirty Bitmask:** Reads mutable columns untracked (`COL_FLAG_UNTRACKED`), stamps `*changed_ticks.add(i) = this_run_tick` *only* on rows passing `.filter(...)` / `if` guards that actually write (and calls `entity_get(..., is_mut = 1)` lazily on `.entity(target)`), returning dirty column bits `0..=62` from `ChunkCallbackFn` so `kalpa_runtime` updates Bevy `0.20.1` `Column::get_summary_tick()` **once per chunk** when `Some(atomic_tick)`.
3. **Pass 3 — Static `FilteredAccessSet` / `ParamSet` Inference & `?T` Hoisting:** Computes exact query + `ResourceAccessDesc` sets, enforces intra-query & nested `.entity(id)` disjointness (`E0201`), tags overlapping sequential queries for automatic Bevy `ParamSet` lowering on Rust transpile, and hoists optional `?&T` / `?&mut T` null checks outside inner row loops.
4. **Pass 4 — Loop-Level `spawn` / `insert` Batch Coalescing:** Lowers `spawn_batch(0..N, |i| ...)` and `.spawn(|c| ...)` chains into 16 B-aligned `CmdOpcode::SpawnBatch` (exact `size_of::<T>()` stride) in JIT and `commands.spawn_batch(...)` in standalone Bevy Rust, and lowers nested `spawn { ... children [...] }` and `insert(e, { ... })` into 16 B-aligned `TempSlot` `CmdOpcode::Spawn` / `CmdOpcode::Insert` records.

> **Slice-4 Profiler Re-Entry Gate for `@cold`/`@soa`:** Because primary data structures live in native Rust and Kratu components are prototypes, Passes 1–4 perform **zero hidden component splitting**. If Slice 4 Criterion / Apple Instruments profiling demonstrates that Kratu-authored prototype component layouts exceed the `1.15×` native budget due to cache-line thrashing, Pass 5 (explicit `@cold`/`@soa` MIR splitting) will be introduced based on measured profiler data.

### 6.4 Standalone Bevy `0.20.1` Rust Graduation, Shared `crates/kalpa_sync` & Zero-Cranelift Shipping Builds

* **Native Bevy Mapping:** `FrameTime` → `Res<Time>` + `Res<Time<Fixed>>`; `InputSnapshot` → `Res<ButtonInput<KeyCode>>`; `EntityName` → `Name`; `Transform`/`GlobalTransform` → `Transform`/`GlobalTransform`; `DespawnOnExit` → `DespawnOnExit`; `AppExit` → `AppExit`; `ChildOf`/`children [...]` → `ChildOf`/`children![]`; `relation` → paired `#[relationship]` + `#[relationship_target]`; `entity event` → `#[derive(EntityEvent)]` + `#[event_target]` + `On<E>`; `on add<C>`/`on remove<C>` → `On<Add<C>>`/`On<Remove<C>>`; `insert`/`remove`/`despawn` → `try_insert`/`try_remove`/`try_despawn`; `set_state` → `NextState::set_if_different`; `messages<M>()`/`.send()` → `MessageReader<M>`/`MessageWriter<M>`.
* **Shared ~200-LOC `crates/kalpa_sync` Crate (Zero String-Templated Boilerplate):** Whenever a `.kratu` module references `SurfaceParams`, `ShaderUniforms`, `SurfaceAssets`, `MeshSource`, `LightParams`, or `CameraParams`, `transpile_rust` emits `use kalpa_sync::{KalpaSyncPlugin, ...};` against the tiny `#![forbid(unsafe_code)]`, UI-free `crates/kalpa_sync` crate (depends *only* on `kalpa_abi` + `bevy = "0.20.1"`, **zero `kalpa_runtime` dependency**, single compiled source of truth!). Pure-ECS `.kratu` scripts graduate with **zero** extra crate dependencies beyond `bevy`.
* **Zero-Cranelift Shipping Binaries:** `crates/kalpa_runtime` gates `kratu` + `cranelift-jit` behind optional `feature = "kratu-jit"` (`default = []`), so shipping release games running graduated Rust plugins carry **zero** Cranelift/parser binary weight.
* **Parity Bar:** **Semantic/behavioral equivalence** (no 4-way bit-exact SHA-256 float lockstep machinery).

---

## 7. Live Verification, Zed / `kratu-lsp` Tooling, Pitfalls & Diagnostics

### 7.1 Live Verification & Parity Workflow

1. **In-App Live Authoring (`examples/sandbox`):** The host game/sandbox app ships a compact native **`bevy_feathers`** starter HUD (`Play/Pause`, `Step +1 FixedUpdate`, roughness slider, `.wesl` shader toggle) + keyboard shortcuts (`Space`/`.`/`R`/`H`/`O`) + `KalpaPlugin`. Editing `.kratu` or `.wesl` in Zed hot-reloads in `<15 ms`; typos log structured diagnostics and roll back to the last-known-good module without stopping the game.
2. **One-Shot Live Checks (`schedule ... { once ... }` + `assert!`):** Schedule any diagnostic `sys` with `once` (or `once(pre)`) and save in Zed or press `O` to inspect/clamp/assert live world invariants on `OncePre`/`OncePost` with zero schedule rebuilds and zero crashes.
3. **JIT-vs-Transpiled Parity (`examples/sandbox/tests/parity.rs`, Slice 3):** Steps identical headless Bevy worlds running `cranelift-jit` vs. `kratu::transpile_rust` output and verifies matching entity counts, states, transforms, and surface parameters.

### 7.2 Visual Graph Projection via Lossless CST (`@meta`)

Every Kratu construct projects 1-to-1 to a visual editor directly from `crates/kratu`'s lossless `rowan` CST (zero separate JSON Graph-IR format to drift!):
* `component` / `tag` → **Schema Nodes** (fields + live entity count)
* `resource` → **Global State Pills**
* `state` / `substate` → **Nested Phase Swimlanes** (`set_state` edges + docked `OnEnter`/`OnExit` systems)
* `fsm` → **Entity State-Transition Diagrams** (variants = nodes, `transition A -> B` = guarded edges)
* Fluent query chains → **Left-to-Right Pipeline Graphs** (`query` → `filter` → `probe` → `sink`)
* `sys` + `set`/`before`/`after` → **Schedule DAG**
* `@meta(pos: [x, y], group: "...", color: "...")` round-trips byte-for-byte without touching `schema_hash`.

### 7.3 Zed Editor & Thin Synchronous `kratu-lsp` (Slice 5 — Last Rung)

* **Zed** is the sole external editor for `.kratu` files (`editors/tree-sitter-kratu/` + `editors/zed/` Wasm extension).
* **`crates/kratu_lsp`** (`#![forbid(unsafe_code)]`, **zero `bevy*`, zero `tokio`, zero `salsa`**) speaks synchronous LSP over stdio (`lsp-server` + `lsp-types`), calling `kratu::parse` + `kratu::analyze` directly in **`< 1 ms`** per `didChange`/`didSave` to provide:
  1. Live diagnostics (`E0001`–`E0405`, `W0101`–`W0104`, `W0201`–`W0210`),
  2. Hover cards (`#[repr(C)]` POD sizes/offsets, `default_bytes`, `@immutable`, `prefab` signatures, fluent-chain column types, `state`/`fsm` transitions),
  3. Intellisense completions (host components/resources, `kalpa::prelude`, `prefab` spreads, fluent pipeline stages, `extern fn`s),
  4. Go-to-definition, and
  5. Document symbols.
* **Out of Scope for Run 1:** Live debugger IPC sockets, remote runtime control, and DAP breakpoint stepping (post-Slice-5 stretch goal).

### 7.4 Top Novice Syntax Pitfalls & Complete Compiler Diagnostic Catalog

**Top 7 Syntax Traps to Avoid:**
1. **Optional query syntax (`?&T` / `Option<&T>`):** Always write `opt: ?&Shield`, `opt: ?&mut Shield`, `opt: Option<&Shield>`, or `opt: Option<&mut Shield>` inside `query(...)` / `single(...)`; bare `?Shield` or `Option<Shield>` without `&` is a syntax error (`E0002`).
2. **No `while` / `loop` / Recursion:** Use fluent `query(...)...update(...)`, `spawn_batch(0..N, |i| ...)`, or bounded `for i in 0..N` (`E0205`, `E0206`).
3. **Never Chain Two Terminal Sinks:** `.update(...).despawn()` is invalid (`E0207`), and `single(...)` returns `Option<...>` directly without sinks or `.entity(...)` (`E0207`). Every `query(...)` chain ends in exactly one terminal sink.
4. **Float & Numeric Suffix Syntax:** Write `1.0` (never `1.`), and suffix numbers with either `_`-prefixed (`16_u32`, `0.5_f32`) or bare Rust suffixes (`16u32`, `0.5f32`, `0xffu32`). Note that hex digits include `a`–`f`, so `0x10_f32` is an invalid float suffix on hex (`E0001`), whereas `0x10f32` is a hex integer!
5. **No `::<>` Turbofish:** Write `.with<Cube>()`, `messages<ScoreDelta>()`, `add_relation<TargetOf>(a, b)` — never `.with::<Cube>()`.
6. **Semicolons on Statements:** `spawn { ... };`, `spawn_batch(...);`, `set_state(...);`, `tag A, B;`, and fluent chain statements all end with `;`.
7. **Declare Resources in the Header, Keep Schedules & `fn` Clean:** Declare singleton resources explicitly as `name: &Res` / `name: &mut Res` on `sys`/`on`/`fsm`, wire all schedule/chain/`once` ordering in separate `schedule { ... }` blocks, and keep helper `fn`s and `prefab`s pure with no ECS query/command access (`E0204`).

### 7.5 Rustc-Style Descriptive Diagnostics With Captured Source Snippets (Zero Extra Deps)

Because `crates/kratu` already holds `source: &str` and lossless `rowan` byte spans, `Diagnostic::render(&self, file_name: &str, source: &str) -> String` (~70 LOC of pure Rust in `crates/kratu/src/diagnostic.rs`, **zero external crates** — no `ariadne`/`miette` bloat!) renders rich Rustc-style error reports directly to `tracing::error!` on live hot-reload compile failures while rolling back cleanly to the last-known-good module (and feeds the exact same structured `Diagnostic` spans to Slice 5 `kratu-lsp`):

```text
error[E0205]: unbounded `while` loop is forbidden in Kratu
 --> assets/scripts/cube.kratu:18:5
   |
18 |     while x < 10.0 {
   |     ^^^^^ unbounded loops can freeze a live Bevy frame
   |
   = help: use a fused `query(...)` chain, `spawn_batch(0..N, |i| ...)`, or a bounded `for i in 0..N` loop

error[E0201]: conflicting resource borrow on `ArenaScore`
 --> assets/scripts/arena.kratu:52:27
   |
52 | sys tally(a: &ArenaScore, b: &mut ArenaScore) {
   |              -----------     ^^^^^^^^^^^^^^^ mutable borrow conflicts with earlier borrow
   |              |
   |              first immutable borrow declared here
   |
   = help: merge both parameters into a single `score: &mut ArenaScore` parameter
```

**Compiler Diagnostic Reference (Shared by `kratu::analyze`, `Diagnostic::render`, & `kratu-lsp`):**

| Code | Severity | Meaning | How to Fix |
|---|---|---|---|
| `E0001` | Error | Lexer invalid token / unterminated string or nested block comment | Fix literal syntax (`1.0`, valid suffix like `16u32`/`16_u32`/`0.5f32`, close `/* ... */`). |
| `E0002` | Error | Parser syntax error (missing `;`, bare `?T` / `Option<T>` without `&`, malformed sparse array `[..]`/`idx: val`, `..Prefab()` outside spawn, empty `single()`, `@immutable`/`@fuel` invalid placement or args, unknown `fsm` hook, `ExprNoStruct` violation) | Check `;`, use `?&T`/`Option<&T>`, place `, ..` last in sparse arrays, validate attributes, and keep `..Prefab()` inside spawn bodies. |
| `E0101` | Error | Unknown type, component, resource, state/variant (`in_state`), event, message, or `extern fn` (or disabled feature-gated host symbol in `HostSchema::disabled_catalog`) | Declare the item, add `use kalpa::prelude;` / `extern ...;` / `use ...;`, or enable the hinted Cargo feature on the host. |
| `E0102` | Error | Type mismatch (assignment, binary/unary op, int overflow or unsigned unary `-`, sparse-array unknown `[T; N]` / negative / OOB / duplicate index, destructured closure `\|()\|`/arity/duplicate binding, `let ... else` non-diverging `else` or refutable `let` without `else`, invalid `when` sub-expression, `fsm` hook arity mismatch, missing/mismatched variant payload fields) | Align types, add `as TargetType`, supply `[T; N]` type/valid indices, match query arity, destructure payload variants `{ ... }`, and keep `when` over `in_state`/`!`/`&&`/`\|\|`/`()`. |
| `E0103` | Error | Non-POD or banned wire type in stored schema (`String`, `Vec`, `usize`, `&T`, `char`, `()`, `OpaqueResource`, or tuple `(T0, T1)` in `component`/`resource`/`struct`/`event`/`message`/`prefab` params, or copying/accessing fields on `extern opaque resource`) | Use `InlineStr<N>`, `[T; N]`, `u32`/`u64`, `u8`, POD fields on `prefab`s, borrow `OpaqueResource` only via `&R`/`&mut R` headers + `&r`/`&mut r` `extern fn` args, or move heap state to a helper DLL. |
| `E0104` | Error | `InlineStr<N>` with `N % 4 != 0`, `[T; N]` or tagged enum exceeding `MAX_POD_BYTES` / `MAX_ARRAY_LEN` (`65_536`), cyclic layout, or compiler padding gap under `@no_pad` | Make `N` a multiple of 4, keep sizes/arrays within limits, break cycles, or reorder fields largest-alignment-first / drop `@no_pad`. |
| `E0105` | Error | Invalid `enum` / `fsm` discriminant (`> 255` or duplicate), `state` variant with fields, or `> 256` variants | Keep `enum` / `fsm` variants within `0..=255` (`0..=254` in `Option<E>`); use `enum` or `fsm` (not `state`) for POD payload variants. |
| `E0106` | Error | Unknown field in struct/component literal, invalid swizzle lane, or un-narrowed field access on `Option<&T>` / `?&T` | Check `HostSchema` / component fields and narrow optional bindings with `if let Some(...)` or `.is_some()`. |
| `E0107` | Error | Invalid `substate` parent (`of S::V` not a declared `state` variant) | Reference an existing `State::Variant` in `substate ... of ...`. |
| `E0108` | Error | Invalid `fsm` transition (`A -> B` references undeclared variant) | Declare both source and destination variants in the `fsm` block. |
| `E0109` | Error | Multiple `@default` variants in one `state`/`substate`/`fsm` | Keep at most one `@default` attribute per state declaration. |
| `E0111` | Error | Invalid string/UTF-8 literal, string exceeding `InlineStr<N>` capacity, non-const literal, or array length mismatch | Shorten string, increase `N` (multiple of 4), or match `[T; N]` element count. |
| `E0112` | Error | Non-exhaustive `match` expression | Cover all `enum` / `Option<T>` / `bool` / tuple variants or add a `_ => ...` arm. |
| `E0201` | Error | Conflicting borrow (`query(...)`, nested `.entity(id)` vs. enclosing `&mut`, header `&R` + `&mut R`, un-narrowed `?&mut T` write, `single(...)` nested in `query`/`fsm`, `spawn_batch` with `prefab` having transitive `children`, or sending & reading same `message M` in one `sys`) | Split sequential chains/systems, hoist `single(...)` before outer queries, avoid `children` in `spawn_batch`, or narrow `?&mut T` before writing. |
| `E0202` | Error | `@par` requested on system that mutates `&mut Res` inside parallel chain or emits `send`/`.send` | Remove `@par`, move `&mut Res` / `send` outside the parallel chain, or run sequentially. |
| `E0203` | Error | ABI column cap exceeded (`> 63` columns in `ChunkView`, bit `63` reserved for `CHUNK_STOP`) | Split query or group cold fields into a separate component. |
| `E0204` | Error | `query`/`single`/`messages`/`spawn`/`insert`/`remove`/`despawn`/`set_state`/`trigger`/`send`/`in_state` used inside pure helper `fn` or `prefab` | Move ECS access directly into the enclosing `sys`/`on`/`fsm`. |
| `E0205` | Error | Forbidden unbounded loop (`while` or `loop`) or constant `for` trip count exceeding `65_536` / `@fuel(N)` | Replace `while`/`loop` with fluent `query(...)` chain, `spawn_batch(0..N, ...)`, or bounded `for`, or raise `@fuel(N)` on the enclosing `sys`/`on`/`fsm`. |
| `E0206` | Error | Recursive call cycle detected in `fn` call graph or cyclic `prefab` spread expansion | Refactor into non-recursive bounded `for i in 0..N`, acyclic `prefab`s, or host `extern fn`. |
| `E0207` | Error | Chained multiple terminal sinks, missing terminal sink on `query(...)`/`messages<M>()`, or chaining a sink / `.entity(...)` onto `single(...)` | Terminate `query(...)` with one sink; chain only filters/taps onto `single(...)`. |
| `E0208` | Error | `once` entry placed inside `chain` or given `before`/`after`/`when` modifiers | Place `once name` (default `OncePost`) or `once(pre) name` (`OncePre`) directly inside `schedule Sched { ... }`. |
| `E0301` | Error | Unresolved variable, resource parameter, closure field, or module import (`use`) | Declare the resource param in the header or check binding name (`c.tf.translation`). |
| `E0302` | Error | Assignment/mutable borrow on immutable binding (`let x`, `&T`, `&Res`, `@immutable` component, `single(&mut T)`, `ChildOf`/Kratu `relation`, or `readonly` host component/resource like `GlobalTransform`/`FrameTime`) | Use `let mut x`, `&mut T` (on mutable components in `query`), `&mut Res`, `insert` for `@immutable`, `add_relation`/`remove_relation`, and keep `GlobalTransform`/`FrameTime` read-only. |
| `E0303` | Error | Duplicate declaration name in module, colliding explicit `extern`, duplicate `module` header, duplicate direct component in `prefab`, or duplicate `on_enter`/`tick`/`on_exit` hook in `fsm` variant | Rename duplicate symbol, remove redundant declaration, or merge duplicate `fsm` hooks / `prefab` components. |
| `E0401` | Error | `extern` signature/schema mismatch against host `HostSchema` | Match host field types/names or `extern fn` parameter/return types. |
| `E0402` | Error | Invalid `debug::gizmo_*` or log macro format argument count / non-POD argument | Match `{}` placeholders to scalar/`vec`/`Entity`/`InlineStr` arguments. |
| `E0403` | Error | Event / observer target mismatch (1-arg `trigger` on `entity event`, or 2-arg `trigger` on global `event`) | Use `entity event` with 2-arg `trigger(target, Ev)` + `on Ev(ev, target: Entity)`, and `event` with 1-arg `trigger(Ev)` + `on Ev(ev)`. |
| `E0405` | Error | MIR verification failure (internal invariant violation) | Simplify control flow and file a minimal repro against `crates/kratu`. |
| `W0101` | Warning | `script_length`: script exceeds `300` lines | Split into focused modules via `use` or graduate hot logic to native Rust / helper DLL. |
| `W0102` | Warning | `unused_declaration`: unused local variable, `const`, `tag`, `component`, `resource`, `struct`, `enum`, or `fn` | Prefix intentionally unused bindings with `_` or remove dead declarations (unused `prefab`s are exempt). |
| `W0103` | Warning | `large_inline_array`: `spawn { ... }` inside bounded `for i in 0..N` loop | Prefer `spawn_batch(0..N, |i| ...)` for single-archetype bulk placement. |
| `W0104` | Warning | `large_component`: dense `component` exceeds `64 B` (1 cache line) | Consider separating cold metadata/paths into a companion component linked via `require(...)` or marking `@sparse`. |
| `W0105` | Warning | `dense_churn`: `insert` or `remove` targets a dense component lacking `@sparse` | Annotate frequently inserted/removed components with `@sparse` to avoid archetype migrations. |
| `W0201` | Warning | `naming_convention`: types should be PascalCase, `sys`/`fn` snake_case, `const` SCREAMING_SNAKE_CASE | Rename declaration to match Kratu naming conventions. |
| `W0202` | Warning | `empty_system`: `sys` or `on` observer body contains no statements | Implement the body or remove the empty declaration. |
| `W0203` | Warning | `unscheduled_system`: `sys` declared in module is not wired in any `schedule { ... }` block | Wire the system into a `schedule` block (unless exported for downstream `use`). |
| `W0204` | Warning | `redundant_par`: `@par` attribute on a `sys` that has no parallel query | Remove `@par` or make the query eligible for parallel execution. |
| `W0205` | Warning | `unused_extern`: `extern` component, resource, message, event, or `fn` is never referenced | Remove unused `extern` item (or rely on `use kalpa::prelude;`). |
| `W0206` | Warning | `boolean_comparison`: comparing an expression directly to `true` or `false` | Use `cond` or `!cond` directly instead of `cond == true` / `cond == false`. |
| `W0207` | Warning | `self_comparison`: comparing an identical expression to itself | Fix the copy-paste operand or remove the tautological check. |
| `W0208` | Warning | `missing_module_header`: script omits a `module foo::bar;` header | Add `module ...;` at the top of the file. |
| `W0209` | Warning | `unnecessary_mut`: `let mut` local variable is never mutated | Drop `mut` from `let mut`. |
| `W0210` | Warning | `dead_code_after_return`: unreachable statement after `return`, `break`, or `continue` | Remove unreachable statements after control-flow transfer. |

---

## 8. Complete Formal EBNF Grammar (1-to-1 `logos` + `rowan` + `tree-sitter-kratu`)

Exact, unambiguous grammar shared between `crates/kratu/src/syntax/` and Slice 5 `editors/tree-sitter-kratu/grammar.js`:
* `IdentOrCtx` = `Ident | ContextualKw`
* `ExprNoStruct` = `Expr` parsed with `allow_struct_lit = false` (prevents `if flag { ... }` from parsing `flag { ... }` as a struct literal).

```ebnf
SourceFile      ::= Attr* 'module' Path ';' ItemDecl*

(* --- Attributes, Paths & Types --- *)
Attr            ::= '@' IdentOrCtx ( '(' (MetaKv (',' MetaKv)* ','? | Expr (',' Expr)* ','?)? ')' )?
MetaKv          ::= IdentOrCtx ':' MetaVal
MetaVal         ::= '-'? IntLit | '-'? FloatLit | StringLit | 'true' | 'false'
                  | '[' (MetaVal (',' MetaVal)* ','?)? ']'
Path            ::= IdentOrCtx ('::' IdentOrCtx)*

Type            ::= ArrayType | OptionType | InlineStrType | TupleType | '(' ')' | Path
ArrayType       ::= '[' Type ';' (IntLit | Path) ']'
OptionType      ::= 'Option' '<' Type '>'
InlineStrType   ::= 'InlineStr' '<' IntLit '>'
TupleType       ::= '(' Type (',' Type)* ','? ')'

(* --- Top-Level Items --- *)
ItemDecl        ::= Attr* (
                      UseDecl | ExternDecl | ConstDecl | StructDecl | EnumDecl
                    | TagDecl | RelDecl | CompDecl | ResDecl | EventDecl | MsgDecl
                    | StateDecl | SubStateDecl | FsmDecl | PrefabDecl | SchedDecl
                    | SysDecl | ObsDecl | FnDecl
                    )

UseDecl         ::= 'use' Path ';'
ExternDecl      ::= 'extern' ( 'component' | 'opaque'? 'resource' | 'entity'? 'event' | 'message' | 'sys' | 'set' )
                    Path (',' Path)* ','? ';'
                  | 'extern' 'fn' Path ExternParamList ('->' Type)? ';'
ExternParamList ::= '(' (ExternParam (',' ExternParam)* ','?)? ')'
ExternParam     ::= IdentOrCtx ':' ('&' 'mut'? Path | Type)
ConstDecl       ::= 'const' IdentOrCtx ':' Type '=' Expr ';'
StructDecl      ::= 'struct' IdentOrCtx FieldBlock
EnumDecl        ::= 'enum' IdentOrCtx '{' (EnumVariant (',' EnumVariant)* ','?)? '}'
EnumVariant     ::= Attr* IdentOrCtx ('=' IntLit | FieldBlock)?
TagDecl         ::= 'tag' IdentOrCtx (',' IdentOrCtx)* ','? ';'
RelDecl         ::= 'relation' IdentOrCtx ';'
CompDecl        ::= 'component' IdentOrCtx RequireClause? FieldBlock
RequireClause   ::= 'require' '(' Path (',' Path)* ','? ')'
ResDecl         ::= 'resource' IdentOrCtx FieldBlock
EventDecl       ::= 'entity'? 'event' IdentOrCtx (';' | FieldBlock)
MsgDecl         ::= 'message' IdentOrCtx (';' | FieldBlock)

FieldBlock      ::= '{' (FieldDecl (',' FieldDecl)* ','?)? '}'
FieldDecl       ::= Attr* IdentOrCtx ':' Type ('=' Expr)?

StateDecl       ::= 'state' IdentOrCtx '{' (StateVariant (',' StateVariant)* ','?)? '}'
SubStateDecl    ::= 'substate' IdentOrCtx 'of' Path '{' (StateVariant (',' StateVariant)* ','?)? '}'
StateVariant    ::= Attr* IdentOrCtx

FsmDecl         ::= 'fsm' IdentOrCtx SysParamList? 'for' 'entity' RequireClause? QuerySrc?
                    '{' FsmStateVariant* FsmTransition* '}'
FsmStateVariant ::= Attr* IdentOrCtx FieldBlock? ( '{' (FsmHook ','?)* '}' ','? | ',' )?
FsmHook         ::= ('on_enter' | 'tick' | 'on_exit') (Closure | Block)
FsmTransition   ::= 'transition' IdentOrCtx '->' IdentOrCtx
                    'when' ( '||' | '|' ClosureParam (',' ClosureParam)* ','? '|' )? ExprNoStruct
                    ('do' Closure)? ';'

PrefabDecl      ::= 'prefab' IdentOrCtx ParamList SpawnBody

SchedDecl       ::= 'schedule' SchedRef SchedMod* '{' SchedNode* '}'
SchedRef        ::= IdentOrCtx ( '(' Path ')' )?
SchedMod        ::= ('before' | 'after') '(' Path ')'
                  | 'when' ExprNoStruct
SchedNode       ::= ('set' | 'chain') IdentOrCtx SchedMod* '{' SchedNode* '}' ','?
                  | 'once' ( '(' ('pre' | 'post') ')' )? Path SchedMod* ','?
                  | Path SchedMod* ','?

SysDecl         ::= 'sys' IdentOrCtx SysParamList? Block
SysParamList    ::= '(' (SysParam (',' SysParam)* ','?)? ')'
SysParam        ::= IdentOrCtx ':' '&' 'mut'? Path
ObsDecl         ::= 'on' ( ('add' | 'remove') '<' Path '>' '(' IdentOrCtx ':' 'Entity' (',' SysParam)* ','? ')'
                         | Path '(' IdentOrCtx (':' Path)? (',' IdentOrCtx ':' 'Entity')? (',' SysParam)* ','? ')' ) Block
FnDecl          ::= 'fn' IdentOrCtx ParamList ('->' Type)? Block
ParamList       ::= '(' (Param (',' Param)* ','?)? ')'
Param           ::= IdentOrCtx ':' Type

(* --- Blocks, Statements & Declarative Spawning --- *)
Block           ::= '{' Stmt* Expr? '}'
Stmt            ::= LetStmt | SpawnStmt | SpawnBatchStmt | InsertStmt | RemoveStmt
                  | DespawnStmt | SetStateStmt | RelStmt
                  | TriggerStmt | SendStmt | StopPropStmt | IfStmt | MatchStmt | ForStmt
                  | BreakStmt | ContinueStmt | ReturnStmt | LogStmt | AssertStmt
                  | AssignOrExprStmt

LetStmt         ::= 'let' ( 'mut'? IdentOrCtx | Pattern ) (':' Type)? '=' Expr ('else' Block)? ';'
SpawnStmt       ::= 'spawn' SpawnBody ';'
SpawnBody       ::= '{' ( (CompInitEntry | PrefabSpread) (',' (CompInitEntry | PrefabSpread))* ','? )? ChildrenBlock? '}'
PrefabSpread    ::= '..' Path '(' ArgList ')'
CompInitEntry   ::= 'observe' '(' Path ')'
                  | Path '{' FieldInitList '}'
                  | Path '(' ArgList ')'
                  | Path
ChildrenBlock   ::= 'children' '[' ('spawn' SpawnBody (',' 'spawn' SpawnBody)* ','?)? ']' ','?
SpawnBatchStmt  ::= 'spawn_batch' '(' Expr ('..' | '..=') Expr ',' ('||' | '|' IdentOrCtx '|') SpawnBody ')' ';'
InsertStmt      ::= 'insert' '(' Expr ',' '{' CompInitEntry (',' CompInitEntry)* ','? '}' ')' ';'
RemoveStmt      ::= 'remove' '<' Path (',' Path)* ','? '>' '(' Expr ')' ';'
DespawnStmt     ::= 'despawn' '(' Expr ')' ';'
SetStateStmt    ::= 'set_state' '(' Path ')' ';'
RelStmt         ::= ('add_relation' | 'remove_relation') '<' Path '>' '(' Expr ',' Expr ')' ';'
TriggerStmt     ::= 'trigger' '(' Expr (',' Expr)? ')' ';'
SendStmt        ::= 'send' '(' Expr ')' ';'
StopPropStmt    ::= 'stop_propagation' '(' ')' ';'

IfStmt          ::= IfExpr
MatchStmt       ::= MatchExpr
ForStmt         ::= 'for' IdentOrCtx 'in' ExprNoStruct ('..' | '..=') ExprNoStruct Block
BreakStmt       ::= 'break' ';'
ContinueStmt    ::= 'continue' ';'
ReturnStmt      ::= 'return' Expr? ';'
LogStmt         ::= ('trace!' | 'debug!' | 'info!' | 'warn!' | 'error!') '(' StringLit (',' Expr)* ','? ')' ';'
AssertStmt      ::= 'assert!' '(' Expr ',' StringLit ')' ';'
AssignOrExprStmt ::= Expr (AssignOp Expr)? ';'
AssignOp        ::= '=' | '+=' | '-=' | '*=' | '/=' | '%=' | '&=' | '|=' | '^=' | '<<=' | '>>='

(* --- Fluent Query & Message Chains --- *)
ChainExpr       ::= (QuerySrc | MsgSrc) ('.' ChainOp)+
                  | SingleSrc ('.' ChainOp)*
QuerySrc        ::= 'query' '(' QueryTerm (',' QueryTerm)* ','? ')'
SingleSrc       ::= 'single' '(' QueryTerm (',' QueryTerm)* ','? ')'
QueryTerm       ::= IdentOrCtx ':' ('Entity' | 'Option' '<' '&' 'mut'? Path '>' | '?'? '&' 'mut'? Path)
MsgSrc          ::= 'messages' '<' Path '>' '(' ')'
ChainOp         ::= ('with' | 'without' | 'changed' | 'added') '<' Path '>' '(' ')'
                  | 'related_from' '<' Path '>' '(' Expr ')'
                  | ('entity' | 'children_of' | 'named' | 'probe') '(' Expr ')'
                  | ('filter' | 'update' | 'for_each' | 'trigger' | 'send' | 'any') '(' Closure ')'
                  | 'spawn' '(' ('||' | '|' ClosureParam (',' ClosureParam)* ','? '|') SpawnBody ')'
                  | 'reduce' '(' Expr ',' Closure ')'
                  | ('despawn' | 'count') '(' ')'
Closure         ::= ('||' | '|' (ClosureParam (',' ClosureParam)* ','?)? '|') (Block | Expr)
ClosureParam    ::= IdentOrCtx | '(' (IdentOrCtx (',' IdentOrCtx)* ','?)? ')'

(* --- Expressions & Patterns (Pratt Precedence in §3.1 — NO '..' or unary '&' in Expr!) --- *)
PrimaryExpr     ::= ('-' | '!' | '~') Expr(bp=24)
                  | IntLit | FloatLit | StringLit | 'true' | 'false'
                  | '(' ')' | '(' Expr ')' | TupleExpr
                  | ArrayExpr
                  | IfExpr | MatchExpr | Block
                  | ChainExpr
                  | 'in_state' '(' Path ')'
                  | 'Some' '(' Expr ')' | 'None'
                  | Path
TupleExpr       ::= '(' Expr ',' (Expr (',' Expr)* ','?)? ')'
ArrayExpr       ::= '[' ( '..' ','?
                        | Expr ';' Expr
                        | ArrayIndexInit (',' ArrayIndexInit)* ',' '..' ','?
                        | (Expr (',' Expr)* ','?)? ) ']'
ArrayIndexInit  ::= Expr ':' Expr
IfExpr          ::= 'if' ('let' Pattern '=' ExprNoStruct | ExprNoStruct) Block ('else' (IfExpr | Block))?
MatchExpr       ::= 'match' ExprNoStruct '{' (MatchArm (',' MatchArm)* ','?)? '}'
MatchArm        ::= Pattern '=>' (Block | Expr)
Pattern         ::= '_' | '-'? IntLit | 'true' | 'false' | 'None'
                  | 'Some' '(' Pattern ')' | TuplePat | Path ('{' FieldPatList '}')?
TuplePat        ::= '(' (Pattern (',' Pattern)* ','?)? ')'
FieldPatList    ::= (FieldPat (',' FieldPat)* (',' '..')? | '..') ','?
FieldPat        ::= IdentOrCtx (':' Pattern)?

PostfixOp       ::= '.' (IdentOrCtx | HardKw) ('(' ArgList ')')?
                  | '(' ArgList ')'
                  | '[' Expr ']'
                  | '{' FieldInitList '}'                (* ONLY when allow_struct_lit == true *)
                  | 'as' Type
FieldInitList   ::= (FieldInit (',' FieldInit)* ','?)?
FieldInit       ::= IdentOrCtx (':' Expr)?
ArgList         ::= (ArgItem (',' ArgItem)* ','?)?
ArgItem         ::= '&' 'mut'? Expr | Expr
```

---

## 9. Progressive Complete Blueprints (All Strictly `< 150` Lines)

Every line of all three blueprints conforms 1-to-1 to the formal EBNF in `§8` and the frozen 13-slot ABI in `CONTRACTS.md`.

### Blueprint 1 (Novice): Live 3D Sandbox Cube (`examples/sandbox/assets/scripts/cube.kratu`)

Demonstrates `extern` host types/functions, `const`, `tag`, `component` + `require`, `resource`, declarative `spawn` with nested `children [...]` (`TempSlot`), `spawn_batch`, hot `48 B SurfaceParams` + cold `SurfaceAssets` (`.wesl`), `.probe()`, `debug::gizmo_sphere`, decoupled `schedule` wiring, and non-crashing `once` + `assert!`.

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

@meta(pos: [40, 120])
sys setup_scene {
    spawn {
        EntityName("hero_cube"),
        Cube,
        CubeMotion {},
        Transform { translation: vec3(0.0, 1.35, 0.0) },
        MeshSource { kind: 1, dims: vec4(0.5, 0.5, 0.5, 0.0) },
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
        MeshSource { kind: 1, dims: vec4(0.25, 0.5, 0.25, 0.0) },
        SurfaceParams { base_color: vec4(0.25, 0.3, 0.4, 1.0), roughness: 0.6 },
    });
}

@meta(pos: [320, 120], group: "motion")
@par
sys orbit_cubes(time: &FrameTime, cfg: &SandboxConfig) {
    let t = time.elapsed as f32;
    let dt = time.fixed_dt;
    let speed = cfg.orbit_speed;
    let amp = cfg.pulse_amp;

    // Hot loop touches ONLY 48B SurfaceParams + 48B Transform + 16B CubeMotion (zero 792B SurfaceAssets!)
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

sys verify_scene {
    let clamped = query(e: Entity, tf: &mut Transform)
        .with<Cube>()
        .filter(|c| c.tf.translation.y < 0.0)
        .update(|c| {
            warn!("Clamping cube {} above floor (y={})", c.e, c.tf.translation.y);
            c.tf.translation.y = 1.35;
        });

    assert!(clamped == 0, "Detected cubes below floor plane!");
    info!("verify_scene passed cleanly");
}

// Decoupled schedule wiring (`once` runs on permanent `OncePost` with zero schedule rebuild!)
schedule Startup {
    setup_scene,
}

schedule FixedUpdate {
    set Motion { orbit_cubes }
    once verify_scene,
}
```

### Blueprint 2 (Intermediate): State-Driven Combat Arena (`state`/`substate`, `fsm`, `entity event`/`on`, `on add`/`on remove`, `insert`/`remove`, `message`/`messages<M>()`, `relation`, `?&mut T`, `.for_each`)

Demonstrates all 9 Bevy/ECS primitives working together cleanly in a single-pass, zero-warning `< 150`-line script:

```kratu
@meta(title: "Combat Arena", color: "#f97316")
module demo::arena;

extern resource FrameTime, InputSnapshot;
extern component Transform, EntityName, DespawnOnExit;

state MatchState { @default Ready, Active }
substate WavePhase of MatchState::Active { @default Fighting }

tag Raider, Defeated;
relation TargetOf;

component Health { current: f32 = 100.0, max: f32 = 100.0 }
@sparse component Shield { points: f32 = 30.0 }
component TargetPos { pos: vec3 = vec3::ZERO }
component AttackCooldown { remaining: f32 = 0.0 }
resource ArenaScore { points: i32 = 0, eliminations: u32 = 0 }

entity event Damaged { amount: f32 }
message ScoreDelta { points: i32 }

@meta(visual: "state_diagram")
fsm AiState for entity require(Transform, Health)
    query(tf: &Transform, target: &TargetPos, rel: ?&TargetOf, cd: ?&AttackCooldown)
{
    @default Idle,
    Chase,
    Attack,

    transition Idle -> Chase
        when |c| length(c.target.pos - c.tf.translation) < 12.0;

    transition Chase -> Attack
        when |c| length(c.target.pos - c.tf.translation) < 2.2
        do |c| {
            if let Some(r) = c.rel {
                trigger(r.target, Damaged { amount: 15.0 });
            }
            insert(c.entity, { AttackCooldown { remaining: 0.75 } });
        };

    transition Attack -> Idle
        when |c| if let Some(timer) = c.cd { timer.remaining <= 0.0 } else { true };
}

sys spawn_wave {
    spawn {
        EntityName("arena_boss"),
        DespawnOnExit(MatchState::Active),
        Transform { translation: vec3::ZERO },
        Health { current: 250.0, max: 250.0 },
        Shield { points: 40.0 },
    };
    spawn_batch(0..4, |i| {
        Raider,
        DespawnOnExit(MatchState::Active),
        AiState::Idle,
        TargetPos { pos: vec3::ZERO },
        Transform { translation: vec3((i as f32) * 0.5, 0.0, 1.5) },
        Health { current: 40.0, max: 40.0 },
    });
}

on add<Raider>(raider: Entity) {
    query(boss: Entity).named("arena_boss").for_each(|c| {
        add_relation<TargetOf>(raider, c.boss);
    });
}

sys begin_match(input: &InputSnapshot) {
    if input.just_pressed(Key::Enter) {
        set_state(MatchState::Active);
    }
}

sys tick_cooldowns(time: &FrameTime) {
    let dt = time.fixed_dt;
    query(cd: &mut AttackCooldown)
        .filter(|c| c.cd.remaining > 0.0)
        .update(|c| { c.cd.remaining = max(0.0, c.cd.remaining - dt); });
}

on Damaged(ev, target: Entity) {
    query(hp: &mut Health, sh: ?&mut Shield)
        .entity(target)
        .update(|c| {
            let mut dmg = ev.amount;
            if let Some(shield) = c.sh {
                if dmg > 0.0 && shield.points > 0.0 {
                    let absorbed = min(shield.points, dmg);
                    shield.points -= absorbed;
                    dmg -= absorbed;
                    if shield.points <= 0.0 {
                        remove<Shield>(target);
                    }
                }
            }
            if dmg > 0.0 {
                c.hp.current = max(0.0, c.hp.current - dmg);
                if c.hp.current <= 0.0 {
                    insert(target, { Defeated });
                }
            }
        });
}

on remove<Shield>(target: Entity) {
    info!("Shield shattered on entity {}", target);
}

sys reap_defeated(score: &mut ArenaScore) {
    let removed = query(e: Entity)
        .with<Raider>()
        .with<Defeated>()
        .for_each(|c| {
            send(ScoreDelta { points: 50 });
            despawn(c.e);
        });
    if removed > 0 {
        score.eliminations += removed as u32;
    }
}

sys tally_scores(score: &mut ArenaScore) {
    let delta = messages<ScoreDelta>().reduce(0, |acc, m| acc + m.points);
    if delta != 0 {
        score.points += delta;
        info!("Score updated: {}", score.points);
    }
}

schedule OnEnter(MatchState::Active) { spawn_wave }
schedule Update when in_state(MatchState::Ready) { begin_match }
schedule FixedUpdate when in_state(WavePhase::Fighting) {
    chain CombatTick {
        tick_cooldowns,
        AiState,
        reap_defeated,
        tally_scores,
    }
}
```

### Blueprint 3 (Advanced): Rust Helper DLL `extern fn` + External System Chaining + `128 B ShaderUniforms` + `OncePre`

Demonstrates keeping heavy procedural noise in a pure-function Rust helper DLL (`extern fn noise::fbm3`), chaining with an external host system (`extern sys host::sync_bounds`), streaming `128 B ShaderUniforms` into a live `.wesl` shader in `@par` chunks, reading `InputSnapshot`, and scheduling `once(pre)`:

```kratu
@meta(title: "Procedural Hologram Field", color: "#a855f7")
module demo::hologram_field;

extern resource FrameTime, InputSnapshot;
extern component Transform, SurfaceParams, ShaderUniforms, SurfaceAssets, MeshSource;
extern sys host::sync_bounds;

// Bound to a pure-function Rust helper DLL (direct-linked leaf symbol in JITBuilder;
// zero per-call atomics, zero stdlib bloat in Kratu!)
extern fn noise::fbm3(p: vec3, octaves: u32) -> f32;

tag HoloTile;

component TileSeed require(Transform, SurfaceParams, ShaderUniforms) {
    phase: f32 = 0.0,
}

resource FieldTuning {
    frequency: f32 = 0.35,
    height_scale: f32 = 1.25,
    frozen: bool = false,
}

sys spawn_grid {
    spawn_batch(0..64, |i| {
        HoloTile,
        TileSeed { phase: (i as f32) * 0.17 },
        Transform { translation: vec3((i % 8) as f32 * 1.1 - 3.85, 0.0, (i / 8) as f32 * 1.1 - 3.85) },
        MeshSource { kind: 1, dims: vec4(0.45, 0.15, 0.45, 0.0) },
        SurfaceParams { base_color: vec4(0.2, 0.85, 1.0, 1.0), metallic: 0.2, roughness: 0.2 },
        ShaderUniforms {},
        SurfaceAssets { frag_shader: "shaders/hologram.wesl" },
    });
}

sys toggle_freeze(input: &InputSnapshot, tuning: &mut FieldTuning) {
    if input.just_pressed(Key::F) {
        tuning.frozen = !tuning.frozen;
        info!("Hologram field frozen = {}", tuning.frozen);
    }
}

@par
sys animate_field(time: &FrameTime, tuning: &FieldTuning) {
    if tuning.frozen {
        return;
    }
    let t = time.elapsed as f32;
    let freq = tuning.frequency;
    let amp = tuning.height_scale;

    query(seed: &TileSeed, tf: &mut Transform, uni: &mut ShaderUniforms)
        .with<HoloTile>()
        .update(|c| {
            let sample_p = vec3(c.tf.translation.x * freq, t * 0.45 + c.seed.phase, c.tf.translation.z * freq);
            let h = noise::fbm3(sample_p, 4_u32);
            c.tf.translation.y = h * amp;
            // Feeds `@group(constants::MATERIAL_BIND_GROUP) @binding(100) kalpa_params[0]`
            c.uni.params[0] = vec4(t, h, c.seed.phase, amp);
        });
}

sys reset_heights {
    let n = query(tf: &mut Transform)
        .with<HoloTile>()
        .update(|c| { c.tf.translation.y = 0.0; });
    info!("Reset {} hologram tiles via OncePre", n);
}

schedule Startup { spawn_grid }
schedule Update { toggle_freeze }
schedule FixedUpdate {
    once(pre) reset_heights,
    chain FieldUpdate {
        animate_field,
        host::sync_bounds,
    }
}
```
