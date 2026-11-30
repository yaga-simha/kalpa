//! Rich hover documentation and idiomatic examples for Kratu keywords, attributes,
//! fluent query operators, built-in macros, intrinsics, custom types, and Kalpa host types.
//!
//! # Intent
//! Turn every hover tooltip in Zed into a self-contained mini-reference for learners writing
//! `.kratu` scripts—showing exact syntax, runtime/memory semantics, and a copy-ready example.
//!
//! # How It Delivers
//! Exposes focused lookup functions grouped by syntactic category:
//! - [`attr_doc`] for `@meta`, `@default`, `@sparse`, `@no_pad`, `@par`
//! - [`macro_doc`] for `trace!`, `debug!`, `info!`, `warn!`, `error!`, `assert!`
//! - [`hard_keyword_doc`] and [`contextual_keyword_doc`] for language declarations and statements
//! - [`method_doc`] for fluent query operators (`.with`, `.filter`, `.update`, `.for_each`, ...)
//! - [`host_type_extra`] for Kalpa host ECS types (`Transform`, `SurfaceParams`, `FrameTime`, ...)
//! - [`builtin_symbol_doc`] for built-in types, schedules, namespaces, math intrinsics, and scalars
//!
//! Every entry is formatted uniformly through [`fmt_card`].
//!
//! # Constraints & Order of Operations
//! - Pure static pattern matching with zero I/O or allocation beyond formatting the returned string.
//! - Multi-word `entity event` is disambiguated in [`hard_keyword_doc`] using adjacent token context.
//!
//! # Outcomes
//! Consistent Markdown hover cards with a fenced `kratu` signature block, concise behavioral
//! summary, and an idiomatic `**Example**` snippet.
//!
//! # Examples
//!
//! ```rust,ignore
//! if let Some(card) = attr_doc("sparse") {
//!     println!("{card}");
//! }
//! ```

/// Formats a documentation card with header, explanation, and a `kratu` example block.
///
/// # Intent
/// Enforces a single, uniform visual structure across every hover card emitted by `kratu-lsp`.
///
/// # Outcomes
/// Produces `{header}\n\n{summary}\n\n**Example**\n\`\`\`kratu\n{example}\n\`\`\``.
pub(crate) fn fmt_card(header: &str, summary: &str, example: &str) -> String {
    format!("{header}\n\n{summary}\n\n**Example**\n```kratu\n{example}\n```")
}

/// Returns hover documentation for `@attribute` annotations (`@meta`, `@sparse`, etc.).
///
/// # Intent
/// Explains compile-time and storage-layout attributes attached to Kratu items and fields.
///
/// # How It Delivers
/// Matches `name` (without the leading `@`) against supported attributes (`meta`, `default`,
/// `sparse`, `no_pad`, `par`, `immutable`) and formats a card via [`fmt_card`].
///
/// # Outcomes
/// Returns `Some(markdown)` for known attributes or `None` for unrecognized names.
pub(crate) fn attr_doc(name: &str) -> Option<String> {
    let (sig, summary, ex) = match name {
        "meta" => (
            "@meta(key: value, ...)",
            "Attaches lossless visual/editor metadata (such as node canvas position, title, group, or color) to a module, declaration, field, or state variant. Stored only in the lossless CST — **zero runtime bytes** and **zero effect on `schema_hash` or JIT codegen**.",
            "@meta(title: \"Hero Motion\", pos: [320, 120], color: \"#38bdf8\")\ncomponent Motion {\n    @meta(range: [0.0, 10.0])\n    speed: f32 = 2.5,\n}",
        ),
        "default" => (
            "@default",
            "Marks the initial variant of a `state`, `substate`, or `fsm` (at most one `@default` per declaration; if omitted, the first variant is used).",
            "state MatchState {\n    @default Lobby,\n    Active,\n    GameOver,\n}",
        ),
        "sparse" => (
            "@sparse",
            "Stores a `component` in a Bevy `SparseSet` (`#[component(storage = \"SparseSet\")]`) instead of dense archetype tables. Ideal for transient buffs, shields, or markers frequently added with `insert` and stripped with `remove` without moving archetypes.",
            "@sparse\ncomponent Shield {\n    hp: f32 = 25.0,\n}\n\n// Fast O(1) add/remove without archetype table migration:\n// insert(e, { Shield { hp: 50.0 } });\n// remove<Shield>(e);",
        ),
        "no_pad" => (
            "@no_pad",
            "Forbids implicit compiler-inserted `_kalpa_pad_N` alignment padding inside a `component` or `struct` (`E0104_PADDING_HAZARD`). Use this to enforce cache-tight manual field ordering (largest-alignment fields first).",
            "@no_pad\nstruct PackedVertex {\n    color: vec4,   // 16 B (align 16)\n    pos: vec3,     // 12 B (align 4)\n    uv_x: f32,     //  4 B (align 4) -> 32 B total, 0 padding bytes\n}",
        ),
        "par" => (
            "@par",
            "Asserts at compile time that a `sys` is safe to execute in parallel across Bevy's `ComputeTaskPool` (`E0202` if violated by conflicting access or sequential-only operations).",
            "@par\nsys integrate(time: &FrameTime) {\n    let dt = time.fixed_dt;\n    query(tf: &mut Transform, vel: &Velocity)\n        .update(|c| { c.tf.translation += c.vel.linear * dt; });\n}",
        ),
        "immutable" => (
            "@immutable",
            "Marks a user `component` as immutable (`#[component(immutable)]` in Bevy `0.20.1`). Forbids `&mut` / `?&mut` / `Option<&mut ...>` queries (`E0302`) while still permitting `spawn`, `insert` (overwrite), `remove`, and shared `&` reads.",
            "@immutable\ncomponent Stats {\n    power: u32 = 10,\n}\n\n// Allowed: read queries + insert/remove\n// Forbidden: query(s: &mut Stats) -> E0302",
        ),
        "fuel" => (
            "@fuel(N)",
            "Overrides the default `65_536` per-invocation JIT `loop_fuel` budget on a `sys` or `on` observer for bounded `for` loops.",
            "@fuel(4096)\nsys heavy_scan {\n    for i in 0..1024 {\n        // bounded loop using custom fuel budget\n    }\n}",
        ),
        _ => return None,
    };
    Some(fmt_card(
        &format!("```kratu\n{sig}\n```\n**Attribute** `@{name}`"),
        summary,
        ex,
    ))
}

/// Returns hover documentation for built-in `!` macro statements (`info!`, `assert!`, etc.).
///
/// # Intent
/// Documents non-panicking structured logging macros and runtime invariant checks available
/// inside Kratu systems and observers.
///
/// # Outcomes
/// Returns `Some(markdown)` for `trace`, `debug`, `info`, `warn`, `error`, and `assert`, or `None`.
pub(crate) fn macro_doc(name: &str) -> Option<String> {
    let (sig, summary, ex) = match name {
        "trace" | "debug" | "info" | "warn" | "error" => (
            format!("{name}!(\"format {{}}\", args...);"),
            format!(
                "Emits a structured `{}` log entry via Kalpa's host logger (`bevy::log::{name}!` when graduated to standalone Bevy Rust) using `{{}}` placeholders with zero heap allocation in hot paths.",
                name.to_ascii_uppercase()
            ),
            format!(
                "sys report_round(score: &ArenaScore) {{\n    {name}!(\"Round cleared with points: {{}}\", score.points);\n}}"
            ),
        ),
        "assert" => (
            "assert!(condition, \"failure message\");".into(),
            "Non-crashing live invariant check. If `condition` evaluates to `false`, logs an `ERROR` diagnostic without panicking or tearing down the live Bevy world (`debug_assert!` in graduated Rust).".into(),
            "sys verify_bounds {\n    let count = query(e: Entity).with<Hero>().count();\n    assert!(count == 1, \"expected exactly 1 Hero entity\");\n}".into(),
        ),
        _ => return None,
    };
    Some(fmt_card(
        &format!("```kratu\n{sig}\n```\n**Built-in Macro** `{name}!`"),
        &summary,
        &ex,
    ))
}

/// Returns hover documentation for Kratu hard keywords (and multi-word `entity event`).
///
/// # Intent
/// Teaches Kratu's core declaration keywords, control flow constructs, command statements, and
/// why unbounded loops (`while` / `loop`) are intentionally disallowed (`E0205`).
///
/// # Constraints & Order of Operations
/// Checks `prev` and `next` adjacent tokens first so hovering either word of `entity event`
/// yields the combined `entity event` card rather than separate `event` documentation.
pub(crate) fn hard_keyword_doc(kw: &str, prev: Option<&str>, next: Option<&str>) -> Option<String> {
    if (kw == "entity" && next == Some("event")) || (kw == "event" && prev == Some("entity")) {
        return Some(fmt_card(
            "```kratu\nentity event Name { field: Type = default, ... }\n```\n**Keyword** `entity event` — *Targeted ECS EntityEvent*",
            "Declares an immediate event targeted at a specific `Entity` (Bevy `0.20.1` `#[derive(EntityEvent)]`). Fired with `trigger(target_entity, Event { ... });` and handled immediately by `on Event(ev, target: Entity) { ... }` observers.",
            "entity event Damaged {\n    amount: f32 = 10.0,\n}\n\non Damaged(ev, target: Entity) {\n    query(hp: &mut Health).entity(target).update(|c| {\n        c.hp.current = max(0.0, c.hp.current - ev.amount);\n    });\n}",
        ));
    }
    let (sig, title, summary, ex) = match kw {
        "module" => (
            "module namespace::name;",
            "Module Declaration",
            "Every `.kratu` script begins with a `module` header naming its namespace. One `.kratu` module compiles to one hot-reloadable `KalpaModuleAsset` live and one standalone Bevy `Plugin` (`NamespaceNamePlugin`) on Rust graduation.",
            "@meta(title: \"Orbital Cube\")\nmodule sandbox::cube;",
        ),
        "use" => (
            "use other::module;",
            "Module Import",
            "Declares a dependency on another `.kratu` module in the asset DAG so shared types trigger atomic cascade reloads when modified.",
            "module game::combat;\nuse game::shared_types;",
        ),
        "extern" => (
            "extern component|resource|event|message|sys|set|fn ...;",
            "Host / FFI Declaration",
            "Binds types, systems, `SystemSet`s, or pure leaf functions provided by the host Bevy app or external Rust `.cdylib` helpers (`Transform`, `FrameTime`, `math::quat_from_euler`).",
            "extern resource FrameTime, InputSnapshot;\nextern component Transform, SurfaceParams, MeshSource;\nextern fn math::quat_from_euler(euler: vec3) -> quat;",
        ),
        "const" => (
            "const NAME: Type = expr;",
            "Compile-Time Constant",
            "Defines an immutable module-wide compile-time constant (scalar, `vec2`/`vec3`/`vec4`, `InlineStr<N>`, or POD struct) inlined directly into JIT code and emitted as `pub const` in Rust.",
            "const GRAVITY: vec3 = vec3(0.0, -9.81, 0.0);\nconst MAX_PILLARS: i32 = 12;",
        ),
        "struct" => (
            "struct Name { field: Type = default, ... }",
            "POD Value Struct",
            "Declares a `#[repr(C)]` Plain-Old-Data helper struct (zero heap pointers) that can be embedded inside components, resources, events, messages, arrays, or local variables.",
            "struct OrbitParams {\n    radius: f32 = 1.5,\n    angular_vel: f32 = 2.0,\n}\n\ncomponent Satellite {\n    orbit: OrbitParams = OrbitParams { radius: 3.0, angular_vel: 1.2 },\n}",
        ),
        "enum" => (
            "enum Name { VariantA = 0, VariantB = 1 }",
            "POD Unit Enum",
            "Declares a 1-byte `#[repr(u8)]` unit enum (discriminants `0..=254` when used inside `Option<Enum>`, since `255` encodes `None`).",
            "enum Team {\n    Neutral = 0,\n    Red = 1,\n    Blue = 2,\n}\n\ncomponent Affiliation {\n    team: Team = Team::Neutral,\n}",
        ),
        "component" => (
            "component Name [require(Dep, ...)] { field: Type = default, ... }",
            "ECS Component",
            "Declares a `#[repr(C)]` POD ECS component stored in dense Bevy archetype tables by default (or `SparseSet` with `@sparse`). Supports Bevy `require(...)` auto-inserted dependencies and selective `Changed<T>` tick tracking.",
            "component Velocity require(Transform) {\n    linear: vec3 = vec3(0.0, 0.0, 0.0),\n    damping: f32 = 0.98,\n}",
        ),
        "tag" => (
            "tag MarkerA, MarkerB;",
            "Zero-Sized Marker Component",
            "Declares one or more `0 B` marker components (`ZST` tags) used to classify entities in `spawn` bundles and filter queries via `.with<Tag>()` / `.without<Tag>()` at zero memory cost.",
            "tag Hero, Frozen, Collectible;\n\nsys setup {\n    spawn { Hero, Transform { translation: vec3(0.0, 1.0, 0.0) } };\n}",
        ),
        "resource" => (
            "resource Name { field: Type = default, ... }",
            "Global ECS Resource",
            "Declares a world-singleton POD resource (`#[derive(Resource)]`). Initialized automatically from field defaults and migrated field-by-field across live `.kratu` hot-reloads without losing runtime state.",
            "resource MatchConfig {\n    spawn_rate: f32 = 1.5,\n    round_number: u32 = 1,\n}\n\nsys advance_round(cfg: &mut MatchConfig) {\n    cfg.round_number += 1;\n}",
        ),
        "state" => (
            "state Name { @default VariantA, VariantB }",
            "World Lifecycle State",
            "Declares a global Bevy `States` enum driving transition schedules (`OnEnter(S::V)`, `OnExit(S::V)`), run conditions (`when in_state(S::V)`), transitions (`set_state(S::V)`), and automatic cleanup (`DespawnOnExit(S::V)`).",
            "state AppScreen {\n    @default Loading,\n    Playing,\n    Paused,\n}\n\nschedule OnEnter(AppScreen::Playing) { spawn_arena }\nschedule FixedUpdate when in_state(AppScreen::Playing) { step_arena }",
        ),
        "substate" => (
            "substate Name of ParentState::Variant { @default SubA, SubB }",
            "Derived World SubState",
            "Declares a Bevy `SubStates` machine that exists only while `ParentState` is in `Variant`, automatically activating its `@default` variant on entry and tearing down on exit.",
            "state MatchState { @default Ready, Active }\n\nsubstate RoundStep of MatchState::Active {\n    @default Spawning,\n    Fighting,\n    Cooldown,\n}",
        ),
        "fsm" => (
            "fsm Name(res: &Res) for entity [require(...)] [query(...)] { @default A { on_enter |...| { ... } tick |...| { ... } on_exit |...| { ... } }, B  transition A -> B when ... [do |c| ...]; }",
            "Per-Entity Finite State Machine",
            "Declarative sugar that desugars into a 1-byte `#[repr(u8)]` `Component` enum plus a single fused `sys` (schedule the `fsm` by name inside a `schedule` block!). Variants may declare optional `on_enter`, `tick`, and `on_exit` behavior hooks alongside `transition` rules.",
            "fsm GuardAi(time: &FrameTime) for entity query(hp: &mut Health) {\n    @default Patrol {\n        tick |(hp)| { hp.regen += 0.1 * time.fixed_dt; }\n    },\n    Alert {\n        on_enter |c| { warn!(\"Alert! hp={}\", c.hp.current); }\n    },\n\n    transition Patrol -> Alert when |(_, hp)| hp.current < 80.0;\n}\n\nschedule FixedUpdate { GuardAi }",
        ),
        "relation" => (
            "relation Name;",
            "Directed Entity Relationship",
            "Declares an immutable `8 B` entity-to-entity relationship component (Bevy `#[relationship]` / `#[relationship_target]`). Linked via `add_relation<Rel>(src, target);`, cleared via `remove_relation<Rel>(src, target);`, and read via `r.target`.",
            "relation TargetOf;\n\nsys lock_on(boss: Entity, drone: Entity) {\n    add_relation<TargetOf>(drone, boss);\n}\n\nsys aim_at_targets {\n    query(rel: &TargetOf, tf: &mut Transform).for_each(|c| {\n        let target_id: Entity = c.rel.target;\n    });\n}",
        ),
        "event" => (
            "event Name { field: Type = default, ... }",
            "Immediate Global Event",
            "Declares a global observer event (`#[derive(Event)]`) dispatched synchronously when `trigger(Event { ... });` commands flush, invoking matching `on Event(ev) { ... }` observers. (Use `entity event` for entity-targeted events, or `message` for frame-buffered streams.)",
            "event AlarmTriggered {\n    zone_id: u32 = 0,\n}\n\non AlarmTriggered(ev) {\n    warn!(\"Alarm in zone {}\", ev.zone_id);\n}",
        ),
        "message" => (
            "message Name { field: Type = default, ... }",
            "Buffered Frame Message Stream",
            "Declares a double-buffered Bevy `Message` stream (`MessageWriter<M>` / `MessageReader<M>`). Unlike `event` observers, messages are written cheaply in bulk via `send(...)` and batch-processed in scheduled systems via `messages<M>()`.",
            "message ScoreDelta {\n    points: i32 = 0,\n}\n\nsys tally_score(score: &mut TotalScore) {\n    messages<ScoreDelta>().for_each(|m| {\n        score.value += m.points;\n    });\n}",
        ),
        "schedule" => (
            "schedule Target [before(Set)|after(Set)] [when cond] { ... }",
            "Schedule DAG Wiring",
            "Wires reusable `sys` / `fsm` items into Bevy schedules (`Startup`, `PreUpdate`, `Update`, `FixedUpdate`, `PostUpdate`, `Last`, `OnEnter(S::V)`, `OnExit(S::V)`), supporting `chain`, `set`, `before`/`after`, `when`, and `once`.",
            "schedule FixedUpdate when in_state(MatchState::Active) {\n    chain combat_step {\n        tick_cooldowns,\n        GuardAi,\n        apply_movement,\n    },\n}",
        ),
        "sys" => (
            "sys name(res: &Res, mut_res: &mut MutRes) { ... }",
            "Reusable ECS System",
            "Declares a schedule-independent ECS system. Singleton resources are listed in the header `(r: &R)`; component queries (`query(...)`) and commands (`spawn`, `insert`, `trigger`, `send`) live directly inside the body.",
            "sys spin_gems(time: &FrameTime) {\n    let dt = time.fixed_dt;\n    query(tf: &mut Transform).with<Gem>().update(|c| {\n        c.tf.translation.y += sin(time.elapsed as f32) * dt;\n    });\n}",
        ),
        "on" => (
            "on Event(ev[, target: Entity], ...) { ... }  |  on add<C>(e: Entity) { ... }",
            "Immediate ECS Observer",
            "Registers a reactive Bevy `Observer` (`On<E>`, `On<Add<C>>`, or `On<Remove<C>>`) that runs immediately when an event is triggered or a component is added/removed.",
            "on add<Boss>(boss: Entity) {\n    info!(\"Boss spawned: {}\", boss);\n}\n\non Damaged(ev, target: Entity) {\n    if ev.amount > 50.0 {\n        remove<Shield>(target);\n    }\n}",
        ),
        "fn" => (
            "fn name(param: Type, ...) -> ReturnType { ... }",
            "Pure Helper Function",
            "Declares a pure, non-recursive module-local helper function. Cannot access ECS queries, resources, or commands (keeps `SystemParam` borrows transparent) and is banned from recursion (`E0206`).",
            "fn pulse_01(t: f32, freq: f32) -> f32 {\n    0.5 + 0.5 * sin(t * freq)\n}",
        ),
        "prefab" => (
            "prefab Name(param: Type, ...) { Comp { ... }, ..Base(...), children [ ... ] }",
            "Compile-Time Entity Prefab Template",
            "Declares a reusable, compile-time-expanded entity bundle template with POD parameters, nested `..Other(...)` composition, and optional `children [...]`. Expands inline inside `spawn`, `spawn_batch`, `.spawn(...)`, and other `prefab`s with zero runtime overhead.",
            "prefab Turret(pos: vec3) {\n    EntityName(\"turret\"),\n    Transform { translation: pos },\n}\n\nsys setup {\n    spawn { ..Turret(vec3(5.0, 0.0, 0.0)) };\n}",
        ),
        "let" => (
            "let [mut] pat[: Type] = expr [else { return; }];",
            "Local Variable / Pattern Binding",
            "Binds a stack-allocated local value or destructured tuple / `Option` pattern (`let (a, b) = pair;`, `let Some(p) = single(...) else { return; };`). Immutable by default; zero heap allocation.",
            "let speed: f32 = 4.5;\nlet Some((tf, hp)) = single(tf: &Transform, hp: &Health).with<Hero>() else {\n    return;\n};",
        ),
        "mut" => (
            "let mut x = ...;  |  res: &mut Resource  |  comp: &mut Component",
            "Mutable Binding / Access Modifier",
            "Marks a local variable, resource borrow (`&mut R`), or query term (`&mut T` / `?&mut T`) as mutable. In `.update(|c| ...)` sinks, Kratu selectively marks Bevy `Changed<T>` ticks **only** on rows actually written.",
            "sys heal_active(pool: &mut ManaPool) {\n    query(hp: &mut Health).filter(|c| c.hp.current < c.hp.max).update(|c| {\n        c.hp.current += 1.0;\n        pool.remaining -= 1.0;\n    });\n}",
        ),
        "if" | "else" => (
            "if cond { ... } else { ... }  |  if let Some(v) = opt { ... }",
            "Conditional Branch / Option Unwrap",
            "Branches on a `bool` condition or unwraps an `Option<T>` via `if let Some(v) = expr`. Can also be used as a value-producing expression when both branches have matching types.",
            "let scale = if is_boosted { 2.0 } else { 1.0 };\n\nif let Some(leader) = squad.leader {\n    add_relation<Follows>(unit, leader);\n}",
        ),
        "for" | "in" => (
            "for var in start..end { ... }  |  for var in start..=end { ... }",
            "Bounded Range Loop",
            "Executes a guaranteed-terminating integer range loop (`..` exclusive or `..=` inclusive). Unbounded `while` and `loop` are banned in Kratu (`E0205`) so scripts can never freeze a live Bevy frame.",
            "let mut sum = 0.0;\nfor i in 0..8 {\n    sum += (i as f32) * 0.25;\n}",
        ),
        "match" => (
            "match value { Pattern => expr, _ => fallback }",
            "Exhaustive Pattern Match",
            "Matches an `enum`, `Option<T>`, integer, or `bool` against pattern arms.",
            "let speed = match ai_mode {\n    AiMode::Idle => 0.0,\n    AiMode::Patrol => 2.5,\n    AiMode::Chase => 6.0,\n};",
        ),
        "return" => (
            "return [expr];",
            "Early Return",
            "Exits the enclosing `fn`, `sys`, `on` observer, or closure body early.",
            "sys step(cfg: &GameConfig) {\n    if cfg.paused {\n        return;\n    }\n}",
        ),
        "break" | "continue" => (
            ["continue;", "break;"][usize::from(kw == "break")],
            "Bounded Loop Control",
            "Exits (`break;`) or skips to the next iteration (`continue;`) of an enclosing bounded `for i in start..end` loop.",
            "for i in 0..16 {\n    if i == 0 { continue; }\n    if i > limit { break; }\n}",
        ),
        "as" => (
            "expr as ScalarType",
            "Explicit Scalar Cast",
            "Converts explicitly between numeric primitive types (`i32 as f32`, `f64 as f32`, `u32 as u8`, `bool as u32`) with zero implicit lossy coercions.",
            "sys tick(time: &FrameTime) {\n    let t: f32 = time.elapsed as f32;\n    let idx: i32 = time.frame as i32;\n}",
        ),
        "true" | "false" => (
            "true  |  false",
            "Boolean Literal (`bool`, `1 B / 1 B`)",
            "Boolean truth value (`0` or `1` across `kalpa_abi`).",
            "component Door {\n    open: bool = false,\n}",
        ),
        "spawn" => (
            "spawn { CompA { ... }, TagB, children [ spawn { ... } ] };",
            "Declarative Entity & Hierarchy Spawn",
            "Queues creation of a new entity (plus optional nested `children [...]` automatically linked with Bevy's `ChildOf` hierarchy) using `HostTypeSchema::default_bytes` for omitted fields.",
            "spawn {\n    EntityName(\"hero_cube\"),\n    Transform { translation: vec3(0.0, 1.5, 0.0) },\n    MeshSource { kind: 0, dims: vec4(1.0, 1.0, 1.0, 0.0) },\n    children [\n        spawn {\n            LightParams { intensity: 1200.0, range: 12.0 },\n        },\n    ]\n};",
        ),
        "spawn_batch" => (
            "spawn_batch(start..end, |i| { Comp { ... } });",
            "Bounded Batch Entity Spawn",
            "Spawns a range of entities (`..` or `..=`) in one batched command (`commands.spawn_batch(...)` in graduated Bevy Rust) parameterized by the induction index `|i|`.",
            "spawn_batch(0..12, |i| {\n    let angle = (i as f32) * 0.5235988;\n    Pillar,\n    Transform { translation: vec3(cos(angle) * 6.0, 1.0, sin(angle) * 6.0) },\n});",
        ),
        "set_state" => (
            "set_state(StateName::Variant);",
            "Queue World State Transition",
            "Requests a transition of a `state` or `substate` to `Variant` (`NextState::set_if_different` in Bevy `0.20.1`), firing `OnExit` and `OnEnter` schedules on transition.",
            "sys start_on_enter(input: &InputSnapshot) {\n    if input.just_pressed(Key::Enter) {\n        set_state(MatchState::Active);\n    }\n}",
        ),
        "once" => (
            "once [(pre|post)] sys_name",
            "One-Shot Scheduled / Live-Reload Hook",
            "Inside `schedule { ... }`, runs `sys_name` **once** rather than every frame (`once(pre)` / `once(post)` attach to Kalpa's hot-reload safe-point anchors; plain `once` uses a one-shot guard on the target schedule).",
            "schedule PostUpdate {\n    once verify_scene_invariants,\n}",
        ),
        "while" | "loop" => (
            "// BANNED (`E0205`): `while` and `loop` are forbidden in Kratu",
            "Forbidden Unbounded Loop (`E0205_UNBOUNDED_LOOP_FORBIDDEN`)",
            "Kratu statically guarantees that every live-edited system terminates within the frame. Replace unbounded `while`/`loop` constructs with a bounded `for i in start..end` loop or a declarative `query(...)` chain.",
            "// Instead of `while` / `loop`, use bounded `for` or `query`:\nfor step in 0..8 {\n    // guaranteed to terminate in <= 8 iterations\n}",
        ),
        _ => return None,
    };
    Some(fmt_card(
        &format!("```kratu\n{sig}\n```\n**Keyword** `{kw}` — *{title}*"),
        summary,
        ex,
    ))
}

/// Returns hover documentation for Kratu contextual keywords (`query`, `messages`, `insert`, etc.).
///
/// # Intent
/// Explains keywords that carry special meaning only in syntactic keyword positions (so
/// user-chosen identifiers with the same spelling are not misdocumented).
pub(crate) fn contextual_keyword_doc(kw: &str) -> Option<String> {
    let (sig, title, summary, ex) = match kw {
        "query" => (
            "query(e: Entity, a: &CompA, b: &mut CompB, opt: ?&CompC | Option<&CompC>).stage()...",
            "Fluent ECS Archetype Query",
            "Builds a zero-allocation push query over Bevy archetype chunks (`?&T`/`?&mut T` or `Option<&T>`/`Option<&mut T>` mark optional access). Closures support both cursor binding `|c|` and positional tuple destructuring `|(e, a, b, opt)|`. Chain filters (`.with<T>()`, `.without<T>()`, `.changed<T>()`, `.filter(...)`) into a terminal sink (`.update(...)`, `.for_each(...)`, `.reduce(...)`, `.count()`, `.any(...)`, `.despawn()`).",
            "query(e: Entity, tf: &mut Transform, vel: &Velocity)\n    .with<Active>()\n    .without<Frozen>()\n    .filter(|(_, _, vel)| length(vel.linear) > 0.01)\n    .update(|(_, tf, vel)| {\n        tf.translation += vel.linear * 0.016;\n    });",
        ),
        "single" => (
            "single(a: &CompA, ...)[.with<T>() | .without<T>() | .changed<T>() | .added<T>() | .filter(...) | .named(...)]",
            "Singleton Entity Snapshot Query",
            "Evaluates a read-only ECS query returning `Some(val)` / `Some((v0, v1, ...))` when **exactly 1** entity matches and `None` when `0` or `>= 2` entities match (graduating to `Option<Single<D, F>>` when unfiltered/non-aliased). Pair with `let Some(x) = single(...) else { return; };`.",
            "sys track_hero {\n    let Some(hero_tf) = single(tf: &Transform).with<Hero>() else {\n        return;\n    };\n    info!(\"Hero y={}\", hero_tf.translation.y);\n}",
        ),
        "messages" => (
            "messages<MessageType>().filter(...).for_each(|m| { ... })",
            "Buffered Message Stream Reader",
            "Iterates unread messages of `MessageType` from Bevy's double-buffered `Messages<M>` queue (`MessageReader<M>`) using the same fluent `.filter` / `.for_each` / `.reduce` / `.count` / `.any` operators as `query(...)`.",
            "sys apply_score(board: &mut Scoreboard) {\n    let gained = messages<ScoreDelta>()\n        .reduce(0, |acc, m| acc + m.points);\n    board.total += gained;\n}",
        ),
        "require" => (
            "component Name require(DepA, DepB) { ... }",
            "Required Component Clause",
            "Declares Bevy `#[require(...)]` component dependencies that are automatically default-inserted whenever `Name` is spawned or inserted.",
            "component OrbitBody require(Transform, SurfaceParams) {\n    radius: f32 = 2.0,\n}",
        ),
        "of" => (
            "substate Child of ParentState::Variant { ... }",
            "SubState Parent Binding",
            "Links a `substate` declaration to the specific `ParentState::Variant` in which the substate is active.",
            "substate CombatMode of MatchState::Active {\n    @default Intro,\n    Battle,\n}",
        ),
        "opaque" => (
            "extern opaque resource Name;",
            "Non-POD Opaque Host Resource",
            "Declares a non-POD host Bevy resource (such as `SpatialWorld`) borrowed exclusively via `&Name` / `&mut Name` (`Slot 4 res_ptr`) and passed by reference to direct-linked `extern fn` helpers.",
            "extern opaque resource SpatialWorld;\nextern fn avian::raycast(world: &SpatialWorld, origin: vec3, dir: vec3, max_dist: f32) -> Option<RaycastHit>;",
        ),
        "transition" => (
            "transition FromVariant -> ToVariant when |c| cond [do |c| { ... }];",
            "FSM Transition Rule",
            "Defines a declarative state transition inside an `fsm` block. Evaluated in declaration order; optional `do |c| { ... }` runs side-effect commands when transitioning.",
            "fsm DoorFsm for entity query(sensor: &Proximity) {\n    @default Closed,\n    Open,\n    transition Closed -> Open when |c| c.sensor.dist < 2.0;\n    transition Open -> Closed when |c| c.sensor.dist >= 2.5;\n}",
        ),
        "when" => (
            "schedule Update when in_state(S::A) || !in_state(S::B) { ... }  |  transition A -> B when cond;",
            "Run Condition / Transition Guard",
            "Attaches a boolean run condition (`run_if` in Bevy) to a `schedule`, `set`, `chain`, or scheduled system (supporting `in_state(S::V)` combined with `&&`, `||`, `!`, and `()`), or guards an `fsm` `transition`.",
            "schedule FixedUpdate when in_state(GameState::Running) && !in_state(Pause::Paused) {\n    physics_step,\n}",
        ),
        "do" => (
            "transition A -> B when |c| cond do |c| { ... };",
            "FSM Transition Action",
            "Executes an optional action closure (emitting events, messages, or entity commands) at the moment an `fsm` entity transitions from `A` to `B` (after `A.on_exit` and before `B.on_enter`).",
            "transition Armed -> Exploded when |c| c.timer.left <= 0.0 do |c| {\n    trigger(Explosion { radius: 5.0 });\n};",
        ),
        "on_enter" => (
            "Variant { on_enter |c| { ... } }",
            "FSM State Entry Hook",
            "Runs when an `fsm` entity transitions into this variant (after `from.on_exit`, state assignment, and transition `do`). Does not run when spawning directly in `@default`. Supports `|c|`, destructured `|(a, b)|`, or `||`; `return;` exits only this hook.",
            "fsm BossAi for entity query(tf: &mut Transform, b: &mut Boss) {\n    @default Orbiting,\n    Staggered {\n        on_enter |(_, b)| { b.timer = 1.0; }\n    },\n    transition Orbiting -> Staggered when |(_, b)| b.stagger;\n}",
        ),
        "tick" => (
            "Variant { tick |c| { ... } }",
            "FSM Per-Tick State Hook",
            "Runs once per scheduled tick while an `fsm` entity is in this variant, before evaluating outgoing `transition` guards. Supports `|c|`, destructured `|(a, b)|`, or `||`; `return;` exits only this hook.",
            "fsm Mover for entity query(tf: &mut Transform, d: &mut Data) {\n    @default Patrol {\n        tick |(tf, d)| {\n            tf.translation.x += 1.0;\n            d.ticks += 1;\n        }\n    },\n}",
        ),
        "on_exit" => (
            "Variant { on_exit |c| { ... } }",
            "FSM State Exit Hook",
            "Runs when an `fsm` entity transitions out of this variant, immediately before assigning the new state, running transition `do`, and running the target variant's `on_enter`. Supports `|c|`, destructured `|(a, b)|`, or `||`; `return;` exits only this hook.",
            "fsm UnitState for entity query(st: &mut UnitStats) {\n    Moving {\n        on_exit |(st)| {\n            send(TurnEvent { code: 2 });\n        }\n    },\n    Exhausted,\n    transition Moving -> Exhausted when |(st)| st.done;\n}",
        ),
        "set" => (
            "set set_name [before(...)|after(...)] [when ...] { sys_a, sys_b }",
            "Unordered Schedule SystemSet",
            "Groups systems inside a `schedule` block into a named Bevy `SystemSet` that can run in parallel with shared `when` conditions and `before`/`after` ordering.",
            "schedule FixedUpdate {\n    set simulation {\n        integrate_velocity,\n        spin_collectibles,\n    },\n}",
        ),
        "chain" => (
            "chain chain_name [when ...] { sys_a, sys_b, sys_c }",
            "Ordered Sequential System Chain",
            "Runs the listed systems strictly in top-to-bottom order (`(sys_a, sys_b, sys_c).chain()` in Bevy) inside a `schedule` block.",
            "schedule FixedUpdate {\n    chain combat_pipeline {\n        gather_inputs,\n        resolve_hits,\n        apply_damage,\n    },\n}",
        ),
        "before" | "after" => (
            ["after(TargetSetOrSystem)", "before(TargetSetOrSystem)"][usize::from(kw == "before")],
            "Explicit Schedule Ordering Constraint",
            "Orders a `schedule`, `set`, `chain`, or system entry explicitly `.before(...)` or `.after(...)` another system or `extern set`.",
            "extern set host::RenderExtract;\n\nschedule PostUpdate before(host::RenderExtract) {\n    sync_visuals,\n}",
        ),
        "pre" | "post" => (
            ["once(post) sys_name", "once(pre) sys_name"][usize::from(kw == "pre")],
            "Hot-Reload Lifecycle Anchor",
            "Selects the `OncePre` or `OncePost` safe-point anchor inside `ModLifecycleFlush` for a `once(...)` system.",
            "schedule Startup {\n    once(post) seed_initial_entities,\n}",
        ),
        "children" => (
            "spawn { ParentComp, children [ spawn { ChildComp }, ... ] };",
            "Declarative Child Hierarchy Block",
            "Spawns child entities inside a parent `spawn { ... }` block and automatically attaches Bevy's `ChildOf(parent)` transform/hierarchy relationship (`children![...]` in Bevy `0.20.1`).",
            "spawn {\n    Transform { translation: vec3(0.0, 1.0, 0.0) },\n    children [\n        spawn { Transform { translation: vec3(0.0, 0.8, 0.0) }, LightParams {} },\n    ]\n};",
        ),
        "in_state" => (
            "in_state(StateName::Variant) -> bool",
            "World State Predicate",
            "Checks whether `StateName` is currently in `Variant`. Usable in composable `schedule ... when` conditions (`&&`, `||`, `!`, `()`) and inside `sys` expressions.",
            "schedule FixedUpdate when in_state(MatchState::Active) && !in_state(PauseState::Paused) {\n    step_gameplay,\n}",
        ),
        "insert" => (
            "insert(entity, { CompA { ... }, TagB });",
            "Deferred Component Insertion",
            "Queues insertion (or overwrite) of one or more components onto `entity` (`commands.entity(e).try_insert(...)` — safe even if `entity` was concurrently despawned).",
            "on AreaEntered(ev, target: Entity) {\n    insert(target, { Shield { hp: 30.0 }, Invulnerable });\n}",
        ),
        "remove" => (
            "remove<CompA, CompB>(entity);  |  on remove<Comp>(e: Entity) { ... }",
            "Component Removal / Lifecycle Observer",
            "As a statement, strips components `CompA, ...` from `entity` (`try_remove`). After `on`, registers a lifecycle observer (`On<Remove<Comp>>`) invoked before removal.",
            "on Broken(ev, target: Entity) {\n    remove<Shield>(target);\n}",
        ),
        "despawn" => (
            "despawn(entity);  |  query(...).despawn();",
            "Recursive Entity Despawn",
            "Queues safe despawn of `entity` and its `ChildOf` hierarchy (`try_despawn()` in Bevy `0.20.1`, ignoring already-despawned handles).",
            "sys cleanup_expired {\n    query(t: &Lifetime).filter(|c| c.t.remaining <= 0.0).despawn();\n}",
        ),
        "add" => (
            "on add<Component>(entity: Entity) { ... }",
            "Component Addition Observer",
            "Used in `on add<C>(e: Entity)` to run an immediate Bevy `On<Add<C>>` observer whenever `C` is added to an entity.",
            "on add<Raider>(raider: Entity) {\n    info!(\"New raider spawned: {}\", raider);\n}",
        ),
        "add_relation" | "remove_relation" => (
            [
                "remove_relation<Relation>(source_entity, target_entity);",
                "add_relation<Relation>(source_entity, target_entity);",
            ][usize::from(kw == "add_relation")],
            "Entity Relationship Command",
            "Attaches (`add_relation`) or detaches (`remove_relation`) a user-declared `relation` component from `source_entity` pointing to `target_entity`.",
            "relation TargetOf;\n\nsys update_lock(src: Entity, dst: Entity) {\n    add_relation<TargetOf>(src, dst);\n}",
        ),
        "trigger" => (
            "trigger(GlobalEvent { ... });  |  trigger(target_entity, EntityEvent { ... });",
            "Fire Immediate Observer Event",
            "Queues an `event` or targeted `entity event` to fire `on ...` observers when commands flush (also available as a fluent query sink `.trigger(|c| ...)`).",
            "trigger(AlarmTriggered { zone_id: 2 });\ntrigger(boss_entity, Damaged { amount: 25.0 });",
        ),
        "send" => (
            "send(MessageType { ... });",
            "Enqueue Buffered Message",
            "Appends a message into Bevy's double-buffered `Messages<M>` queue (`MessageWriter::write`) to be read by `messages<M>()` readers.",
            "send(ScoreDelta { points: 100 });",
        ),
        "Some" | "None" => (
            "Some(value)  |  None",
            "POD Option Constructor / Pattern",
            "Constructs or pattern-matches a deterministic zero-heap `Option<T>` value (`EntityNiche`, `BoolNiche`, `EnumNiche`, or `#[repr(C)] PodOption<T>`).",
            "let target: Option<Entity> = Some(boss);\nif let Some(id) = target {\n    despawn(id);\n}",
        ),
        _ => return None,
    };
    Some(fmt_card(
        &format!("```kratu\n{sig}\n```\n**Keyword** `{kw}` — *{title}*"),
        summary,
        ex,
    ))
}

/// Returns hover documentation for `.method` fluent query operators and built-in type methods.
///
/// # Intent
/// Documents fluent query filters (`.with`, `.without`, `.changed`, `.added`, `.entity`,
/// `.named`, `.filter`, `.probe`), terminal sinks (`.update`, `.for_each`, `.spawn`,
/// `.despawn`, `.trigger`, `.send`, `.reduce`, `.count`, `.any`), and value methods on
/// `InputSnapshot`, `GlobalTransform`, `Option<T>`, and `InlineStr<N>`.
pub(crate) fn method_doc(method: &str) -> Option<String> {
    let (sig, kind, summary, ex) = match method {
        "with" => (
            ".with<Component>()",
            "Fluent Query Filter",
            "Restricts a `query(...)` to archetypes containing `Component` (`With<Component>`) without fetching its column bytes.",
            "query(tf: &mut Transform).with<Cube>().update(|c| {\n    c.tf.translation.y += 0.1;\n});",
        ),
        "without" => (
            ".without<Component>()",
            "Fluent Query Exclusion Filter",
            "Excludes archetypes containing `Component` (`Without<Component>`).",
            "query(tf: &mut Transform).with<Cube>().without<Frozen>().update(|c| {\n    c.tf.translation.x += 0.1;\n});",
        ),
        "changed" => (
            ".changed<Component>()",
            "Fluent Change-Tick Filter",
            "Matches only entities whose `Component` was added or mutated since this system last ran (`Changed<Component>`).",
            "query(cfg: &LodSettings, mesh: &mut MeshSource)\n    .changed<LodSettings>()\n    .update(|c| { c.mesh.dims = vec4(c.cfg.radius, 0.0, 0.0, 0.0); });",
        ),
        "added" => (
            ".added<Component>()",
            "Fluent Added-Tick Filter",
            "Matches only entities to which `Component` was newly added since this system last ran (`Added<Component>`).",
            "query(e: Entity, tf: &Transform).added<Enemy>().for_each(|c| {\n    info!(\"New enemy at {}\", c.tf.translation);\n});",
        ),
        "entity" => (
            ".entity(target_entity)",
            "Single-Entity O(1) Query Lookup",
            "Restricts a `query(...)` to a single `Entity` (`q.get(entity)` / `q.get_mut(entity)` via `KalpaHostApi` Slot 5 `entity_get`, skipping non-matching or despawned entities).",
            "on Damaged(ev, target: Entity) {\n    query(hp: &mut Health).entity(target).update(|c| {\n        c.hp.current = max(0.0, c.hp.current - ev.amount);\n    });\n}",
        ),
        "named" => (
            ".named(\"entity_name\")",
            "EntityName Filter",
            "Filters a `query(...)` to entities whose `EntityName` (`bevy::ecs::name::Name`) equals the given string literal.",
            "query(tf: &mut Transform).named(\"hero_cube\").update(|c| {\n    c.tf.translation.y = 2.0;\n});",
        ),
        "related_from" => (
            ".related_from<Relation>(target_entity)",
            "Relationship Target Filter",
            "Filters a `query(...)` to entities whose `Relation` component points to `target_entity` (`QUERY_KIND_RELATION_TARGET`).",
            "query(e: Entity, tf: &mut Transform).related_from<TargetOf>(boss).update(|c| {\n    c.tf.translation.y += 0.1;\n});",
        ),
        "children_of" => (
            ".children_of(parent_entity)",
            "Child Hierarchy Filter",
            "Filters a `query(...)` to direct child entities whose `ChildOf.parent` equals `parent_entity`.",
            "query(tf: &mut Transform).children_of(parent).update(|c| {\n    c.tf.translation.y += 0.2;\n});",
        ),
        "filter" => (
            ".filter(|c| predicate_bool)",
            "Row Predicate Filter",
            "Evaluates `predicate_bool` per row before reaching the sink. Untouched rows in `.update(...)` do **not** have their Bevy `Changed<T>` ticks dirtied!",
            "query(hp: &mut Health)\n    .filter(|c| c.hp.current < c.hp.max)\n    .update(|c| { c.hp.current += 0.5; });",
        ),
        "probe" => (
            ".probe(\"label\")",
            "Live Telemetry Probe",
            "Records matched row counts under `\"label\"` during live Kalpa development; compiled out completely to zero instructions in graduated standalone Bevy Rust.",
            "query(tf: &mut Transform)\n    .with<Cube>()\n    .probe(\"active_cubes\")\n    .update(|c| { c.tf.translation.y += 0.01; });",
        ),
        "update" => (
            ".update(|c| { ... }) -> usize",
            "Parallel-Capable Mutable Query Sink",
            "Mutates matched component columns in place (parallelized via `par_iter_mut` when command-free) and selectively updates Bevy `0.20.1` `Column::summary_tick` only on mutated rows. Returns matched row count (`usize`).",
            "query(tf: &mut Transform, vel: &Velocity).update(|c| {\n    c.tf.translation += c.vel.linear * 0.016;\n});",
        ),
        "for_each" => (
            ".for_each(|c| { ... }) -> usize",
            "Command-Emitting Read Sink",
            "Runs a closure over each matched query row or `messages<M>()` item to emit ECS commands (`spawn`, `insert`, `remove`, `despawn`, `trigger`, `send`, `add_relation`).",
            "query(e: Entity, hp: &Health)\n    .filter(|c| c.hp.current <= 0.0)\n    .for_each(|c| {\n        send(ScoreDelta { points: 10 });\n        despawn(c.e);\n    });",
        ),
        "spawn" => (
            ".spawn(|c| { Comp { ... } }) -> usize",
            "Fluent Batch Spawn Sink",
            "Spawns one new entity per matched query row or message using values from `|c|`.",
            "query(tf: &Transform).with<Spawner>().spawn(|c| {\n    Spark,\n    Transform { translation: c.tf.translation },\n});",
        ),
        "despawn" => (
            ".despawn() -> usize",
            "Fluent Entity Despawn Sink",
            "Despawns all entities matched by the preceding `query(...)` filters (`try_despawn()`).",
            "query(e: Entity).with<Expired>().despawn();",
        ),
        "trigger" => (
            ".trigger(|c| Event { ... }) -> usize",
            "Fluent Event Trigger Sink",
            "Fires an immediate observer `Event` for every matched row.",
            "query(tf: &Transform).with<Alarm>().trigger(|c| Alert { pos: c.tf.translation });",
        ),
        "send" => (
            ".send(|c| Message { ... }) -> usize",
            "Fluent Message Stream Sink",
            "Appends a buffered `Message` to `Messages<M>` for every matched row.",
            "query(b: &Bounty).with<Defeated>().send(|c| ScoreDelta { points: c.b.value });",
        ),
        "reduce" => (
            ".reduce(init, |acc, c| next_acc) -> T",
            "Pure Fold / Aggregation Sink",
            "Folds matched query rows or messages into a single accumulator value of type `T`.",
            "let total_hp = query(hp: &Health)\n    .reduce(0.0, |acc, c| acc + c.hp.current);",
        ),
        "count" => (
            ".count() -> usize",
            "Row Count Sink",
            "Counts the number of entities or messages matching all preceding filters.",
            "let alive = query(e: Entity).with<Raider>().count();",
        ),
        "any" => (
            ".any(|c| predicate_bool) -> bool",
            "Short-Circuiting Predicate Sink",
            "Returns `true` and stops iterating immediately (`CHUNK_STOP`) as soon as any row satisfies `predicate_bool`.",
            "let danger = query(hp: &Health).any(|c| c.hp.current < 10.0);",
        ),
        "is_pressed" | "just_pressed" => (
            [
                "input.is_pressed(Key::*) -> bool",
                "input.just_pressed(Key::*) -> bool",
            ][usize::from(method == "just_pressed")],
            "InputSnapshot Keyboard Method",
            if method == "is_pressed" {
                "Returns `true` while the specified `Key::*` is held down (`ButtonInput<KeyCode>::pressed`)."
            } else {
                "Returns `true` only on the frame the specified `Key::*` transitioned to pressed (`ButtonInput<KeyCode>::just_pressed`)."
            },
            "sys handle_keys(input: &InputSnapshot) {\n    if input.just_pressed(Key::Space) {\n        info!(\"Jump!\");\n    }\n    if input.is_pressed(Key::W) {\n        // move forward\n    }\n}",
        ),
        "mouse_pressed" => (
            "input.mouse_pressed(MouseButton::*) -> bool",
            "InputSnapshot Mouse Method",
            "Returns `true` while `MouseButton::{Left, Right, Middle, Back, Forward}` is held down.",
            "sys fire_on_click(input: &InputSnapshot) {\n    if input.mouse_pressed(MouseButton::Left) {\n        trigger(ShotFired {});\n    }\n}",
        ),
        "translation" | "forward" | "right" | "up" => (
            "gtf.translation() | gtf.forward() | gtf.right() | gtf.up() -> vec3",
            "GlobalTransform World-Space Accessor",
            "Extracts world-space position (`.translation()`) or unit basis axes (`.forward()` `-Z`, `.right()` `+X`, `.up()` `+Y`) from a propagated `GlobalTransform`.",
            "query(gtf: &GlobalTransform).for_each(|c| {\n    let world_pos: vec3 = c.gtf.translation();\n    let aim_dir: vec3 = c.gtf.forward();\n});",
        ),
        "is_some" | "is_none" | "unwrap_or" => (
            "opt.is_some() -> bool  |  opt.is_none() -> bool  |  opt.unwrap_or(fallback) -> T",
            "Option<T> Method",
            "Inspects or unwraps a POD `Option<T>` value with a fallback default.",
            "let bonus: f32 = item.multiplier.unwrap_or(1.0);\nif item.owner.is_some() {\n    // owned\n}",
        ),
        "len" | "is_empty" => (
            "s.len() -> u32  |  s.is_empty() -> bool",
            "InlineStr<N> Method",
            "Reads the UTF-8 byte length (`.len()`) or emptiness (`.is_empty()`) of a fixed-capacity `InlineStr<N>`.",
            "if !tag.label.is_empty() {\n    info!(\"Label ({} bytes)\", tag.label.len());\n}",
        ),
        _ => return None,
    };
    Some(fmt_card(
        &format!("```kratu\n{sig}\n```\n**{kind}** `.{method}`"),
        summary,
        ex,
    ))
}

/// Returns `(summary, example)` documentation for Kalpa host ECS types (`Transform`, `SurfaceParams`, etc.).
///
/// # Intent
/// Enriches the raw `#[repr(C)]` field layout block synthesized by `type_hover_md` with
/// Bevy/Kalpa domain context (such as why `SurfaceParams` is hot-synced vs. `792 B` `SurfaceAssets`).
///
/// # Outcomes
/// Returns `Some((summary, example))` for all host types declared in `schema::default_host_schema`.
pub(crate) fn host_type_extra(name: &str) -> Option<(&'static str, &'static str)> {
    Some(match name {
        "Transform" => (
            "**Host Component (`bevy::transform::components::Transform`)** — Local-space 3D position (`translation`), orientation (`rotation` unit quaternion, defaults to `quat::IDENTITY`), and `scale` (defaults to `vec3(1.0, 1.0, 1.0)`).",
            "extern component Transform;\n\nsys move_up(time: &FrameTime) {\n    query(tf: &mut Transform).update(|c| {\n        c.tf.translation.y += 1.5 * time.fixed_dt;\n    });\n}",
        ),
        "GlobalTransform" => (
            "**Read-Only Host Component (`bevy::transform::components::GlobalTransform`)** — World-space 3D affine transform propagated by Bevy after hierarchy updates. Read via `.translation()`, `.forward()`, `.right()`, and `.up()`.",
            "extern component GlobalTransform;\n\nsys debug_world_pos {\n    query(gtf: &GlobalTransform).for_each(|c| {\n        debug::gizmo_sphere(c.gtf.translation(), 0.1, vec4(0.0, 1.0, 0.5, 1.0));\n    });\n}",
        ),
        "SurfaceParams" => (
            "**Hot Render Sync Component (`kalpa_sync::SurfaceParams`, 64 B)** — Cache-friendly PBR material properties (`base_color`, `emissive`, `metallic`, `roughness`, `unlit`, `alpha_mode`, `cull_mode`, `shader_defs`, `uv_scale`, `uv_offset`) synced to Bevy `StandardMaterial` in `PostUpdate`. Safe to mutate every frame without touching `792 B` `SurfaceAssets`!",
            "extern component SurfaceParams;\n\nspawn {\n    SurfaceParams {\n        base_color: vec4(0.18, 0.76, 1.0, 1.0),\n        metallic: 0.35,\n        roughness: 0.25,\n    },\n};",
        ),
        "ShaderUniforms" => (
            "**Hot Shader Uniform Component (`kalpa_sync::ShaderUniforms`, 128 B)** — Up to 8 custom `vec4` uniform slots (`params: [vec4; 8]`) bound directly to custom `.wesl` vertex/fragment shaders.",
            "extern component ShaderUniforms;\n\nquery(u: &mut ShaderUniforms).update(|c| {\n    c.u.params[0] = vec4(time_sec, 1.0, 0.5, 0.0);\n});",
        ),
        "SurfaceAssets" => (
            "**Cold Render Asset Component (`kalpa_sync::SurfaceAssets`, 792 B)** — Optional `.wesl` shader and texture asset paths (`vert_shader`, `frag_shader`, `tex_paths`). Keep in `Startup` / spawn or cold queries so hot per-frame loops stay cache-dense!",
            "extern component SurfaceAssets;\n\nspawn {\n    SurfaceAssets { frag_shader: \"shaders/hologram.wesl\" },\n};",
        ),
        "MeshSource" => (
            "**Render Sync Mesh Component (`kalpa_sync::MeshSource`, 152 B)** — Procedural primitive or asset mesh selector (`kind`: `0 = Cuboid`, `1 = Sphere`, `2 = Plane`, `3 = Cylinder`, `4 = Asset`, `5 = Capsule3d`, `6 = Rectangle`; `dims: vec4` extents/radius; `path: InlineStr<128>`).",
            "extern component MeshSource;\n\nspawn {\n    // kind: 0 = Cuboid (dims.xyz = size), 1 = Sphere (dims.x = radius)\n    MeshSource { kind: 0, dims: vec4(1.0, 1.0, 1.0, 0.0) },\n};",
        ),
        "LightParams" => (
            "**Render Sync Light Component (`kalpa_sync::LightParams`, 36 B)** — Dynamic 3D light (`kind`: `0 = Point`, `1 = Directional`, `2 = Spot`; `color`, `intensity` in lumens/lux, `range`, `shadows_enabled`, `inner_angle`, `outer_angle`).",
            "extern component Transform, LightParams;\n\nspawn {\n    Transform { translation: vec3(2.0, 4.0, 2.0) },\n    LightParams { color: vec4(1.0, 0.95, 0.8, 1.0), intensity: 2500.0, range: 16.0 },\n};",
        ),
        "CameraParams" => (
            "**Render Sync Camera Component (`kalpa_sync::CameraParams`, 48 B)** — Declarative camera (`clear_color`, `fov_deg`, `near`, `far`, `active`, `projection_mode`, `hdr`, `order`, `ortho_scale`).",
            "extern component Transform, CameraParams;\n\nspawn {\n    Transform { translation: vec3(0.0, 3.0, 8.0) },\n    CameraParams { fov_deg: 50.0, active: 1 },\n};",
        ),
        "EntityName" => (
            "**Host Name Component (`bevy::ecs::name::Name`)** — Human-readable entity label constructible via tuple shorthand `EntityName(\"label\")` and queryable with `.named(\"label\")`.",
            "extern component EntityName, Transform;\n\nspawn { EntityName(\"arena_boss\"), Transform {} };\n// Later: query(e: Entity).named(\"arena_boss\").for_each(|c| { ... });",
        ),
        "DespawnOnExit" => (
            "**State-Scoped Lifetime Component (`bevy::state::state_scoped::DespawnOnExit`)** — Automatically despawns the entity (and its children) when the world exits the given `State::Variant`.",
            "extern component DespawnOnExit;\n\nspawn {\n    DespawnOnExit(MatchState::Active),\n    Transform { translation: vec3(0.0, 1.0, 0.0) },\n};",
        ),
        "ChildOf" => (
            "**Read-Only Built-In Hierarchy Relation (`bevy::ecs::hierarchy::ChildOf`)** — Stores `parent: Entity` for child entities spawned inside `children [ spawn { ... } ]`.",
            "extern component ChildOf;\n\nquery(rel: &ChildOf).for_each(|c| {\n    let parent_entity: Entity = c.rel.parent;\n});",
        ),
        "FrameTime" => (
            "**Read-Only Host Resource (`Time` + `Time<Fixed>`)** — Frame timing snapshot providing `dt: f32` (variable delta), `fixed_dt: f32` (fixed timestep delta), `elapsed: f64` (seconds since startup), and `frame: u64`.",
            "extern resource FrameTime;\n\nsys step(time: &FrameTime) {\n    let t = time.elapsed as f32;\n    let dt = time.fixed_dt;\n}",
        ),
        "InputSnapshot" => (
            "**Read-Only Host Resource (`ButtonInput<KeyCode>` + `MouseButton`)** — Keyboard, mouse button, cursor (`cursor_pos`, `cursor_delta`), and `scroll_delta` state. Query keys with `.is_pressed(Key::*)`, `.just_pressed(Key::*)`, and `.mouse_pressed(MouseButton::*)`.",
            "extern resource InputSnapshot;\n\nsys controls(input: &InputSnapshot) {\n    if input.just_pressed(Key::R) {\n        info!(\"Reset requested at cursor {}\", input.cursor_pos);\n    }\n}",
        ),
        "TransformLayout" => (
            "**Read-Only Host ABI Resource** — Verifies `Transform` byte size/alignment/field offsets across the `kalpa_abi` boundary.",
            "extern resource TransformLayout;",
        ),
        "AppExit" => (
            "**Host Message (`bevy::app::AppExit`)** — Send via `send(AppExit { code: 0 });` to request a clean application shutdown.",
            "extern message AppExit;\n\nsys quit_on_esc(input: &InputSnapshot) {\n    if input.just_pressed(Key::Escape) {\n        send(AppExit { code: 0 });\n    }\n}",
        ),
        _ => return None,
    })
}

/// Returns hover documentation for built-in custom/composite types, math types, scalars,
/// intrinsics, schedules, and built-in namespaces (`InlineStr`, `Option`, `vec3`, `Key`, etc.).
///
/// # Intent
/// Serves as the fallback symbol lookup for built-in language types, Bevy schedule names
/// (`Startup`, `FixedUpdate`, `OnEnter`, ...), input enums (`Key`, `MouseButton`), debug gizmos,
/// math intrinsics, and scalar primitives.
///
/// # Constraints & Order of Operations
/// Checks qualified namespaces (`Key::*`, `MouseButton::*`, `debug::*`) via `q` first, then
/// composite/schedule names, then delegates math functions to `intrinsic_doc` and numeric
/// primitives to `scalar_doc`.
pub(crate) fn builtin_symbol_doc(w: &str, q: Option<&str>) -> Option<String> {
    if q == Some("Key") || w == "Key" {
        let v = if q == Some("Key") { w } else { "Space" };
        return Some(fmt_card(
            &format!("```kratu\nKey::{v}\n```\n**Built-in Enum** `Key`"),
            "Keyboard key identifier always in scope for `InputSnapshot::is_pressed(Key::*)` and `InputSnapshot::just_pressed(Key::*)` (`A`..`Z`, `Digit0`..`Digit9`, `Space`, `Enter`, `Escape`, `Up`/`Down`/`Left`/`Right`, `ShiftLeft`, `F1`..`F12`, etc.).",
            &format!(
                "sys check_key(input: &InputSnapshot) {{\n    if input.just_pressed(Key::{v}) {{\n        info!(\"Pressed Key::{v}\");\n    }}\n}}"
            ),
        ));
    }
    if q == Some("MouseButton") || w == "MouseButton" {
        let v = if q == Some("MouseButton") { w } else { "Left" };
        return Some(fmt_card(
            &format!("```kratu\nMouseButton::{v}\n```\n**Built-in Enum** `MouseButton`"),
            "Mouse button identifier (`Left`, `Right`, `Middle`, `Back`, `Forward`) used with `InputSnapshot::mouse_pressed(...)`.",
            &format!(
                "sys on_click(input: &InputSnapshot) {{\n    if input.mouse_pressed(MouseButton::{v}) {{\n        // active\n    }}\n}}"
            ),
        ));
    }
    if q == Some("debug") || matches!(w, "debug" | "gizmo_line" | "gizmo_sphere" | "gizmo_aabb") {
        return Some(fmt_card(
            "```kratu\ndebug::gizmo_line(a: vec3, b: vec3, color: vec4);\ndebug::gizmo_sphere(center: vec3, radius: f32, color: vec4);\ndebug::gizmo_aabb(min: vec3, max: vec3, color: vec4);\n```\n**Built-in Debug Namespace** `debug`",
            "Draws immediate 3D wireframe gizmos during live Kalpa authoring. Automatically stripped to zero instructions when graduated via `kratu::transpile_rust`.",
            "debug::gizmo_sphere(vec3(0.0, 1.5, 0.0), 0.25, vec4(0.2, 0.8, 1.0, 1.0));\ndebug::gizmo_line(vec3::ZERO, target_pos, vec4(1.0, 0.3, 0.3, 1.0));",
        ));
    }
    let (hdr, summary, ex) = match w {
        "InlineStr" => (
            "```kratu\nInlineStr<N> // size: (4 + N) B, align: 4 B (requires N % 4 == 0)\n```\n**Custom POD Type** `InlineStr<N>`",
            "Fixed-capacity, zero-heap UTF-8 string stored inline inside POD components, structs, events, or resources (`u32` byte length + `[u8; N]`). Supports string literal initialization (checked at compile time for `len <= N`), `==`/`!=`, `.len()`, and `.is_empty()`.",
            "component Nameplate {\n    title: InlineStr<32> = \"Guardian\",\n}\n\nsys greet {\n    query(np: &Nameplate).filter(|c| !c.np.title.is_empty()).for_each(|c| {\n        info!(\"Unitlen: {}\", c.np.title.len());\n    });\n}",
        ),
        "Option" => (
            "```kratu\nOption<T> // Entity: 8B niche | bool/enum: 1B niche | POD T: #[repr(C)] PodOption<T>\n```\n**Custom POD Type** `Option<T>`",
            "Deterministic C-ABI optional value (`Some(v)` / `None`) safe for archetype storage across hot-reloads, graduating to native Rust `Option<T>`. Supports `.is_some()`, `.is_none()`, `.unwrap_or(default)`, `if let Some(x) = ...`, and `match`.",
            "component HomingMissile {\n    target: Option<Entity> = None,\n    boost: Option<f32> = Some(1.5),\n}\n\nsys track {\n    query(m: &HomingMissile).for_each(|c| {\n        if let Some(t) = c.m.target {\n            let mult = c.m.boost.unwrap_or(1.0);\n        }\n    });\n}",
        ),
        "Entity" => (
            "```kratu\nEntity // size: 8 B, align: 8 B (kalpa_abi::EntityBits)\n```\n**Built-in ECS Handle** `Entity`",
            "Opaque 64-bit Bevy entity identifier (`Entity::to_bits()`, `0` = invalid sentinel). Queried via `e: Entity`, stored in components/relations (or `Option<Entity>` with zero size overhead!), and passed to `insert`, `remove`, `despawn`, `trigger`, and `.entity(e)`.",
            "query(e: Entity, hp: &Health)\n    .filter(|c| c.hp.current <= 0.0)\n    .for_each(|c| { despawn(c.e); });",
        ),
        "vec2" | "vec3" | "vec4" => {
            let (sz, al, ctor) = match w {
                "vec2" => ("8 B", "4 B", "vec2(1.0, 2.0)"),
                "vec3" => ("12 B", "4 B", "vec3(0.0, 1.5, 0.0)"),
                _ => ("16 B", "16 B", "vec4(0.2, 0.8, 1.0, 1.0)"),
            };
            return Some(fmt_card(
                &format!(
                    "```kratu\n{w} // size: {sz}, align: {al} (glam::{})\n```\n**Built-in Math Vector** `{w}`",
                    w.to_ascii_uppercase()
                ),
                "SIMD-friendly 32-bit float vector matching `glam` layout. Supports `+`, `-`, `*`, `/` with scalars/vectors, `.x`/`.y`/`.z`/`.w` & `.xyz` swizzles, `::ZERO` / `::ONE` constants, and math intrinsics (`dot`, `length`, `normalize`, `mix`, `clamp`).",
                &format!(
                    "let a: {w} = {ctor};\nlet dir: {w} = normalize(a);\nlet zero = {w}::ZERO;"
                ),
            ));
        }
        "quat" => (
            "```kratu\nquat // size: 16 B, align: 16 B (glam::Quat [x, y, z, w])\n```\n**Built-in Rotation Quaternion** `quat`",
            "3D rotation quaternion (`quat::IDENTITY` = no rotation). Combine rotations via `q1 * q2`, rotate a `vec3` via `q * v`, or construct from XYZ Euler radians via `math::quat_from_euler(vec3)`.",
            "extern fn math::quat_from_euler(v: vec3) -> quat;\n\nlet rot: quat = math::quat_from_euler(vec3(0.0, 1.57, 0.0));\nlet rotated_dir: vec3 = rot * vec3(0.0, 0.0, -1.0);",
        ),
        "mat4" => (
            "```kratu\nmat4 // size: 64 B, align: 16 B (column-major 4x4 f32 matrix)\n```\n**Built-in Matrix** `mat4`",
            "Column-major `4x4` float transformation matrix (`glam::Mat4`, `mat4::IDENTITY`). Supports `mat4 * mat4` and `mat4 * vec4`.",
            "let m: mat4 = mat4::IDENTITY;\nlet clip: vec4 = m * vec4(1.0, 2.0, 3.0, 1.0);",
        ),
        "Startup" | "PreUpdate" | "Update" | "FixedUpdate" | "PostUpdate" | "Last" => {
            return Some(fmt_card(
                &format!("```kratu\nschedule {w} {{ ... }}\n```\n**Built-in Bevy Schedule** `{w}`"),
                "`Startup` runs once when the module/app initializes; `FixedUpdate` runs at deterministic fixed timesteps (`time.fixed_dt` — preferred for simulation/motion); `PreUpdate`, `Update`, `PostUpdate`, and `Last` run once per rendered frame.",
                &format!("schedule {w} {{\n    my_system,\n}}"),
            ));
        }
        "OnEnter" | "OnExit" => {
            return Some(fmt_card(
                &format!(
                    "```kratu\nschedule {w}(State::Variant) {{ ... }}\n```\n**State Transition Schedule** `{w}`"
                ),
                "Runs scheduled systems whenever a world `state` or `substate` enters (`OnEnter`) or exits (`OnExit`) a variant.",
                &format!("schedule {w}(MatchState::Active) {{\n    setup_or_cleanup_arena,\n}}"),
            ));
        }
        "abs" | "min" | "max" | "clamp" | "mix" | "sqrt" | "sin" | "cos" | "dot" | "cross"
        | "length" | "normalize" => {
            return Some(intrinsic_doc(w));
        }
        _ => return scalar_doc(w),
    };
    Some(fmt_card(hdr, summary, ex))
}

/// Formats hover documentation for built-in Kratu math intrinsics (`sin`, `mix`, `normalize`, etc.).
///
/// # Constraints & Order of Operations
/// Caller must ensure `w` is one of the 12 supported math intrinsics; unrecognized names fall
/// through to the `normalize` arm.
fn intrinsic_doc(w: &str) -> String {
    let (sig, desc, ex) = match w {
        "abs" => (
            "abs(x) -> T",
            "Absolute value for signed integers, floats, or float vectors.",
            "let d = abs(a - b);",
        ),
        "min" => (
            "min(a, b) -> T",
            "Component-wise or scalar minimum.",
            "let hp = min(hp + 10.0, 100.0);",
        ),
        "max" => (
            "max(a, b) -> T",
            "Component-wise or scalar maximum.",
            "let hp = max(0.0, hp - dmg);",
        ),
        "clamp" => (
            "clamp(x, lo, hi) -> T",
            "Clamps `x` into the closed range `[lo, hi]`.",
            "let alpha = clamp(t, 0.0, 1.0);",
        ),
        "mix" => (
            "mix(a, b, t: f32) -> T",
            "Linear interpolation `a + (b - a) * t` (`lerp`) on `f32` or `vec2`/`vec3`/`vec4`.",
            "let color = mix(COLOR_A, COLOR_B, 0.5);",
        ),
        "sqrt" => (
            "sqrt(x: f32) -> f32",
            "Square root (guarded in JIT so negative inputs never hardware-trap).",
            "let r = sqrt(x * x + z * z);",
        ),
        "sin" => (
            "sin(radians: f32) -> f32",
            "Sine of angle in radians.",
            "let y = 1.0 + sin(t * 2.0) * 0.25;",
        ),
        "cos" => (
            "cos(radians: f32) -> f32",
            "Cosine of angle in radians.",
            "let x = cos(angle) * radius;",
        ),
        "dot" => (
            "dot(a: vecN, b: vecN) -> f32",
            "Dot (inner) product of two vectors of matching dimension.",
            "let facing = dot(forward, to_target);",
        ),
        "cross" => (
            "cross(a: vec3, b: vec3) -> vec3",
            "3D right-handed cross product.",
            "let up = cross(right, forward);",
        ),
        "length" => (
            "length(v: vecN) -> f32",
            "Euclidean vector magnitude `sqrt(dot(v, v))`.",
            "let dist = length(target_pos - my_pos);",
        ),
        _ => (
            "normalize(v: vecN) -> vecN",
            "Safe unit-length normalization (returns zero vector instead of `NaN` when length is `0`).",
            "let dir = normalize(vel);",
        ),
    };
    fmt_card(
        &format!("```kratu\nfn {sig}\n```\n**Built-in Math Intrinsic** `{w}`"),
        desc,
        ex,
    )
}

/// Formats hover documentation for Kratu primitive scalar types (`bool`, `u8`..`i64`, `usize`, `f32`, `f64`).
///
/// # Intent
/// Surfaces exact byte size, alignment, literal suffixes, and storage restrictions (such as
/// `usize` being local-only under `E0103`).
fn scalar_doc(w: &str) -> Option<String> {
    let (sz, desc, lit) = match w {
        "bool" => (
            "1 B / align 1 B",
            "Boolean primitive (`true` or `false`; `0`/`1` across C ABI).",
            "let active: bool = true;",
        ),
        "u8" => (
            "1 B / align 1 B",
            "Unsigned 8-bit integer (`0..=255`).",
            "let mask: u8 = 0xFF_u8;",
        ),
        "i8" => (
            "1 B / align 1 B",
            "Signed 8-bit integer (`-128..=127`).",
            "let delta: i8 = -4_i8;",
        ),
        "u16" => (
            "2 B / align 2 B",
            "Unsigned 16-bit integer.",
            "let port: u16 = 1024_u16;",
        ),
        "i16" => (
            "2 B / align 2 B",
            "Signed 16-bit integer.",
            "let offset: i16 = -16_i16;",
        ),
        "u32" => (
            "4 B / align 4 B",
            "Unsigned 32-bit integer.",
            "let count: u32 = 42_u32;",
        ),
        "i32" => (
            "4 B / align 4 B",
            "Signed 32-bit integer (default type for unsuffixed integer literals).",
            "let score: i32 = 100;",
        ),
        "u64" => (
            "8 B / align 8 B",
            "Unsigned 64-bit integer.",
            "let tick: u64 = 1_000_u64;",
        ),
        "i64" => (
            "8 B / align 8 B",
            "Signed 64-bit integer.",
            "let timestamp: i64 = 0_i64;",
        ),
        "usize" => (
            "8 B / align 8 B",
            "Pointer-sized count returned by `.count()`, `.update()`, and `.for_each()`. **Local variables only** — banned inside stored POD fields (`E0103`) to keep 64-bit/Wasm layouts portable.",
            "let n: usize = query(e: Entity).with<Cube>().count();",
        ),
        "f32" => (
            "4 B / align 4 B",
            "32-bit IEEE-754 float (default type for unsuffixed float literals).",
            "let speed: f32 = 3.5;",
        ),
        "f64" => (
            "8 B / align 8 B",
            "64-bit IEEE-754 double-precision float (e.g. `FrameTime.elapsed`; cast with `as f32` for vector math).",
            "let secs: f32 = time.elapsed as f32;",
        ),
        _ => return None,
    };
    Some(fmt_card(
        &format!("```kratu\n{w} // {sz}\n```\n**Primitive Scalar Type** `{w}`"),
        desc,
        lit,
    ))
}
