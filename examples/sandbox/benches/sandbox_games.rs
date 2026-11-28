#![forbid(unsafe_code)]
#![allow(missing_docs)]
//! Criterion benchmarks for the `examples/sandbox` Kratu arcade games and JIT-vs-transpiled-Rust
//! step parity (`--features kratu-jit`).

include!(concat!(env!("OUT_DIR"), "/parity_mods.rs"));

use std::hint::black_box;
use std::time::Duration;

use bevy::MinimalPlugins;
use bevy::input::ButtonInput;
use bevy::input::keyboard::KeyCode;
use bevy::prelude::*;
use bevy::state::app::StatesPlugin;
use bevy::time::{Fixed, TimeUpdateStrategy};
use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use kalpa_runtime::{
    DEFAULT_MOD_HEAP_LIMIT, KalpaPlugin, KalpaWorldExt, build_host_schema, host_api_syms,
};

const CUBE_SRC: &str = include_str!("../assets/scripts/cube.kratu");
const ARENA_SRC: &str = include_str!("../tests/fixtures/arena.kratu");

const NEON_BREAKER_SRC: &str = include_str!("../assets/scripts/games/neon_breaker.kratu");
const CYBER_SNAKE_SRC: &str = include_str!("../assets/scripts/games/cyber_snake.kratu");
const ASTRO_VECTOR_SRC: &str = include_str!("../assets/scripts/games/astro_vector.kratu");
const DUNGEON_TACTICS_SRC: &str = include_str!("../assets/scripts/games/dungeon_tactics.kratu");
const SKY_HOPPER_SRC: &str = include_str!("../assets/scripts/games/sky_hopper.kratu");
const ORBITAL_TD_SRC: &str = include_str!("../assets/scripts/games/orbital_td.kratu");
const MARBLE_LABYRINTH_SRC: &str = include_str!("../assets/scripts/games/marble_labyrinth.kratu");
const COLISEUM_FX_SRC: &str = include_str!("../assets/scripts/games/coliseum_fx.kratu");
const COLISEUM_SRC: &str = include_str!("../assets/scripts/games/coliseum.kratu");

fn new_headless_app<P: Plugin>(plugin: P) -> App {
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, StatesPlugin, plugin));
    app.init_resource::<ButtonInput<KeyCode>>();
    app.init_resource::<ButtonInput<MouseButton>>();
    app.insert_resource(Time::<Fixed>::from_hz(60.0));
    app.insert_resource(TimeUpdateStrategy::FixedTimesteps(1));
    app
}

fn compile_and_mount(app: &mut App, src: &str) {
    let schema = build_host_schema(app.world());
    let parsed = kratu::parse(src);
    assert!(parsed.diagnostics.is_empty());
    let (mir, _) = kratu::sema::analyze_with_warnings(&parsed, &schema).expect("sema");
    let compiled = kratu::compile_jit(&mir, &host_api_syms()).expect("compile_jit");
    app.world_mut()
        .load_compiled_kratu(compiled, DEFAULT_MOD_HEAP_LIMIT)
        .expect("load_compiled_kratu");
}

fn bench_arcade_compile_and_mount(c: &mut Criterion) {
    let mut group = c.benchmark_group("arcade_compile_and_mount");
    group.sample_size(10);
    group.measurement_time(Duration::from_secs(4));

    let single_games: [(&str, &str); 7] = [
        ("neon_breaker", NEON_BREAKER_SRC),
        ("cyber_snake", CYBER_SNAKE_SRC),
        ("astro_vector", ASTRO_VECTOR_SRC),
        ("dungeon_tactics", DUNGEON_TACTICS_SRC),
        ("sky_hopper", SKY_HOPPER_SRC),
        ("orbital_td", ORBITAL_TD_SRC),
        ("marble_labyrinth", MARBLE_LABYRINTH_SRC),
    ];

    for (name, src) in single_games {
        group.bench_function(name, |b| {
            b.iter_batched(
                || new_headless_app(KalpaPlugin::default()),
                |mut app| {
                    compile_and_mount(&mut app, black_box(src));
                    let _ = black_box(app);
                },
                BatchSize::PerIteration,
            );
        });
    }

    group.bench_function("coliseum_fx_plus_coliseum", |b| {
        b.iter_batched(
            || new_headless_app(KalpaPlugin::default()),
            |mut app| {
                compile_and_mount(&mut app, black_box(COLISEUM_FX_SRC));
                compile_and_mount(&mut app, black_box(COLISEUM_SRC));
                let _ = black_box(app);
            },
            BatchSize::PerIteration,
        );
    });

    group.finish();
}

fn bench_arcade_frame_tick_60hz(c: &mut Criterion) {
    let mut group = c.benchmark_group("arcade_frame_tick_60hz");
    group.sample_size(40);
    group.measurement_time(Duration::from_secs(3));

    let games: [(&str, &[&str]); 4] = [
        ("neon_breaker_2d", &[NEON_BREAKER_SRC]),
        ("cyber_snake_2d", &[CYBER_SNAKE_SRC]),
        ("orbital_td_3d", &[ORBITAL_TD_SRC]),
        ("coliseum_3d", &[COLISEUM_FX_SRC, COLISEUM_SRC]),
    ];

    for (label, srcs) in games {
        let mut app = new_headless_app(KalpaPlugin::default());
        for src in srcs {
            compile_and_mount(&mut app, src);
        }
        for _ in 0..3 {
            app.update();
        }
        group.bench_function(label, |b| {
            b.iter(|| {
                black_box(&mut app).update();
            });
        });
    }

    group.finish();
}

fn press_enter_once(app: &mut App) {
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .press(KeyCode::Enter);
    app.update();
    let mut keys = app.world_mut().resource_mut::<ButtonInput<KeyCode>>();
    keys.release(KeyCode::Enter);
    keys.clear();
    app.update();
}

fn bench_jit_vs_transpiled_rust_10_ticks(c: &mut Criterion) {
    let mut group = c.benchmark_group("jit_vs_transpiled_rust_10_ticks");
    group.sample_size(30);
    group.measurement_time(Duration::from_secs(3));

    {
        let mut cube_jit = new_headless_app(KalpaPlugin::default());
        compile_and_mount(&mut cube_jit, CUBE_SRC);
        cube_jit.update();
        group.bench_function("orbit_cube_jit", |b| {
            b.iter(|| {
                for _ in 0..10 {
                    black_box(&mut cube_jit).update();
                }
            });
        });

        let mut cube_rust = new_headless_app(orbit_cube_mod::SandboxCubePlugin);
        cube_rust.update();
        group.bench_function("orbit_cube_transpiled_rust", |b| {
            b.iter(|| {
                for _ in 0..10 {
                    black_box(&mut cube_rust).update();
                }
            });
        });
    }

    {
        let mut arena_jit = new_headless_app(KalpaPlugin::default());
        compile_and_mount(&mut arena_jit, ARENA_SRC);
        arena_jit.update();
        press_enter_once(&mut arena_jit);
        group.bench_function("combat_arena_jit", |b| {
            b.iter(|| {
                for _ in 0..10 {
                    black_box(&mut arena_jit).update();
                }
            });
        });

        let mut arena_rust = new_headless_app(combat_arena_mod::DemoArenaPlugin);
        arena_rust.update();
        press_enter_once(&mut arena_rust);
        group.bench_function("combat_arena_transpiled_rust", |b| {
            b.iter(|| {
                for _ in 0..10 {
                    black_box(&mut arena_rust).update();
                }
            });
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_arcade_compile_and_mount,
    bench_arcade_frame_tick_60hz,
    bench_jit_vs_transpiled_rust_10_ticks
);
criterion_main!(benches);
