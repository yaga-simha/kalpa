#![forbid(unsafe_code)]
//! Opt-in `hotpath` CPU & allocation profiling harness for `examples/sandbox`.
//!
//! Run with:
//! `cargo test --profile profiling -p sandbox --features kratu-jit,profiling --test hotpath_profile -- --nocapture`
//! `cargo test --profile profiling -p sandbox --features kratu-jit,profiling-alloc --test hotpath_profile -- --nocapture`

#[cfg(all(feature = "kratu-jit", feature = "profiling"))]
mod prof {
    use bevy::MinimalPlugins;
    use bevy::input::ButtonInput;
    use bevy::input::keyboard::KeyCode;
    use bevy::prelude::*;
    use bevy::state::app::StatesPlugin;
    use bevy::time::{Fixed, TimeUpdateStrategy};
    use kalpa::runtime::{
        DEFAULT_MOD_HEAP_LIMIT, KalpaPlugin, KalpaWorldExt, build_host_schema, host_api_syms,
    };

    #[cfg(feature = "profiling-alloc")]
    #[global_allocator]
    static ALLOC: hotpath::CountingAllocator = hotpath::CountingAllocator::new();

    const CUBE_SRC: &str = include_str!("../assets/scripts/cube.kratu");
    const ARENA_SRC: &str = include_str!("fixtures/arena.kratu");
    const NEON_BREAKER_SRC: &str = include_str!("../assets/scripts/games/neon_breaker.kratu");
    const CYBER_SNAKE_SRC: &str = include_str!("../assets/scripts/games/cyber_snake.kratu");
    const ORBITAL_TD_SRC: &str = include_str!("../assets/scripts/games/orbital_td.kratu");
    const COLISEUM_FX_SRC: &str = include_str!("../assets/scripts/games/coliseum_fx.kratu");
    const COLISEUM_SRC: &str = include_str!("../assets/scripts/games/coliseum.kratu");

    fn new_headless_app() -> App {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, StatesPlugin, KalpaPlugin::default()));
        app.init_resource::<ButtonInput<KeyCode>>();
        app.init_resource::<ButtonInput<MouseButton>>();
        app.insert_resource(Time::<Fixed>::from_hz(60.0));
        app.insert_resource(TimeUpdateStrategy::FixedTimesteps(1));
        app
    }

    #[hotpath::measure]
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

    #[hotpath::measure]
    fn tick_orbit_cube_10(app: &mut App) {
        for _ in 0..10 {
            app.update();
        }
    }

    #[hotpath::measure]
    fn tick_combat_arena_10(app: &mut App) {
        for _ in 0..10 {
            app.update();
        }
    }

    #[hotpath::measure]
    fn tick_neon_breaker_frame(app: &mut App) {
        app.update();
    }

    #[hotpath::measure]
    fn tick_cyber_snake_frame(app: &mut App) {
        app.update();
    }

    #[hotpath::measure]
    fn tick_orbital_td_frame(app: &mut App) {
        app.update();
    }

    #[hotpath::measure]
    fn tick_coliseum_frame(app: &mut App) {
        app.update();
    }

    #[test]
    fn hotpath_profile_sandbox_games() {
        let _guard = hotpath::HotpathGuardBuilder::new("sandbox_games")
            .functions_limit(30)
            .build();

        // 1. Orbit cube (JIT 10-tick batches)
        let mut cube = new_headless_app();
        compile_and_mount(&mut cube, CUBE_SRC);
        cube.update();
        for _ in 0..20 {
            tick_orbit_cube_10(&mut cube);
        }

        // 2. Combat arena (JIT 10-tick batches in Active/Fighting state)
        let mut arena = new_headless_app();
        compile_and_mount(&mut arena, ARENA_SRC);
        arena.update();
        arena
            .world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(KeyCode::Enter);
        arena.update();
        {
            let mut keys = arena.world_mut().resource_mut::<ButtonInput<KeyCode>>();
            keys.release(KeyCode::Enter);
            keys.clear();
        }
        arena.update();
        for _ in 0..15 {
            tick_combat_arena_10(&mut arena);
        }

        // 3. Arcade 60 Hz frame ticks across 2D + 3D flagship games
        let mut neon = new_headless_app();
        compile_and_mount(&mut neon, NEON_BREAKER_SRC);
        for _ in 0..3 {
            neon.update();
        }
        for _ in 0..40 {
            tick_neon_breaker_frame(&mut neon);
        }

        let mut snake = new_headless_app();
        compile_and_mount(&mut snake, CYBER_SNAKE_SRC);
        for _ in 0..3 {
            snake.update();
        }
        for _ in 0..40 {
            tick_cyber_snake_frame(&mut snake);
        }

        let mut td = new_headless_app();
        compile_and_mount(&mut td, ORBITAL_TD_SRC);
        for _ in 0..3 {
            td.update();
        }
        for _ in 0..40 {
            tick_orbital_td_frame(&mut td);
        }

        let mut coliseum = new_headless_app();
        compile_and_mount(&mut coliseum, COLISEUM_FX_SRC);
        compile_and_mount(&mut coliseum, COLISEUM_SRC);
        for _ in 0..3 {
            coliseum.update();
        }
        for _ in 0..40 {
            tick_coliseum_frame(&mut coliseum);
        }
    }
}
