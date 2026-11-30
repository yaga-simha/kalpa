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
    use kalpa::avian3d::KalpaAvianPlugin;
    use kalpa::runtime::{
        DEFAULT_MOD_HEAP_LIMIT, KalpaPlugin, KalpaWorldExt, build_host_schema,
        host_api_syms_for_world,
    };

    #[cfg(feature = "profiling-alloc")]
    #[global_allocator]
    static ALLOC: hotpath::CountingAllocator = hotpath::CountingAllocator::new();

    const ECS_QUERIES_SRC: &str =
        include_str!("../assets/scripts/features/01_ecs_queries.kratu");
    const ARENA_SRC: &str = include_str!("fixtures/arena.kratu");
    const PHYSICS_UI_SRC: &str =
        include_str!("../assets/scripts/combined/physics_ui_sandbox.kratu");
    const TACTICAL_HUD_SRC: &str =
        include_str!("../assets/scripts/combined/tactical_fsm_hud.kratu");
    const ARCADE_2D_SRC: &str =
        include_str!("../assets/scripts/combined/arcade_2d_shader_audio.kratu");
    const PAR_SWARM_SRC: &str =
        include_str!("../assets/scripts/stress/stress_par_swarm.kratu");

    fn new_headless_app(with_physics: bool) -> App {
        let mut app = App::new();
        if with_physics {
            app.add_plugins((
                MinimalPlugins,
                StatesPlugin,
                TransformPlugin,
                bevy::asset::AssetPlugin::default(),
                bevy::world_serialization::WorldSerializationPlugin,
                bevy::mesh::MeshPlugin,
                KalpaPlugin::default(),
                KalpaAvianPlugin,
            ));
            app.init_asset::<Shader>();
            app.init_asset::<Image>();
            app.init_asset::<Font>();
        } else {
            app.add_plugins((MinimalPlugins, StatesPlugin, KalpaPlugin::default()));
        }
        app.init_resource::<ButtonInput<KeyCode>>();
        app.init_resource::<ButtonInput<MouseButton>>();
        app.insert_resource(Time::<Fixed>::from_hz(60.0));
        app.insert_resource(TimeUpdateStrategy::FixedTimesteps(1));
        app.finish();
        app.cleanup();
        app
    }

    #[hotpath::measure]
    fn compile_and_mount(app: &mut App, src: &str) {
        let schema = build_host_schema(app.world());
        let syms = host_api_syms_for_world(app.world());
        let parsed = kratu::parse(src);
        assert!(parsed.diagnostics.is_empty());
        let (mir, _) = kratu::sema::analyze_with_warnings(&parsed, &schema).expect("sema");
        let compiled = kratu::compile_jit(&mir, &syms).expect("compile_jit");
        app.world_mut()
            .load_compiled_kratu(compiled, DEFAULT_MOD_HEAP_LIMIT)
            .expect("load_compiled_kratu");
    }

    #[hotpath::measure]
    fn tick_ecs_queries_10(app: &mut App) {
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
    fn tick_physics_ui_frame(app: &mut App) {
        app.update();
    }

    #[hotpath::measure]
    fn tick_tactical_hud_frame(app: &mut App) {
        app.update();
    }

    #[hotpath::measure]
    fn tick_arcade_2d_frame(app: &mut App) {
        app.update();
    }

    #[hotpath::measure]
    fn tick_par_swarm_frame(app: &mut App) {
        app.update();
    }

    #[test]
    fn hotpath_profile_sandbox_examples() {
        let _guard = hotpath::HotpathGuardBuilder::new("sandbox_examples")
            .functions_limit(30)
            .build();

        let mut ecs = new_headless_app(false);
        compile_and_mount(&mut ecs, ECS_QUERIES_SRC);
        ecs.update();
        for _ in 0..20 {
            tick_ecs_queries_10(&mut ecs);
        }

        let mut arena = new_headless_app(false);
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

        let mut phys_ui = new_headless_app(true);
        compile_and_mount(&mut phys_ui, PHYSICS_UI_SRC);
        for _ in 0..3 {
            phys_ui.update();
        }
        for _ in 0..40 {
            tick_physics_ui_frame(&mut phys_ui);
        }

        let mut tact = new_headless_app(false);
        compile_and_mount(&mut tact, TACTICAL_HUD_SRC);
        for _ in 0..3 {
            tact.update();
        }
        for _ in 0..40 {
            tick_tactical_hud_frame(&mut tact);
        }

        let mut arc2d = new_headless_app(false);
        compile_and_mount(&mut arc2d, ARCADE_2D_SRC);
        for _ in 0..3 {
            arc2d.update();
        }
        for _ in 0..40 {
            tick_arcade_2d_frame(&mut arc2d);
        }

        let mut swarm = new_headless_app(false);
        compile_and_mount(&mut swarm, PAR_SWARM_SRC);
        for _ in 0..3 {
            swarm.update();
        }
        for _ in 0..40 {
            tick_par_swarm_frame(&mut swarm);
        }
    }
}
