#![forbid(unsafe_code)]
#![allow(missing_docs)]
//! Criterion microbenchmarks for non-JIT/non-heap `kalpa_runtime` subsystems:
//! - `build_host_schema` construction latency
//! - `KalpaInspectorExt` POD read/write latency (`Transform` & custom POD component)
//! - `DynamicStates` transition + `KalpaDespawnOnExit` across 1,000 entities
//! - `LogRingBuffer` push & `KalpaLogLayer::drain_into` throughput
//! - (`signed-mods`) Ed25519 verification latency on inline `.kratu` & binary envelopes

use std::hint::black_box;
use std::mem::size_of;

use bevy::MinimalPlugins;
use bevy::prelude::*;
use bevy::state::app::StatesPlugin;
use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use kalpa_abi::{HandleId, LOG_LEVEL_INFO};
use kalpa_runtime::{
    DEFAULT_MOD_HEAP_LIMIT, DynamicStates, KalpaDespawnOnExit, KalpaInspectorExt, KalpaLogLayer,
    KalpaPlugin, KalpaWorldExt, LogEntry, LogRingBuffer, build_host_schema,
    kalpa_state_transition_system,
};
use tracing_subscriber::prelude::*;

fn new_headless_world() -> World {
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, StatesPlugin, KalpaPlugin::default()));
    app.update();
    std::mem::take(app.world_mut())
}

fn bench_build_host_schema(c: &mut Criterion) {
    let mut group = c.benchmark_group("runtime_host_schema");
    let world = new_headless_world();
    group.bench_function("build_host_schema", |b| {
        b.iter(|| {
            let schema = build_host_schema(black_box(&world));
            black_box(schema.components.len() + schema.resources.len());
        });
    });
    group.finish();
}

fn bench_inspector_ext_pod_rw(c: &mut Criterion) {
    let mut group = c.benchmark_group("runtime_inspector_ext");
    let mut app = App::new();
    app.add_plugins((MinimalPlugins, StatesPlugin, KalpaPlugin::default()));
    let src = r#"
module bench::inspector_pod;
extern component Transform;
component BodyStats {
    hp: f32 = 100.0,
    speed: f32 = 5.0,
    flags: u32 = 1,
}
sys init {
    spawn {
        Transform { translation: vec3(1.0, 2.0, 3.0) },
        BodyStats { hp: 80.0, speed: 6.5, flags: 3 },
    };
}
schedule Startup { init }
"#;
    app.world_mut()
        .reload_kratu_source(src, "inspector_pod.kratu", DEFAULT_MOD_HEAP_LIMIT)
        .expect("load inspector_pod");
    app.update();

    let world = app.world_mut();
    let entity = world
        .query_filtered::<Entity, With<Transform>>()
        .iter(world)
        .next()
        .expect("spawned entity");

    let tf_handle = world
        .kalpa_types()
        .iter()
        .find(|t| t.name == "Transform")
        .expect("Transform handle")
        .handle;
    let stats_handle = world
        .kalpa_types()
        .iter()
        .find(|t| t.name == "BodyStats")
        .expect("BodyStats handle")
        .handle;

    let mut tf_buf = vec![0u8; size_of::<Transform>()];
    let mut stats_buf = vec![0u8; 12];

    group.bench_function("read_write_transform_pod", |b| {
        b.iter(|| {
            let tick = world
                .read_pod_component_into(entity, tf_handle, &mut tf_buf)
                .expect("read Transform");
            let new_tick = world
                .write_pod_component(entity, tf_handle, &tf_buf)
                .expect("write Transform");
            black_box((tick, new_tick));
        });
    });

    group.bench_function("read_write_dynamic_component_pod", |b| {
        b.iter(|| {
            let tick = world
                .read_pod_component_into(entity, stats_handle, &mut stats_buf)
                .expect("read BodyStats");
            let new_tick = world
                .write_pod_component(entity, stats_handle, &stats_buf)
                .expect("write BodyStats");
            black_box((tick, new_tick));
        });
    });

    group.finish();
}

fn bench_dynamic_states_and_despawn_1000(c: &mut Criterion) {
    let mut group = c.benchmark_group("runtime_dynamic_states");
    group.sample_size(30);

    let root = HandleId(10);
    let sub = HandleId(11);

    group.bench_function("transition_and_despawn_1000_entities", |b| {
        b.iter_batched(
            || {
                let mut world = World::new();
                let mut states = DynamicStates::default();
                states.register_state(root, None, 2, 0);
                states.register_state(sub, Some((root, 1)), 2, 0);
                world.insert_resource(states);
                kalpa_state_transition_system(&mut world);

                world
                    .resource_mut::<DynamicStates>()
                    .set_next_state(root, 1, false);
                kalpa_state_transition_system(&mut world);

                let batch: Vec<KalpaDespawnOnExit> = (0..1000)
                    .map(|i| {
                        if i % 2 == 0 {
                            KalpaDespawnOnExit {
                                state: root,
                                variant: 1,
                            }
                        } else {
                            KalpaDespawnOnExit {
                                state: sub,
                                variant: 0,
                            }
                        }
                    })
                    .collect();
                world.spawn_batch(batch);
                world
                    .resource_mut::<DynamicStates>()
                    .set_next_state(root, 0, false);
                world
            },
            |mut world| {
                kalpa_state_transition_system(&mut world);
                black_box(world.entities().len());
            },
            BatchSize::SmallInput,
        );
    });

    group.finish();
}

fn bench_log_ring_buffer_push_drain(c: &mut Criterion) {
    let mut group = c.benchmark_group("runtime_logging");

    let sample = LogEntry {
        level: LOG_LEVEL_INFO,
        target: "kalpa::bench".to_owned(),
        message: "frame tick completed cleanly".to_owned(),
    };

    group.bench_function("push_512_entries_wraparound", |b| {
        let mut ring = LogRingBuffer::default();
        b.iter(|| {
            for _ in 0..512 {
                ring.push(sample.clone());
            }
            black_box(ring.len());
        });
    });

    group.bench_function("layer_capture_and_drain_512", |b| {
        let layer = KalpaLogLayer::default();
        let subscriber = std::sync::Arc::new(tracing_subscriber::registry().with(layer.clone()));
        let mut dst = LogRingBuffer::default();
        b.iter(|| {
            tracing::subscriber::with_default(std::sync::Arc::clone(&subscriber), || {
                for i in 0..512u32 {
                    tracing::info!(target: "kalpa::bench", step = i, "tick");
                }
            });
            dst.clear();
            layer.drain_into(&mut dst);
            black_box(dst.len());
        });
    });

    group.finish();
}

#[cfg(feature = "signed-mods")]
fn bench_ed25519_verify(c: &mut Criterion) {
    use ed25519_dalek::SigningKey;
    use kalpa_runtime::TrustMode;
    use kalpa_runtime::trust::{
        sign_binary_envelope, sign_kratu_envelope, verify_binary_bundle, verify_kratu_source,
    };

    let mut group = c.benchmark_group("runtime_ed25519_verify");
    let sk = SigningKey::from_bytes(&[0x42u8; 32]);
    let pk = sk.verifying_key().to_bytes();
    let mode = TrustMode::Signed(pk);

    let kratu_src = include_str!("../../../examples/sandbox/tests/fixtures/arena.kratu");
    let signed_kratu = sign_kratu_envelope(&sk, kratu_src);
    let binary_payload = kratu_src.as_bytes();
    let signed_binary = sign_binary_envelope(&sk, binary_payload);

    group.bench_function("verify_kratu_inline_envelope", |b| {
        b.iter(|| {
            let out = verify_kratu_source(&mode, black_box(&signed_kratu), None, None)
                .expect("verify kratu");
            black_box(out.len());
        });
    });

    group.bench_function("verify_binary_bundle_envelope", |b| {
        b.iter(|| {
            let out = verify_binary_bundle(&mode, black_box(&signed_binary), None)
                .expect("verify binary");
            black_box(out.len());
        });
    });

    group.finish();
}

#[cfg(not(feature = "signed-mods"))]
fn bench_ed25519_verify(_c: &mut Criterion) {}

criterion_group!(
    benches,
    bench_build_host_schema,
    bench_inspector_ext_pod_rw,
    bench_dynamic_states_and_despawn_1000,
    bench_log_ring_buffer_push_drain,
    bench_ed25519_verify
);
criterion_main!(benches);
