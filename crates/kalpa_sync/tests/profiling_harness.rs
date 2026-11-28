//! Opt-in `hotpath` CPU & allocation profiling harness driving `kalpa_abi` wire operations
//! and `kalpa_sync` `PostUpdate` synchronization pipelines.
#![forbid(unsafe_code)]

#[cfg(feature = "profiling")]
mod harness {
    use std::hint::black_box;

    use bevy::prelude::*;
    use kalpa_abi::{
        CmdBatchComp, CmdComp, CmdOpcode, CmdWriter, EntityBits, EntityTarget, GIZMO_KIND_LINE,
        HandleId, InlineStr, KalpaCmd,
    };
    use kalpa_sync::{
        AbstractMaterial, CameraParams, KalpaSyncPlugin, LightParams, MeshSource, SurfaceParams,
    };

    #[cfg(feature = "profiling-alloc")]
    #[global_allocator]
    static ALLOC: hotpath::CountingAllocator = hotpath::CountingAllocator::new();

    #[repr(C, align(16))]
    struct AlignedSlab<const N: usize>([u8; N]);

    fn build_sync_app() -> App {
        let mut app = App::new();
        app.insert_resource(Assets::<AbstractMaterial>::default());
        app.insert_resource(Assets::<Mesh>::default());
        app.add_plugins(KalpaSyncPlugin);
        app
    }

    #[test]
    fn profile_abi_and_sync_hotpaths() {
        let _guard = hotpath::HotpathGuardBuilder::new("kalpa_abi_and_sync_profile")
            .functions_limit(0)
            .build();

        // 1. kalpa_abi wire encoding & decoding paths
        {
            let mut aligned = Box::new(AlignedSlab::<65536>([0u8; 65536]));

            let col_pos = vec![0x3Fu8; 1000 * 12];
            let col_vel = vec![0x7Au8; 1000 * 12];
            let batch_comps = [
                CmdBatchComp {
                    comp: HandleId(1),
                    stride: 12,
                    align: 4,
                    bytes: &col_pos,
                },
                CmdBatchComp {
                    comp: HandleId(2),
                    stride: 12,
                    align: 4,
                    bytes: &col_vel,
                },
            ];
            let batch_cmd = KalpaCmd::SpawnBatch {
                count: 1000,
                comps: &batch_comps,
            };

            for _ in 0..200 {
                hotpath::measure_block!("abi_spawn_batch_1000", {
                    if let Ok(mut w) = CmdWriter::new(&mut aligned.0) {
                        let _ = w.write(black_box(batch_cmd));
                        black_box(w.written());
                    }
                });
            }

            let pos_bytes = [0x42u8; 12];
            let vel_bytes = [0x24u8; 12];
            let insert_comps = [
                CmdComp {
                    comp: HandleId(1),
                    align: 4,
                    bytes: &pos_bytes,
                },
                CmdComp {
                    comp: HandleId(2),
                    align: 4,
                    bytes: &vel_bytes,
                },
            ];
            let mut insert_slab = Box::new(AlignedSlab::<131_072>([0u8; 131_072]));
            for _ in 0..50 {
                hotpath::measure_block!("abi_insert_1000", {
                    if let Ok(mut w) = CmdWriter::new(&mut insert_slab.0) {
                        for idx in 1u64..=1000 {
                            let _ = w.write(KalpaCmd::Insert {
                                target: EntityTarget::Existing(EntityBits(black_box(idx))),
                                comps: black_box(&insert_comps),
                            });
                        }
                        black_box(w.written());
                    }
                });
            }

            let c_odd = [0x22u8; 7];
            for _ in 0..200 {
                hotpath::measure_block!("abi_mixed_commands", {
                    if let Ok(mut w) = CmdWriter::new(&mut aligned.0) {
                        let _ = w.write(KalpaCmd::Spawn {
                            parent: EntityTarget::Root,
                            temp_slot: 1,
                            comps: &insert_comps,
                        });
                        let _ = w.write(KalpaCmd::SetState {
                            state: HandleId(4),
                            next_variant: 2,
                            force: true,
                        });
                        let _ = w.write(KalpaCmd::Trigger {
                            target: EntityTarget::Temp(1),
                            event: HandleId(5),
                            bytes: &c_odd,
                        });
                        let _ = w.write(KalpaCmd::DebugGizmo {
                            kind: GIZMO_KIND_LINE,
                            radius: 0.0,
                            p0: [0.0, 1.0, 2.0],
                            p1: [3.0, 4.0, 5.0],
                            color: [1.0; 4],
                        });
                        black_box(w.written());
                    }
                });
            }

            let mut decode_acc = 0u64;
            for _ in 0..200 {
                hotpath::measure_block!("abi_decode_walk", {
                    let buf = &insert_slab.0[..64_000];
                    let mut off = 0usize;
                    while off + 16 <= buf.len() {
                        let op = CmdOpcode::from_u8(buf[off]);
                        let len_bytes: [u8; 4] =
                            [buf[off + 4], buf[off + 5], buf[off + 6], buf[off + 7]];
                        let payload_len = u32::from_ne_bytes(len_bytes) as usize;
                        let rec_len = 16 + ((payload_len + 15) & !15);
                        if off + rec_len > buf.len() {
                            break;
                        }
                        if let Some(op) = op {
                            decode_acc = decode_acc.wrapping_add(u8::from(op) as u64);
                        }
                        off += rec_len;
                    }
                    black_box(decode_acc);
                });
            }

            for _ in 0..10_000 {
                hotpath::measure_block!("abi_inline_str_trunc", {
                    let s = InlineStr::<64>::from_str_trunc(black_box(
                        "kalpa_संस्कृत_ééé_🦀🦀🦀_boundary_utf8_truncation_benchmark_string_exceeding_64_bytes",
                    ));
                    black_box(s.as_str().len());
                });
            }
        }

        // 2. kalpa_sync PostUpdate pipelines
        {
            // Cold static dedup + 1000 meshes
            for _ in 0..10 {
                let mut app = build_sync_app();
                let batch: Vec<_> = (0..1_000usize)
                    .map(|i| {
                        (
                            SurfaceParams {
                                metallic: (i % 8) as f32 * 0.125,
                                ..Default::default()
                            },
                            MeshSource {
                                kind: (i % 4) as u8,
                                dims: [1.0, 1.5, 2.0, 0.0],
                                ..Default::default()
                            },
                        )
                    })
                    .collect();
                app.world_mut().spawn_batch(batch);
                hotpath::measure_block!("sync_cold_1000_surfaces_and_meshes", {
                    app.update();
                });
            }

            // COW fork + animated in-place + 0% noop
            let mut app = build_sync_app();
            let entities: Vec<Entity> = (0..1_000usize)
                .map(|i| {
                    app.world_mut()
                        .spawn((
                            SurfaceParams {
                                metallic: (i % 8) as f32 * 0.125,
                                ..Default::default()
                            },
                            LightParams {
                                kind: (i % 3) as u8,
                                ..Default::default()
                            },
                            CameraParams::default(),
                        ))
                        .id()
                })
                .collect();
            app.update();

            // 10% COW fork
            for (idx, &e) in entities.iter().enumerate() {
                if idx % 10 == 0
                    && let Some(mut s) = app.world_mut().get_mut::<SurfaceParams>(e)
                {
                    s.roughness = 0.25;
                }
            }
            hotpath::measure_block!("sync_cow_fork_10pct_1000", {
                app.update();
            });

            // 100% animated owned + lights + cameras
            for &e in &entities {
                if let Some(mut s) = app.world_mut().get_mut::<SurfaceParams>(e) {
                    s.metallic = 0.9;
                }
            }
            app.update();

            for frame in 0..20 {
                let v = if frame % 2 == 0 { 0.3 } else { 0.7 };
                for &e in &entities {
                    if let Some(mut s) = app.world_mut().get_mut::<SurfaceParams>(e) {
                        s.roughness = v;
                    }
                    if let Some(mut lp) = app.world_mut().get_mut::<LightParams>(e) {
                        lp.intensity = 1000.0 + v * 500.0;
                    }
                    if let Some(mut cp) = app.world_mut().get_mut::<CameraParams>(e) {
                        cp.fov_deg = 45.0 + v * 20.0;
                    }
                }
                hotpath::measure_block!("sync_animated_1000_frame", {
                    app.update();
                });
            }

            // 0% noop frames
            for _ in 0..50 {
                hotpath::measure_block!("sync_noop_0pct_1000_frame", {
                    app.update();
                });
            }
        }
    }
}
