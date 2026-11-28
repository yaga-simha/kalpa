#![allow(missing_docs)]

use core::hint::black_box;
use std::time::Instant;

use kalpa_abi::{
    CmdBatchComp, CmdComp, CmdOpcode, CmdWriter, EntityBits, EntityTarget, GIZMO_KIND_LINE,
    HandleId, InlineStr, KalpaCmd,
};

const WARMUP_BATCHES: usize = 5;
const SAMPLE_BATCHES: usize = 50;

#[repr(C, align(16))]
struct AlignedSlab<const N: usize>([u8; N]);

struct BenchResult {
    name: &'static str,
    min_ns: f64,
    median_ns: f64,
    mean_ns: f64,
    p95_ns: f64,
    ops_per_sec: f64,
    mib_per_sec: f64,
}

fn run_bench<F>(
    name: &'static str,
    iters_per_batch: usize,
    ops_per_iter: usize,
    bytes_per_iter: usize,
    mut f: F,
) -> BenchResult
where
    F: FnMut(),
{
    for _ in 0..WARMUP_BATCHES {
        for _ in 0..iters_per_batch {
            f();
        }
    }

    let mut per_op_ns = Vec::with_capacity(SAMPLE_BATCHES);
    let mut batch_secs = Vec::with_capacity(SAMPLE_BATCHES);
    let total_ops_per_batch = (iters_per_batch * ops_per_iter) as f64;

    for _ in 0..SAMPLE_BATCHES {
        let start = Instant::now();
        for _ in 0..iters_per_batch {
            f();
        }
        let elapsed = start.elapsed();
        let secs = elapsed.as_secs_f64();
        let ns = elapsed.as_nanos() as f64;
        batch_secs.push(secs);
        per_op_ns.push(ns / total_ops_per_batch);
    }

    per_op_ns.sort_by(|a, b| a.total_cmp(b));
    let min_ns = per_op_ns[0];
    let median_ns = (per_op_ns[SAMPLE_BATCHES / 2 - 1] + per_op_ns[SAMPLE_BATCHES / 2]) * 0.5;
    let mean_ns = per_op_ns.iter().sum::<f64>() / (SAMPLE_BATCHES as f64);
    let p95_idx = ((SAMPLE_BATCHES as f64) * 0.95).ceil() as usize - 1;
    let p95_ns = per_op_ns[p95_idx.min(SAMPLE_BATCHES - 1)];

    let total_secs: f64 = batch_secs.iter().sum();
    let total_ops = total_ops_per_batch * (SAMPLE_BATCHES as f64);
    let total_bytes = ((iters_per_batch * bytes_per_iter) as f64) * (SAMPLE_BATCHES as f64);
    let ops_per_sec = total_ops / total_secs;
    let mib_per_sec = total_bytes / (total_secs * 1024.0 * 1024.0);

    BenchResult {
        name,
        min_ns,
        median_ns,
        mean_ns,
        p95_ns,
        ops_per_sec,
        mib_per_sec,
    }
}

fn read_u32_ne(buf: &[u8], off: usize) -> u32 {
    let mut arr = [0u8; 4];
    arr.copy_from_slice(&buf[off..off + 4]);
    u32::from_ne_bytes(arr)
}

fn bench_cmd_writer_spawn_batch_1000() -> BenchResult {
    let mut slab = Box::new(AlignedSlab::<65536>([0u8; 65536]));
    let col_pos = vec![0x3Fu8; 1000 * 12];
    let col_vel = vec![0x7Au8; 1000 * 12];
    let comps = [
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
    let cmd = KalpaCmd::SpawnBatch {
        count: 1000,
        comps: &comps,
    };
    let bytes_per_iter = cmd.encoded_len().map(|(_, t)| t).unwrap_or(0);

    run_bench(
        "cmd_writer_spawn_batch_1000",
        200,
        1,
        bytes_per_iter,
        || {
            if let Ok(mut w) = CmdWriter::new(&mut slab.0) {
                let _ = w.write(black_box(cmd));
                black_box(w.written());
            }
        },
    )
}

fn bench_cmd_writer_insert_1000() -> BenchResult {
    let mut slab = Box::new(AlignedSlab::<131_072>([0u8; 131_072]));
    let pos_bytes = [0x42u8; 12];
    let vel_bytes = [0x24u8; 12];
    let comps = [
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
    let single_cmd = KalpaCmd::Insert {
        target: EntityTarget::Existing(EntityBits(1)),
        comps: &comps,
    };
    let bytes_per_iter = 1000 * single_cmd.encoded_len().map(|(_, t)| t).unwrap_or(0);

    run_bench("cmd_writer_insert_1000", 20, 1, bytes_per_iter, || {
        if let Ok(mut w) = CmdWriter::new(&mut slab.0) {
            for idx in 1u64..=1000 {
                let _ = w.write(KalpaCmd::Insert {
                    target: EntityTarget::Existing(EntityBits(black_box(idx))),
                    comps: black_box(&comps),
                });
            }
            black_box(w.written());
        }
    })
}

fn emit_mixed_cycle(w: &mut CmdWriter<'_>, c_small: &[u8], c_odd: &[u8], batch_bytes: &[u8]) {
    let comps = [CmdComp {
        comp: HandleId(1),
        align: 4,
        bytes: c_small,
    }];
    let batch_comps = [CmdBatchComp {
        comp: HandleId(2),
        stride: 4,
        align: 4,
        bytes: batch_bytes,
    }];

    let _ = w.write(KalpaCmd::Spawn {
        parent: EntityTarget::Root,
        temp_slot: 1,
        comps: &comps,
    });
    let _ = w.write(KalpaCmd::SpawnBatch {
        count: 4,
        comps: &batch_comps,
    });
    let _ = w.write(KalpaCmd::Insert {
        target: EntityTarget::Temp(1),
        comps: &comps,
    });
    let _ = w.write(KalpaCmd::Remove {
        target: EntityTarget::Temp(1),
        comp: HandleId(1),
    });
    let _ = w.write(KalpaCmd::InsertRes { comp: comps[0] });
    let _ = w.write(KalpaCmd::RemoveRes { res: HandleId(3) });
    let _ = w.write(KalpaCmd::SetState {
        state: HandleId(4),
        next_variant: 2,
        force: true,
    });
    let _ = w.write(KalpaCmd::Trigger {
        target: EntityTarget::Existing(EntityBits(99)),
        event: HandleId(5),
        bytes: c_odd,
    });
    let _ = w.write(KalpaCmd::SendMsg {
        msg: HandleId(6),
        bytes: c_odd,
    });
    let _ = w.write(KalpaCmd::Observe {
        target: EntityTarget::Temp(1),
        observer_idx: 2,
    });
    let _ = w.write(KalpaCmd::AddRelation {
        source: EntityTarget::Temp(1),
        target: EntityTarget::Existing(EntityBits(99)),
        rel: HandleId(7),
    });
    let _ = w.write(KalpaCmd::RemoveRelation {
        source: EntityTarget::Temp(1),
        target: EntityTarget::Existing(EntityBits(99)),
        rel: HandleId(7),
    });
    let _ = w.write(KalpaCmd::DebugGizmo {
        kind: GIZMO_KIND_LINE,
        radius: 0.0,
        p0: [0.0, 1.0, 2.0],
        p1: [3.0, 4.0, 5.0],
        color: [1.0, 1.0, 1.0, 1.0],
    });
    let _ = w.write(KalpaCmd::Despawn {
        target: EntityTarget::Temp(1),
    });
}

fn bench_cmd_writer_mixed_frame_stream() -> BenchResult {
    let mut slab = Box::new(AlignedSlab::<16384>([0u8; 16384]));
    let c_small = [0x11u8; 12];
    let c_odd = [0x22u8; 7];
    let batch_bytes = [0x33u8; 16];

    let bytes_per_cycle = {
        let mut measure = AlignedSlab::<2048>([0u8; 2048]);
        let mut w = CmdWriter::new(&mut measure.0).ok();
        if let Some(ref mut writer) = w {
            emit_mixed_cycle(writer, &c_small, &c_odd, &batch_bytes);
            writer.cursor()
        } else {
            0
        }
    };

    run_bench(
        "cmd_writer_mixed_frame_stream",
        500,
        14,
        bytes_per_cycle,
        || {
            if let Ok(mut w) = CmdWriter::new(&mut slab.0) {
                emit_mixed_cycle(
                    &mut w,
                    black_box(&c_small),
                    black_box(&c_odd),
                    black_box(&batch_bytes),
                );
                black_box(w.written());
            }
        },
    )
}

fn bench_cmd_frame_decode_walk_64kib() -> BenchResult {
    let mut slab = Box::new(AlignedSlab::<65536>([0u8; 65536]));
    let c_small = [0x11u8; 12];
    let c_odd = [0x22u8; 7];
    let batch_bytes = [0x33u8; 16];

    let (written_len, record_count) = {
        let mut count = 0usize;
        let len = if let Ok(mut w) = CmdWriter::new(&mut slab.0) {
            while w.remaining() >= 1024 {
                emit_mixed_cycle(&mut w, &c_small, &c_odd, &batch_bytes);
                count += 14;
            }
            w.cursor()
        } else {
            0
        };
        (len, count)
    };
    let stream = &slab.0[..written_len];

    run_bench(
        "cmd_frame_decode_walk_64kib",
        200,
        record_count,
        written_len,
        || {
            let buf = black_box(stream);
            let mut off = 0usize;
            let mut acc = 0u64;
            while off + 16 <= buf.len() {
                let op = CmdOpcode::from_u8(buf[off]);
                let payload_len = read_u32_ne(buf, off + 4) as usize;
                let rec_len = 16 + ((payload_len + 15) & !15);
                if off + rec_len > buf.len() {
                    break;
                }
                if let Some(op) = op {
                    acc = acc.wrapping_add(u8::from(op) as u64 + payload_len as u64);
                }
                off += rec_len;
            }
            black_box(acc);
        },
    )
}

fn bench_inline_str_64_ascii_trunc() -> BenchResult {
    let input = "kalpa_ecs_runtime_component_identifier_exceeding_sixty_four_bytes_ascii_payload_0123456789";
    run_bench("inline_str_64_ascii_trunc", 50_000, 1, 64, || {
        let s = InlineStr::<64>::from_str_trunc(black_box(input));
        black_box(s);
    })
}

fn bench_inline_str_64_utf8_trunc() -> BenchResult {
    let input =
        "kalpa_संस्कृत_ééé_🦀🦀🦀_boundary_utf8_truncation_benchmark_string_exceeding_64_bytes";
    run_bench("inline_str_64_utf8_trunc", 50_000, 1, 64, || {
        let s = InlineStr::<64>::from_str_trunc(black_box(input));
        black_box(s);
    })
}

fn bench_inline_str_128_as_str_valid() -> BenchResult {
    let payload = "kalpa::sandbox::components::TransformVelocityLabel_valid_utf8_payload_100_bytes_0123456789abcdef0123";
    let s = InlineStr::<128>::from_str_trunc(payload);
    let byte_len = s.len as usize;
    run_bench("inline_str_128_as_str_valid", 50_000, 1, byte_len, || {
        let out = black_box(&s).as_str();
        black_box(out.len());
    })
}

fn bench_cmd_opcode_from_u8_sweep() -> BenchResult {
    run_bench("cmd_opcode_from_u8_sweep", 10_000, 256, 256, || {
        let mut hits = 0u32;
        for raw in 0u8..=255 {
            if let Some(op) = CmdOpcode::from_u8(black_box(raw)) {
                hits = hits.wrapping_add(u8::from(op) as u32);
            }
        }
        black_box(hits);
    })
}

fn main() {
    let results = [
        bench_cmd_writer_spawn_batch_1000(),
        bench_cmd_writer_insert_1000(),
        bench_cmd_writer_mixed_frame_stream(),
        bench_cmd_frame_decode_walk_64kib(),
        bench_inline_str_64_ascii_trunc(),
        bench_inline_str_64_utf8_trunc(),
        bench_inline_str_128_as_str_valid(),
        bench_cmd_opcode_from_u8_sweep(),
    ];

    println!("kalpa_abi wire benchmarks (warmup={WARMUP_BATCHES}, batches={SAMPLE_BATCHES})");
    println!(
        "{:<32} {:>10} {:>10} {:>10} {:>10} {:>14} {:>12}",
        "benchmark", "min(ns)", "med(ns)", "mean(ns)", "p95(ns)", "ops/sec", "MiB/sec"
    );
    println!("{}", "-".repeat(104));
    for r in results {
        println!(
            "{:<32} {:>10.2} {:>10.2} {:>10.2} {:>10.2} {:>14.1} {:>12.2}",
            r.name, r.min_ns, r.median_ns, r.mean_ns, r.p95_ns, r.ops_per_sec, r.mib_per_sec
        );
    }
}
