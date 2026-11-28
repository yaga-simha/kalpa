#![forbid(unsafe_code)]
#![allow(missing_docs)]
//! Criterion microbenchmarks for `kalpa_cli`: template rendering, project scaffolding,
//! and Kratu workflow script discovery / formatting / linting / transpilation throughput.

use std::fs;
use std::hint::black_box;
use std::path::PathBuf;

use criterion::{BatchSize, Criterion, Throughput, criterion_group, criterion_main};
use kalpa_cli::scaffold::{
    KalpaDepSource, ScaffoldOptions, TemplateKind, detect_kalpa_workspace_root, scaffold_project,
};
use kalpa_cli::templates::render_template_files;
use kalpa_cli::workflow::{cmd_fmt, cmd_lint, cmd_transpile, collect_kratu_files};

fn make_opts(template: TemplateKind, target_dir: PathBuf) -> ScaffoldOptions {
    let dep_source = detect_kalpa_workspace_root()
        .map(KalpaDepSource::Path)
        .unwrap_or_else(|| KalpaDepSource::Git {
            url: "https://example.com/kalpa.git".to_string(),
            branch: Some("main".to_string()),
            rev: None,
            tag: None,
        });
    ScaffoldOptions {
        name: "bench-game".to_string(),
        target_dir,
        template,
        dep_source,
        init_git: false,
        force: true,
        is_init: false,
    }
}

fn bench_render_templates(c: &mut Criterion) {
    let mut group = c.benchmark_group("templates");
    for template in [
        TemplateKind::ThreeD,
        TemplateKind::Hud,
        TemplateKind::Headless,
    ] {
        let opts = make_opts(template, PathBuf::from("/tmp/kalpa_bench_unused"));
        group.bench_function(format!("render_{}", template.as_str()), |b| {
            b.iter(|| black_box(render_template_files(black_box(&opts))));
        });
    }
    group.finish();
}

fn bench_scaffold_project(c: &mut Criterion) {
    let base =
        std::env::temp_dir().join(format!("kalpa_cli_bench_scaffold_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    fs::create_dir_all(&base).expect("create scaffold bench temp dir");

    let mut group = c.benchmark_group("scaffold");
    for template in [
        TemplateKind::ThreeD,
        TemplateKind::Hud,
        TemplateKind::Headless,
    ] {
        let proj_dir = base.join(format!("proj_{}", template.as_str()));
        let opts = make_opts(template, proj_dir.clone());
        group.bench_function(format!("project_{}", template.as_str()), |b| {
            b.iter_batched(
                || {
                    let _ = fs::remove_dir_all(&proj_dir);
                },
                |()| black_box(scaffold_project(black_box(&opts)).expect("scaffold_project")),
                BatchSize::SmallInput,
            );
        });
    }
    group.finish();

    let _ = fs::remove_dir_all(&base);
}

fn bench_workflow_batch(c: &mut Criterion) {
    let base =
        std::env::temp_dir().join(format!("kalpa_cli_bench_workflow_{}", std::process::id()));
    let _ = fs::remove_dir_all(&base);
    let scripts_dir = base.join("scripts");
    let nested_dir = scripts_dir.join("gameplay");
    let target_ignored = scripts_dir.join("target");
    let git_ignored = scripts_dir.join(".git");
    let out_dir = base.join("generated");
    fs::create_dir_all(&nested_dir).expect("create nested scripts dir");
    fs::create_dir_all(&target_ignored).expect("create ignored target dir");
    fs::create_dir_all(&git_ignored).expect("create ignored .git dir");
    fs::create_dir_all(&out_dir).expect("create out dir");

    let templates = [
        TemplateKind::ThreeD,
        TemplateKind::Hud,
        TemplateKind::Headless,
    ];
    let script_count = 8usize;
    for idx in 0..script_count {
        let template = templates[idx % templates.len()];
        let opts = make_opts(template, base.join("unused"));
        let files = render_template_files(&opts);
        let kratu_src = &files
            .iter()
            .find(|f| f.rel_path == std::path::Path::new("assets/scripts/main.kratu"))
            .expect("main.kratu present")
            .contents;
        let dest_dir = if idx % 2 == 0 {
            &scripts_dir
        } else {
            &nested_dir
        };
        fs::write(dest_dir.join(format!("mod_{idx}.kratu")), kratu_src)
            .expect("write bench kratu script");
    }
    // Ignored files that `collect_kratu_files` must skip.
    fs::write(target_ignored.join("ignored.kratu"), "invalid kratu").expect("write target file");
    fs::write(git_ignored.join("ignored.kratu"), "invalid kratu").expect("write git file");

    let scripts_arg = scripts_dir.to_string_lossy().into_owned();
    let out_arg = out_dir.to_string_lossy().into_owned();

    let mut group = c.benchmark_group("workflow");
    group.throughput(Throughput::Elements(script_count as u64));

    group.bench_function("discover_scripts", |b| {
        b.iter(|| {
            let mut found = Vec::with_capacity(script_count);
            collect_kratu_files(black_box(&scripts_dir), &mut found).expect("collect");
            black_box(found)
        });
    });

    group.bench_function("fmt_check_batch", |b| {
        b.iter(|| {
            cmd_fmt(vec!["--check".to_string(), scripts_arg.clone()]).expect("fmt --check");
        });
    });

    group.bench_function("lint_batch", |b| {
        b.iter(|| {
            cmd_lint(vec!["--quiet".to_string(), scripts_arg.clone()]).expect("lint --quiet");
        });
    });

    group.bench_function("transpile_check_batch", |b| {
        b.iter(|| {
            cmd_transpile(vec![
                "--check".to_string(),
                "--quiet".to_string(),
                scripts_arg.clone(),
            ])
            .expect("transpile --check");
        });
    });

    group.bench_function("transpile_out_dir_batch", |b| {
        b.iter(|| {
            cmd_transpile(vec![
                "--quiet".to_string(),
                "--out-dir".to_string(),
                out_arg.clone(),
                scripts_arg.clone(),
            ])
            .expect("transpile --out-dir");
        });
    });

    group.finish();
    let _ = fs::remove_dir_all(&base);
}

criterion_group!(
    benches,
    bench_render_templates,
    bench_scaffold_project,
    bench_workflow_batch
);
criterion_main!(benches);
