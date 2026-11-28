#![forbid(unsafe_code)]
//! Opt-in `hotpath` CPU & allocation profiling harness for `kalpa_cli`.
//!
//! Run with:
//! `cargo test --profile profiling -p kalpa_cli --features profiling -- --nocapture`
//! `cargo test --profile profiling -p kalpa_cli --features profiling-alloc -- --nocapture`

#[cfg(feature = "profiling")]
mod prof {
    use std::fs;
    use std::path::PathBuf;

    use kalpa_cli::scaffold::{
        KalpaDepSource, ScaffoldOptions, TemplateKind, detect_kalpa_workspace_root,
        scaffold_project,
    };
    use kalpa_cli::templates::render_template_files;
    use kalpa_cli::workflow::{cmd_fmt, cmd_lint, cmd_transpile};

    #[cfg(feature = "profiling-alloc")]
    #[global_allocator]
    static ALLOC: hotpath::CountingAllocator = hotpath::CountingAllocator::new();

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
            name: "prof-game".to_string(),
            target_dir,
            template,
            dep_source,
            init_git: false,
            force: true,
            is_init: false,
        }
    }

    #[test]
    fn hotpath_profile_cli_operations() {
        let _guard = hotpath::HotpathGuardBuilder::new("kalpa_cli").build();

        let base = std::env::temp_dir().join(format!("kalpa_cli_hotpath_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let scripts_dir = base.join("scripts");
        let nested_dir = scripts_dir.join("gameplay");
        let out_dir = base.join("generated");
        fs::create_dir_all(&nested_dir).expect("mkdir nested");
        fs::create_dir_all(&out_dir).expect("mkdir out");

        for template in [
            TemplateKind::ThreeD,
            TemplateKind::Hud,
            TemplateKind::Headless,
        ] {
            for _ in 0..20 {
                let opts = make_opts(template, base.join("unused"));
                let _ = render_template_files(&opts);
            }
            let proj_dir = base.join(format!("proj_{}", template.as_str()));
            for _ in 0..5 {
                let _ = fs::remove_dir_all(&proj_dir);
                let opts = make_opts(template, proj_dir.clone());
                let _ = scaffold_project(&opts).expect("scaffold_project");
            }
        }

        let templates = [
            TemplateKind::ThreeD,
            TemplateKind::Hud,
            TemplateKind::Headless,
        ];
        for idx in 0..8usize {
            let opts = make_opts(templates[idx % templates.len()], base.join("unused"));
            let files = render_template_files(&opts);
            let kratu_src = &files
                .iter()
                .find(|f| f.rel_path == std::path::Path::new("assets/scripts/main.kratu"))
                .expect("main.kratu")
                .contents;
            let dest_dir = if idx % 2 == 0 {
                &scripts_dir
            } else {
                &nested_dir
            };
            fs::write(dest_dir.join(format!("mod_{idx}.kratu")), kratu_src).expect("write script");
        }

        let scripts_arg = scripts_dir.to_string_lossy().into_owned();
        let out_arg = out_dir.to_string_lossy().into_owned();

        for _ in 0..10 {
            cmd_fmt(vec!["--check".into(), scripts_arg.clone()]).expect("fmt --check");
            cmd_lint(vec!["--quiet".into(), scripts_arg.clone()]).expect("lint --quiet");
        }
        for _ in 0..3 {
            cmd_transpile(vec![
                "--check".into(),
                "--quiet".into(),
                scripts_arg.clone(),
            ])
            .expect("transpile --check");
            cmd_transpile(vec![
                "--quiet".into(),
                "--out-dir".into(),
                out_arg.clone(),
                scripts_arg.clone(),
            ])
            .expect("transpile --out-dir");
        }

        let _ = fs::remove_dir_all(&base);
    }
}
