use std::env;

fn main() {
    let sources = [
        "src/sha256.c",
        "src/dict.c",
        "src/ac.c",
        "src/pack.c",
        "src/decode.c",
        "src/train.c",
        "src/rank_data.c",
    ];
    println!("cargo:rerun-if-changed=include/greedyspeedy.h");
    println!("cargo:rerun-if-changed=src/gs_internal.h");
    println!("cargo:rerun-if-changed=src/rank_internal.h");
    println!("cargo:rerun-if-changed=src/unicode_tables.h");
    for source in sources {
        println!("cargo:rerun-if-changed={source}");
    }

    let mut build = cc::Build::new();
    build
        .include("include")
        .include("src")
        .opt_level(3)
        .warnings(false);
    for source in sources {
        build.file(source);
    }
    if !cfg!(target_env = "msvc") {
        build.flag_if_supported("-std=c11");
    }
    build.compile("greedyspeedy");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "windows" {
        println!("cargo:rustc-link-lib=pthread");
        println!("cargo:rustc-link-lib=m");
    }
}
