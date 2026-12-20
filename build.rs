use std::env;
use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let build_dir = manifest_dir.join("build");

    println!("cargo:rerun-if-changed=include/vkhost.h");
    println!("cargo:rerun-if-changed=src/vkhost.c");
    println!("cargo:rerun-if-changed=CMakeLists.txt");
    println!("cargo:rustc-link-search=native={}", build_dir.display());
    println!("cargo:rustc-link-lib=dylib=little_vk");

    #[cfg(target_os = "linux")]
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}", build_dir.display());
}
