fn main() {
    #[cfg(target_os = "windows")]
    build_windows();

    #[cfg(not(target_os = "windows"))]
    tauri_build::build();
}

/// The Tauri-linked unit-test executable imports `TaskDialogIndirect`. Unlike
/// the desktop binary, Cargo's test harness does not receive Tauri's Common
/// Controls v6 manifest automatically, so Windows loads comctl32 v5 and aborts
/// before the first test with STATUS_ENTRYPOINT_NOT_FOUND.
#[cfg(target_os = "windows")]
fn build_windows() {
    let manifest = std::path::PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap())
        .join("windows-common-controls.manifest");
    println!("cargo:rerun-if-changed={}", manifest.display());

    // Keep Tauri's icon/version resource, but omit its manifest resource so
    // the same explicit linker manifest can serve both the desktop executable
    // and Cargo's unit-test harness without a duplicate resource at release
    // link time.
    let windows = tauri_build::WindowsAttributes::new_without_app_manifest();
    let attributes = tauri_build::Attributes::new().windows_attributes(windows);
    tauri_build::try_build(attributes).expect("failed to run Tauri build script");

    println!("cargo:rustc-link-arg=/MANIFEST:EMBED");
    println!("cargo:rustc-link-arg=/MANIFESTINPUT:{}", manifest.display());
}
