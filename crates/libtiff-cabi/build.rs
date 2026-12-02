// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Build script configuring shared-library `SONAME`, `install_name`, and `.def` linker flags
//! while preserving `scripts/versioned_cc.sh` `--version-script` compatibility.

use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=libtiff.map");
    println!("cargo:rerun-if-changed=libtiff.exports");
    println!("cargo:rerun-if-changed=tiff.def");
    println!("cargo:rerun-if-changed=libtiff-4.pc.in");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = std::env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap_or_default());

    if target_os == "windows" {
        let def_path = manifest_dir.join("tiff.def");
        if target_env == "msvc" {
            println!("cargo:rustc-cdylib-link-arg=/DEF:{}", def_path.display());
        } else {
            println!("cargo:rustc-cdylib-link-arg={}", def_path.display());
        }
    } else if matches!(target_os.as_str(), "macos" | "ios" | "tvos" | "watchos") {
        let exports_path = manifest_dir.join("libtiff.exports");
        println!("cargo:rustc-cdylib-link-arg=-Wl,-install_name,@rpath/libtiff.6.dylib");
        println!(
            "cargo:rustc-cdylib-link-arg=-Wl,-exported_symbols_list,{}",
            exports_path.display()
        );
        println!("cargo:rustc-cdylib-link-arg=-Wl,-compatibility_version,7.0");
        println!("cargo:rustc-cdylib-link-arg=-Wl,-current_version,7.2");
    } else if std::env::var("CARGO_CFG_TARGET_FAMILY")
        .unwrap_or_default()
        .split(',')
        .any(|f| f == "unix")
    {
        println!("cargo:rustc-cdylib-link-arg=-Wl,-soname,libtiff.so.6");
        println!("cargo:rustc-cdylib-link-arg=-Wl,-z,relro");
        println!("cargo:rustc-cdylib-link-arg=-Wl,-z,now");
        println!("cargo:rustc-cdylib-link-arg=-Wl,-z,noexecstack");
    }
}
