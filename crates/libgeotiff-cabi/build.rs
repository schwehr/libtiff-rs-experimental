// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Build script configuring SONAME, hardening flags, and DEF exports for `libgeotiff-cabi`.

use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=libgeotiff.map");
    println!("cargo:rerun-if-changed=libgeotiff.exports");
    println!("cargo:rerun-if-changed=geotiff.def");

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();

    if matches!(
        target_os.as_str(),
        "linux" | "android" | "freebsd" | "openbsd" | "netbsd" | "dragonfly"
    ) {
        println!("cargo:rustc-cdylib-link-arg=-Wl,-soname,libgeotiff.so.5");
        println!("cargo:rustc-cdylib-link-arg=-Wl,-z,relro,-z,now");
        println!("cargo:rustc-cdylib-link-arg=-Wl,-z,noexecstack");
    } else if target_os == "macos" {
        let manifest_dir = env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| ".".to_string());
        let exports_path = PathBuf::from(manifest_dir).join("libgeotiff.exports");
        println!("cargo:rustc-cdylib-link-arg=-Wl,-install_name,@rpath/libgeotiff.5.dylib");
        println!("cargo:rustc-cdylib-link-arg=-Wl,-compatibility_version,5.0");
        println!("cargo:rustc-cdylib-link-arg=-Wl,-current_version,5.2.3");
        println!(
            "cargo:rustc-cdylib-link-arg=-Wl,-exported_symbols_list,{}",
            exports_path.display()
        );
    } else if target_os == "windows" {
        let manifest_dir = env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| ".".to_string());
        let def_path = PathBuf::from(manifest_dir).join("geotiff.def");
        if target_env == "msvc" {
            println!("cargo:rustc-cdylib-link-arg=/DEF:{}", def_path.display());
        } else {
            println!("cargo:rustc-cdylib-link-arg={}", def_path.display());
        }
    }
}
