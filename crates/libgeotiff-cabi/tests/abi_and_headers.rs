// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! ABI layout, header SPDX verification, and cross-OS C11/C++20 compile+link+run integration tests.

// FFI test callbacks require `unsafe extern "C" fn` declarations documented inline.
#![allow(unsafe_code)]

use std::collections::BTreeMap;
use std::ffi::{OsStr, c_void};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

use geotiff::abi_types::{
    AbiFieldDescriptor, AbiLayoutDescriptor, AbiValidationError, CplErr, GeoKey, GeoKeyId,
    GtifDefn, GtifDefnNoTowgs84, Gtiff, GtiffFlags, KeyEntry, KeyHeader, KeyInfo, MapSys,
    ModelType, RasterType, SimpleTagType, StKey, StTiff, TagType, TagTypeRaw, TempKeyData,
    TiffMethod, gtiff_size_at,
};

static CARGO_BUILD_LOCK: Mutex<()> = Mutex::new(());

fn workspace_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates/")
        .parent()
        .expect("workspace root")
        .to_path_buf()
}

fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn target_profile_dir(out_dir: &Path) -> PathBuf {
    if let Ok(exe) = std::env::current_exe()
        && let Some(profile_dir) = exe.parent().and_then(Path::parent)
        && profile_dir.is_dir()
    {
        return profile_dir.to_path_buf();
    }
    let _ = out_dir;
    workspace_root().join("target/debug")
}

#[cfg(unix)]
fn find_clang() -> (String, String) {
    let mut cc = String::from("cc");
    if let Ok(env_cc) = std::env::var("CC")
        && !env_cc.trim().is_empty()
        && Command::new(&env_cc).arg("--version").output().is_ok()
    {
        cc = env_cc;
    } else {
        for cand in [
            "/usr/bin/clang-21",
            "clang-21",
            "/usr/bin/clang",
            "clang",
            "/usr/bin/gcc",
            "gcc",
            "cc",
        ] {
            if Command::new(cand).arg("--version").output().is_ok() {
                cc = cand.to_string();
                break;
            }
        }
    }
    let mut cxx = String::from("c++");
    if let Ok(env_cxx) = std::env::var("CXX")
        && !env_cxx.trim().is_empty()
        && Command::new(&env_cxx).arg("--version").output().is_ok()
    {
        cxx = env_cxx;
    } else {
        for cand in [
            "/usr/bin/clang++-21",
            "clang++-21",
            "/usr/bin/clang++",
            "clang++",
            "/usr/bin/g++",
            "g++",
            "c++",
        ] {
            if Command::new(cand).arg("--version").output().is_ok() {
                cxx = cand.to_string();
                break;
            }
        }
    }
    (cc, cxx)
}

#[cfg(windows)]
enum WinToolchain {
    MsvcCl(String),
    ClangGnu(String, String),
}

#[cfg(windows)]
fn is_msvc_cl_name(cc: &str) -> bool {
    let base = Path::new(cc)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(cc)
        .to_ascii_lowercase();
    matches!(base.as_str(), "cl" | "cl.exe" | "clang-cl" | "clang-cl.exe")
}

#[cfg(windows)]
fn detect_win_toolchain() -> WinToolchain {
    let env_cc = std::env::var("CC").ok().filter(|s| !s.trim().is_empty());
    let env_cxx = std::env::var("CXX").ok().filter(|s| !s.trim().is_empty());

    if cfg!(target_env = "gnu") {
        if let Some(ref cc) = env_cc
            && !is_msvc_cl_name(cc)
            && Command::new(cc).arg("--version").output().is_ok()
        {
            let cxx = env_cxx
                .filter(|c| Command::new(c).arg("--version").output().is_ok())
                .unwrap_or_else(|| {
                    if cc.contains("clang") {
                        "clang++".to_string()
                    } else {
                        "g++".to_string()
                    }
                });
            return WinToolchain::ClangGnu(cc.clone(), cxx);
        }
        for (cc, cxx) in [
            ("clang", "clang++"),
            ("gcc", "g++"),
            ("x86_64-w64-mingw32-gcc", "x86_64-w64-mingw32-g++"),
            ("cc", "c++"),
        ] {
            if Command::new(cc).arg("--version").output().is_ok() {
                return WinToolchain::ClangGnu(cc.to_string(), cxx.to_string());
            }
        }
        panic!("no Windows GNU C/C++ compiler found (tried CC/CXX, clang, gcc)");
    }

    if let Some(ref cc) = env_cc {
        if is_msvc_cl_name(cc) && Command::new(cc).arg("/help").output().is_ok() {
            return WinToolchain::MsvcCl(cc.clone());
        }
        if Command::new(cc).arg("--version").output().is_ok() {
            let cxx = env_cxx
                .filter(|c| Command::new(c).arg("--version").output().is_ok())
                .unwrap_or_else(|| "clang++".to_string());
            return WinToolchain::ClangGnu(cc.clone(), cxx);
        }
    }
    for cc in ["clang-cl", "cl"] {
        if Command::new(cc).arg("/help").output().is_ok() {
            return WinToolchain::MsvcCl(cc.to_string());
        }
    }
    for (cc, cxx) in [("clang", "clang++"), ("gcc", "g++")] {
        if Command::new(cc).arg("--version").output().is_ok() {
            return WinToolchain::ClangGnu(cc.to_string(), cxx.to_string());
        }
    }
    panic!("no Windows C/C++ compiler found (tried clang-cl, cl, clang, gcc)");
}

fn static_sys_libs() -> &'static [&'static str] {
    #[cfg(target_os = "linux")]
    {
        &["-lm", "-ldl", "-lpthread"]
    }
    #[cfg(target_os = "macos")]
    {
        &["-lm"]
    }
    #[cfg(all(unix, not(any(target_os = "linux", target_os = "macos"))))]
    {
        &["-lm", "-lpthread"]
    }
    #[cfg(all(windows, target_env = "msvc"))]
    {
        &[
            "ws2_32.lib",
            "userenv.lib",
            "bcrypt.lib",
            "ntdll.lib",
            "advapi32.lib",
        ]
    }
    #[cfg(all(windows, not(target_env = "msvc")))]
    {
        &["-lws2_32", "-luserenv", "-lbcrypt", "-lntdll", "-ladvapi32"]
    }
}

fn locate_shared_lib(profile_dir: &Path, stem: &str) -> Option<PathBuf> {
    let candidates: Vec<String> = if cfg!(windows) {
        vec![
            format!("{stem}.dll"),
            format!("lib{stem}.dll"),
            format!("lib{stem}_cabi.dll"),
        ]
    } else if cfg!(target_os = "macos") {
        vec![format!("lib{stem}.dylib"), format!("lib{stem}_cabi.dylib")]
    } else {
        vec![format!("lib{stem}.so"), format!("lib{stem}_cabi.so")]
    };
    candidates
        .into_iter()
        .map(|name| profile_dir.join(name))
        .find(|p| p.is_file())
}

fn locate_static_lib(profile_dir: &Path, stem: &str) -> Option<PathBuf> {
    let candidates: Vec<String> = if cfg!(windows) {
        vec![format!("{stem}.lib"), format!("lib{stem}.a")]
    } else {
        vec![format!("lib{stem}.a")]
    };
    candidates
        .into_iter()
        .map(|name| profile_dir.join(name))
        .find(|p| p.is_file())
}

#[cfg(windows)]
fn locate_win_import_lib(profile_dir: &Path, stem: &str) -> PathBuf {
    for name in [
        format!("{stem}.dll.lib"),
        format!("{stem}.lib"),
        format!("{stem}.dll.a"),
        format!("lib{stem}.dll.a"),
        format!("lib{stem}_cabi.dll.lib"),
        format!("lib{stem}_cabi.dll.a"),
    ] {
        let cand = profile_dir.join(name);
        if cand.is_file() {
            return cand;
        }
    }
    panic!(
        "expected Windows import library for {stem} in {}",
        profile_dir.display()
    );
}

fn ensure_package_libs(profile_dir: &Path, pkg: &str, stem: &str) -> (PathBuf, PathBuf) {
    if let (Some(shared), Some(static_lib)) = (
        locate_shared_lib(profile_dir, stem),
        locate_static_lib(profile_dir, stem),
    ) {
        return (shared, static_lib);
    }
    let _guard = CARGO_BUILD_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let (Some(shared), Some(static_lib)) = (
        locate_shared_lib(profile_dir, stem),
        locate_static_lib(profile_dir, stem),
    ) {
        return (shared, static_lib);
    }
    let cargo_bin = std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let parent = profile_dir.parent().unwrap_or(profile_dir);
    let (target_root, target_triple) = if !parent.join("CACHEDIR.TAG").exists()
        && !parent.join(".rustc_info.json").exists()
        && let Some(grandparent) = parent.parent()
        && (grandparent.join("CACHEDIR.TAG").exists()
            || grandparent.join(".rustc_info.json").exists())
    {
        (grandparent, parent.file_name().and_then(OsStr::to_str))
    } else {
        (parent, None)
    };
    let is_release = profile_dir.file_name() == Some(OsStr::new("release"));
    let mut cmd = Command::new(cargo_bin);
    cmd.current_dir(workspace_root())
        .env("CARGO_TARGET_DIR", target_root)
        .args(["build", "--offline", "-p", pkg]);
    if let Some(triple) = target_triple {
        cmd.args(["--target", triple]);
    }
    if is_release {
        cmd.arg("--release");
    }
    let out = cmd.output().expect("invoke cargo build");
    assert!(
        out.status.success(),
        "cargo build --offline -p {pkg} failed in {}:\nstdout:{}\nstderr:{}",
        profile_dir.display(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let shared = locate_shared_lib(profile_dir, stem).unwrap_or_else(|| {
        panic!(
            "expected built shared library for {pkg} in {}",
            profile_dir.display()
        )
    });
    let static_lib = locate_static_lib(profile_dir, stem).unwrap_or_else(|| {
        panic!(
            "expected built static library for {pkg} in {}",
            profile_dir.display()
        )
    });
    (shared, static_lib)
}

fn stage_soname_link(shared_lib: &Path, out_dir: &Path, stem: &str, soversion: &str) {
    #[cfg(target_os = "macos")]
    {
        let soname_link = out_dir.join(format!("lib{stem}.{soversion}.dylib"));
        let _ = std::fs::remove_file(&soname_link);
        std::os::unix::fs::symlink(shared_lib, &soname_link).expect("symlink macos dylib soname");
        let dev_link = out_dir.join(format!("lib{stem}.dylib"));
        let _ = std::fs::remove_file(&dev_link);
        std::os::unix::fs::symlink(&soname_link, &dev_link).expect("symlink macos dylib");
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        let soname_link = out_dir.join(format!("lib{stem}.so.{soversion}"));
        let _ = std::fs::remove_file(&soname_link);
        std::os::unix::fs::symlink(shared_lib, &soname_link).expect("symlink ELF soname");
        let dev_link = out_dir.join(format!("lib{stem}.so"));
        let _ = std::fs::remove_file(&dev_link);
        std::os::unix::fs::symlink(&soname_link, &dev_link).expect("symlink ELF .so");
    }
    #[cfg(windows)]
    {
        let _ = (stem, soversion);
        if let Some(fname) = shared_lib.file_name() {
            std::fs::copy(shared_lib, out_dir.join(fname)).expect("copy Windows DLL to out_dir");
        }
    }
}

fn runtime_link_arg(profile_dir: &Path, out_dir: &Path, shared: &Path, stem: &str) -> PathBuf {
    #[cfg(windows)]
    {
        let _ = (out_dir, shared);
        locate_win_import_lib(profile_dir, stem)
    }
    #[cfg(not(windows))]
    {
        let _ = (profile_dir, out_dir, stem);
        shared.to_path_buf()
    }
}

fn apply_profile_flag(cmd: &mut Command, compiler: &str) {
    if std::env::var_os("LLVM_PROFILE_FILE").is_some() && compiler.contains("clang") {
        cmd.arg("-fprofile-instr-generate");
    }
}

#[allow(clippy::too_many_arguments)]
fn compile_native(
    srcs: &[&Path],
    out_bin: &Path,
    includes: &[&Path],
    defs: &[&str],
    libs: &[&Path],
    extra_link_args: &[&str],
    rpaths: &[&Path],
    is_cpp: bool,
    compile_only: bool,
) {
    #[cfg(unix)]
    {
        let (cc, cxx) = find_clang();
        let compiler = if is_cpp { &cxx } else { &cc };
        let std_flag = if is_cpp { "-std=c++20" } else { "-std=c11" };
        let mut cmd = Command::new(compiler);
        cmd.args([std_flag, "-Wall", "-Wextra", "-Werror", "-pedantic"]);
        if !compile_only {
            apply_profile_flag(&mut cmd, compiler);
        }
        #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
        cmd.args(["-arch", "x86_64"]);
        for inc in includes {
            cmd.arg("-I").arg(inc);
        }
        for d in defs {
            cmd.arg(d);
        }
        if compile_only {
            cmd.arg("-c");
        }
        if is_cpp {
            cmd.args(["-x", "c++"]);
        }
        for s in srcs {
            cmd.arg(s);
        }
        if is_cpp && !compile_only && !libs.is_empty() {
            cmd.args(["-x", "none"]);
        }
        if !compile_only {
            for lib in libs {
                cmd.arg(lib);
            }
            for rp in rpaths {
                cmd.arg(format!("-Wl,-rpath,{}", rp.display()));
            }
            for arg in extra_link_args {
                cmd.arg(arg);
            }
        }
        let out = cmd
            .arg("-o")
            .arg(out_bin)
            .output()
            .expect("invoke Unix C/C++ compiler");
        assert!(
            out.status.success(),
            "{compiler} ({std_flag}) failed for {srcs:?}:\nstdout:{}\nstderr:{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    #[cfg(windows)]
    {
        let _ = rpaths;
        match detect_win_toolchain() {
            WinToolchain::MsvcCl(cc) => {
                let mut cmd = Command::new(&cc);
                cmd.args([
                    "/nologo",
                    "/W4",
                    "/WX",
                    "/D_CRT_SECURE_NO_WARNINGS",
                    if is_cpp { "/std:c++20" } else { "/std:c11" },
                ]);
                for inc in includes {
                    cmd.arg(format!("/I{}", inc.display()));
                }
                for d in defs {
                    cmd.arg(d);
                }
                if compile_only {
                    cmd.arg("/c");
                    cmd.arg(format!("/Fo{}", out_bin.display()));
                } else {
                    cmd.arg(format!("/Fe{}", out_bin.display()));
                }
                for s in srcs {
                    if is_cpp {
                        cmd.arg(format!("/Tp{}", s.display()));
                    } else {
                        cmd.arg(s);
                    }
                }
                if !compile_only {
                    cmd.arg("/link");
                    for lib in libs {
                        cmd.arg(lib);
                    }
                    for arg in extra_link_args {
                        if !matches!(*arg, "-lm" | "-ldl" | "-lpthread") {
                            cmd.arg(arg);
                        }
                    }
                }
                let out = cmd.output().expect("invoke MSVC cl/clang-cl");
                assert!(
                    out.status.success(),
                    "{cc} failed:\nstdout:{}\nstderr:{}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
            }
            WinToolchain::ClangGnu(cc, cxx) => {
                let compiler = if is_cpp { cxx } else { cc };
                let mut cmd = Command::new(&compiler);
                cmd.args([
                    if is_cpp { "-std=c++20" } else { "-std=c11" },
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                ]);
                for inc in includes {
                    cmd.arg("-I").arg(inc);
                }
                for d in defs {
                    cmd.arg(d);
                }
                if compile_only {
                    cmd.arg("-c");
                }
                if is_cpp {
                    cmd.args(["-x", "c++"]);
                }
                for s in srcs {
                    cmd.arg(s);
                }
                if is_cpp {
                    cmd.args(["-x", "none"]);
                }
                if !compile_only {
                    for lib in libs {
                        cmd.arg(lib);
                    }
                    for arg in extra_link_args {
                        if !matches!(*arg, "-ldl" | "-lpthread") {
                            cmd.arg(arg);
                        }
                    }
                }
                let out = cmd
                    .arg("-o")
                    .arg(out_bin)
                    .output()
                    .expect("invoke MinGW C/C++ compiler");
                assert!(
                    out.status.success(),
                    "{compiler} failed:\nstdout:{}\nstderr:{}",
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
            }
        }
    }
}

fn verify_struct_layout(
    structs: &BTreeMap<String, (usize, usize)>,
    offsets: &BTreeMap<String, usize>,
    c_name: &str,
    expected_layout: AbiLayoutDescriptor,
    expected_fields: &[AbiFieldDescriptor],
) {
    let &(sz, al) = structs
        .get(c_name)
        .unwrap_or_else(|| panic!("missing S {c_name} in probe_headers output"));
    assert_eq!(
        (sz, al),
        (expected_layout.size, expected_layout.align),
        "layout mismatch for C struct {c_name}"
    );
    for f in expected_fields {
        let key = format!("{c_name}.{}", f.name);
        let &off = offsets
            .get(&key)
            .unwrap_or_else(|| panic!("missing O {key} in probe_headers output"));
        assert_eq!(off, f.offset, "offset mismatch for {key}");
    }
}

fn verify_probe_headers_output(stdout: &str, expect_disable_towgs84: bool, check_link_size: bool) {
    let mut macros = BTreeMap::<String, String>::new();
    let mut structs = BTreeMap::<String, (usize, usize)>::new();
    let mut offsets = BTreeMap::<String, usize>::new();

    for line in stdout.lines() {
        if let Some(rest) = line.strip_prefix("M ")
            && let Some((k, v)) = rest.split_once('=')
        {
            macros.insert(k.to_string(), v.to_string());
        } else if let Some(rest) = line.strip_prefix("S ") {
            let parts: Vec<&str> = rest.split_whitespace().collect();
            assert_eq!(parts.len(), 3, "malformed S line: {line}");
            let sz: usize = parts[1]
                .strip_prefix("size=")
                .expect("size=")
                .parse()
                .expect("usize");
            let al: usize = parts[2]
                .strip_prefix("align=")
                .expect("align=")
                .parse()
                .expect("usize");
            structs.insert(parts[0].to_string(), (sz, al));
        } else if let Some(rest) = line.strip_prefix("O ")
            && let Some((k, v)) = rest.split_once('=')
        {
            offsets.insert(k.to_string(), v.parse().expect("offset usize"));
        }
    }

    assert_eq!(
        macros
            .get("GEO_NORMALIZE_DISABLE_TOWGS84")
            .map(String::as_str),
        Some(if expect_disable_towgs84 { "1" } else { "0" })
    );
    assert_eq!(
        macros.get("HAVE_TIFFClientOpenExt").map(String::as_str),
        Some("1")
    );

    verify_struct_layout(
        &structs,
        &offsets,
        "TIFFMethod",
        TiffMethod::layout_descriptor(),
        &TiffMethod::field_offsets(),
    );
    verify_struct_layout(
        &structs,
        &offsets,
        "GeoKey",
        GeoKey::layout_descriptor(),
        &GeoKey::field_offsets(),
    );
    verify_struct_layout(
        &structs,
        &offsets,
        "KeyEntry",
        KeyEntry::layout_descriptor(),
        &KeyEntry::field_offsets(),
    );
    verify_struct_layout(
        &structs,
        &offsets,
        "KeyHeader",
        KeyHeader::layout_descriptor(),
        &KeyHeader::field_offsets(),
    );
    verify_struct_layout(
        &structs,
        &offsets,
        "TempKeyData",
        TempKeyData::layout_descriptor(),
        &TempKeyData::field_offsets(),
    );
    verify_struct_layout(
        &structs,
        &offsets,
        "GTIF",
        Gtiff::layout_descriptor(),
        &Gtiff::field_offsets(),
    );
    verify_struct_layout(
        &structs,
        &offsets,
        "KeyInfo",
        KeyInfo::layout_descriptor(),
        &KeyInfo::field_offsets(),
    );
    verify_struct_layout(
        &structs,
        &offsets,
        "ST_KEY",
        StKey::layout_descriptor(),
        &StKey::field_offsets(),
    );
    verify_struct_layout(
        &structs,
        &offsets,
        "ST_TIFF",
        StTiff::layout_descriptor(),
        &StTiff::field_offsets(),
    );

    if expect_disable_towgs84 {
        let mut expected_no_towgs: Vec<AbiFieldDescriptor> =
            GtifDefn::field_offsets()[..13].to_vec();
        let tail = [
            ("ProjCode", GtifDefnNoTowgs84::OFFSET_PROJ_CODE),
            ("Projection", GtifDefnNoTowgs84::OFFSET_PROJECTION),
            ("CTProjection", GtifDefnNoTowgs84::OFFSET_CT_PROJECTION),
            ("nParms", GtifDefnNoTowgs84::OFFSET_N_PARMS),
            ("ProjParm", GtifDefnNoTowgs84::OFFSET_PROJ_PARM),
            ("ProjParmId", GtifDefnNoTowgs84::OFFSET_PROJ_PARM_ID),
            ("MapSys", GtifDefnNoTowgs84::OFFSET_MAP_SYS),
            ("Zone", GtifDefnNoTowgs84::OFFSET_ZONE),
            ("DefnSet", GtifDefnNoTowgs84::OFFSET_DEFN_SET),
        ];
        for (name, offset) in tail {
            expected_no_towgs.push(AbiFieldDescriptor {
                name,
                offset,
                size: 0,
            });
        }
        verify_struct_layout(
            &structs,
            &offsets,
            "GTIFDefn",
            GtifDefnNoTowgs84::layout_descriptor(),
            &expected_no_towgs,
        );
        assert!(!offsets.contains_key("GTIFDefn.TOWGS84"));
        assert!(!offsets.contains_key("GTIFDefn.TOWGS84Count"));
    } else {
        verify_struct_layout(
            &structs,
            &offsets,
            "GTIFDefn",
            GtifDefn::layout_descriptor(),
            &GtifDefn::field_offsets(),
        );
    }

    if check_link_size {
        assert!(stdout.contains("G _gtiff_size=0,1,2,4,8,1,4,8,1,2,4,1"));
        let expected: Vec<String> = (0..12)
            .map(|i| gtiff_size_at(i).expect("0..12").to_string())
            .collect();
        assert!(stdout.contains(&format!("G _gtiff_size={}", expected.join(","))));
    }
}

#[test]
fn spdx_headers_present_across_headers_and_crate() {
    let root = workspace_root();
    let geo_inc = root.join("include/geotiff");
    let mut header_count = 0usize;
    for entry in std::fs::read_dir(&geo_inc).expect("read include/geotiff") {
        let path = entry.expect("dir entry").path();
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        assert!(
            ext == "h" || ext == "inc",
            "unexpected file in include/geotiff: {path:?}"
        );
        let content = std::fs::read_to_string(&path).expect("read header");
        let top: String = content.lines().take(10).collect::<Vec<_>>().join("\n");
        assert!(
            top.contains("SPDX-License-Identifier: Apache-2.0"),
            "missing SPDX in {}",
            path.display()
        );
        header_count += 1;
    }
    assert_eq!(header_count, 23);

    for rel in [
        "Cargo.toml",
        "build.rs",
        "libgeotiff.map",
        "libgeotiff.exports",
        "geotiff.def",
        "libgeotiff.pc.in",
    ] {
        let path = crate_dir().join(rel);
        let content = std::fs::read_to_string(&path).expect("read crate file");
        let top: String = content.lines().take(10).collect::<Vec<_>>().join("\n");
        assert!(
            top.contains("SPDX-License-Identifier: Apache-2.0"),
            "missing SPDX in {rel}"
        );
    }
}

#[test]
fn abi_types_full_descriptors_and_validators() {
    // SAFETY: Test-only dummy C callback adhering to `GTGetFunction` signature.
    unsafe extern "C" fn dummy_get(
        _: *mut geotiff::abi_types::Tiff,
        _: u16,
        _: *mut i32,
        _: *mut c_void,
    ) -> i32 {
        0
    }
    // SAFETY: Test-only dummy C callback adhering to `GTSetFunction` signature.
    unsafe extern "C" fn dummy_set(
        _: *mut geotiff::abi_types::Tiff,
        _: u16,
        _: i32,
        _: *mut c_void,
    ) -> i32 {
        0
    }
    // SAFETY: Test-only dummy C callback adhering to `GTTypeFunction` signature.
    unsafe extern "C" fn dummy_type(_: *mut geotiff::abi_types::Tiff, _: u16) -> TagTypeRaw {
        TagTypeRaw(11)
    }

    assert_eq!(gtiff_size_at(2), Some(2));
    assert_eq!(gtiff_size_at(99), None);

    assert_eq!(CplErr::from_raw(0), Ok(CplErr::None));
    assert_eq!(CplErr::from_raw(1), Ok(CplErr::Log));
    assert_eq!(CplErr::from_raw(2), Ok(CplErr::Warning));
    assert_eq!(CplErr::from_raw(3), Ok(CplErr::Failure));
    assert_eq!(CplErr::from_raw(4), Ok(CplErr::Fatal));
    assert!(CplErr::from_raw(9).is_err());
    assert_eq!(CplErr::Warning.as_raw(), 2);

    for raw in 1..=11 {
        let tt = TagType::from_raw(raw).expect("valid TagType");
        assert_eq!(tt.as_raw(), raw);
        assert_eq!(Some(tt.element_size()), gtiff_size_at(raw as usize));
        let wrapped = TagTypeRaw::from(tt);
        assert_eq!(wrapped.try_into_type(), Ok(tt));
    }
    assert!(TagType::from_raw(99).is_err());
    assert!(TagTypeRaw(99).try_into_type().is_err());

    assert_eq!(GtiffFlags::FileOpen.bit(), 1);
    assert_eq!(GtiffFlags::FileModified.bit(), 2);

    for id in [1024_u32, 1025, 2048, 3072, 4096] {
        let g = GeoKeyId::from_raw(id);
        assert_eq!(g.as_raw(), id);
        let _ = g.is_reserved_standard();
        let _ = g.is_private();
    }
    assert!(!GeoKeyId::from_raw(1).is_reserved_standard());
    assert!(!GeoKeyId::from_raw(70_000).is_private());
    assert!(GeoKeyId(1024).is_reserved_standard());
    assert!(GeoKeyId(32768).is_private());

    for raw in 1..=3 {
        let st = SimpleTagType::from_raw(raw).expect("valid simple tag type");
        assert_eq!(st.as_raw(), raw);
    }
    assert!(SimpleTagType::from_raw(4).is_err());

    for raw in 1..=3 {
        let mt = ModelType::from_raw(raw).expect("valid model type");
        assert_eq!(mt.as_raw(), raw);
    }
    assert!(ModelType::from_raw(99).is_err());

    for raw in 1..=2 {
        let rt = RasterType::from_raw(raw).expect("valid raster type");
        assert_eq!(rt.as_raw(), raw);
    }
    assert!(RasterType::from_raw(99).is_err());

    for raw in [-9004, -9003, -9002, -9001] {
        let ms = MapSys::from_raw(raw).expect("valid mapsys");
        assert_eq!(ms.as_raw(), raw);
    }
    assert!(MapSys::from_raw(0).is_err());

    let tm_layout = TiffMethod::layout_descriptor();
    assert_eq!(tm_layout.size, 3 * std::mem::size_of::<usize>());
    assert_eq!(TiffMethod::field_offsets().len(), 3);
    assert!(TiffMethod::new_validated(None, Some(dummy_set), Some(dummy_type)).is_err());
    assert!(TiffMethod::new_validated(Some(dummy_get), None, Some(dummy_type)).is_err());
    assert!(TiffMethod::new_validated(Some(dummy_get), Some(dummy_set), None).is_err());
    assert!(TiffMethod::new_validated(Some(dummy_get), Some(dummy_set), Some(dummy_type)).is_ok());

    let _ = GeoKey::layout_descriptor();
    assert_eq!(GeoKey::expected_layout_for_abi(4, 8, 8, 8), (40, 8, 24, 32));
    assert_eq!(GeoKey::expected_layout_for_abi(4, 8, 4, 8), (32, 8, 20, 24));
    assert_eq!(GeoKey::expected_layout_for_abi(4, 4, 4, 4), (20, 4, 12, 16));
    assert_eq!(
        GeoKey::expected_layout_for_abi(4, 4, 8, 16),
        (48, 16, 16, 32)
    );
    assert_eq!(
        GeoKey::expected_layout_for_abi(4, 16, 8, 12),
        (64, 16, 40, 48)
    );
    assert_eq!(
        GeoKey::expected_layout_for_abi(4, 4, 16, 8),
        (48, 16, 16, 32)
    );
    assert_eq!(GeoKey::field_offsets().len(), 5);
    assert!(GeoKey::new_validated(-1, TagType::Short, 1, std::ptr::null_mut()).is_err());
    assert!(GeoKey::new_validated(1, TagType::Short, 1, std::ptr::null_mut()).is_err());
    assert!(GeoKey::new_validated(1024, TagType::Short, 0, std::ptr::null_mut()).is_err());
    assert!(GeoKey::new_validated(1024, TagType::Short, 2000, std::ptr::null_mut()).is_err());
    assert!(GeoKey::new_validated(1024, TagType::Short, 1, std::ptr::null_mut()).is_err());
    let mut short_dummy = 1_u16;
    assert!(GeoKey::new_validated(1024, TagType::Short, 1, (&raw mut short_dummy).cast(),).is_ok());

    let _ = KeyEntry::layout_descriptor();
    assert_eq!(KeyEntry::field_offsets().len(), 4);
    let _ = KeyHeader::layout_descriptor();
    assert_eq!(KeyHeader::field_offsets().len(), 4);
    assert!(KeyHeader::new_validated(2, 1, 0, 0).is_err());
    assert!(KeyHeader::new_validated(1, 1, 0, 200).is_err());
    assert!(KeyHeader::new_validated(1, 1, 0, 3).is_ok());

    let _ = TempKeyData::layout_descriptor();
    assert_eq!(TempKeyData::field_offsets().len(), 3);

    let gt = Gtiff::default();
    assert!(!format!("{gt:?}").is_empty());
    let _ = Gtiff::layout_descriptor();
    assert_eq!(Gtiff::field_offsets().len(), 20);

    let _ = KeyInfo::layout_descriptor();
    assert_eq!(KeyInfo::field_offsets().len(), 2);

    let _ = StKey::layout_descriptor();
    assert_eq!(StKey::field_offsets().len(), 4);
    assert!(StKey::new_validated(0, 1, SimpleTagType::Short, std::ptr::null_mut()).is_err());
    assert!(StKey::new_validated(34735, 0, SimpleTagType::Short, std::ptr::null_mut()).is_err());
    assert!(StKey::new_validated(34735, 1, SimpleTagType::Short, std::ptr::null_mut()).is_err());
    assert!(StKey::new_validated(34735, 1, SimpleTagType::Short, std::ptr::null_mut()).is_err());
    assert!(
        StKey::new_validated(
            34735,
            1,
            SimpleTagType::Short,
            (&raw mut short_dummy).cast()
        )
        .is_ok()
    );

    let _ = StTiff::default();
    let _ = StTiff::layout_descriptor();
    assert_eq!(StTiff::field_offsets().len(), 2);

    let _ = GtifDefn::default();
    let _ = GtifDefn::layout_descriptor();
    assert_eq!(GtifDefn::field_offsets().len(), 24);
    let _ = GtifDefnNoTowgs84::default();
    let _ = GtifDefnNoTowgs84::layout_descriptor();

    for err in [
        AbiValidationError::InvalidCplErr(9),
        AbiValidationError::InvalidTagType(9),
        AbiValidationError::InvalidSimpleTagType(9),
        AbiValidationError::InvalidModelType(9),
        AbiValidationError::InvalidRasterType(9),
        AbiValidationError::InvalidMapSys(9),
        AbiValidationError::UnsupportedVersion(9),
        AbiValidationError::TooManyKeys(101),
        AbiValidationError::InvalidCount(0),
        AbiValidationError::InvalidIdentifier(0),
        AbiValidationError::NullPointer("p"),
    ] {
        assert!(!err.to_string().is_empty());
    }
}

#[test]
fn c11_and_cpp20_headers_compile_link_and_run_e2e() {
    let root = workspace_root();
    let cdir = crate_dir().join("tests/c_src");
    let tiff_inc = root.join("include/tiff");
    let geo_root_inc = root.join("include");
    let geo_inc = geo_root_inc.join("geotiff");
    let incs = [
        tiff_inc.as_path(),
        geo_root_inc.as_path(),
        geo_inc.as_path(),
    ];

    let out_dir = PathBuf::from(
        std::env::var("CARGO_TARGET_DIR")
            .unwrap_or_else(|_| root.join("target").to_string_lossy().into_owned()),
    )
    .join("c_e2e_test_bins");
    std::fs::create_dir_all(&out_dir).expect("create test bin dir");
    let profile_dir = target_profile_dir(&out_dir);
    let (so_path, a_path) = ensure_package_libs(&profile_dir, "libgeotiff-cabi", "geotiff");
    stage_soname_link(&so_path, &out_dir, "geotiff", "5");
    let link_shared = runtime_link_arg(&profile_dir, &out_dir, &so_path, "geotiff");
    let exe_suffix = if cfg!(windows) { ".exe" } else { "" };

    // 1. Compile C11 static header assertions (`check_c11.c` -c)
    let check_c11_obj = out_dir.join("check_c11.o");
    compile_native(
        &[&cdir.join("check_c11.c")],
        &check_c11_obj,
        &incs,
        &[],
        &[],
        &[],
        &[],
        false,
        true,
    );

    let dll_defs: &[&str] = if cfg!(all(windows, target_env = "msvc")) {
        &["-DGTIF_DLL=__declspec(dllimport)"]
    } else {
        &[]
    };

    // 2. Compile & run `probe_headers.c` in C11 & C++20 (both default and `-DGEO_NORMALIZE_DISABLE_TOWGS84`)
    for (tag, is_cpp, disable_towgs, linked) in [
        ("c11_default", false, false, true),
        ("cpp20_default", true, false, true),
        ("c11_no_towgs", false, true, false),
        ("cpp20_no_towgs", true, true, false),
    ] {
        let probe_bin = out_dir.join(format!("probe_headers_{tag}{exe_suffix}"));
        let mut defs = Vec::new();
        if linked {
            defs.push("-DLINK_LIBGEOTIFF");
            if cfg!(all(windows, target_env = "msvc")) {
                defs.push("-DGTIF_DLL=__declspec(dllimport)");
            }
        }
        if disable_towgs {
            defs.push("-DGEO_NORMALIZE_DISABLE_TOWGS84");
        }
        let libs: Vec<&Path> = if linked {
            vec![link_shared.as_path()]
        } else {
            vec![]
        };
        compile_native(
            &[&cdir.join("probe_headers.c")],
            &probe_bin,
            &incs,
            &defs,
            &libs,
            &[],
            &[out_dir.as_path(), profile_dir.as_path()],
            is_cpp,
            false,
        );
        let probe_out = Command::new(&probe_bin)
            .env("LD_LIBRARY_PATH", &out_dir)
            .env("DYLD_LIBRARY_PATH", &out_dir)
            .output()
            .expect("run probe_headers");
        assert!(probe_out.status.success(), "probe_headers_{tag} failed");
        verify_probe_headers_output(
            &String::from_utf8_lossy(&probe_out.stdout),
            disable_towgs,
            linked,
        );
    }

    // 3. Compile & run full 106-symbol C11 E2E test linked dynamically against `libgeotiff`
    let c11_bin = out_dir.join(format!("cabi_e2e_c11{exe_suffix}"));
    compile_native(
        &[&cdir.join("cabi_e2e_c11.c")],
        &c11_bin,
        &incs,
        dll_defs,
        &[link_shared.as_path()],
        &["-lm"],
        &[out_dir.as_path(), profile_dir.as_path()],
        false,
        false,
    );
    let c11_tmp = out_dir.join("c11_scratch");
    std::fs::create_dir_all(&c11_tmp).expect("mkdir scratch");
    let c11_run = Command::new(&c11_bin)
        .arg(&c11_tmp)
        .env("LD_LIBRARY_PATH", &out_dir)
        .env("DYLD_LIBRARY_PATH", &out_dir)
        .output()
        .expect("run cabi_e2e_c11");
    assert!(
        c11_run.status.success(),
        "cabi_e2e_c11 failed: {}",
        String::from_utf8_lossy(&c11_run.stderr)
    );
    assert!(String::from_utf8_lossy(&c11_run.stdout).contains("cabi_e2e_c11 OK"));

    // Invoke `cabi_e2e_c11` with `"stdin"` to exercise `GTIFImport(imp, NULL, NULL)` on stdin.
    let mut c11_stdin_cmd = Command::new(&c11_bin);
    c11_stdin_cmd
        .args([c11_tmp.to_str().expect("utf8"), "stdin"])
        .env("LD_LIBRARY_PATH", &out_dir)
        .env("DYLD_LIBRARY_PATH", &out_dir)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped());
    if std::path::Path::new("/usr/share/proj/proj.db").is_file() {
        c11_stdin_cmd.env("PROJ_DATA", "/usr/share/proj");
    }
    let mut c11_stdin_child = c11_stdin_cmd.spawn().expect("spawn cabi_e2e_c11 stdin");
    if let Some(mut stdin_pipe) = c11_stdin_child.stdin.take() {
        use std::io::Write as _;
        stdin_pipe
            .write_all(
                b"Geotiff_Information:\n\
                  \x20  Version: 1\n\
                  \x20  Key_Revision: 1.0\n\
                  \x20  Tagged_Information:\n\
                  \x20     End_Of_Tags.\n\
                  \x20  Keyed_Information:\n\
                  \x20     ProjectedCSTypeGeoKey (Short,1): PCS_WGS84_UTM_zone_10N\n\
                  \x20     End_Of_Keys.\n\
                  \x20  End_Of_Geotiff.\n",
            )
            .expect("write cabi_e2e_c11 stdin");
    }
    let c11_stdin_out = c11_stdin_child
        .wait_with_output()
        .expect("wait cabi_e2e_c11 stdin");
    assert!(
        c11_stdin_out.status.success(),
        "cabi_e2e_c11 stdin failed: {}",
        String::from_utf8_lossy(&c11_stdin_out.stderr)
    );
    let stdin_stdout = String::from_utf8_lossy(&c11_stdin_out.stdout);
    assert!(stdin_stdout.contains("ProjectedCSTypeGeoKey"));
    assert!(stdin_stdout.contains("cabi_e2e_c11_stdin OK"));

    // 4. Compile & run C++20 E2E test + `check_cpp20.cpp` linked statically against `libgeotiff.a` / `.lib`
    let cpp20_bin = out_dir.join(format!("cabi_e2e_cpp20{exe_suffix}"));
    let static_sys = static_sys_libs();

    compile_native(
        &[
            &cdir.join("check_cpp20.cpp"),
            &cdir.join("cabi_e2e_cpp20.cpp"),
        ],
        &cpp20_bin,
        &incs,
        &[],
        &[a_path.as_path()],
        static_sys,
        &[],
        true,
        false,
    );
    let cpp_run = Command::new(&cpp20_bin)
        .output()
        .expect("run cabi_e2e_cpp20");
    assert!(
        cpp_run.status.success(),
        "cabi_e2e_cpp20 failed: {}",
        String::from_utf8_lossy(&cpp_run.stderr)
    );
    assert!(String::from_utf8_lossy(&cpp_run.stdout).contains("cabi_e2e_cpp20 OK"));
}

#[test]
fn cross_abi_e2e() {
    let root = workspace_root();
    let tiff_inc = root.join("include/tiff");
    let geo_root_inc = root.join("include");
    let geo_inc = geo_root_inc.join("geotiff");
    let incs = [
        tiff_inc.as_path(),
        geo_root_inc.as_path(),
        geo_inc.as_path(),
    ];

    let out_dir = PathBuf::from(
        std::env::var("CARGO_TARGET_DIR")
            .unwrap_or_else(|_| root.join("target").to_string_lossy().into_owned()),
    )
    .join("c_e2e_cross_bins");
    std::fs::create_dir_all(&out_dir).expect("create cross bin dir");
    let profile_dir = target_profile_dir(&out_dir);
    let (so_path, a_path) = ensure_package_libs(&profile_dir, "libgeotiff-cabi", "geotiff");
    let (tiff_so_path, tiff_a_path) = ensure_package_libs(&profile_dir, "libtiff-cabi", "tiff");
    stage_soname_link(&so_path, &out_dir, "geotiff", "5");
    stage_soname_link(&tiff_so_path, &out_dir, "tiff", "6");

    let link_geo = runtime_link_arg(&profile_dir, &out_dir, &so_path, "geotiff");
    let link_tiff = runtime_link_arg(&profile_dir, &out_dir, &tiff_so_path, "tiff");
    let exe_suffix = if cfg!(windows) { ".exe" } else { "" };

    // A. Dynamic cross-ABI integration (`libgeotiff` + `libtiff`)
    let cross_src = out_dir.join("cross_abi_e2e.c");
    let cross_bin = out_dir.join(format!("cross_abi_e2e{exe_suffix}"));
    let cross_tif1 = out_dir.join("cross1.tif");
    let cross_tif2 = out_dir.join("cross2.tif");
    let cross_code = r#"
#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <io.h>
#include <sys/stat.h>
#define open _open
#define OPEN_BIN_FLAGS _O_BINARY
#define CREAT_MODE (_S_IREAD | _S_IWRITE)
#else
#include <unistd.h>
#define OPEN_BIN_FLAGS 0
#define CREAT_MODE 0644
#endif

#include "tiffio.h"
#include "xtiffio.h"
#include "geotiff.h"
#include "geotiffio.h"
#include "geo_normalize.h"
#include "geo_tiffp.h"

typedef struct {
    unsigned char *data;
    size_t len, cap, pos;
} MemBag;

static tmsize_t bag_read(thandle_t h, void *p, tmsize_t n) {
    MemBag *b = (MemBag *)h;
    size_t avail = b->pos < b->len ? b->len - b->pos : 0;
    size_t take = (size_t)n < avail ? (size_t)n : avail;
    if (take > 0) memcpy(p, b->data + b->pos, take);
    b->pos += take;
    return (tmsize_t)take;
}
static tmsize_t bag_write(thandle_t h, void *p, tmsize_t n) {
    MemBag *b = (MemBag *)h;
    size_t need = b->pos + (size_t)n;
    if (need > b->cap) {
        size_t ncap = b->cap ? b->cap * 2 : 4096;
        while (ncap < need) ncap *= 2;
        b->data = (unsigned char *)realloc(b->data, ncap);
        b->cap = ncap;
    }
    memcpy(b->data + b->pos, p, (size_t)n);
    b->pos += (size_t)n;
    if (b->pos > b->len) b->len = b->pos;
    return n;
}
static toff_t bag_seek(thandle_t h, toff_t off, int whence) {
    MemBag *b = (MemBag *)h;
    if (whence == 0) b->pos = (size_t)off;
    else if (whence == 1) b->pos += (size_t)off;
    else if (whence == 2) b->pos = b->len + (size_t)off;
    return (toff_t)b->pos;
}
static int bag_close(thandle_t h) { (void)h; return 0; }
static toff_t bag_size(thandle_t h) { return (toff_t)((MemBag *)h)->len; }

static void dummy_prev_ext(TIFF *tif) { (void)tif; }

int main(int argc, char **argv) {
    assert(argc == 3);
    TIFFSetTagExtender(dummy_prev_ext);
    XTIFFInitialize();

    /* Case A: XTIFFOpen writes raster + GeoTIFF keys + tags via libtiff */
    TIFF *xt = XTIFFOpen(argv[1], "w");
    assert(xt != NULL);
    assert(TIFFSetField(xt, TIFFTAG_IMAGEWIDTH, 4u) == 1);
    assert(TIFFSetField(xt, TIFFTAG_IMAGELENGTH, 2u) == 1);
    assert(TIFFSetField(xt, TIFFTAG_BITSPERSAMPLE, (uint16_t)8) == 1);
    assert(TIFFSetField(xt, TIFFTAG_SAMPLESPERPIXEL, (uint16_t)1) == 1);
    assert(TIFFSetField(xt, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK) == 1);
    double scale[3] = {10.0, 10.0, 0.0};
    double tie[6] = {0.0, 0.0, 0.0, 500000.0, 4000000.0, 0.0};
    assert(TIFFSetField(xt, TIFFTAG_GEOPIXELSCALE, (uint16_t)3, scale) == 1);
    assert(TIFFSetField(xt, TIFFTAG_GEOTIEPOINTS, (uint16_t)6, tie) == 1);
    uint8_t row[4] = {1, 2, 3, 4};
    assert(TIFFWriteScanline(xt, row, 0, 0) == 1);
    assert(TIFFWriteScanline(xt, row, 1, 0) == 1);

    GTIF *g = GTIFNew(xt);
    assert(g != NULL);
    assert(GTIFKeySet(g, GTModelTypeGeoKey, TYPE_SHORT, 1, ModelTypeProjected) == 1);
    assert(GTIFKeySet(g, ProjectedCSTypeGeoKey, TYPE_SHORT, 1, 32610) == 1);
    assert(GTIFKeySet(g, GTCitationGeoKey, TYPE_ASCII, 0, "CrossABI") == 1);
    assert(GTIFWriteKeys(g) == 1);
    GTIFFree(g);
    XTIFFClose(xt);

    /* Case B: TIFFOpen opens existing GeoTIFF -> GTIFNew reads back via libtiff */
    TIFF *rt = TIFFOpen(argv[1], "r");
    assert(rt != NULL);
    GTIF *gr = GTIFNew(rt);
    assert(gr != NULL);
    char cit[64] = {0};
    assert(GTIFKeyGetASCII(gr, GTCitationGeoKey, cit, sizeof(cit)) > 0);
    assert(strcmp(cit, "CrossABI") == 0);
    GTIFDefn defn;
    assert(GTIFGetDefn(gr, &defn) == 1);
    assert(defn.PCS == 32610);
    double x = 2.0, y = 1.0;
    assert(GTIFImageToPCS(gr, &x, &y) == 1);
    assert(x == 500020.0 && y == 3999990.0);
    GTIFFree(gr);
    XTIFFClose(rt);

    TIFF *rt_nm = XTIFFOpen(argv[1], NULL);
    assert(rt_nm != NULL);
    XTIFFClose(rt_nm);

    /* Case C: XTIFFFdOpen, XTIFFClientOpen, and _GTIFSetDefaultTIFF owned get copies */
    int fd = open(argv[2], O_CREAT | O_RDWR | O_TRUNC | OPEN_BIN_FLAGS, CREAT_MODE);
    assert(fd >= 0);
    TIFF *ft = XTIFFFdOpen(fd, NULL, "w");
    assert(ft != NULL);
    assert(TIFFSetField(ft, TIFFTAG_IMAGEWIDTH, 2u) == 1);
    assert(TIFFSetField(ft, TIFFTAG_IMAGELENGTH, 2u) == 1);
    assert(TIFFSetField(ft, TIFFTAG_BITSPERSAMPLE, (uint16_t)8) == 1);
    assert(TIFFSetField(ft, TIFFTAG_SAMPLESPERPIXEL, (uint16_t)1) == 1);
    assert(TIFFSetField(ft, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK) == 1);
    uint8_t r2[2] = {9, 10};
    assert(TIFFWriteScanline(ft, r2, 0, 0) == 1);
    assert(TIFFWriteScanline(ft, r2, 1, 0) == 1);
    GTIF *fg = GTIFNew(ft);
    assert(fg != NULL);
    assert(GTIFKeySet(fg, GTModelTypeGeoKey, TYPE_SHORT, 1, ModelTypeProjected) == 1);
    assert(GTIFKeySet(fg, GTCitationGeoKey, TYPE_ASCII, 0, "DropMe") == 1);
    assert(GTIFWriteKeys(fg) == 1);
    TIFFMethod dm;
    _GTIFSetDefaultTIFF(&dm);
    int dc = 0; void *dp = NULL;
    assert(dm.get(ft, 9999, &dc, &dp) == 0);
    assert(dm.set(ft, 9999, 1, &dc) == 0);
    assert(dm.get(ft, 34735, &dc, &dp) == 1 && dp != NULL && dc > 0);
    _GTIFFree(dp);
    dp = NULL;
    assert(dm.get(ft, 34737, &dc, &dp) == 1 && dp != NULL && dc > 0);
    _GTIFFree(dp);
    GTIFFree(fg);
    XTIFFClose(ft);

    int fd2 = open(argv[2], O_RDONLY | OPEN_BIN_FLAGS);
    assert(fd2 >= 0);
    TIFF *ft_named = XTIFFFdOpen(fd2, "named_fd.tif", "r");
    assert(ft_named != NULL);
    XTIFFClose(ft_named);

    int fd3 = open(argv[2], O_RDONLY | OPEN_BIN_FLAGS);
    assert(fd3 >= 0);
    TIFF *ft_nm = XTIFFFdOpen(fd3, "named_fd.tif", NULL);
    assert(ft_nm != NULL);
    XTIFFClose(ft_nm);

    MemBag bag = {NULL, 0, 0, 0};
    TIFF *ct = XTIFFClientOpen(NULL, "w", (thandle_t)&bag, bag_read, bag_write, bag_seek, bag_close, bag_size, NULL, NULL);
    assert(ct != NULL);
    assert(TIFFSetField(ct, TIFFTAG_IMAGEWIDTH, 2u) == 1);
    assert(TIFFSetField(ct, TIFFTAG_IMAGELENGTH, 1u) == 1);
    assert(TIFFSetField(ct, TIFFTAG_BITSPERSAMPLE, (uint16_t)8) == 1);
    assert(TIFFSetField(ct, TIFFTAG_SAMPLESPERPIXEL, (uint16_t)1) == 1);
    assert(TIFFSetField(ct, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK) == 1);
    assert(TIFFWriteScanline(ct, r2, 0, 0) == 1);
    XTIFFClose(ct);

    bag.pos = 0;
    TIFF *ct_named = XTIFFClientOpen("named_client.tif", "r", (thandle_t)&bag, bag_read, bag_write, bag_seek, bag_close, bag_size, NULL, NULL);
    assert(ct_named != NULL);
    XTIFFClose(ct_named);

    bag.pos = 0;
    TIFF *ct_nm = XTIFFClientOpen("named_client.tif", NULL, (thandle_t)&bag, bag_read, bag_write, bag_seek, bag_close, bag_size, NULL, NULL);
    assert(ct_nm != NULL);
    assert(dm.get(ct_nm, 34737, &dc, &dp) == 0);
    XTIFFClose(ct_nm);
    free(bag.data);

    printf("cross_abi_e2e OK\n");
    return 0;
}
"#;
    std::fs::write(&cross_src, cross_code).expect("write cross_abi_e2e.c");
    let dll_defs: &[&str] = if cfg!(all(windows, target_env = "msvc")) {
        &["-DGTIF_DLL=__declspec(dllimport)"]
    } else {
        &[]
    };
    compile_native(
        &[&cross_src],
        &cross_bin,
        &incs,
        dll_defs,
        &[link_geo.as_path(), link_tiff.as_path()],
        &["-lm"],
        &[out_dir.as_path(), profile_dir.as_path()],
        false,
        false,
    );
    let cross_run = Command::new(&cross_bin)
        .args([&cross_tif1, &cross_tif2])
        .env("LD_LIBRARY_PATH", &out_dir)
        .env("DYLD_LIBRARY_PATH", &out_dir)
        .output()
        .expect("run cross_abi_e2e");
    assert!(
        cross_run.status.success(),
        "cross_abi_e2e failed: {}",
        String::from_utf8_lossy(&cross_run.stderr)
    );
    assert!(String::from_utf8_lossy(&cross_run.stdout).contains("cross_abi_e2e OK"));

    // B. Static C11 link smoke test (`libgeotiff.a + libtiff.a`, WITHOUT `-rdynamic`)
    let static_src = out_dir.join("cross_abi_static.c");
    let static_bin = out_dir.join(format!("cross_abi_static{exe_suffix}"));
    let static_tif = out_dir.join("cross_static.tif");
    let static_code = r#"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include "tiffio.h"
#include "xtiffio.h"
#include "geotiff.h"
#include "geotiffio.h"

int main(int argc, char **argv) {
    assert(argc == 2);
    TIFF *xt = XTIFFOpen(argv[1], "w");
    assert(xt != NULL);
    assert(TIFFSetField(xt, TIFFTAG_IMAGEWIDTH, 2u) == 1);
    assert(TIFFSetField(xt, TIFFTAG_IMAGELENGTH, 2u) == 1);
    assert(TIFFSetField(xt, TIFFTAG_BITSPERSAMPLE, (uint16_t)8) == 1);
    assert(TIFFSetField(xt, TIFFTAG_SAMPLESPERPIXEL, (uint16_t)1) == 1);
    assert(TIFFSetField(xt, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK) == 1);
    uint8_t row[2] = {1, 2};
    assert(TIFFWriteScanline(xt, row, 0, 0) == 1);
    assert(TIFFWriteScanline(xt, row, 1, 0) == 1);
    GTIF *g = GTIFNew(xt);
    assert(g != NULL);
    assert(GTIFKeySet(g, GTModelTypeGeoKey, TYPE_SHORT, 1, ModelTypeProjected) == 1);
    assert(GTIFKeySet(g, ProjectedCSTypeGeoKey, TYPE_SHORT, 1, 32610) == 1);
    assert(GTIFWriteKeys(g) == 1);
    GTIFFree(g);
    XTIFFClose(xt);

    TIFF *rt = TIFFOpen(argv[1], "r");
    assert(rt != NULL);
    GTIF *gr = GTIFNew(rt);
    assert(gr != NULL);
    unsigned short pcs = 0;
    assert(GTIFKeyGetSHORT(gr, ProjectedCSTypeGeoKey, &pcs, 0, 1) == 1);
    assert(pcs == 32610);
    GTIFFree(gr);
    TIFFClose(rt);
    printf("cross_abi_static OK\n");
    return 0;
}
"#;
    std::fs::write(&static_src, static_code).expect("write cross_abi_static.c");
    let static_sys = static_sys_libs();
    compile_native(
        &[&static_src],
        &static_bin,
        &incs,
        &[],
        &[a_path.as_path(), tiff_a_path.as_path()],
        static_sys,
        &[],
        false,
        false,
    );
    let static_run = Command::new(&static_bin)
        .arg(&static_tif)
        .output()
        .expect("run cross_abi_static");
    assert!(
        static_run.status.success(),
        "cross_abi_static failed: {}",
        String::from_utf8_lossy(&static_run.stderr)
    );
    assert!(String::from_utf8_lossy(&static_run.stdout).contains("cross_abi_static OK"));

    // C. Unix `dlopen(..., RTLD_LOCAL)` C11 probe (verifies libtiff/libgeotiff interop without RTLD_GLOBAL)
    #[cfg(unix)]
    {
        let rtld_src = out_dir.join("cross_abi_rtld_local.c");
        let rtld_bin = out_dir.join("cross_abi_rtld_local");
        let rtld_tif = out_dir.join("cross_rtld.tif");
        let tiff_soname = if cfg!(target_os = "macos") {
            out_dir.join("libtiff.6.dylib")
        } else {
            out_dir.join("libtiff.so.6")
        };
        let geo_soname = if cfg!(target_os = "macos") {
            out_dir.join("libgeotiff.5.dylib")
        } else {
            out_dir.join("libgeotiff.so.5")
        };
        let rtld_code = r#"
#include <assert.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define LOAD_FN(h, fn, sym)                                                    \
    do {                                                                       \
        void *p_ = dlsym((h), (sym));                                          \
        assert(p_ != NULL);                                                    \
        memcpy(&(fn), &p_, sizeof(fn));                                        \
    } while (0)

int main(int argc, char **argv) {
    assert(argc == 4);
    void *htiff = dlopen(argv[1], RTLD_LAZY | RTLD_LOCAL);
    assert(htiff != NULL);
    void *hgeo = dlopen(argv[2], RTLD_LAZY | RTLD_LOCAL);
    assert(hgeo != NULL);

    void *(*fn_xtiff_open)(const char *, const char *) = NULL;
    void (*fn_xtiff_close)(void *) = NULL;
    void *(*fn_gtif_new)(void *) = NULL;
    void (*fn_gtif_free)(void *) = NULL;
    int (*fn_gtif_key_set)(void *, unsigned, unsigned, int, ...) = NULL;
    int (*fn_gtif_write_keys)(void *) = NULL;
    int (*fn_gtif_key_get_short)(void *, unsigned, unsigned short *, int, int) = NULL;
    int (*fn_tiff_set_field)(void *, unsigned, ...) = NULL;
    int (*fn_tiff_write_scanline)(void *, void *, unsigned, unsigned short) = NULL;
    LOAD_FN(hgeo, fn_xtiff_open, "XTIFFOpen");
    LOAD_FN(hgeo, fn_xtiff_close, "XTIFFClose");
    LOAD_FN(hgeo, fn_gtif_new, "GTIFNew");
    LOAD_FN(hgeo, fn_gtif_free, "GTIFFree");
    LOAD_FN(hgeo, fn_gtif_key_set, "GTIFKeySet");
    LOAD_FN(hgeo, fn_gtif_write_keys, "GTIFWriteKeys");
    LOAD_FN(hgeo, fn_gtif_key_get_short, "GTIFKeyGetSHORT");
    LOAD_FN(htiff, fn_tiff_set_field, "TIFFSetField");
    LOAD_FN(htiff, fn_tiff_write_scanline, "TIFFWriteScanline");

    void *t = fn_xtiff_open(argv[3], "w");
    assert(t != NULL);
    assert(fn_tiff_set_field(t, 256u, 2u) == 1);
    assert(fn_tiff_set_field(t, 257u, 2u) == 1);
    assert(fn_tiff_set_field(t, 258u, (unsigned)8) == 1);
    assert(fn_tiff_set_field(t, 277u, (unsigned)1) == 1);
    assert(fn_tiff_set_field(t, 262u, (unsigned)1) == 1);
    uint8_t row[2] = {1, 2};
    assert(fn_tiff_write_scanline(t, row, 0u, 0) == 1);
    assert(fn_tiff_write_scanline(t, row, 1u, 0) == 1);
    void *g = fn_gtif_new(t);
    assert(g != NULL);
    assert(fn_gtif_key_set(g, 1024u, 2u, 1, 1) == 1);
    assert(fn_gtif_key_set(g, 3072u, 2u, 1, 32610) == 1);
    assert(fn_gtif_write_keys(g) == 1);
    fn_gtif_free(g);
    fn_xtiff_close(t);

    void *rt = fn_xtiff_open(argv[3], "r");
    assert(rt != NULL);
    void *rg = fn_gtif_new(rt);
    assert(rg != NULL);
    unsigned short pcs = 0;
    assert(fn_gtif_key_get_short(rg, 3072u, &pcs, 0, 1) == 1 && pcs == 32610);
    fn_gtif_free(rg);
    fn_xtiff_close(rt);
    printf("cross_abi_rtld_local OK\n");
    return 0;
}
"#;
        std::fs::write(&rtld_src, rtld_code).expect("write cross_abi_rtld_local.c");
        compile_native(
            &[&rtld_src],
            &rtld_bin,
            &[],
            &[],
            &[],
            &["-ldl"],
            &[],
            false,
            false,
        );
        let rtld_run = Command::new(&rtld_bin)
            .args([&tiff_soname, &geo_soname, &rtld_tif])
            .output()
            .expect("run cross_abi_rtld_local");
        assert!(
            rtld_run.status.success(),
            "cross_abi_rtld_local failed: {}",
            String::from_utf8_lossy(&rtld_run.stderr)
        );
        assert!(String::from_utf8_lossy(&rtld_run.stdout).contains("cross_abi_rtld_local OK"));
    }
}
