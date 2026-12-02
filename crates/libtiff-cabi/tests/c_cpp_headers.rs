// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Integration tests compiling and running C11 and C++20 programs against `include/tiff/`.

use std::ffi::OsStr;
use std::fs;
use std::mem::{align_of, size_of};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;

use tiff::abi_types::*;

static CARGO_BUILD_LOCK: Mutex<()> = Mutex::new(());

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/libtiff-cabi is two levels below repo root")
        .to_path_buf()
}

fn target_profile_dir() -> PathBuf {
    let exe = std::env::current_exe().expect("current_exe");
    // `<target_dir>/<profile>/deps/<test_bin>` -> `<target_dir>/<profile>`
    exe.parent()
        .and_then(Path::parent)
        .expect("test binary is under deps/")
        .to_path_buf()
}

#[cfg(unix)]
fn find_clang() -> (&'static str, &'static str) {
    let cc = if Path::new("/usr/bin/clang-21").exists() {
        "/usr/bin/clang-21"
    } else if Path::new("/usr/bin/clang").exists() {
        "/usr/bin/clang"
    } else if Path::new("/usr/bin/gcc").exists() {
        "/usr/bin/gcc"
    } else {
        "cc"
    };
    let cxx = if Path::new("/usr/bin/clang++-21").exists() {
        "/usr/bin/clang++-21"
    } else if Path::new("/usr/bin/clang++").exists() {
        "/usr/bin/clang++"
    } else if Path::new("/usr/bin/g++").exists() {
        "/usr/bin/g++"
    } else {
        "c++"
    };
    (cc, cxx)
}

#[cfg(windows)]
enum WinToolchain {
    MsvcCl(&'static str),
    ClangGnu(&'static str, &'static str),
}

#[cfg(windows)]
fn detect_win_toolchain() -> WinToolchain {
    for cc in ["clang-cl", "cl"] {
        if Command::new(cc).arg("/help").output().is_ok() {
            return WinToolchain::MsvcCl(cc);
        }
    }
    for (cc, cxx) in [("clang", "clang++"), ("gcc", "g++")] {
        if Command::new(cc).arg("--version").output().is_ok() {
            return WinToolchain::ClangGnu(cc, cxx);
        }
    }
    panic!("no Windows C/C++ compiler found (tried clang-cl, cl, clang, gcc)");
}

fn locate_shared_lib_candidates(profile_dir: &Path) -> Option<PathBuf> {
    let candidates: &[&str] = if cfg!(windows) {
        &["tiff.dll", "libtiff.dll", "libtiff_cabi.dll"]
    } else if cfg!(target_os = "macos") {
        &["libtiff.dylib", "liblibtiff_cabi.dylib"]
    } else {
        &["libtiff.so", "liblibtiff_cabi.so"]
    };
    for name in candidates {
        let cand = profile_dir.join(name);
        if cand.exists() {
            return Some(cand);
        }
    }
    None
}

fn find_cabi_shared_lib(profile_dir: &Path) -> PathBuf {
    if let Some(found) = locate_shared_lib_candidates(profile_dir) {
        return found;
    }
    let _guard = CARGO_BUILD_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(found) = locate_shared_lib_candidates(profile_dir) {
        return found;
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
    cmd.current_dir(repo_root())
        .env("CARGO_TARGET_DIR", target_root)
        .args(["build", "--offline", "-p", "libtiff-cabi"]);
    if let Some(triple) = target_triple {
        cmd.args(["--target", triple]);
    }
    if is_release {
        cmd.arg("--release");
    }
    let out = cmd.output().expect("invoke cargo build for libtiff-cabi");
    assert!(
        out.status.success(),
        "auto-build of libtiff-cabi failed in {}:\nstdout:{}\nstderr:{}",
        profile_dir.display(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    locate_shared_lib_candidates(profile_dir).unwrap_or_else(|| {
        panic!(
            "expected built shared library in {} after cargo build",
            profile_dir.display()
        )
    })
}

#[cfg(windows)]
fn find_win_import_lib(profile_dir: &Path) -> PathBuf {
    for name in [
        "tiff.dll.lib",
        "tiff.lib",
        "libtiff.dll.a",
        "libtiff_cabi.dll.lib",
        "libtiff_cabi.dll.a",
    ] {
        let cand = profile_dir.join(name);
        if cand.exists() {
            return cand;
        }
    }
    panic!(
        "expected Windows import library (.dll.lib/.dll.a) in {}",
        profile_dir.display()
    );
}

fn stage_soname_link(shared_lib: &Path, out_dir: &Path) {
    #[cfg(target_os = "linux")]
    {
        let soname_link = out_dir.join("libtiff.so.6");
        let _ = fs::remove_file(&soname_link);
        std::os::unix::fs::symlink(shared_lib, &soname_link).expect("symlink libtiff.so.6");
    }
    #[cfg(target_os = "macos")]
    {
        let soname_link = out_dir.join("libtiff.6.dylib");
        let _ = fs::remove_file(&soname_link);
        std::os::unix::fs::symlink(shared_lib, &soname_link).expect("symlink libtiff.6.dylib");
        let fname = shared_lib
            .file_name()
            .unwrap_or_else(|| OsStr::new("libtiff.dylib"));
        let dst = out_dir.join(fname);
        if dst != shared_lib && dst != soname_link {
            let _ = fs::remove_file(&dst);
            std::os::unix::fs::symlink(shared_lib, &dst).expect("symlink macos dylib");
        }
    }
    #[cfg(windows)]
    {
        let fname = shared_lib
            .file_name()
            .unwrap_or_else(|| OsStr::new("tiff.dll"));
        fs::copy(shared_lib, out_dir.join(fname)).expect("copy Windows DLL to out_dir");
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    {
        let _ = (shared_lib, out_dir);
    }
}

#[allow(clippy::too_many_arguments)]
fn compile_and_link_c_or_cpp(
    src: &Path,
    bin: &Path,
    inc_dir: &Path,
    inc_tiff_dir: &Path,
    profile_dir: &Path,
    out_dir: &Path,
    shared_lib: &Path,
    is_cpp: bool,
    extra_defs: &[String],
) {
    #[cfg(unix)]
    {
        let (cc, cxx) = find_clang();
        let compiler = if is_cpp { cxx } else { cc };
        let std_flag = if is_cpp { "-std=c++20" } else { "-std=c11" };
        let mut cmd = Command::new(compiler);
        cmd.args([std_flag, "-Wall", "-Wextra", "-Werror"]);
        #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
        cmd.args(["-arch", "x86_64"]);
        if std::env::var_os("LLVM_PROFILE_FILE").is_some() {
            cmd.arg("-fprofile-instr-generate");
        }
        cmd.arg("-I").arg(inc_dir).arg("-I").arg(inc_tiff_dir);
        for d in extra_defs {
            cmd.arg(d);
        }
        if is_cpp {
            cmd.args(["-x", "c++"]);
        }
        cmd.arg(src);
        if is_cpp {
            cmd.args(["-x", "none"]);
        }
        cmd.arg(shared_lib);
        cmd.arg(format!("-Wl,-rpath,{}", out_dir.display()));
        cmd.arg(format!("-Wl,-rpath,{}", profile_dir.display()));
        if !is_cpp {
            cmd.arg("-lm");
        }
        let out = cmd
            .arg("-o")
            .arg(bin)
            .output()
            .expect("invoke C/C++ compiler");
        assert!(
            out.status.success(),
            "{compiler} ({std_flag}) compile/link failed for {}:\nstdout:{}\nstderr:{}",
            src.display(),
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    #[cfg(windows)]
    {
        let import_lib = find_win_import_lib(profile_dir);
        match detect_win_toolchain() {
            WinToolchain::MsvcCl(cl) => {
                let mut cmd = Command::new(cl);
                cmd.args([
                    "/nologo",
                    if is_cpp { "/std:c++20" } else { "/std:c11" },
                    "/W4",
                    "/WX",
                    "/D_CRT_SECURE_NO_WARNINGS",
                ]);
                if is_cpp {
                    cmd.arg("/TP");
                } else {
                    cmd.arg("/TC");
                }
                cmd.arg(format!("/I{}", inc_dir.display()))
                    .arg(format!("/I{}", inc_tiff_dir.display()));
                for d in extra_defs {
                    cmd.arg(d.replacen("-D", "/D", 1));
                }
                cmd.arg(src)
                    .arg(format!("/Fe:{}", bin.display()))
                    .arg(format!("/Fo:{}.obj", bin.display()))
                    .args(["/link"])
                    .arg(&import_lib);
                let out = cmd.output().expect("invoke MSVC compiler");
                assert!(
                    out.status.success(),
                    "{cl} compile/link failed for {}:\nstdout:{}\nstderr:{}",
                    src.display(),
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
            }
            WinToolchain::ClangGnu(cc, cxx) => {
                let compiler = if is_cpp { cxx } else { cc };
                let std_flag = if is_cpp { "-std=c++20" } else { "-std=c11" };
                let mut cmd = Command::new(compiler);
                cmd.args([std_flag, "-Wall", "-Wextra", "-Werror"])
                    .arg("-I")
                    .arg(inc_dir)
                    .arg("-I")
                    .arg(inc_tiff_dir);
                for d in extra_defs {
                    cmd.arg(d);
                }
                if is_cpp {
                    cmd.args(["-x", "c++"]);
                }
                cmd.arg(src);
                if is_cpp {
                    cmd.args(["-x", "none"]);
                }
                cmd.arg(&import_lib);
                if !is_cpp {
                    cmd.arg("-lm");
                }
                let out = cmd
                    .arg("-o")
                    .arg(bin)
                    .output()
                    .expect("invoke Windows GNU/clang");
                assert!(
                    out.status.success(),
                    "{compiler} compile/link failed for {}:\nstdout:{}\nstderr:{}",
                    src.display(),
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
            }
        }
    }
}

fn run_harness_bin(bin: &Path, out_dir: &Path, profile_dir: &Path, args: &[&Path]) {
    let mut cmd = Command::new(bin);
    #[cfg(target_os = "linux")]
    cmd.env(
        "LD_LIBRARY_PATH",
        format!("{}:{}", out_dir.display(), profile_dir.display()),
    );
    #[cfg(target_os = "macos")]
    cmd.env(
        "DYLD_LIBRARY_PATH",
        format!("{}:{}", out_dir.display(), profile_dir.display()),
    );
    #[cfg(windows)]
    {
        let prev = std::env::var_os("PATH").unwrap_or_default();
        let joined = std::env::join_paths(
            [out_dir.to_path_buf(), profile_dir.to_path_buf()]
                .into_iter()
                .chain(std::env::split_paths(&prev)),
        )
        .expect("join Windows PATH");
        cmd.env("PATH", joined);
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
    let _ = (out_dir, profile_dir);

    for a in args {
        cmd.arg(a);
    }
    let out = cmd.output().expect("run harness binary");
    assert!(
        out.status.success(),
        "binary {} failed:\nstdout:{}\nstderr:{}",
        bin.display(),
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn c11_headers_compile_generic_signatures_and_run_end_to_end() {
    let root = repo_root();
    let inc_dir = root.join("include");
    let inc_tiff_dir = inc_dir.join("tiff");
    let profile_dir = target_profile_dir();
    let shared_lib = find_cabi_shared_lib(&profile_dir);
    let out_dir = profile_dir.join("c11_cabi_harness");
    fs::create_dir_all(&out_dir).expect("create C11 harness dir");
    stage_soname_link(&shared_lib, &out_dir);

    let c_src = out_dir.join("c11_full_abi.c");
    let c_bin = out_dir.join(if cfg!(windows) {
        "c11_full_abi.exe"
    } else {
        "c11_full_abi"
    });
    let tif_path = out_dir.join("c11_out.tif");
    let tif_big = out_dir.join("c11_big.tif");
    let print_path = out_dir.join("c11_print.txt");

    let code = r#"
#include <assert.h>
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "tiffio.h"

/* Compile-time prototype verification via C11 _Generic */
#define CHECK_SIG(fn, type) (void)_Generic((fn), type: 1)

static void verify_all_public_prototypes(void) {
    CHECK_SIG(&TIFFGetVersion, const char *(*)(void));
    CHECK_SIG(&TIFFFindCODEC, const TIFFCodec *(*)(uint16_t));
    CHECK_SIG(&TIFFRegisterCODEC, TIFFCodec *(*)(uint16_t, const char *, TIFFInitMethod));
    CHECK_SIG(&TIFFUnRegisterCODEC, void (*)(TIFFCodec *));
    CHECK_SIG(&TIFFIsCODECConfigured, int (*)(uint16_t));
    CHECK_SIG(&TIFFGetConfiguredCODECs, TIFFCodec *(*)(void));
    CHECK_SIG(&_TIFFmalloc, void *(*)(tmsize_t));
    CHECK_SIG(&_TIFFcalloc, void *(*)(tmsize_t, tmsize_t));
    CHECK_SIG(&_TIFFrealloc, void *(*)(void *, tmsize_t));
    CHECK_SIG(&_TIFFfree, void (*)(void *));
    CHECK_SIG(&_TIFFmemset, void (*)(void *, int, tmsize_t));
    CHECK_SIG(&_TIFFmemcpy, void (*)(void *, const void *, tmsize_t));
    CHECK_SIG(&_TIFFmemcmp, int (*)(const void *, const void *, tmsize_t));
    CHECK_SIG(&TIFFGetTagListCount, int (*)(TIFF *));
    CHECK_SIG(&TIFFGetTagListEntry, uint32_t (*)(TIFF *, int));
    CHECK_SIG(&TIFFFindField, const TIFFField *(*)(TIFF *, uint32_t, TIFFDataType));
    CHECK_SIG(&TIFFFieldWithTag, const TIFFField *(*)(TIFF *, uint32_t));
    CHECK_SIG(&TIFFFieldWithName, const TIFFField *(*)(TIFF *, const char *));
    CHECK_SIG(&TIFFFieldTag, uint32_t (*)(const TIFFField *));
    CHECK_SIG(&TIFFFieldName, const char *(*)(const TIFFField *));
    CHECK_SIG(&TIFFFieldDataType, TIFFDataType (*)(const TIFFField *));
    CHECK_SIG(&TIFFFieldPassCount, int (*)(const TIFFField *));
    CHECK_SIG(&TIFFFieldReadCount, int (*)(const TIFFField *));
    CHECK_SIG(&TIFFFieldWriteCount, int (*)(const TIFFField *));
    CHECK_SIG(&TIFFFieldSetGetSize, int (*)(const TIFFField *));
    CHECK_SIG(&TIFFFieldSetGetCountSize, int (*)(const TIFFField *));
    CHECK_SIG(&TIFFFieldIsAnonymous, int (*)(const TIFFField *));
    CHECK_SIG(&TIFFAccessTagMethods, TIFFTagMethods *(*)(TIFF *));
    CHECK_SIG(&TIFFGetClientInfo, void *(*)(TIFF *, const char *));
    CHECK_SIG(&TIFFSetClientInfo, void (*)(TIFF *, void *, const char *));
    CHECK_SIG(&TIFFCleanup, void (*)(TIFF *));
    CHECK_SIG(&TIFFClose, void (*)(TIFF *));
    CHECK_SIG(&TIFFFlush, int (*)(TIFF *));
    CHECK_SIG(&TIFFFlushData, int (*)(TIFF *));
    CHECK_SIG(&TIFFGetField, int (*)(TIFF *, uint32_t, ...));
    CHECK_SIG(&TIFFVGetField, int (*)(TIFF *, uint32_t, va_list));
    CHECK_SIG(&TIFFGetFieldDefaulted, int (*)(TIFF *, uint32_t, ...));
    CHECK_SIG(&TIFFVGetFieldDefaulted, int (*)(TIFF *, uint32_t, va_list));
    CHECK_SIG(&TIFFReadDirectory, int (*)(TIFF *));
    CHECK_SIG(&TIFFReadCustomDirectory, int (*)(TIFF *, toff_t, const TIFFFieldArray *));
    CHECK_SIG(&TIFFReadEXIFDirectory, int (*)(TIFF *, toff_t));
    CHECK_SIG(&TIFFReadGPSDirectory, int (*)(TIFF *, toff_t));
    CHECK_SIG(&TIFFScanlineSize64, uint64_t (*)(TIFF *));
    CHECK_SIG(&TIFFScanlineSize, tmsize_t (*)(TIFF *));
    CHECK_SIG(&TIFFRasterScanlineSize64, uint64_t (*)(TIFF *));
    CHECK_SIG(&TIFFRasterScanlineSize, tmsize_t (*)(TIFF *));
    CHECK_SIG(&TIFFStripSize64, uint64_t (*)(TIFF *));
    CHECK_SIG(&TIFFStripSize, tmsize_t (*)(TIFF *));
    CHECK_SIG(&TIFFRawStripSize64, uint64_t (*)(TIFF *, uint32_t));
    CHECK_SIG(&TIFFRawStripSize, tmsize_t (*)(TIFF *, uint32_t));
    CHECK_SIG(&TIFFVStripSize64, uint64_t (*)(TIFF *, uint32_t));
    CHECK_SIG(&TIFFVStripSize, tmsize_t (*)(TIFF *, uint32_t));
    CHECK_SIG(&TIFFTileRowSize64, uint64_t (*)(TIFF *));
    CHECK_SIG(&TIFFTileRowSize, tmsize_t (*)(TIFF *));
    CHECK_SIG(&TIFFTileSize64, uint64_t (*)(TIFF *));
    CHECK_SIG(&TIFFTileSize, tmsize_t (*)(TIFF *));
    CHECK_SIG(&TIFFVTileSize64, uint64_t (*)(TIFF *, uint32_t));
    CHECK_SIG(&TIFFVTileSize, tmsize_t (*)(TIFF *, uint32_t));
    CHECK_SIG(&TIFFDefaultStripSize, uint32_t (*)(TIFF *, uint32_t));
    CHECK_SIG(&TIFFDefaultTileSize, void (*)(TIFF *, uint32_t *, uint32_t *));
    CHECK_SIG(&TIFFFileno, int (*)(TIFF *));
    CHECK_SIG(&TIFFSetFileno, int (*)(TIFF *, int));
    CHECK_SIG(&TIFFClientdata, thandle_t (*)(TIFF *));
    CHECK_SIG(&TIFFSetClientdata, thandle_t (*)(TIFF *, thandle_t));
    CHECK_SIG(&TIFFGetMode, int (*)(TIFF *));
    CHECK_SIG(&TIFFSetMode, int (*)(TIFF *, int));
    CHECK_SIG(&TIFFIsTiled, int (*)(TIFF *));
    CHECK_SIG(&TIFFIsByteSwapped, int (*)(TIFF *));
    CHECK_SIG(&TIFFIsUpSampled, int (*)(TIFF *));
    CHECK_SIG(&TIFFIsMSB2LSB, int (*)(TIFF *));
    CHECK_SIG(&TIFFIsBigEndian, int (*)(TIFF *));
    CHECK_SIG(&TIFFIsBigTIFF, int (*)(TIFF *));
    CHECK_SIG(&TIFFGetReadProc, TIFFReadWriteProc (*)(TIFF *));
    CHECK_SIG(&TIFFGetWriteProc, TIFFReadWriteProc (*)(TIFF *));
    CHECK_SIG(&TIFFGetSeekProc, TIFFSeekProc (*)(TIFF *));
    CHECK_SIG(&TIFFGetCloseProc, TIFFCloseProc (*)(TIFF *));
    CHECK_SIG(&TIFFGetSizeProc, TIFFSizeProc (*)(TIFF *));
    CHECK_SIG(&TIFFGetMapFileProc, TIFFMapFileProc (*)(TIFF *));
    CHECK_SIG(&TIFFGetUnmapFileProc, TIFFUnmapFileProc (*)(TIFF *));
    CHECK_SIG(&TIFFCurrentRow, uint32_t (*)(TIFF *));
    CHECK_SIG(&TIFFCurrentDirectory, tdir_t (*)(TIFF *));
    CHECK_SIG(&TIFFNumberOfDirectories, tdir_t (*)(TIFF *));
    CHECK_SIG(&TIFFCurrentDirOffset, uint64_t (*)(TIFF *));
    CHECK_SIG(&TIFFCurrentStrip, uint32_t (*)(TIFF *));
    CHECK_SIG(&TIFFCurrentTile, uint32_t (*)(TIFF *));
    CHECK_SIG(&TIFFReadBufferSetup, int (*)(TIFF *, void *, tmsize_t));
    CHECK_SIG(&TIFFWriteBufferSetup, int (*)(TIFF *, void *, tmsize_t));
    CHECK_SIG(&TIFFSetupStrips, int (*)(TIFF *));
    CHECK_SIG(&TIFFWriteCheck, int (*)(TIFF *, int, const char *));
    CHECK_SIG(&TIFFFreeDirectory, void (*)(TIFF *));
    CHECK_SIG(&TIFFCreateDirectory, int (*)(TIFF *));
    CHECK_SIG(&TIFFCreateCustomDirectory, int (*)(TIFF *, const TIFFFieldArray *));
    CHECK_SIG(&TIFFCreateEXIFDirectory, int (*)(TIFF *));
    CHECK_SIG(&TIFFCreateGPSDirectory, int (*)(TIFF *));
    CHECK_SIG(&TIFFLastDirectory, int (*)(TIFF *));
    CHECK_SIG(&TIFFSetDirectory, int (*)(TIFF *, tdir_t));
    CHECK_SIG(&TIFFSetSubDirectory, int (*)(TIFF *, uint64_t));
    CHECK_SIG(&TIFFUnlinkDirectory, int (*)(TIFF *, tdir_t));
    CHECK_SIG(&TIFFSetField, int (*)(TIFF *, uint32_t, ...));
    CHECK_SIG(&TIFFVSetField, int (*)(TIFF *, uint32_t, va_list));
    CHECK_SIG(&TIFFUnsetField, int (*)(TIFF *, uint32_t));
    CHECK_SIG(&TIFFWriteDirectory, int (*)(TIFF *));
    CHECK_SIG(&TIFFWriteCustomDirectory, int (*)(TIFF *, uint64_t *));
    CHECK_SIG(&TIFFCheckpointDirectory, int (*)(TIFF *));
    CHECK_SIG(&TIFFRewriteDirectory, int (*)(TIFF *));
    CHECK_SIG(&TIFFDeferStrileArrayWriting, int (*)(TIFF *));
    CHECK_SIG(&TIFFForceStrileArrayWriting, int (*)(TIFF *));
    CHECK_SIG(&TIFFPrintDirectory, void (*)(TIFF *, FILE *, long));
    CHECK_SIG(&TIFFReadScanline, int (*)(TIFF *, void *, uint32_t, uint16_t));
    CHECK_SIG(&TIFFWriteScanline, int (*)(TIFF *, void *, uint32_t, uint16_t));
    CHECK_SIG(&TIFFReadRGBAImage, int (*)(TIFF *, uint32_t, uint32_t, uint32_t *, int));
    CHECK_SIG(&TIFFReadRGBAImageOriented, int (*)(TIFF *, uint32_t, uint32_t, uint32_t *, int, int));
    CHECK_SIG(&TIFFReadRGBAStrip, int (*)(TIFF *, uint32_t, uint32_t *));
    CHECK_SIG(&TIFFReadRGBATile, int (*)(TIFF *, uint32_t, uint32_t, uint32_t *));
    CHECK_SIG(&TIFFReadRGBAStripExt, int (*)(TIFF *, uint32_t, uint32_t *, int));
    CHECK_SIG(&TIFFReadRGBATileExt, int (*)(TIFF *, uint32_t, uint32_t, uint32_t *, int));
    CHECK_SIG(&TIFFRGBAImageOK, int (*)(TIFF *, char *));
    CHECK_SIG(&TIFFRGBAImageBegin, int (*)(TIFFRGBAImage *, TIFF *, int, char *));
    CHECK_SIG(&TIFFRGBAImageGet, int (*)(TIFFRGBAImage *, uint32_t *, uint32_t, uint32_t));
    CHECK_SIG(&TIFFRGBAImageEnd, void (*)(TIFFRGBAImage *));
    CHECK_SIG(&TIFFFileName, const char *(*)(TIFF *));
    CHECK_SIG(&TIFFSetFileName, const char *(*)(TIFF *, const char *));
    CHECK_SIG(&TIFFError, void (*)(const char *, const char *, ...));
    CHECK_SIG(&TIFFErrorExt, void (*)(thandle_t, const char *, const char *, ...));
    CHECK_SIG(&TIFFWarning, void (*)(const char *, const char *, ...));
    CHECK_SIG(&TIFFWarningExt, void (*)(thandle_t, const char *, const char *, ...));
    CHECK_SIG(&TIFFSetErrorHandler, TIFFErrorHandler (*)(TIFFErrorHandler));
    CHECK_SIG(&TIFFSetErrorHandlerExt, TIFFErrorHandlerExt (*)(TIFFErrorHandlerExt));
    CHECK_SIG(&TIFFSetWarningHandler, TIFFErrorHandler (*)(TIFFErrorHandler));
    CHECK_SIG(&TIFFSetWarningHandlerExt, TIFFErrorHandlerExt (*)(TIFFErrorHandlerExt));
    CHECK_SIG(&TIFFWarningExtR, void (*)(TIFF *, const char *, const char *, ...));
    CHECK_SIG(&TIFFErrorExtR, void (*)(TIFF *, const char *, const char *, ...));
    CHECK_SIG(&TIFFOpenOptionsAlloc, TIFFOpenOptions *(*)(void));
    CHECK_SIG(&TIFFOpenOptionsFree, void (*)(TIFFOpenOptions *));
    CHECK_SIG(&TIFFOpenOptionsSetMaxSingleMemAlloc, void (*)(TIFFOpenOptions *, tmsize_t));
    CHECK_SIG(&TIFFOpenOptionsSetMaxCumulatedMemAlloc, void (*)(TIFFOpenOptions *, tmsize_t));
    CHECK_SIG(&TIFFOpenOptionsSetWarnAboutUnknownTags, void (*)(TIFFOpenOptions *, int));
    CHECK_SIG(&TIFFOpenOptionsSetErrorHandlerExtR, void (*)(TIFFOpenOptions *, TIFFErrorHandlerExtR, void *));
    CHECK_SIG(&TIFFOpenOptionsSetWarningHandlerExtR, void (*)(TIFFOpenOptions *, TIFFErrorHandlerExtR, void *));
    CHECK_SIG(&TIFFOpen, TIFF *(*)(const char *, const char *));
    CHECK_SIG(&TIFFOpenExt, TIFF *(*)(const char *, const char *, TIFFOpenOptions *));
#ifdef _WIN32
    CHECK_SIG(&TIFFOpenW, TIFF *(*)(const wchar_t *, const char *));
    CHECK_SIG(&TIFFOpenWExt, TIFF *(*)(const wchar_t *, const char *, TIFFOpenOptions *));
#endif
    CHECK_SIG(&TIFFFdOpen, TIFF *(*)(int, const char *, const char *));
    CHECK_SIG(&TIFFFdOpenExt, TIFF *(*)(int, const char *, const char *, TIFFOpenOptions *));
    CHECK_SIG(&TIFFClientOpen, TIFF *(*)(const char *, const char *, thandle_t, TIFFReadWriteProc, TIFFReadWriteProc, TIFFSeekProc, TIFFCloseProc, TIFFSizeProc, TIFFMapFileProc, TIFFUnmapFileProc));
    CHECK_SIG(&TIFFClientOpenExt, TIFF *(*)(const char *, const char *, thandle_t, TIFFReadWriteProc, TIFFReadWriteProc, TIFFSeekProc, TIFFCloseProc, TIFFSizeProc, TIFFMapFileProc, TIFFUnmapFileProc, TIFFOpenOptions *));
    CHECK_SIG(&TIFFSetTagExtender, TIFFExtendProc (*)(TIFFExtendProc));
    CHECK_SIG(&TIFFComputeTile, uint32_t (*)(TIFF *, uint32_t, uint32_t, uint32_t, uint16_t));
    CHECK_SIG(&TIFFCheckTile, int (*)(TIFF *, uint32_t, uint32_t, uint32_t, uint16_t));
    CHECK_SIG(&TIFFNumberOfTiles, uint32_t (*)(TIFF *));
    CHECK_SIG(&TIFFReadTile, tmsize_t (*)(TIFF *, void *, uint32_t, uint32_t, uint32_t, uint16_t));
    CHECK_SIG(&TIFFWriteTile, tmsize_t (*)(TIFF *, void *, uint32_t, uint32_t, uint32_t, uint16_t));
    CHECK_SIG(&TIFFComputeStrip, uint32_t (*)(TIFF *, uint32_t, uint16_t));
    CHECK_SIG(&TIFFNumberOfStrips, uint32_t (*)(TIFF *));
    CHECK_SIG(&TIFFReadEncodedStrip, tmsize_t (*)(TIFF *, uint32_t, void *, tmsize_t));
    CHECK_SIG(&TIFFReadRawStrip, tmsize_t (*)(TIFF *, uint32_t, void *, tmsize_t));
    CHECK_SIG(&TIFFReadEncodedTile, tmsize_t (*)(TIFF *, uint32_t, void *, tmsize_t));
    CHECK_SIG(&TIFFReadRawTile, tmsize_t (*)(TIFF *, uint32_t, void *, tmsize_t));
    CHECK_SIG(&TIFFReadFromUserBuffer, int (*)(TIFF *, uint32_t, void *, tmsize_t, void *, tmsize_t));
    CHECK_SIG(&TIFFWriteEncodedStrip, tmsize_t (*)(TIFF *, uint32_t, void *, tmsize_t));
    CHECK_SIG(&TIFFWriteRawStrip, tmsize_t (*)(TIFF *, uint32_t, void *, tmsize_t));
    CHECK_SIG(&TIFFWriteEncodedTile, tmsize_t (*)(TIFF *, uint32_t, void *, tmsize_t));
    CHECK_SIG(&TIFFWriteRawTile, tmsize_t (*)(TIFF *, uint32_t, void *, tmsize_t));
    CHECK_SIG(&TIFFGetMaxCompressionRatio, uint64_t (*)(TIFF *));
    CHECK_SIG(&TIFFDataWidth, int (*)(TIFFDataType));
    CHECK_SIG(&TIFFSetWriteOffset, void (*)(TIFF *, toff_t));
    CHECK_SIG(&TIFFSwabShort, void (*)(uint16_t *));
    CHECK_SIG(&TIFFSwabLong, void (*)(uint32_t *));
    CHECK_SIG(&TIFFSwabLong8, void (*)(uint64_t *));
    CHECK_SIG(&TIFFSwabFloat, void (*)(float *));
    CHECK_SIG(&TIFFSwabDouble, void (*)(double *));
    CHECK_SIG(&TIFFSwabArrayOfShort, void (*)(uint16_t *, tmsize_t));
    CHECK_SIG(&TIFFSwabArrayOfTriples, void (*)(uint8_t *, tmsize_t));
    CHECK_SIG(&TIFFSwabArrayOfLong, void (*)(uint32_t *, tmsize_t));
    CHECK_SIG(&TIFFSwabArrayOfLong8, void (*)(uint64_t *, tmsize_t));
    CHECK_SIG(&TIFFSwabArrayOfFloat, void (*)(float *, tmsize_t));
    CHECK_SIG(&TIFFSwabArrayOfDouble, void (*)(double *, tmsize_t));
    CHECK_SIG(&TIFFReverseBits, void (*)(uint8_t *, tmsize_t));
    CHECK_SIG(&TIFFGetBitRevTable, const unsigned char *(*)(int));
    CHECK_SIG(&TIFFGetStrileOffset, uint64_t (*)(TIFF *, uint32_t));
    CHECK_SIG(&TIFFGetStrileByteCount, uint64_t (*)(TIFF *, uint32_t));
    CHECK_SIG(&TIFFGetStrileOffsetWithErr, uint64_t (*)(TIFF *, uint32_t, int *));
    CHECK_SIG(&TIFFGetStrileByteCountWithErr, uint64_t (*)(TIFF *, uint32_t, int *));
    CHECK_SIG(&LogL16toY, double (*)(int));
    CHECK_SIG(&LogL10toY, double (*)(int));
    CHECK_SIG(&XYZtoRGB24, void (*)(float *, uint8_t *));
    CHECK_SIG(&uv_decode, int (*)(double *, double *, int));
    CHECK_SIG(&LogLuv24toXYZ, void (*)(uint32_t, float *));
    CHECK_SIG(&LogLuv32toXYZ, void (*)(uint32_t, float *));
    CHECK_SIG(&LogL16fromY, int (*)(double, int));
    CHECK_SIG(&LogL10fromY, int (*)(double, int));
    CHECK_SIG(&uv_encode, int (*)(double, double, int));
    CHECK_SIG(&LogLuv24fromXYZ, uint32_t (*)(float *, int));
    CHECK_SIG(&LogLuv32fromXYZ, uint32_t (*)(float *, int));
    CHECK_SIG(&TIFFCIELabToRGBInit, int (*)(TIFFCIELabToRGB *, const TIFFDisplay *, float *));
    CHECK_SIG(&TIFFCIELabToXYZ, void (*)(TIFFCIELabToRGB *, uint32_t, int32_t, int32_t, float *, float *, float *));
    CHECK_SIG(&TIFFXYZToRGB, void (*)(TIFFCIELabToRGB *, float, float, float, uint32_t *, uint32_t *, uint32_t *));
    CHECK_SIG(&TIFFYCbCrToRGBInit, int (*)(TIFFYCbCrToRGB *, float *, float *));
    CHECK_SIG(&TIFFYCbCrtoRGB, void (*)(TIFFYCbCrToRGB *, uint32_t, int32_t, int32_t, uint32_t *, uint32_t *, uint32_t *));
    CHECK_SIG(&TIFFMergeFieldInfo, int (*)(TIFF *, const TIFFFieldInfo *, uint32_t));
}

static int g_err_r_hits = 0;
static char g_err_msg[256];

static int test_err_r(TIFF *tif, void *user, const char *mod, const char *fmt, va_list ap) {
    (void)tif;
    int *tag = (int *)user;
    if (tag && *tag == 1234) {
        g_err_r_hits++;
    }
    char tmp[200];
    vsnprintf(tmp, sizeof(tmp), fmt, ap);
    snprintf(g_err_msg, sizeof(g_err_msg), "%s:%s", mod ? mod : "", tmp);
    return 1;
}

static TIFFExtendProc g_prev_ext = NULL;
static const TIFFFieldInfo g_custom_fields[] = {
    { 65100, 1, 1, TIFF_LONG, FIELD_CUSTOM, 1, 0, "C11CustomTag" },
};
static void my_extender(TIFF *tif) {
    TIFFMergeFieldInfo(tif, g_custom_fields, 1);
    if (g_prev_ext) {
        g_prev_ext(tif);
    }
}

typedef struct {
    uint8_t *buf;
    size_t len;
    size_t cap;
    size_t pos;
} MemBuf;

static tmsize_t mem_read(thandle_t h, void *p, tmsize_t sz) {
    MemBuf *m = (MemBuf *)h;
    size_t avail = m->pos < m->len ? (m->len - m->pos) : 0;
    size_t take = (size_t)sz < avail ? (size_t)sz : avail;
    if (take > 0) memcpy(p, m->buf + m->pos, take);
    m->pos += take;
    return (tmsize_t)take;
}
static tmsize_t mem_write(thandle_t h, void *p, tmsize_t sz) {
    MemBuf *m = (MemBuf *)h;
    size_t need = m->pos + (size_t)sz;
    if (need > m->cap) {
        size_t ncap = need * 2 + 4096;
        m->buf = (uint8_t *)realloc(m->buf, ncap);
        m->cap = ncap;
    }
    memcpy(m->buf + m->pos, p, (size_t)sz);
    m->pos += (size_t)sz;
    if (m->pos > m->len) m->len = m->pos;
    return sz;
}
static toff_t mem_seek(thandle_t h, toff_t off, int whence) {
    MemBuf *m = (MemBuf *)h;
    size_t next = 0;
    if (whence == SEEK_SET) next = (size_t)off;
    else if (whence == SEEK_CUR) next = m->pos + (size_t)off;
    else if (whence == SEEK_END) next = m->len + (size_t)off;
    m->pos = next;
    return (toff_t)m->pos;
}
static int mem_close(thandle_t h) { (void)h; return 0; }
static toff_t mem_size(thandle_t h) { return (toff_t)((MemBuf *)h)->len; }

int main(int argc, char **argv) {
    assert(argc == 4);
    const char *path = argv[1];
    const char *big_path = argv[2];
    const char *print_path = argv[3];

    verify_all_public_prototypes();
    assert(strstr(TIFFGetVersion(), "4.7.2") != NULL);

    g_prev_ext = TIFFSetTagExtender(my_extender);

    int err_token = 1234;
    TIFFOpenOptions *opts = TIFFOpenOptionsAlloc();
    assert(opts != NULL);
    TIFFOpenOptionsSetMaxSingleMemAlloc(opts, 64 * 1024 * 1024);
    TIFFOpenOptionsSetMaxCumulatedMemAlloc(opts, 128 * 1024 * 1024);
    TIFFOpenOptionsSetWarnAboutUnknownTags(opts, 1);
    TIFFOpenOptionsSetErrorHandlerExtR(opts, test_err_r, &err_token);

    TIFF *tif = TIFFOpenExt(path, "w", opts);
    assert(tif != NULL);
    assert(TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, 8u) == 1);
    assert(TIFFSetField(tif, TIFFTAG_IMAGELENGTH, 4u) == 1);
    assert(TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, (uint16_t)8) == 1);
    assert(TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, (uint16_t)3) == 1);
    assert(TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_RGB) == 1);
    assert(TIFFSetField(tif, TIFFTAG_PLANARCONFIG, PLANARCONFIG_CONTIG) == 1);
    assert(TIFFSetField(tif, TIFFTAG_ROWSPERSTRIP, 2u) == 1);
    assert(TIFFSetField(tif, TIFFTAG_COMPRESSION, COMPRESSION_LZW) == 1);
    assert(TIFFSetField(tif, TIFFTAG_XRESOLUTION, 150.0f) == 1);
    assert(TIFFSetField(tif, TIFFTAG_IMAGEDESCRIPTION, "C11 Test") == 1);
    assert(TIFFSetField(tif, 65100u, 987654u) == 1);

    for (uint32_t y = 0; y < 4; y++) {
        uint8_t row[24];
        for (int i = 0; i < 24; i++) row[i] = (uint8_t)(y * 30 + i);
        assert(TIFFWriteScanline(tif, row, y, 0) == 1);
    }
    assert(TIFFWriteDirectory(tif) == 1);
    TIFFClose(tif);

    TIFF *rt = TIFFOpenExt(path, "r", opts);
    assert(rt != NULL);
    uint32_t w = 0, h = 0, cust = 0;
    float xres = 0.0f;
    char *desc = NULL;
    assert(TIFFGetField(rt, TIFFTAG_IMAGEWIDTH, &w) == 1 && w == 8);
    assert(TIFFGetField(rt, TIFFTAG_IMAGELENGTH, &h) == 1 && h == 4);
    assert(TIFFGetField(rt, TIFFTAG_XRESOLUTION, &xres) == 1 && fabsf(xres - 150.0f) < 0.01f);
    assert(TIFFGetField(rt, TIFFTAG_IMAGEDESCRIPTION, &desc) == 1 && strcmp(desc, "C11 Test") == 0);
    assert(TIFFGetField(rt, 65100u, &cust) == 1 && cust == 987654u);

    uint32_t rgba[32];
    assert(TIFFReadRGBAImageOriented(rt, 8, 4, rgba, ORIENTATION_TOPLEFT, 1) == 1);
    assert((rgba[0] & 0xFFu) == 0u);
    assert(((rgba[0] >> 8) & 0xFFu) == 1u);
    assert(((rgba[0] >> 16) & 0xFFu) == 2u);
    assert(((rgba[0] >> 24) & 0xFFu) == 255u);

    FILE *fp = fopen(print_path, "wb+");
    assert(fp != NULL);
    TIFFPrintDirectory(NULL, fp, 0);
    TIFFPrintDirectory(rt, fp, TIFFPRINT_STRIPS);
    fclose(fp);

    TIFFErrorExtR(rt, "C11Mod", "val=%d:%.2f", 7, 3.25);
    assert(g_err_r_hits == 1);
    assert(strstr(g_err_msg, "C11Mod:val=7:3.25") != NULL);
    TIFFClose(rt);

    /* BigTIFF + Custom in-memory client + YCbCr single allocation */
    TIFF *bt = TIFFOpen(big_path, "w8b");
    assert(bt != NULL && TIFFIsBigTIFF(bt) == 1 && TIFFIsBigEndian(bt) == 1);
    assert(TIFFSetField(bt, TIFFTAG_IMAGEWIDTH, 16u) == 1);
    assert(TIFFSetField(bt, TIFFTAG_IMAGELENGTH, 16u) == 1);
    assert(TIFFSetField(bt, TIFFTAG_BITSPERSAMPLE, (uint16_t)8) == 1);
    assert(TIFFSetField(bt, TIFFTAG_SAMPLESPERPIXEL, (uint16_t)1) == 1);
    assert(TIFFSetField(bt, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK) == 1);
    assert(TIFFSetField(bt, TIFFTAG_TILEWIDTH, 16u) == 1);
    assert(TIFFSetField(bt, TIFFTAG_TILELENGTH, 16u) == 1);
    uint8_t tile[256];
    memset(tile, 0x5A, sizeof(tile));
    assert(TIFFWriteTile(bt, tile, 0, 0, 0, 0) == 256);
    assert(TIFFWriteDirectory(bt) == 1);
    TIFFClose(bt);

    MemBuf mem = { NULL, 0, 0, 0 };
    TIFF *mt = TIFFClientOpen("mem", "w", (thandle_t)&mem, mem_read, mem_write, mem_seek, mem_close, mem_size, NULL, NULL);
    assert(mt != NULL);
    assert(TIFFSetField(mt, TIFFTAG_IMAGEWIDTH, 4u) == 1);
    assert(TIFFSetField(mt, TIFFTAG_IMAGELENGTH, 2u) == 1);
    assert(TIFFSetField(mt, TIFFTAG_BITSPERSAMPLE, (uint16_t)8) == 1);
    assert(TIFFSetField(mt, TIFFTAG_SAMPLESPERPIXEL, (uint16_t)1) == 1);
    assert(TIFFSetField(mt, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK) == 1);
    uint8_t strip[8] = {10, 20, 30, 40, 50, 60, 70, 80};
    assert(TIFFWriteEncodedStrip(mt, 0, strip, 8) == 8);
    TIFFClose(mt);
    mem.pos = 0;
    TIFF *mr = TIFFClientOpen("mem", "r", (thandle_t)&mem, mem_read, mem_write, mem_seek, mem_close, mem_size, NULL, NULL);
    assert(mr != NULL);
    uint8_t out_strip[8] = {0};
    assert(TIFFReadEncodedStrip(mr, 0, out_strip, -1) == 8);
    assert(memcmp(strip, out_strip, 8) == 0);
    TIFFClose(mr);
    free(mem.buf);

    size_t ycbcr_bytes = (((sizeof(TIFFYCbCrToRGB) + sizeof(long) - 1) / sizeof(long)) * sizeof(long))
        + 4 * 256 * sizeof(TIFFRGBValue) + 2 * 256 * sizeof(int) + 3 * 256 * sizeof(int32_t);
    TIFFYCbCrToRGB *ycbcr = (TIFFYCbCrToRGB *)_TIFFmalloc((tmsize_t)ycbcr_bytes);
    assert(ycbcr != NULL);
    float luma[3] = { 0.299f, 0.587f, 0.114f };
    float rbw[6] = { 0.0f, 255.0f, 128.0f, 255.0f, 128.0f, 255.0f };
    assert(TIFFYCbCrToRGBInit(ycbcr, luma, rbw) == 0);
    uint32_t r = 0, g = 0, b = 0;
    TIFFYCbCrtoRGB(ycbcr, 128, 128, 128, &r, &g, &b);
    assert(r == 128 && g == 128 && b == 128);
    _TIFFfree(ycbcr);

    TIFFOpenOptionsFree(opts);
    TIFFSetTagExtender(g_prev_ext);
    return 0;
}
"#;

    fs::write(&c_src, code).expect("write c11 test source");
    compile_and_link_c_or_cpp(
        &c_src,
        &c_bin,
        &inc_dir,
        &inc_tiff_dir,
        &profile_dir,
        &out_dir,
        &shared_lib,
        false,
        &[],
    );
    run_harness_bin(
        &c_bin,
        &out_dir,
        &profile_dir,
        &[&tif_path, &tif_big, &print_path],
    );
}

#[test]
fn cpp20_headers_compile_and_run_end_to_end() {
    let root = repo_root();
    let inc_dir = root.join("include");
    let inc_tiff_dir = inc_dir.join("tiff");
    let profile_dir = target_profile_dir();
    let shared_lib = find_cabi_shared_lib(&profile_dir);
    let out_dir = profile_dir.join("cpp20_cabi_harness");
    fs::create_dir_all(&out_dir).expect("create C++20 harness dir");
    stage_soname_link(&shared_lib, &out_dir);

    let cpp_src = out_dir.join("cpp20_full_abi.cpp");
    let cpp_bin = out_dir.join(if cfg!(windows) {
        "cpp20_full_abi.exe"
    } else {
        "cpp20_full_abi"
    });
    let tif_path = out_dir.join("cpp20_out.tif");

    let code = r#"
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <sstream>
#include "tiff/tiffio.h"
#include "tiff/tiffio.hxx"

// Verify C++20 declarations of tiffio.hxx overloads exist and compile cleanly
using IstmOpenFn = TIFF *(*)(const char *, std::istream *);
using OstmOpenFn = TIFF *(*)(const char *, std::ostream *);

int main(int argc, char **argv) {
    assert(argc == 2);
    IstmOpenFn f_in = &TIFFStreamOpen;
    OstmOpenFn f_out = &TIFFStreamOpen;
    assert(f_in != nullptr && f_out != nullptr);

    TIFF *tif = TIFFOpen(argv[1], "w");
    assert(tif != nullptr);
    assert(TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, 4u) == 1);
    assert(TIFFSetField(tif, TIFFTAG_IMAGELENGTH, 2u) == 1);
    assert(TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, static_cast<uint16_t>(8)) == 1);
    assert(TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, static_cast<uint16_t>(1)) == 1);
    assert(TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK) == 1);
    uint8_t row0[4] = {11, 22, 33, 44};
    uint8_t row1[4] = {55, 66, 77, 88};
    assert(TIFFWriteScanline(tif, row0, 0, 0) == 1);
    assert(TIFFWriteScanline(tif, row1, 1, 0) == 1);
    TIFFClose(tif);

    TIFF *rd = TIFFOpen(argv[1], "r");
    assert(rd != nullptr);
    uint32_t w = 0, h = 0;
    assert(TIFFGetField(rd, TIFFTAG_IMAGEWIDTH, &w) == 1 && w == 4);
    assert(TIFFGetField(rd, TIFFTAG_IMAGELENGTH, &h) == 1 && h == 2);
    uint8_t out_row[4] = {0};
    assert(TIFFReadScanline(rd, out_row, 1, 0) == 1);
    assert(std::memcmp(out_row, row1, 4) == 0);
    TIFFClose(rd);
    return 0;
}
"#;

    fs::write(&cpp_src, code).expect("write cpp20 test source");
    #[cfg(unix)]
    {
        let (_, cxx) = find_clang();
        let obj_only = out_dir.join("cpp20_hdr.o");
        let mut compile_cmd = Command::new(cxx);
        compile_cmd.args(["-std=c++20", "-Wall", "-Wextra", "-Werror", "-c"]);
        #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
        compile_cmd.args(["-arch", "x86_64"]);
        let compile_only = compile_cmd
            .arg("-I")
            .arg(&inc_dir)
            .arg("-I")
            .arg(&inc_tiff_dir)
            .arg(&cpp_src)
            .arg("-o")
            .arg(&obj_only)
            .output()
            .expect("compile C++20 object");
        assert!(
            compile_only.status.success(),
            "C++20 compile failed:\nstdout:{}\nstderr:{}",
            String::from_utf8_lossy(&compile_only.stdout),
            String::from_utf8_lossy(&compile_only.stderr)
        );
    }

    let cpp_link_src = out_dir.join("cpp20_run.cpp");
    let link_code = r#"
#include <cassert>
#include <cstdint>
#include <cstring>
#include "tiff/tiffio.h"

int main(int argc, char **argv) {
    assert(argc == 2);
    TIFF *tif = TIFFOpen(argv[1], "w");
    assert(tif != nullptr);
    assert(TIFFSetField(tif, TIFFTAG_IMAGEWIDTH, 4u) == 1);
    assert(TIFFSetField(tif, TIFFTAG_IMAGELENGTH, 2u) == 1);
    assert(TIFFSetField(tif, TIFFTAG_BITSPERSAMPLE, static_cast<uint16_t>(8)) == 1);
    assert(TIFFSetField(tif, TIFFTAG_SAMPLESPERPIXEL, static_cast<uint16_t>(1)) == 1);
    assert(TIFFSetField(tif, TIFFTAG_PHOTOMETRIC, PHOTOMETRIC_MINISBLACK) == 1);
    uint8_t row0[4] = {11, 22, 33, 44};
    uint8_t row1[4] = {55, 66, 77, 88};
    assert(TIFFWriteScanline(tif, row0, 0, 0) == 1);
    assert(TIFFWriteScanline(tif, row1, 1, 0) == 1);
    TIFFClose(tif);

    TIFF *rd = TIFFOpen(argv[1], "r");
    assert(rd != nullptr);
    uint32_t w = 0, h = 0;
    assert(TIFFGetField(rd, TIFFTAG_IMAGEWIDTH, &w) == 1 && w == 4);
    assert(TIFFGetField(rd, TIFFTAG_IMAGELENGTH, &h) == 1 && h == 2);
    uint8_t out_row[4] = {0};
    assert(TIFFReadScanline(rd, out_row, 1, 0) == 1);
    assert(std::memcmp(out_row, row1, 4) == 0);
    TIFFClose(rd);
    return 0;
}
"#;
    fs::write(&cpp_link_src, link_code).expect("write cpp20 link source");
    compile_and_link_c_or_cpp(
        &cpp_link_src,
        &cpp_bin,
        &inc_dir,
        &inc_tiff_dir,
        &profile_dir,
        &out_dir,
        &shared_lib,
        true,
        &[],
    );
    run_harness_bin(&cpp_bin, &out_dir, &profile_dir, &[&tif_path]);
}

#[test]
fn abi_layout_test_c11_and_cpp20_match_rust_constants() {
    let root = repo_root();
    let inc_dir = root.join("include");
    let inc_tiff_dir = inc_dir.join("tiff");
    let layout_src = root
        .join("include")
        .join("c_tests")
        .join("abi_layout_test.c");
    let profile_dir = target_profile_dir();
    let shared_lib = find_cabi_shared_lib(&profile_dir);
    let out_dir = profile_dir.join("abi_layout_harness");
    fs::create_dir_all(&out_dir).expect("create abi_layout harness dir");
    stage_soname_link(&shared_lib, &out_dir);

    let defs = vec![
        String::from("-DRUST_CHECK_ALL"),
        format!("-DRUST_SIZEOF_TMSIZE_T={}", size_of::<TmsizeT>()),
        format!("-DRUST_ALIGNOF_TMSIZE_T={}", align_of::<TmsizeT>()),
        format!("-DRUST_SIZEOF_TOFF_T={}", size_of::<ToffT>()),
        format!("-DRUST_SIZEOF_TDIR_T={}", size_of::<TdirT>()),
        format!("-DRUST_SIZEOF_TTAG_T={}", size_of::<TtagT>()),
        format!("-DRUST_SIZEOF_TSAMPLE_T={}", size_of::<TsampleT>()),
        format!("-DRUST_SIZEOF_TSTRILE_T={}", size_of::<TstrileT>()),
        format!("-DRUST_SIZEOF_TSTRIP_T={}", size_of::<TstripT>()),
        format!("-DRUST_SIZEOF_TTILE_T={}", size_of::<TtileT>()),
        format!("-DRUST_SIZEOF_TSIZE_T={}", size_of::<TsizeT>()),
        format!("-DRUST_SIZEOF_TDATA_T={}", size_of::<TdataT>()),
        format!("-DRUST_SIZEOF_THANDLE_T={}", size_of::<ThandleT>()),
        format!("-DRUST_SIZEOF_TIFFRGBVALUE={}", size_of::<TiffRgbValue>()),
        format!("-DRUST_SIZEOF_UINT16_VAP={}", size_of::<Uint16Vap>()),
        format!(
            "-DRUST_SIZEOF_TIFFDATATYPE={}",
            size_of::<TiffDataTypeRaw>()
        ),
        format!(
            "-DRUST_ALIGNOF_TIFFDATATYPE={}",
            align_of::<TiffDataTypeRaw>()
        ),
        format!(
            "-DRUST_SIZEOF_TIFFHEADERCOMMON={}",
            size_of::<TiffHeaderCommon>()
        ),
        format!(
            "-DRUST_ALIGNOF_TIFFHEADERCOMMON={}",
            align_of::<TiffHeaderCommon>()
        ),
        format!(
            "-DRUST_OFF_THC_MAGIC={}",
            TiffHeaderCommon::OFFSET_TIFF_MAGIC
        ),
        format!(
            "-DRUST_OFF_THC_VERSION={}",
            TiffHeaderCommon::OFFSET_TIFF_VERSION
        ),
        format!(
            "-DRUST_SIZEOF_TIFFHEADERCLASSIC={}",
            size_of::<TiffHeaderClassic>()
        ),
        format!(
            "-DRUST_ALIGNOF_TIFFHEADERCLASSIC={}",
            align_of::<TiffHeaderClassic>()
        ),
        format!(
            "-DRUST_OFF_THCL_MAGIC={}",
            TiffHeaderClassic::OFFSET_TIFF_MAGIC
        ),
        format!(
            "-DRUST_OFF_THCL_VERSION={}",
            TiffHeaderClassic::OFFSET_TIFF_VERSION
        ),
        format!(
            "-DRUST_OFF_THCL_DIROFF={}",
            TiffHeaderClassic::OFFSET_TIFF_DIROFF
        ),
        format!("-DRUST_SIZEOF_TIFFHEADERBIG={}", size_of::<TiffHeaderBig>()),
        format!(
            "-DRUST_ALIGNOF_TIFFHEADERBIG={}",
            align_of::<TiffHeaderBig>()
        ),
        format!("-DRUST_OFF_THB_MAGIC={}", TiffHeaderBig::OFFSET_TIFF_MAGIC),
        format!(
            "-DRUST_OFF_THB_VERSION={}",
            TiffHeaderBig::OFFSET_TIFF_VERSION
        ),
        format!(
            "-DRUST_OFF_THB_OFFSETSIZE={}",
            TiffHeaderBig::OFFSET_TIFF_OFFSETSIZE
        ),
        format!(
            "-DRUST_OFF_THB_UNUSED={}",
            TiffHeaderBig::OFFSET_TIFF_UNUSED
        ),
        format!(
            "-DRUST_OFF_THB_DIROFF={}",
            TiffHeaderBig::OFFSET_TIFF_DIROFF
        ),
        format!("-DRUST_SIZEOF_TIFFDISPLAY={}", size_of::<TiffDisplay>()),
        format!("-DRUST_ALIGNOF_TIFFDISPLAY={}", align_of::<TiffDisplay>()),
        format!("-DRUST_OFF_TD_MAT={}", TiffDisplay::OFFSET_D_MAT),
        format!("-DRUST_OFF_TD_YCR={}", TiffDisplay::OFFSET_D_YCR),
        format!("-DRUST_OFF_TD_YCG={}", TiffDisplay::OFFSET_D_YCG),
        format!("-DRUST_OFF_TD_YCB={}", TiffDisplay::OFFSET_D_YCB),
        format!("-DRUST_OFF_TD_VRWR={}", TiffDisplay::OFFSET_D_VRWR),
        format!("-DRUST_OFF_TD_VRWG={}", TiffDisplay::OFFSET_D_VRWG),
        format!("-DRUST_OFF_TD_VRWB={}", TiffDisplay::OFFSET_D_VRWB),
        format!("-DRUST_OFF_TD_Y0R={}", TiffDisplay::OFFSET_D_Y0R),
        format!("-DRUST_OFF_TD_Y0G={}", TiffDisplay::OFFSET_D_Y0G),
        format!("-DRUST_OFF_TD_Y0B={}", TiffDisplay::OFFSET_D_Y0B),
        format!("-DRUST_OFF_TD_GAMMAR={}", TiffDisplay::OFFSET_D_GAMMA_R),
        format!("-DRUST_OFF_TD_GAMMAG={}", TiffDisplay::OFFSET_D_GAMMA_G),
        format!("-DRUST_OFF_TD_GAMMAB={}", TiffDisplay::OFFSET_D_GAMMA_B),
        format!(
            "-DRUST_SIZEOF_TIFFYCBCRTORGB={}",
            size_of::<TiffYCbCrToRgb>()
        ),
        format!(
            "-DRUST_ALIGNOF_TIFFYCBCRTORGB={}",
            align_of::<TiffYCbCrToRgb>()
        ),
        format!(
            "-DRUST_OFF_YCB_CLAMPTAB={}",
            TiffYCbCrToRgb::OFFSET_CLAMPTAB
        ),
        format!("-DRUST_OFF_YCB_CR_R={}", TiffYCbCrToRgb::OFFSET_CR_R_TAB),
        format!("-DRUST_OFF_YCB_CB_B={}", TiffYCbCrToRgb::OFFSET_CB_B_TAB),
        format!("-DRUST_OFF_YCB_CR_G={}", TiffYCbCrToRgb::OFFSET_CR_G_TAB),
        format!("-DRUST_OFF_YCB_CB_G={}", TiffYCbCrToRgb::OFFSET_CB_G_TAB),
        format!("-DRUST_OFF_YCB_Y={}", TiffYCbCrToRgb::OFFSET_Y_TAB),
        format!(
            "-DRUST_SIZEOF_TIFFCIELABTORGB={}",
            size_of::<TiffCieLabToRgb>()
        ),
        format!(
            "-DRUST_ALIGNOF_TIFFCIELABTORGB={}",
            align_of::<TiffCieLabToRgb>()
        ),
        format!("-DRUST_OFF_LAB_RANGE={}", TiffCieLabToRgb::OFFSET_RANGE),
        format!("-DRUST_OFF_LAB_RSTEP={}", TiffCieLabToRgb::OFFSET_RSTEP),
        format!("-DRUST_OFF_LAB_GSTEP={}", TiffCieLabToRgb::OFFSET_GSTEP),
        format!("-DRUST_OFF_LAB_BSTEP={}", TiffCieLabToRgb::OFFSET_BSTEP),
        format!("-DRUST_OFF_LAB_X0={}", TiffCieLabToRgb::OFFSET_X0),
        format!("-DRUST_OFF_LAB_Y0={}", TiffCieLabToRgb::OFFSET_Y0),
        format!("-DRUST_OFF_LAB_Z0={}", TiffCieLabToRgb::OFFSET_Z0),
        format!("-DRUST_OFF_LAB_DISPLAY={}", TiffCieLabToRgb::OFFSET_DISPLAY),
        format!("-DRUST_OFF_LAB_YR2R={}", TiffCieLabToRgb::OFFSET_YR2R),
        format!("-DRUST_OFF_LAB_YG2G={}", TiffCieLabToRgb::OFFSET_YG2G),
        format!("-DRUST_OFF_LAB_YB2B={}", TiffCieLabToRgb::OFFSET_YB2B),
        format!("-DRUST_SIZEOF_TIFFCODEC={}", size_of::<TiffCodec>()),
        format!("-DRUST_ALIGNOF_TIFFCODEC={}", align_of::<TiffCodec>()),
        format!("-DRUST_OFF_CODEC_NAME={}", TiffCodec::OFFSET_NAME),
        format!("-DRUST_OFF_CODEC_SCHEME={}", TiffCodec::OFFSET_SCHEME),
        format!("-DRUST_OFF_CODEC_INIT={}", TiffCodec::OFFSET_INIT),
        format!("-DRUST_SIZEOF_TIFFRATIONAL={}", size_of::<TiffRational>()),
        format!("-DRUST_ALIGNOF_TIFFRATIONAL={}", align_of::<TiffRational>()),
        format!("-DRUST_OFF_RAT_NUM={}", TiffRational::OFFSET_U_NUM),
        format!("-DRUST_OFF_RAT_DENOM={}", TiffRational::OFFSET_U_DENOM),
        format!(
            "-DRUST_SIZEOF_TIFFTAGMETHODS={}",
            size_of::<TiffTagMethods>()
        ),
        format!(
            "-DRUST_ALIGNOF_TIFFTAGMETHODS={}",
            align_of::<TiffTagMethods>()
        ),
        format!("-DRUST_OFF_TM_VSET={}", TiffTagMethods::OFFSET_VSETFIELD),
        format!("-DRUST_OFF_TM_VGET={}", TiffTagMethods::OFFSET_VGETFIELD),
        format!("-DRUST_OFF_TM_PRINTDIR={}", TiffTagMethods::OFFSET_PRINTDIR),
        format!("-DRUST_SIZEOF_TIFFFIELDINFO={}", size_of::<TiffFieldInfo>()),
        format!(
            "-DRUST_ALIGNOF_TIFFFIELDINFO={}",
            align_of::<TiffFieldInfo>()
        ),
        format!("-DRUST_OFF_FI_TAG={}", TiffFieldInfo::OFFSET_FIELD_TAG),
        format!(
            "-DRUST_OFF_FI_READCOUNT={}",
            TiffFieldInfo::OFFSET_FIELD_READCOUNT
        ),
        format!(
            "-DRUST_OFF_FI_WRITECOUNT={}",
            TiffFieldInfo::OFFSET_FIELD_WRITECOUNT
        ),
        format!("-DRUST_OFF_FI_TYPE={}", TiffFieldInfo::OFFSET_FIELD_TYPE),
        format!("-DRUST_OFF_FI_BIT={}", TiffFieldInfo::OFFSET_FIELD_BIT),
        format!(
            "-DRUST_OFF_FI_OKTOCHANGE={}",
            TiffFieldInfo::OFFSET_FIELD_OKTOCHANGE
        ),
        format!(
            "-DRUST_OFF_FI_PASSCOUNT={}",
            TiffFieldInfo::OFFSET_FIELD_PASSCOUNT
        ),
        format!("-DRUST_OFF_FI_NAME={}", TiffFieldInfo::OFFSET_FIELD_NAME),
        format!("-DRUST_SIZEOF_TIFFRGBAIMAGE={}", size_of::<TiffRgbaImage>()),
        format!(
            "-DRUST_ALIGNOF_TIFFRGBAIMAGE={}",
            align_of::<TiffRgbaImage>()
        ),
        format!("-DRUST_OFF_RGBA_TIF={}", TiffRgbaImage::OFFSET_TIF),
        format!(
            "-DRUST_OFF_RGBA_STOPONERR={}",
            TiffRgbaImage::OFFSET_STOPONERR
        ),
        format!(
            "-DRUST_OFF_RGBA_IS_CONTIG={}",
            TiffRgbaImage::OFFSET_IS_CONTIG
        ),
        format!("-DRUST_OFF_RGBA_ALPHA={}", TiffRgbaImage::OFFSET_ALPHA),
        format!("-DRUST_OFF_RGBA_WIDTH={}", TiffRgbaImage::OFFSET_WIDTH),
        format!("-DRUST_OFF_RGBA_HEIGHT={}", TiffRgbaImage::OFFSET_HEIGHT),
        format!(
            "-DRUST_OFF_RGBA_BPS={}",
            TiffRgbaImage::OFFSET_BITSPERSAMPLE
        ),
        format!(
            "-DRUST_OFF_RGBA_SPP={}",
            TiffRgbaImage::OFFSET_SAMPLESPERPIXEL
        ),
        format!(
            "-DRUST_OFF_RGBA_ORIENTATION={}",
            TiffRgbaImage::OFFSET_ORIENTATION
        ),
        format!(
            "-DRUST_OFF_RGBA_REQ_ORIENTATION={}",
            TiffRgbaImage::OFFSET_REQ_ORIENTATION
        ),
        format!(
            "-DRUST_OFF_RGBA_PHOTOMETRIC={}",
            TiffRgbaImage::OFFSET_PHOTOMETRIC
        ),
        format!("-DRUST_OFF_RGBA_REDCMAP={}", TiffRgbaImage::OFFSET_REDCMAP),
        format!(
            "-DRUST_OFF_RGBA_GREENCMAP={}",
            TiffRgbaImage::OFFSET_GREENCMAP
        ),
        format!(
            "-DRUST_OFF_RGBA_BLUECMAP={}",
            TiffRgbaImage::OFFSET_BLUECMAP
        ),
        format!("-DRUST_OFF_RGBA_GET={}", TiffRgbaImage::OFFSET_GET),
        format!("-DRUST_OFF_RGBA_PUT={}", TiffRgbaImage::OFFSET_PUT),
        format!("-DRUST_OFF_RGBA_MAP={}", TiffRgbaImage::OFFSET_MAP),
        format!("-DRUST_OFF_RGBA_BWMAP={}", TiffRgbaImage::OFFSET_BW_MAP),
        format!("-DRUST_OFF_RGBA_PALMAP={}", TiffRgbaImage::OFFSET_PAL_MAP),
        format!("-DRUST_OFF_RGBA_YCBCR={}", TiffRgbaImage::OFFSET_YCBCR),
        format!("-DRUST_OFF_RGBA_CIELAB={}", TiffRgbaImage::OFFSET_CIELAB),
        format!("-DRUST_OFF_RGBA_UATOAA={}", TiffRgbaImage::OFFSET_UA_TO_AA),
        format!(
            "-DRUST_OFF_RGBA_BITDEPTH16TO8={}",
            TiffRgbaImage::OFFSET_BITDEPTH16_TO_8
        ),
        format!(
            "-DRUST_OFF_RGBA_ROW_OFFSET={}",
            TiffRgbaImage::OFFSET_ROW_OFFSET
        ),
        format!(
            "-DRUST_OFF_RGBA_COL_OFFSET={}",
            TiffRgbaImage::OFFSET_COL_OFFSET
        ),
    ];

    let c_bin = out_dir.join(if cfg!(windows) {
        "abi_layout_c11.exe"
    } else {
        "abi_layout_c11"
    });
    compile_and_link_c_or_cpp(
        &layout_src,
        &c_bin,
        &inc_dir,
        &inc_tiff_dir,
        &profile_dir,
        &out_dir,
        &shared_lib,
        false,
        &defs,
    );
    run_harness_bin(&c_bin, &out_dir, &profile_dir, &[]);

    let cpp_bin = out_dir.join(if cfg!(windows) {
        "abi_layout_cpp20.exe"
    } else {
        "abi_layout_cpp20"
    });
    compile_and_link_c_or_cpp(
        &layout_src,
        &cpp_bin,
        &inc_dir,
        &inc_tiff_dir,
        &profile_dir,
        &out_dir,
        &shared_lib,
        true,
        &defs,
    );
    run_harness_bin(&cpp_bin, &out_dir, &profile_dir, &[]);
}
