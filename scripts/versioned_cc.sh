#!/usr/bin/env bash
# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
#
# Linker wrapper for cdylib builds with GNU ELF --version-script maps.
# Rust's cdylib linker driver emits an anonymous `-Wl,--version-script=/tmp/.../list`.
# GNU ld rejects combining an anonymous script with a named version script, so
# when LIBTIFF_VERSION_SCRIPT is set (or LIBTIFF_AUTO_VERSION_SCRIPT!=0 selects the
# matching map by SONAME / output filename), this wrapper filters out Rust's `/list`
# script and supplies `--version-script=<map>` instead.

set -euo pipefail

REAL_CC="${LIBTIFF_REAL_CC:-clang-21}"
if ! command -v "${REAL_CC}" >/dev/null 2>&1; then
  REAL_CC="cc"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SELECTED_MAP="${LIBTIFF_VERSION_SCRIPT:-}"
RUST_LIST_FILE=""
for arg in "$@"; do
  if [[ "${arg}" == -Wl,--version-script=*/list ]]; then
    RUST_LIST_FILE="${arg#-Wl,--version-script=}"
  fi
done

if [[ -z "${SELECTED_MAP}" && "${LIBTIFF_AUTO_VERSION_SCRIPT:-1}" != "0" ]]; then
  for arg in "$@"; do
    case "${arg}" in
      -Wl,-soname,libtiff.so.6)
        SELECTED_MAP="${REPO_ROOT}/crates/libtiff-cabi/libtiff.map"
        ;;
      -Wl,-soname,libgeotiff.so.5)
        SELECTED_MAP="${REPO_ROOT}/crates/libgeotiff-cabi/libgeotiff.map"
        ;;
      *libc_variadic_abi*.so)
        if [[ -n "${RUST_LIST_FILE}" && -f "${RUST_LIST_FILE}" ]] && grep -q "libtiff_rs_varargs_probe_2" "${RUST_LIST_FILE}"; then
          SELECTED_MAP="${REPO_ROOT}/include/c_tests/variadic_abi.map"
        fi
        ;;
    esac
  done
fi

if [[ -z "${SELECTED_MAP}" ]]; then
  exec "${REAL_CC}" "$@"
fi

filtered=()
for arg in "$@"; do
  if [[ "${arg}" == -Wl,--version-script=*/list ]]; then
    continue
  fi
  filtered+=("${arg}")
done

exec "${REAL_CC}" "${filtered[@]}" "-Wl,--version-script=${SELECTED_MAP}"
