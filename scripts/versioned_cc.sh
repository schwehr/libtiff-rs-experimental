#!/usr/bin/env bash
# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
#
# Linker wrapper for cdylib builds with GNU ELF --version-script maps.
# Rust's cdylib linker driver emits an anonymous `-Wl,--version-script=/tmp/.../list`.
# GNU ld rejects combining an anonymous script with a named version script, so
# when LIBTIFF_VERSION_SCRIPT is set this wrapper filters out Rust's `/list`
# script and supplies `--version-script=$LIBTIFF_VERSION_SCRIPT` instead.

set -euo pipefail

REAL_CC="${LIBTIFF_REAL_CC:-clang-21}"
if ! command -v "${REAL_CC}" >/dev/null 2>&1; then
  REAL_CC="cc"
fi

if [[ -z "${LIBTIFF_VERSION_SCRIPT:-}" ]]; then
  exec "${REAL_CC}" "$@"
fi

filtered=()
for arg in "$@"; do
  if [[ "${arg}" == -Wl,--version-script=*/list ]]; then
    continue
  fi
  filtered+=("${arg}")
done

exec "${REAL_CC}" "${filtered[@]}" "-Wl,--version-script=${LIBTIFF_VERSION_SCRIPT}"
