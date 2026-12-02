#!/usr/bin/env bash
# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0
#
# Package macOS Universal2 (arm64 + x86_64) fat libraries for libtiff-cabi
# (libtiff.6.dylib, libtiff.a) and optionally libgeotiff-cabi (libgeotiff.5.dylib,
# libgeotiff.a), and verify lipo, otool -D/-L, and nm -gU export hygiene.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

PROFILE="release"
TARGET_DIR="${REPO_ROOT}/target"
OUT_DIR=""
REQUIRE_GEOTIFF="0"

usage() {
  cat <<'EOF' >&2
Usage: package_macos_universal2.sh [--profile debug|release] [--target-dir DIR] [--out-dir DIR] [--with-geotiff]
EOF
  exit 2
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile)
      [[ $# -ge 2 ]] || usage
      PROFILE="$2"
      shift 2
      ;;
    --target-dir)
      [[ $# -ge 2 ]] || usage
      TARGET_DIR="$2"
      shift 2
      ;;
    --out-dir)
      [[ $# -ge 2 ]] || usage
      OUT_DIR="$2"
      shift 2
      ;;
    --with-geotiff)
      REQUIRE_GEOTIFF="1"
      shift
      ;;
    -h|--help)
      usage
      ;;
    *)
      usage
      ;;
  esac
done

if [[ -z "${OUT_DIR}" ]]; then
  OUT_DIR="${TARGET_DIR}/universal2/${PROFILE}"
fi

mkdir -p "${OUT_DIR}"

check_no_forbidden_deps() {
  local dylib="$1"
  local otool_l
  otool_l="$(otool -L "${dylib}" | tail -n +2)"
  if printf '%s\n' "${otool_l}" | grep -Eqi '(libz(\.|/|$)|libdeflate|libzstd|liblzma|libjpeg|libturbojpeg|libwebp|libsharpyuv|libLerc|libjbig|libsqlite3|libproj|/opt/homebrew|/usr/local)'; then
    echo "ERROR: ${dylib} links forbidden external/C-codec library:" >&2
    printf '%s\n' "${otool_l}" >&2
    return 1
  fi
}

verify_dylib_exports() {
  local dylib="$1"
  local exports_file="$2"
  local arch
  local expected_list
  expected_list="$(grep -v -E '^\s*(#|$)' "${exports_file}" | LC_ALL=C sort -u)"

  for arch in arm64 x86_64; do
    local actual_list
    actual_list="$(nm -gU -arch "${arch}" "${dylib}" | awk '{print $NF}' | LC_ALL=C sort -u)"
    if ! diff -u <(printf '%s\n' "${expected_list}") <(printf '%s\n' "${actual_list}"); then
      echo "ERROR: ${dylib} (${arch}) exported symbol mismatch against ${exports_file}" >&2
      return 1
    fi
  done
}

package_one() {
  local base_name="$1"
  local versioned_dylib="$2"
  local install_name="$3"
  local exports_file="${4:-}"

  local arm_dir="${TARGET_DIR}/aarch64-apple-darwin/${PROFILE}"
  local x86_dir="${TARGET_DIR}/x86_64-apple-darwin/${PROFILE}"
  local arm_dylib="${arm_dir}/lib${base_name}.dylib"
  local x86_dylib="${x86_dir}/lib${base_name}.dylib"
  local out_dylib="${OUT_DIR}/${versioned_dylib}"

  if [[ ! -f "${arm_dylib}" || ! -f "${x86_dylib}" ]]; then
    echo "ERROR: Missing slice(s): ${arm_dylib} or ${x86_dylib}" >&2
    return 1
  fi

  lipo -create "${arm_dylib}" "${x86_dylib}" -output "${out_dylib}"
  ln -sf "${versioned_dylib}" "${OUT_DIR}/lib${base_name}.dylib"

  local lipo_out
  lipo_out="$(lipo -info "${out_dylib}")"
  echo "${lipo_out}"
  printf '%s\n' "${lipo_out}" | grep -q "arm64"
  printf '%s\n' "${lipo_out}" | grep -q "x86_64"

  local id_out
  id_out="$(otool -D "${out_dylib}")"
  echo "${id_out}"
  printf '%s\n' "${id_out}" | grep -Fq "${install_name}"

  otool -L "${out_dylib}"
  check_no_forbidden_deps "${out_dylib}"

  if [[ "${base_name}" == "tiff" ]]; then
    otool -L "${out_dylib}" | grep -Fq "compatibility version 7.0.0"
    otool -L "${out_dylib}" | grep -Fq "current version 7.2.0"
  elif [[ "${base_name}" == "geotiff" ]]; then
    otool -L "${out_dylib}" | grep -Fq "compatibility version 5.0.0"
    otool -L "${out_dylib}" | grep -Fq "current version 5.2.3"
  fi

  if [[ -n "${exports_file}" ]]; then
    if [[ ! -f "${exports_file}" ]]; then
      echo "ERROR: Missing exports file: ${exports_file}" >&2
      return 1
    fi
    verify_dylib_exports "${out_dylib}" "${exports_file}"
  fi

  local arm_a="${arm_dir}/lib${base_name}.a"
  local x86_a="${x86_dir}/lib${base_name}.a"
  if [[ -f "${arm_a}" && -f "${x86_a}" ]]; then
    local out_a="${OUT_DIR}/lib${base_name}.a"
    lipo -create "${arm_a}" "${x86_a}" -output "${out_a}"
    lipo -info "${out_a}"
    if nm -gU "${out_a}" 2>/dev/null | grep -Eq "lib(geo)?tiff_rs_.*_probe"; then
      echo "ERROR: ${out_a} contains leaked lib(geo)tiff_rs_*_probe symbols" >&2
      return 1
    fi
  fi
}

package_one \
  "tiff" \
  "libtiff.6.dylib" \
  "@rpath/libtiff.6.dylib" \
  "${REPO_ROOT}/crates/libtiff-cabi/libtiff.exports"

GEOTIFF_ARM="${TARGET_DIR}/aarch64-apple-darwin/${PROFILE}/libgeotiff.dylib"
GEOTIFF_X86="${TARGET_DIR}/x86_64-apple-darwin/${PROFILE}/libgeotiff.dylib"
if [[ "${REQUIRE_GEOTIFF}" == "1" || ( -f "${GEOTIFF_ARM}" && -f "${GEOTIFF_X86}" ) ]]; then
  package_one \
    "geotiff" \
    "libgeotiff.5.dylib" \
    "@rpath/libgeotiff.5.dylib" \
    "${REPO_ROOT}/crates/libgeotiff-cabi/libgeotiff.exports"
fi

echo "OK: Packaged Universal2 macOS libraries in ${OUT_DIR}"
