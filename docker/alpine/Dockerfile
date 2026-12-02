# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

FROM alpine:3.20
RUN apk add --no-cache bash build-base clang llvm python3 py3-coverage binutils \
    curl ca-certificates pkgconf musl-dev tiff-dev libgeotiff-dev
ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH \
    RUSTFLAGS="-C target-feature=-crt-static -C relocation-model=pic"
RUN ARCH="$(uname -m)" && \
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- \
    -y --profile minimal --default-toolchain 1.95.0 --default-host "${ARCH}-unknown-linux-musl" && \
    rustup target add "${ARCH}-unknown-linux-musl" && \
    rustup --version && rustc --version && cargo --version
WORKDIR /src
COPY . /src
