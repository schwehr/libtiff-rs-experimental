# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

FROM debian:bookworm
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential clang llvm python3 python3-coverage curl ca-certificates binutils \
    pkg-config libtiff-dev libgeotiff-dev && rm -rf /var/lib/apt/lists/*
ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- \
    -y --profile minimal --default-toolchain 1.95.0 && \
    rustup --version && rustc --version && cargo --version
WORKDIR /src
COPY . /src
