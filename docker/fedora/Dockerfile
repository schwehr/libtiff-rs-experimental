# Copyright 2026 Google LLC
# SPDX-License-Identifier: Apache-2.0

FROM fedora:41
RUN dnf install -y gcc gcc-c++ make clang llvm python3 python3-coverage binutils \
    curl ca-certificates pkgconf-pkg-config libtiff-devel libgeotiff-devel && dnf clean all
ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH=/usr/local/cargo/bin:$PATH \
    RUSTFLAGS="-C relocation-model=pic -C link-arg=-Wl,-z,relro,-z,now"
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- \
    -y --profile minimal --default-toolchain 1.95.0 && \
    rustup --version && rustc --version && cargo --version
WORKDIR /src
COPY . /src
