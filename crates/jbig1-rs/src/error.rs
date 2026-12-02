// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Error types for ITU-T T.82 / ISO/IEC 11544 JBIG1 encoding and decoding.

use core::fmt;

/// Result alias for JBIG1 codec operations.
pub type Result<T> = core::result::Result<T, JbigError>;

/// Errors produced while parsing, validating, encoding, or decoding JBIG1 (ITU-T T.82) streams.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JbigError {
    /// Input buffer ended before the required header, table, marker, or stripe data was read.
    TruncatedInput {
        /// Minimum number of bytes expected at this point.
        expected: usize,
        /// Actual number of remaining bytes.
        actual: usize,
    },
    /// BIH `dl > d` (lowest resolution layer exceeds highest resolution layer).
    InvalidLayerRange {
        /// Initial (lowest) resolution layer in this BIE.
        dl: u8,
        /// Final (highest) resolution layer in this BIE.
        d: u8,
    },
    /// BIH number of bit-planes `p` is zero or exceeds configured limits.
    InvalidPlanes(u8),
    /// BIH reserved byte 3 was non-zero.
    InvalidReservedByte(u8),
    /// Image dimensions `xd`, `yd`, or stripe height `l0` were zero or invalid.
    InvalidDimensions {
        /// Horizontal image width at highest layer.
        xd: u32,
        /// Vertical image height at highest layer.
        yd: u32,
        /// Lines per stripe at lowest layer.
        l0: u32,
    },
    /// Adaptive template limits exceeded ITU-T T.82 bounds (`mx <= 127`, `my <= 255`).
    InvalidAtBounds {
        /// Maximum horizontal AT offset.
        mx: u8,
        /// Maximum vertical AT offset.
        my: u8,
    },
    /// BIH `order` byte has reserved bits set or an illegal `(SEQ, ILEAVE, SMID)` combination.
    InvalidOrder(u8),
    /// BIH `options` byte has reserved bits set or invalid option combination.
    InvalidOptions(u8),
    /// Image dimensions exceed configured `DoS` protection bounds.
    DimensionLimitExceeded {
        /// Requested image width.
        width: u32,
        /// Requested image height.
        height: u32,
        /// Configured maximum width.
        max_width: u32,
        /// Configured maximum height.
        max_height: u32,
    },
    /// Buffer allocation would exceed configured memory limit.
    AllocationLimitExceeded {
        /// Requested allocation size in bytes.
        requested: usize,
        /// Configured limit in bytes.
        limit: usize,
    },
    /// Encoded output stream would exceed configured byte limit.
    OutputLimitExceeded {
        /// Configured maximum encoded output size in bytes.
        limit: usize,
    },
    /// BIH requested `DPLAST` reuse of a prior private DP table, but none was provided.
    MissingPreviousDpTable,
    /// Unknown or reserved marker code after `ESC` (`0xFF`).
    InvalidMarker(u8),
    /// Valid marker encountered in a disallowed stream location.
    UnexpectedMarker {
        /// Marker code byte following `0xFF`.
        marker: u8,
        /// Human-readable description of the stream context.
        context: &'static str,
    },
    /// Stream contained an `ABORT` (`0xFF 0x04`) marker.
    Aborted,
    /// `NEWLEN` marker was illegal (e.g., `VLENGTH` disabled or out of bounds).
    InvalidNewlen {
        /// Proposed new `YD`.
        new_yd: u32,
        /// Current `YD` prior to update.
        current_yd: u32,
        /// Minimum allowed `YD` given already-decoded lines.
        min_yd: u32,
    },
    /// `ATMOVE` marker specified out-of-range or non-causal offsets.
    InvalidAtmove {
        /// Stripe-relative line index `y_at`.
        y_at: u32,
        /// Horizontal AT offset `tx`.
        tx: i8,
        /// Vertical AT offset `ty`.
        ty: u8,
    },
    /// Stripe coded data ended without `SDNORM` (`0xFF 0x02`) or `SDRST` (`0xFF 0x03`).
    MissingStripeTerminator,
    /// Unexpected trailing bytes remained after decoding all stripes/layers/planes.
    TrailingData(usize),
    /// Caller-provided encoder or configuration parameters were invalid.
    InvalidInput(&'static str),
}

impl fmt::Display for JbigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedInput { expected, actual } => {
                write!(
                    f,
                    "truncated JBIG1 input: expected at least {expected} bytes, got {actual}"
                )
            }
            Self::InvalidLayerRange { dl, d } => {
                write!(f, "invalid resolution layer range: dl={dl} > d={d}")
            }
            Self::InvalidPlanes(p) => write!(f, "invalid plane count: {p}"),
            Self::InvalidReservedByte(v) => {
                write!(f, "invalid BIH reserved byte 3: 0x{v:02x} (expected 0x00)")
            }
            Self::InvalidDimensions { xd, yd, l0 } => {
                write!(f, "invalid JBIG1 dimensions: xd={xd}, yd={yd}, l0={l0}")
            }
            Self::InvalidAtBounds { mx, my } => {
                write!(
                    f,
                    "invalid AT offset bounds: mx={mx}, my={my} (mx must be <= 127)"
                )
            }
            Self::InvalidOrder(order) => write!(f, "invalid BIH order flags: 0x{order:02x}"),
            Self::InvalidOptions(opt) => write!(f, "invalid BIH options flags: 0x{opt:02x}"),
            Self::DimensionLimitExceeded {
                width,
                height,
                max_width,
                max_height,
            } => write!(
                f,
                "image dimensions {width}x{height} exceed limit {max_width}x{max_height}"
            ),
            Self::AllocationLimitExceeded { requested, limit } => {
                write!(
                    f,
                    "allocation {requested} bytes exceeds limit {limit} bytes"
                )
            }
            Self::OutputLimitExceeded { limit } => {
                write!(f, "encoded JBIG1 output exceeds limit {limit} bytes")
            }
            Self::MissingPreviousDpTable => {
                write!(f, "BIH specifies DPLAST without a prior private DP table")
            }
            Self::InvalidMarker(m) => write!(f, "invalid JBIG1 marker code: 0x{m:02x}"),
            Self::UnexpectedMarker { marker, context } => {
                write!(f, "unexpected JBIG1 marker 0x{marker:02x} in {context}")
            }
            Self::Aborted => write!(f, "JBIG1 stream aborted via ABORT marker"),
            Self::InvalidNewlen {
                new_yd,
                current_yd,
                min_yd,
            } => write!(
                f,
                "invalid NEWLEN yd={new_yd} (current={current_yd}, min={min_yd})"
            ),
            Self::InvalidAtmove { y_at, tx, ty } => {
                write!(f, "invalid ATMOVE y_at={y_at}, tx={tx}, ty={ty}")
            }
            Self::MissingStripeTerminator => {
                write!(f, "stripe ended without SDNORM or SDRST marker")
            }
            Self::TrailingData(n) => {
                write!(f, "unexpected {n} trailing bytes after end of JBIG1 stream")
            }
            Self::InvalidInput(msg) => write!(f, "invalid JBIG1 input: {msg}"),
        }
    }
}

impl std::error::Error for JbigError {}
