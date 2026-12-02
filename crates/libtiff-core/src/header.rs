// Copyright 2026 Google LLC
// SPDX-License-Identifier: Apache-2.0

//! Container header parsing and serialization for Classic TIFF (`42`),
//! `BigTIFF` (`43`), and Microsoft Document Imaging (`MDI`, `EP`/`PE`, `42`),
//! plus byte-order helpers.

use crate::common::{ByteOrder, HeaderKind, Result, TiffError, TiffIo};

/// Byte length of a Classic TIFF file header (`8` bytes).
pub const CLASSIC_HEADER_LEN: usize = 8;
/// Byte length of a `BigTIFF` file header (`16` bytes).
pub const BIGTIFF_HEADER_LEN: usize = 16;
/// Byte length of an `MDI` file header (`8` bytes).
pub const MDI_HEADER_LEN: usize = 8;

/// TIFF header version number for Classic TIFF and `MDI` (`42`).
pub const TIFF_VERSION_CLASSIC: u16 = 42;
/// TIFF header version number for `BigTIFF` (`43`).
pub const TIFF_VERSION_BIG: u16 = 43;

/// Required `BigTIFF` byte-offset size field (`8` bytes).
pub const BIGTIFF_OFFSET_SIZE: u16 = 8;
/// Required `BigTIFF` reserved header field (`0`).
pub const BIGTIFF_RESERVED: u16 = 0;

/// Little-endian TIFF magic bytes (`"II"`, `0x4949`).
pub const MAGIC_LITTLE_ENDIAN: [u8; 2] = [b'I', b'I'];
/// Big-endian TIFF magic bytes (`"MM"`, `0x4D4D`).
pub const MAGIC_BIG_ENDIAN: [u8; 2] = [b'M', b'M'];
/// Little-endian `MDI` magic bytes (`"EP"`, `0x5045` on little-endian hosts).
pub const MAGIC_MDI_LITTLE_ENDIAN: [u8; 2] = [b'E', b'P'];
/// Big-endian `MDI` magic bytes (`"PE"`, `0x4550` on little-endian hosts).
pub const MAGIC_MDI_BIG_ENDIAN: [u8; 2] = [b'P', b'E'];

/// Parsed or constructible TIFF / `BigTIFF` / `MDI` container file header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TiffHeader {
    /// Container kind (`Classic`, `BigTiff`, or `Mdi`).
    pub kind: HeaderKind,
    /// Byte order used throughout the file (`Little` or `Big`).
    pub byte_order: ByteOrder,
    /// Byte offset of the first Image File Directory (`0` if empty).
    pub first_ifd_offset: u64,
}

impl TiffHeader {
    /// Constructs a validated [`TiffHeader`].
    ///
    /// Rejects `first_ifd_offset > u32::MAX` for `Classic` and `Mdi` containers.
    pub fn new(kind: HeaderKind, byte_order: ByteOrder, first_ifd_offset: u64) -> Result<Self> {
        if !kind.is_bigtiff() && first_ifd_offset > u64::from(u32::MAX) {
            return Err(TiffError::Overflow(
                "classic/MDI first IFD offset exceeds u32::MAX",
            ));
        }
        Ok(Self {
            kind,
            byte_order,
            first_ifd_offset,
        })
    }

    /// Constructs a Classic TIFF header (`42`).
    #[must_use]
    pub const fn classic(byte_order: ByteOrder, first_ifd_offset: u32) -> Self {
        Self {
            kind: HeaderKind::Classic,
            byte_order,
            first_ifd_offset: first_ifd_offset as u64,
        }
    }

    /// Constructs a `BigTIFF` header (`43`).
    #[must_use]
    pub const fn bigtiff(byte_order: ByteOrder, first_ifd_offset: u64) -> Self {
        Self {
            kind: HeaderKind::BigTiff,
            byte_order,
            first_ifd_offset,
        }
    }

    /// Constructs an `MDI` header (`42`).
    #[must_use]
    pub const fn mdi(byte_order: ByteOrder, first_ifd_offset: u32) -> Self {
        Self {
            kind: HeaderKind::Mdi,
            byte_order,
            first_ifd_offset: first_ifd_offset as u64,
        }
    }

    /// Returns the serialized byte length of this header (`8` or `16`).
    #[must_use]
    pub const fn header_len(&self) -> usize {
        match self.kind {
            HeaderKind::Classic => CLASSIC_HEADER_LEN,
            HeaderKind::BigTiff => BIGTIFF_HEADER_LEN,
            HeaderKind::Mdi => MDI_HEADER_LEN,
        }
    }

    /// Returns the version number stored in the header (`42` or `43`).
    #[must_use]
    pub const fn version(&self) -> u16 {
        self.kind.version_number()
    }

    /// Returns `true` for `BigTIFF` containers (`64`-bit offsets).
    #[must_use]
    pub const fn is_bigtiff(&self) -> bool {
        self.kind.is_bigtiff()
    }

    /// Returns `true` for Microsoft Document Imaging (`MDI`) containers.
    #[must_use]
    pub const fn is_mdi(&self) -> bool {
        matches!(self.kind, HeaderKind::Mdi)
    }

    /// Returns `true` when the container uses big-endian byte order (`MM` / `PE`).
    #[must_use]
    pub const fn is_big_endian(&self) -> bool {
        matches!(self.byte_order, ByteOrder::Big)
    }

    /// Returns `true` when the container byte order differs from host endianness.
    #[must_use]
    pub const fn is_byte_swapped(&self) -> bool {
        !matches!(
            (self.byte_order, ByteOrder::native()),
            (ByteOrder::Little, ByteOrder::Little) | (ByteOrder::Big, ByteOrder::Big)
        )
    }

    /// Returns the 2-byte magic signature corresponding to `kind` and `byte_order`.
    #[must_use]
    pub const fn magic_bytes(&self) -> [u8; 2] {
        match (self.kind, self.byte_order) {
            (HeaderKind::Classic | HeaderKind::BigTiff, ByteOrder::Little) => MAGIC_LITTLE_ENDIAN,
            (HeaderKind::Classic | HeaderKind::BigTiff, ByteOrder::Big) => MAGIC_BIG_ENDIAN,
            (HeaderKind::Mdi, ByteOrder::Little) => MAGIC_MDI_LITTLE_ENDIAN,
            (HeaderKind::Mdi, ByteOrder::Big) => MAGIC_MDI_BIG_ENDIAN,
        }
    }

    /// Parses a [`TiffHeader`] from the start of `bytes`.
    pub fn parse_slice(bytes: &[u8]) -> Result<Self> {
        if bytes.len() < CLASSIC_HEADER_LEN {
            return Err(TiffError::InvalidHeader(
                "truncated TIFF header (fewer than 8 bytes)",
            ));
        }

        let (is_mdi, byte_order) = match [bytes[0], bytes[1]] {
            MAGIC_LITTLE_ENDIAN => (false, ByteOrder::Little),
            MAGIC_BIG_ENDIAN => (false, ByteOrder::Big),
            MAGIC_MDI_LITTLE_ENDIAN => (true, ByteOrder::Little),
            MAGIC_MDI_BIG_ENDIAN => (true, ByteOrder::Big),
            other => return Err(TiffError::InvalidMagic(u16::from_be_bytes(other))),
        };

        let version = byte_order.read_u16([bytes[2], bytes[3]]);
        match version {
            TIFF_VERSION_CLASSIC => {
                let first_ifd_offset =
                    u64::from(byte_order.read_u32([bytes[4], bytes[5], bytes[6], bytes[7]]));
                Ok(Self {
                    kind: if is_mdi {
                        HeaderKind::Mdi
                    } else {
                        HeaderKind::Classic
                    },
                    byte_order,
                    first_ifd_offset,
                })
            }
            TIFF_VERSION_BIG => {
                if is_mdi {
                    return Err(TiffError::InvalidHeader(
                        "MDI header cannot use BigTIFF version 43",
                    ));
                }
                if bytes.len() < BIGTIFF_HEADER_LEN {
                    return Err(TiffError::InvalidHeader(
                        "truncated BigTIFF header (fewer than 16 bytes)",
                    ));
                }
                let offset_size = byte_order.read_u16([bytes[4], bytes[5]]);
                if offset_size != BIGTIFF_OFFSET_SIZE {
                    return Err(TiffError::InvalidHeader("BigTIFF offset size must be 8"));
                }
                let reserved = byte_order.read_u16([bytes[6], bytes[7]]);
                if reserved != BIGTIFF_RESERVED {
                    return Err(TiffError::InvalidHeader(
                        "BigTIFF reserved header field must be 0",
                    ));
                }
                let first_ifd_offset = byte_order.read_u64([
                    bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14],
                    bytes[15],
                ]);
                Ok(Self {
                    kind: HeaderKind::BigTiff,
                    byte_order,
                    first_ifd_offset,
                })
            }
            other => Err(TiffError::UnsupportedVersion(other)),
        }
    }

    /// Reads and validates a [`TiffHeader`] from offset `0` of `io`.
    ///
    /// Reads only `8` bytes for Classic/`MDI` streams so valid `8`-byte
    /// header-only files do not fail with premature EOF.
    pub fn read_from(io: &dyn TiffIo) -> Result<Self> {
        let total_len = io.len()?;
        if total_len < CLASSIC_HEADER_LEN as u64 {
            return Err(TiffError::InvalidHeader(
                "truncated TIFF header (fewer than 8 bytes)",
            ));
        }
        let mut head = [0u8; BIGTIFF_HEADER_LEN];
        io.read_at(0, &mut head[..CLASSIC_HEADER_LEN])?;

        // Check whether version is BigTIFF before reading the second 8 bytes.
        let is_bigtiff_candidate = match [head[0], head[1]] {
            MAGIC_LITTLE_ENDIAN => {
                ByteOrder::Little.read_u16([head[2], head[3]]) == TIFF_VERSION_BIG
            }
            MAGIC_BIG_ENDIAN => ByteOrder::Big.read_u16([head[2], head[3]]) == TIFF_VERSION_BIG,
            _ => false,
        };
        if !is_bigtiff_candidate {
            return Self::parse_slice(&head[..CLASSIC_HEADER_LEN]);
        }
        if total_len < BIGTIFF_HEADER_LEN as u64 {
            return Err(TiffError::InvalidHeader(
                "truncated BigTIFF header (fewer than 16 bytes)",
            ));
        }
        io.read_at(CLASSIC_HEADER_LEN as u64, &mut head[CLASSIC_HEADER_LEN..])?;
        Self::parse_slice(&head)
    }

    /// Encodes the header into `out` and returns the number of bytes written
    /// (`8` for Classic/`MDI`, `16` for `BigTIFF`).
    pub fn encode_into(&self, out: &mut [u8]) -> Result<usize> {
        let needed = self.header_len();
        if out.len() < needed {
            return Err(TiffError::OutOfBounds(format!(
                "output buffer length {} is smaller than header length {needed}",
                out.len()
            )));
        }
        let magic = self.magic_bytes();
        out[0..2].copy_from_slice(&magic);
        out[2..4].copy_from_slice(&self.byte_order.write_u16(self.version()));

        if self.is_bigtiff() {
            out[4..6].copy_from_slice(&self.byte_order.write_u16(BIGTIFF_OFFSET_SIZE));
            out[6..8].copy_from_slice(&self.byte_order.write_u16(BIGTIFF_RESERVED));
            out[8..16].copy_from_slice(&self.byte_order.write_u64(self.first_ifd_offset));
        } else {
            let off32 = u32::try_from(self.first_ifd_offset).map_err(|_| {
                TiffError::Overflow("classic/MDI first IFD offset exceeds u32::MAX")
            })?;
            out[4..8].copy_from_slice(&self.byte_order.write_u32(off32));
        }
        Ok(needed)
    }

    /// Serializes the header into a newly allocated `Vec<u8>`.
    pub fn to_vec(&self) -> Result<Vec<u8>> {
        let mut buf = vec![0u8; self.header_len()];
        self.encode_into(&mut buf)?;
        Ok(buf)
    }

    /// Writes the serialized header at offset `0` of `io` and returns the
    /// number of bytes written (`8` or `16`).
    pub fn write_to(&self, io: &mut dyn TiffIo) -> Result<usize> {
        let mut buf = [0u8; BIGTIFF_HEADER_LEN];
        let written = self.encode_into(&mut buf)?;
        io.write_at(0, &buf[..written])?;
        Ok(written)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;
    use crate::io::{FaultTrigger, FaultyIo, MemIo};

    #[test]
    fn roundtrip_all_valid_header_variants() {
        let cases = [
            TiffHeader::classic(ByteOrder::Little, 8),
            TiffHeader::classic(ByteOrder::Big, 0x1234_5678),
            TiffHeader::mdi(ByteOrder::Little, 16),
            TiffHeader::mdi(ByteOrder::Big, 0x8000_0020),
            TiffHeader::bigtiff(ByteOrder::Little, 16),
            TiffHeader::bigtiff(ByteOrder::Big, 0x0123_4567_89AB_CDEF),
        ];

        let mut set = HashSet::new();
        for hdr in cases {
            set.insert(hdr);
            let encoded = hdr.to_vec().unwrap();
            assert_eq!(encoded.len(), hdr.header_len());
            let parsed = TiffHeader::parse_slice(&encoded).unwrap();
            assert_eq!(parsed, hdr);

            let mut mem = MemIo::new();
            assert_eq!(hdr.write_to(&mut mem).unwrap(), hdr.header_len());
            assert_eq!(TiffHeader::read_from(&mem).unwrap(), hdr);
            assert_eq!(hdr.is_big_endian(), hdr.byte_order == ByteOrder::Big);
            assert_eq!(hdr.is_byte_swapped(), hdr.byte_order != ByteOrder::native());
            assert_eq!(hdr.is_mdi(), hdr.kind == HeaderKind::Mdi);
            assert!(!format!("{hdr:?}").is_empty());
        }
        assert_eq!(set.len(), cases.len());
    }

    #[test]
    fn validated_constructor_and_encode_bounds() {
        assert!(TiffHeader::new(HeaderKind::Classic, ByteOrder::Little, 8).is_ok());
        assert!(TiffHeader::new(HeaderKind::Mdi, ByteOrder::Big, u64::from(u32::MAX)).is_ok());
        assert!(TiffHeader::new(HeaderKind::BigTiff, ByteOrder::Little, u64::MAX).is_ok());
        assert_eq!(
            TiffHeader::new(
                HeaderKind::Classic,
                ByteOrder::Little,
                u64::from(u32::MAX) + 1
            )
            .unwrap_err(),
            TiffError::Overflow("classic/MDI first IFD offset exceeds u32::MAX")
        );
        assert_eq!(
            TiffHeader::new(HeaderKind::Mdi, ByteOrder::Big, 1 << 40).unwrap_err(),
            TiffError::Overflow("classic/MDI first IFD offset exceeds u32::MAX")
        );

        let mut too_small = [0u8; 7];
        assert_eq!(
            TiffHeader::classic(ByteOrder::Little, 8)
                .encode_into(&mut too_small)
                .unwrap_err(),
            TiffError::OutOfBounds(String::from(
                "output buffer length 7 is smaller than header length 8"
            ))
        );

        let invalid_raw = TiffHeader {
            kind: HeaderKind::Classic,
            byte_order: ByteOrder::Little,
            first_ifd_offset: 1 << 40,
        };
        assert_eq!(
            invalid_raw.to_vec().unwrap_err(),
            TiffError::Overflow("classic/MDI first IFD offset exceeds u32::MAX")
        );
    }

    #[test]
    fn reject_all_invalid_and_truncated_headers() {
        for n in 0..8usize {
            let mem = MemIo::read_only(vec![b'I'; n]);
            assert_eq!(
                TiffHeader::parse_slice(&mem.as_slice()[..n]).unwrap_err(),
                TiffError::InvalidHeader("truncated TIFF header (fewer than 8 bytes)")
            );
            assert_eq!(
                TiffHeader::read_from(&mem).unwrap_err(),
                TiffError::InvalidHeader("truncated TIFF header (fewer than 8 bytes)")
            );
        }

        assert_eq!(
            TiffHeader::parse_slice(b"XX\x2a\x00\x00\x00\x00\x00"),
            Err(TiffError::InvalidMagic(0x5858))
        );
        assert_eq!(
            TiffHeader::parse_slice(b"IM\x2a\x00\x00\x00\x00\x00"),
            Err(TiffError::InvalidMagic(0x494D))
        );

        assert_eq!(
            TiffHeader::parse_slice(b"II\x2c\x00\x00\x00\x00\x00"),
            Err(TiffError::UnsupportedVersion(44))
        );
        assert_eq!(
            TiffHeader::parse_slice(b"MM\x00\x29\x00\x00\x00\x00"),
            Err(TiffError::UnsupportedVersion(41))
        );
        assert_eq!(
            TiffHeader::parse_slice(b"EP\x00\x2a\x00\x00\x00\x00"),
            Err(TiffError::UnsupportedVersion(0x2a00))
        );

        assert_eq!(
            TiffHeader::parse_slice(b"EP\x2b\x00\x08\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00")
                .unwrap_err(),
            TiffError::InvalidHeader("MDI header cannot use BigTIFF version 43")
        );
        assert_eq!(
            TiffHeader::parse_slice(b"PE\x00\x2b\x00\x08\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00")
                .unwrap_err(),
            TiffError::InvalidHeader("MDI header cannot use BigTIFF version 43")
        );

        for n in 8..16usize {
            let mut raw_le = *b"II\x2b\x00\x08\x00\x00\x00\x10\x00\x00\x00\x00\x00\x00\x00";
            let mem_le = MemIo::read_only(raw_le[..n].to_vec());
            assert_eq!(
                TiffHeader::parse_slice(&raw_le[..n]).unwrap_err(),
                TiffError::InvalidHeader("truncated BigTIFF header (fewer than 16 bytes)")
            );
            assert_eq!(
                TiffHeader::read_from(&mem_le).unwrap_err(),
                TiffError::InvalidHeader("truncated BigTIFF header (fewer than 16 bytes)")
            );
            raw_le[0..4].copy_from_slice(b"MM\x00\x2b");
            let mem_be = MemIo::read_only(raw_le[..n].to_vec());
            assert_eq!(
                TiffHeader::read_from(&mem_be).unwrap_err(),
                TiffError::InvalidHeader("truncated BigTIFF header (fewer than 16 bytes)")
            );
        }

        assert_eq!(
            TiffHeader::parse_slice(b"II\x2b\x00\x04\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00")
                .unwrap_err(),
            TiffError::InvalidHeader("BigTIFF offset size must be 8")
        );
        assert_eq!(
            TiffHeader::parse_slice(b"MM\x00\x2b\x00\x10\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00")
                .unwrap_err(),
            TiffError::InvalidHeader("BigTIFF offset size must be 8")
        );

        assert_eq!(
            TiffHeader::parse_slice(b"II\x2b\x00\x08\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00")
                .unwrap_err(),
            TiffError::InvalidHeader("BigTIFF reserved header field must be 0")
        );
        assert_eq!(
            TiffHeader::parse_slice(b"MM\x00\x2b\x00\x08\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00")
                .unwrap_err(),
            TiffError::InvalidHeader("BigTIFF reserved header field must be 0")
        );

        let len_err = FaultyIo::new(MemIo::new()).with_len_op_fault(FaultTrigger::AtOp(0));
        assert!(
            TiffHeader::read_from(&len_err)
                .unwrap_err()
                .to_string()
                .contains("injected len failure")
        );
        let head_read_err =
            FaultyIo::new(MemIo::from_vec(vec![0u8; 16])).with_read_op_fault(FaultTrigger::AtOp(0));
        assert!(
            TiffHeader::read_from(&head_read_err)
                .unwrap_err()
                .to_string()
                .contains("injected read failure")
        );
        let tail_read_err = FaultyIo::new(MemIo::from_vec(
            b"II\x2b\x00\x08\x00\x00\x00\x10\x00\x00\x00\x00\x00\x00\x00".to_vec(),
        ))
        .with_read_op_fault(FaultTrigger::AtOp(1));
        assert!(
            TiffHeader::read_from(&tail_read_err)
                .unwrap_err()
                .to_string()
                .contains("injected read failure")
        );
        let mut ro_io = MemIo::read_only(Vec::new());
        assert_eq!(
            TiffHeader::classic(ByteOrder::Little, 8).write_to(&mut ro_io),
            Err(TiffError::ReadOnly)
        );
        let invalid_off = TiffHeader {
            kind: HeaderKind::Classic,
            byte_order: ByteOrder::Little,
            first_ifd_offset: 1 << 40,
        };
        assert_eq!(
            invalid_off.write_to(&mut MemIo::new()).unwrap_err(),
            TiffError::Overflow("classic/MDI first IFD offset exceeds u32::MAX")
        );
    }
}
