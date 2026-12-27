//! Minimal PNG writer for embedding a captured frame in a page.
//!
//! The workspace carries no image dependency and does not need one for this.
//! PNG's compressed stream is zlib, and zlib permits *stored* deflate blocks —
//! literal bytes with a five-byte header — so a valid PNG can be written with
//! no compressor at all. A 256×240 NES frame comes out at about 185 KB, which
//! is nothing for a page written a few times a minute onto a local disk, and
//! it buys the run a picture of itself without adding a crate.

/// Encode 8-bit RGB pixels as a PNG.
///
/// `rgb` must hold `width * height * 3` bytes in row-major order. Returns
/// `None` when it does not, rather than writing a file that claims otherwise.
#[must_use]
pub fn encode_rgb(width: u32, height: u32, rgb: &[u8]) -> Option<Vec<u8>> {
    let expected = (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(3)?;
    if rgb.len() != expected || width == 0 || height == 0 {
        return None;
    }
    // Every PNG scanline is prefixed by its filter type; zero means "none".
    let mut raw = Vec::with_capacity(expected + height as usize);
    for row in rgb.chunks_exact(width as usize * 3) {
        raw.push(0);
        raw.extend_from_slice(row);
    }

    let mut png = Vec::with_capacity(raw.len() + 1024);
    png.extend_from_slice(&[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);
    let mut header = Vec::with_capacity(13);
    header.extend_from_slice(&width.to_be_bytes());
    header.extend_from_slice(&height.to_be_bytes());
    header.extend_from_slice(&[8, 2, 0, 0, 0]);
    write_chunk(&mut png, *b"IHDR", &header);
    write_chunk(&mut png, *b"IDAT", &zlib_stored(&raw));
    write_chunk(&mut png, *b"IEND", &[]);
    Some(png)
}

/// Wrap bytes as a data URI a page can use as an image source.
#[must_use]
pub fn data_uri(png: &[u8]) -> String {
    format!("data:image/png;base64,{}", base64(png))
}

fn write_chunk(out: &mut Vec<u8>, kind: [u8; 4], body: &[u8]) {
    let length = u32::try_from(body.len()).unwrap_or(u32::MAX);
    out.extend_from_slice(&length.to_be_bytes());
    out.extend_from_slice(&kind);
    out.extend_from_slice(body);
    let mut crc = Crc::new();
    crc.update(&kind);
    crc.update(body);
    out.extend_from_slice(&crc.finish().to_be_bytes());
}

/// A zlib stream whose deflate blocks are all stored.
fn zlib_stored(raw: &[u8]) -> Vec<u8> {
    const MAX_BLOCK: usize = 65_535;
    let mut out = Vec::with_capacity(raw.len() + raw.len() / MAX_BLOCK * 5 + 8);
    // 0x78 0x01: deflate, 32 KiB window, no preset dictionary, fastest level.
    out.extend_from_slice(&[0x78, 0x01]);
    let mut chunks = raw.chunks(MAX_BLOCK).peekable();
    if raw.is_empty() {
        out.extend_from_slice(&[0x01, 0x00, 0x00, 0xff, 0xff]);
    }
    while let Some(chunk) = chunks.next() {
        let length = u16::try_from(chunk.len()).unwrap_or(u16::MAX);
        out.push(u8::from(chunks.peek().is_none()));
        out.extend_from_slice(&length.to_le_bytes());
        out.extend_from_slice(&(!length).to_le_bytes());
        out.extend_from_slice(chunk);
    }
    out.extend_from_slice(&adler32(raw).to_be_bytes());
    out
}

fn adler32(bytes: &[u8]) -> u32 {
    let (mut low, mut high) = (1_u32, 0_u32);
    for byte in bytes {
        low = (low + u32::from(*byte)) % 65_521;
        high = (high + low) % 65_521;
    }
    (high << 16) | low
}

/// Bitwise CRC-32, computed without a lookup table.
struct Crc(u32);

impl Crc {
    const fn new() -> Self {
        Self(0xffff_ffff)
    }

    fn update(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 ^= u32::from(*byte);
            for _ in 0..8 {
                let carry = self.0 & 1;
                self.0 >>= 1;
                if carry != 0 {
                    self.0 ^= 0xedb8_8320;
                }
            }
        }
    }

    const fn finish(self) -> u32 {
        self.0 ^ 0xffff_ffff
    }
}

fn base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for group in bytes.chunks(3) {
        let packed = group
            .iter()
            .enumerate()
            .fold(0_u32, |packed, (index, byte)| {
                packed | (u32::from(*byte) << (16 - 8 * index))
            });
        for slot in 0..4 {
            if slot <= group.len() {
                let index = (packed >> (18 - 6 * slot)) & 0x3f;
                out.push(char::from(ALPHABET[index as usize]));
            } else {
                out.push('=');
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_encoded_frame_is_a_png_of_the_right_shape() {
        let png = encode_rgb(2, 2, &[255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255])
            .expect("four pixels encode");
        assert_eq!(&png[..8], &[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a]);
        assert_eq!(&png[12..16], b"IHDR");
        assert_eq!(&png[16..20], &2_u32.to_be_bytes());
        assert_eq!(&png[20..24], &2_u32.to_be_bytes());
        assert_eq!(&png[png.len() - 8..png.len() - 4], b"IEND");
    }

    #[test]
    fn a_wrong_sized_buffer_is_refused_rather_than_mislabelled() {
        assert!(encode_rgb(2, 2, &[0; 11]).is_none());
        assert!(encode_rgb(0, 2, &[]).is_none());
    }

    #[test]
    fn adler_and_crc_match_their_published_check_values() {
        // The zlib and PNG specifications both publish a check value for
        // "123456789"; a transposed constant would pass every visual test and
        // still produce a file no decoder accepts.
        assert_eq!(adler32(b"123456789"), 0x091e_01de);
        let mut crc = Crc::new();
        crc.update(b"123456789");
        assert_eq!(crc.finish(), 0xcbf4_3926);
    }

    #[test]
    fn base64_matches_its_published_vectors() {
        assert_eq!(base64(b""), "");
        assert_eq!(base64(b"f"), "Zg==");
        assert_eq!(base64(b"fo"), "Zm8=");
        assert_eq!(base64(b"foo"), "Zm9v");
        assert_eq!(base64(b"foobar"), "Zm9vYmFy");
    }
}
