// SPDX-License-Identifier: Apache-2.0

//! The size in a PNG header says nothing about how much its compressed data unpacks to.
#![allow(clippy::unwrap_used)]
mod peak;

struct Bits {
    bytes: Vec<u8>,
    used: usize,
}

impl Bits {
    fn put(&mut self, bit: u8) {
        if self.used.is_multiple_of(8) {
            self.bytes.push(0);
        }
        let last = self.bytes.len() - 1;
        self.bytes[last] |= bit << (self.used % 8);
        self.used += 1;
    }

    fn code(&mut self, code: u16, length: u32) {
        for at in (0..length).rev() {
            self.put(u8::from(code >> at & 1 == 1));
        }
    }
}

/// zlib data of at least `size` zeros, 13 bits for every 258 of them.
fn zeros(size: usize) -> Vec<u8> {
    let mut bits = Bits {
        bytes: vec![0x78, 0x01],
        used: 16,
    };
    for bit in [1, 1, 0] {
        bits.put(bit);
    }
    bits.code(0b0011_0000, 8);
    for _ in 0..size.div_ceil(258) {
        bits.code(0b1100_0101, 8);
        bits.code(0, 5);
    }
    bits.code(0, 7);
    bits.bytes.extend([0; 4]);
    bits.bytes
}

fn chunk(file: &mut Vec<u8>, kind: &[u8], data: &[u8]) {
    file.extend(u32::try_from(data.len()).unwrap().to_be_bytes());
    file.extend(kind);
    file.extend(data);
    file.extend([0; 4]);
}

#[test]
fn one_pixel_does_not_unpack_to_half_a_gigabyte() {
    let mut file = b"\x89PNG\r\n\x1a\n".to_vec();
    chunk(&mut file, b"IHDR", &[0, 0, 0, 1, 0, 0, 0, 1, 8, 2, 0, 0, 0]);
    chunk(&mut file, b"IDAT", &zeros(512 << 20));
    chunk(&mut file, b"IEND", &[]);
    let before = peak::bytes();
    let decoded = konyok_media::decode(&file).map(|image| (image.w, image.h));
    let grown = peak::bytes() - before;
    assert!(
        grown < 64 << 20,
        "a file of {} KiB with one pixel took {} MiB ({decoded:?})",
        file.len() >> 10,
        grown >> 20
    );
}
