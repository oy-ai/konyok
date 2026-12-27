// SPDX-License-Identifier: Apache-2.0

//! The random number generator of llama.cpp's `dist` sampler, bit for bit.
//!
//! llama.cpp seeds a `std::mt19937` with the request's 32-bit seed and draws one
//! `std::uniform_real_distribution<double>(0, 1)` per sampled token. With libstdc++ (the fork's build,
//! gcc 13) that draw is `std::generate_canonical<double, 53>`: two 32-bit outputs `r1`, `r2`,
//! `(r1 + r2·2³²) / 2⁶⁴` evaluated in `double`, clamped below 1. [`Mt19937`] and
//! [`Mt19937::next_canonical`] reproduce exactly that, so a seeded request draws the same numbers as
//! llama-server.

/// `std::mt19937` (32-bit Mersenne Twister, MT19937 reference parameters).
#[derive(Clone)]
pub struct Mt19937 {
    state: [u32; 624],
    index: usize,
}

impl std::fmt::Debug for Mt19937 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Mt19937")
            .field("index", &self.index)
            .finish()
    }
}

/// llama.cpp's `LLAMA_DEFAULT_SEED` (`0xFFFFFFFF` = pick a random seed).
pub const DEFAULT_SEED: u32 = 0xFFFF_FFFF;

impl Mt19937 {
    /// `std::mt19937(seed)`.
    pub fn new(seed: u32) -> Self {
        let mut state = [0u32; 624];
        state[0] = seed;
        for i in 1..624 {
            let prev = state[i - 1];
            state[i] = 1_812_433_253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        Mt19937 { state, index: 624 }
    }

    fn twist(&mut self) {
        for i in 0..624 {
            let y = (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % 624] & 0x7fff_ffff);
            let mut v = self.state[(i + 397) % 624] ^ (y >> 1);
            if y & 1 != 0 {
                v ^= 0x9908_b0df;
            }
            self.state[i] = v;
        }
        self.index = 0;
    }

    /// The next 32-bit output (`operator()`).
    pub fn next_u32(&mut self) -> u32 {
        if self.index >= 624 {
            self.twist();
        }
        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// libstdc++ `std::generate_canonical<double, 53>(mt19937)`: a double in `[0, 1)`; a sum that
    /// rounds to 1 becomes `std::nextafter(1.0, 0.0)`.
    pub fn next_canonical(&mut self) -> f64 {
        let r = 4_294_967_296.0f64;
        let mut sum = 0.0f64;
        let mut tmp = 1.0f64;
        for _ in 0..2 {
            sum += f64::from(self.next_u32()) * tmp;
            tmp *= r;
        }
        let ret = sum / tmp;
        if ret >= 1.0 {
            f64::from_bits(1.0f64.to_bits() - 1)
        } else {
            ret
        }
    }
}

/// A seed for `seed = None` / [`DEFAULT_SEED`]: llama.cpp takes `std::random_device`; we mix the
/// clock with a process-wide counter (never `DEFAULT_SEED` itself).
pub fn random_seed() -> u32 {
    use std::hash::{BuildHasher, Hasher};
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let mut h = std::collections::hash_map::RandomState::new().build_hasher();
    h.write_u64(COUNTER.fetch_add(1, Ordering::Relaxed));
    if let Ok(d) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        h.write_u128(d.as_nanos());
    }
    let s = (h.finish() & 0xFFFF_FFFF) as u32;
    if s == DEFAULT_SEED { 0 } else { s }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 10000th output is the one C++11 `[rand.predef]` states for the default seed 5489, the first
    /// outputs come from the reference implementation (`mt19937ar.c`).
    #[test]
    fn matches_the_reference_mt19937() {
        let mut m = Mt19937::new(5489);
        let mut last = 0;
        for _ in 0..10000 {
            last = m.next_u32();
        }
        assert_eq!(last, 4_123_659_995);
        let mut m = Mt19937::new(5489);
        assert_eq!(m.next_u32(), 3_499_211_612);
        assert_eq!(m.next_u32(), 581_869_302);
        assert_eq!(m.next_u32(), 3_890_346_734);
    }

    #[test]
    fn canonical_is_two_draws_in_double() {
        let mut a = Mt19937::new(42);
        let mut b = Mt19937::new(42);
        let r1 = f64::from(b.next_u32());
        let r2 = f64::from(b.next_u32());
        let want = (r1 + r2 * 4_294_967_296.0) / 18_446_744_073_709_551_616.0;
        assert_eq!(a.next_canonical(), want);
        for _ in 0..1000 {
            let v = a.next_canonical();
            assert!((0.0..1.0).contains(&v));
        }
    }

    #[test]
    fn random_seeds_differ() {
        assert_ne!(random_seed(), random_seed());
    }
}
