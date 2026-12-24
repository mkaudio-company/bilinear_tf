//! Discrete Fourier transform for any length.
//!
//! Lengths that are powers of two use an iterative radix-2 transform. All other lengths are
//! expressed as a convolution (Bluestein's algorithm), so every length costs `O(n log n)`.

use num_complex::Complex;
use std::f64::consts::PI;

/// Precomputed tables for transforms of one length. Neither direction is normalized.
pub(crate) struct Fft {
    len: usize,
    radix2: Radix2,
    /// Only present when `len` is not a power of two.
    bluestein: Option<Bluestein>,
}

struct Bluestein {
    /// `exp(-i*pi*k^2/len)` for each `k`.
    chirp: Vec<Complex<f64>>,
    /// Transform of the conjugated chirp, scaled to normalize the convolution.
    filter: Vec<Complex<f64>>,
}

impl Fft {
    pub(crate) fn new(len: usize) -> Self {
        if len <= 1 || len.is_power_of_two() {
            return Self {
                len,
                radix2: Radix2::new(len.max(1)),
                bluestein: None,
            };
        }

        let size = (2 * len - 1).next_power_of_two();
        let radix2 = Radix2::new(size);
        // k^2 is reduced modulo 2*len first, so the angle stays small and exact.
        let period = 2 * len as u128;
        let chirp: Vec<Complex<f64>> = (0..len as u128)
            .map(|k| Complex::from_polar(1.0, -PI * (k * k % period) as f64 / len as f64))
            .collect();

        let mut filter = vec![Complex::new(0.0, 0.0); size];
        for (k, value) in chirp.iter().enumerate() {
            let value = value.conj() / size as f64;
            filter[k] = value;
            filter[(size - k) % size] = value;
        }
        radix2.run(&mut filter);

        Self {
            len,
            radix2,
            bluestein: Some(Bluestein { chirp, filter }),
        }
    }

    /// Replaces `data` with `sum_k data[k] * exp(-i*2*pi*k*n/len)`. `scratch` is reused between
    /// calls to avoid allocating.
    pub(crate) fn forward(&self, data: &mut [Complex<f64>], scratch: &mut Vec<Complex<f64>>) {
        debug_assert_eq!(data.len(), self.len);
        let Some(Bluestein { chirp, filter }) = &self.bluestein else {
            if self.len > 1 {
                self.radix2.run(data);
            }
            return;
        };

        scratch.clear();
        scratch.extend(data.iter().zip(chirp).map(|(x, c)| x * c));
        scratch.resize(filter.len(), Complex::new(0.0, 0.0));
        self.radix2.run(scratch);
        // Conjugating around a second forward transform gives the inverse one.
        for (x, f) in scratch.iter_mut().zip(filter) {
            *x = (*x * f).conj();
        }
        self.radix2.run(scratch);
        for ((out, x), c) in data.iter_mut().zip(scratch.iter()).zip(chirp) {
            *out = x.conj() * c;
        }
    }

    /// Replaces `data` with `sum_k data[k] * exp(+i*2*pi*k*n/len)`.
    pub(crate) fn inverse(&self, data: &mut [Complex<f64>], scratch: &mut Vec<Complex<f64>>) {
        self.forward(data, scratch);
        // Reversing all bins but the first turns the forward transform into the inverse one.
        if let Some(rest) = data.get_mut(1..) {
            rest.reverse();
        }
    }
}

/// Iterative radix-2 transform of a power-of-two length.
struct Radix2 {
    len: usize,
    /// Twiddle factors of all stages one after another: 1, 2, 4, ... values.
    twiddles: Vec<Complex<f64>>,
}

impl Radix2 {
    fn new(len: usize) -> Self {
        debug_assert!(len.is_power_of_two());
        let mut twiddles = Vec::with_capacity(len.saturating_sub(1));
        let mut half = 1;
        while half < len {
            twiddles
                .extend((0..half).map(|k| Complex::from_polar(1.0, -PI * k as f64 / half as f64)));
            half *= 2;
        }
        Self { len, twiddles }
    }

    fn run(&self, data: &mut [Complex<f64>]) {
        debug_assert_eq!(data.len(), self.len);
        if self.len < 2 {
            return;
        }
        let shift = usize::BITS - self.len.trailing_zeros();
        for i in 0..self.len {
            let j = i.reverse_bits() >> shift;
            if i < j {
                data.swap(i, j);
            }
        }

        let mut half = 1;
        while half < self.len {
            let twiddles = &self.twiddles[half - 1..2 * half - 1];
            for block in data.chunks_exact_mut(2 * half) {
                let (low, high) = block.split_at_mut(half);
                for ((a, b), w) in low.iter_mut().zip(high).zip(twiddles) {
                    let t = *b * w;
                    *b = *a - t;
                    *a += t;
                }
            }
            half *= 2;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    fn dft(input: &[Complex<f64>], sign: f64) -> Vec<Complex<f64>> {
        let len = input.len();
        (0..len)
            .map(|n| {
                (0..len)
                    .map(|k| {
                        input[k]
                            * Complex::from_polar(
                                1.0,
                                sign * TAU * (k * n % len) as f64 / len as f64,
                            )
                    })
                    .sum()
            })
            .collect()
    }

    #[test]
    fn matches_the_definition_for_every_length() {
        let mut scratch = Vec::new();
        for len in (0..70).chain([97, 128, 210]) {
            let input: Vec<Complex<f64>> = (0..len)
                .map(|k| Complex::new((k as f64 * 0.7).sin(), (k as f64 * 1.3).cos()))
                .collect();
            let fft = Fft::new(len);

            let mut forward = input.clone();
            fft.forward(&mut forward, &mut scratch);
            let mut inverse = input.clone();
            fft.inverse(&mut inverse, &mut scratch);

            for (actual, expected) in [(forward, dft(&input, -1.0)), (inverse, dft(&input, 1.0))] {
                for (a, e) in actual.iter().zip(&expected) {
                    assert!((a - e).norm() < 1e-10, "len {len}: expected {e}, got {a}");
                }
            }
        }
    }
}
