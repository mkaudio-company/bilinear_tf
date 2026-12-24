//! This crate implements Cohen's class of time-frequency distributions in Rust. It allows computation of the time-frequency distribution of a signal with a chosen kernel function applied in the ambiguity domain.
//! ### Usage
//! ```
//! use bilinear_tf::*;
//! use rand::prelude::*;
//! use rayon::prelude::*;
//!
//! let mut input = vec![0.0;128];
//! input.par_iter_mut().for_each(|element| { *element = thread_rng().gen_range(-1.0..1.0); });
//! let result = bilinear_tf_distribution(&input, cone_shape, 0.001);
//! ```

mod fft;

use fft::Fft;
use no_denormals::*;
use rayon::prelude::*;
use std::f64::consts::PI;

pub use num_complex::Complex;

/// Rows (or columns) moved at once when transposing, to stay within the cache.
const BLOCK: usize = 32;

/// Cohen's Class Distribution Function.
///
/// Returns `result[time][freq]`, with `input.len()` times and frequencies. The ambiguity function
/// of `input` is multiplied by `kernel(eta, tau, alpha)` and transformed back:
///
/// `exp(i*2*pi*(time*eta + freq*tau)/len)` is separable into
/// `exp(i*2*pi*time*eta/len) * exp(i*2*pi*freq*tau/len)`, so this takes one FFT pass over eta and
/// one over tau, `O(len^2 * log(len))` in total for any length.
///
/// `eta` and `tau` are passed to the kernel as bin indices in `0..len`, not as normalized
/// frequencies, so `alpha` usually has to shrink as the input gets longer.
///
/// An empty input gives an empty result.
pub fn bilinear_tf_distribution<F: Fn(f64, f64, f64) -> f64 + Sync>(
    input: &[f64],
    kernel: F,
    alpha: f64,
) -> Vec<Vec<f64>> {
    let len = input.len();
    if len == 0 {
        return Vec::new();
    }
    let fft = Fft::new(len);

    // Pass 1: weight each ambiguity row and transform it over eta -> by_tau[tau][time].
    let mut by_tau = ambiguity_by_tau(input, &fft);
    by_tau
        .par_chunks_mut(len)
        .enumerate()
        .for_each_init(Vec::new, |scratch, (tau, row)| {
            no_denormals(|| {
                for (eta, value) in row.iter_mut().enumerate() {
                    *value *= kernel(eta as f64, tau as f64, alpha);
                }
                fft.inverse(row, scratch);
            })
        });

    // Pass 2: gather each time across all tau and transform over tau -> result[time][freq].
    let scale = 1.0 / (len as f64 * len as f64);
    let mut result = vec![Vec::new(); len];
    result.par_chunks_mut(BLOCK).enumerate().for_each_init(
        || (vec![Complex::new(0.0, 0.0); BLOCK * len], Vec::new()),
        |(columns, scratch), (block, rows)| {
            no_denormals(|| {
                gather_columns(&by_tau, len, block * BLOCK, rows.len(), columns);
                for (row, column) in rows.iter_mut().zip(columns.chunks_exact_mut(len)) {
                    fft.inverse(column, scratch);
                    *row = column.iter().map(|value| value.re * scale).collect();
                }
            })
        },
    );
    result
}

/// Ambiguity Function.
///
/// Returns `result[eta][tau]`, the sum over `t` of
/// `input[t + tau/2] * input[t - tau/2] * exp(-i*2*pi*eta*t/len)` with `tau/2` rounded down and
/// samples outside of the input taken as zero.
pub fn ambiguity(input: &[f64]) -> Vec<Vec<Complex<f64>>> {
    let len = input.len();
    if len == 0 {
        return Vec::new();
    }
    let by_tau = ambiguity_by_tau(input, &Fft::new(len));
    let mut result = vec![vec![Complex::new(0.0, 0.0); len]; len];
    result
        .par_chunks_mut(BLOCK)
        .enumerate()
        .for_each(|(block, rows)| {
            for (tau, line) in by_tau.chunks_exact(len).enumerate() {
                for (row, value) in rows.iter_mut().zip(&line[block * BLOCK..]) {
                    row[tau] = *value;
                }
            }
        });
    result
}

/// The ambiguity function as one flat buffer, `result[tau * len + eta]`.
fn ambiguity_by_tau(input: &[f64], fft: &Fft) -> Vec<Complex<f64>> {
    let len = input.len();
    let mut result = vec![Complex::new(0.0, 0.0); len * len];
    // tau and tau + 1 share the same lag product when tau is even, so rows are handled in pairs.
    result
        .par_chunks_mut(2 * len)
        .enumerate()
        .for_each_init(Vec::new, |scratch, (half, rows)| {
            if half >= len - half {
                return;
            }
            let (row, next) = rows.split_at_mut(len);
            for (t, value) in row.iter_mut().enumerate().take(len - half).skip(half) {
                value.re = input[t + half] * input[t - half];
            }
            fft.forward(row, scratch);
            if !next.is_empty() {
                next.copy_from_slice(row);
            }
        });
    result
}

/// Copies `count` columns of the `len` x `len` matrix `source`, starting at `first`, to the rows
/// of `columns`.
fn gather_columns(
    source: &[Complex<f64>],
    len: usize,
    first: usize,
    count: usize,
    columns: &mut [Complex<f64>],
) {
    for (row, line) in source.chunks_exact(len).enumerate() {
        for (column, value) in line[first..first + count].iter().enumerate() {
            columns[column * len + row] = *value;
        }
    }
}

/// Wigner Distribution Function
#[inline(always)]
pub fn wigner(_: f64, _: f64, _: f64) -> f64 {
    1.0
}

/// Choi-Williams Distribution Function
#[inline]
pub fn choi_williams(eta: f64, tau: f64, alpha: f64) -> f64 {
    (-alpha * (eta * eta) * (tau * tau) / 2.0).exp()
}

/// Rihaczek Distribution Function
#[inline]
pub fn rihaczek(eta: f64, tau: f64, alpha: f64) -> f64 {
    (-alpha * eta * tau).exp()
}

/// Zhao-Atlas-Marks Distribution Function
#[inline]
pub fn cone_shape(eta: f64, tau: f64, alpha: f64) -> f64 {
    sinc(eta * tau) * (-2.0 * PI * alpha * tau.powi(2)).exp()
}

/// Born-Jordan Distribution Function
///
/// Use `alpha = 1 / input.len()` for the classic distribution.
#[inline]
pub fn born_jordan(eta: f64, tau: f64, alpha: f64) -> f64 {
    sinc(alpha * eta * tau)
}

/// Margenau-Hill Distribution Function
///
/// Use `alpha = 1 / input.len()` for the classic distribution.
#[inline]
pub fn margenau_hill(eta: f64, tau: f64, alpha: f64) -> f64 {
    (PI * alpha * eta * tau).cos()
}

/// `sin(pi*x) / (pi*x)`
#[inline]
fn sinc(x: f64) -> f64 {
    let x = PI * x;
    if x == 0.0 {
        1.0
    } else {
        x.sin() / x
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::prelude::*;
    use std::f64::consts::TAU;

    /// Direct, unoptimized O(len^4) evaluation of Cohen's class distribution, kept only as a
    /// correctness reference for the FFT-based implementation above.
    fn naive_reference<F: Fn(f64, f64, f64) -> f64>(
        input: &[f64],
        kernel: F,
        alpha: f64,
    ) -> Vec<Vec<f64>> {
        let len = input.len();
        let ambiguity = ambiguity(input);
        (0..len)
            .map(|time| {
                (0..len)
                    .map(|freq| {
                        let mut sum = 0.0;
                        for (eta, row) in ambiguity.iter().enumerate() {
                            for (tau, value) in row.iter().enumerate() {
                                let exponent =
                                    TAU * ((time * eta + freq * tau) as f64) / len as f64;
                                sum += (value
                                    * kernel(eta as f64, tau as f64, alpha)
                                    * Complex::new(0.0, exponent).exp())
                                .re;
                            }
                        }
                        sum / (len * len) as f64
                    })
                    .collect()
            })
            .collect()
    }

    fn assert_close(a: &[Vec<f64>], b: &[Vec<f64>], tolerance: f64) {
        assert_eq!(a.len(), b.len());
        for (row_a, row_b) in a.iter().zip(b) {
            assert_eq!(row_a.len(), row_b.len());
            for (&x, &y) in row_a.iter().zip(row_b) {
                assert!((x - y).abs() < tolerance, "expected {y}, got {x}");
            }
        }
    }

    #[test]
    fn matches_naive_reference() {
        let mut rng = StdRng::seed_from_u64(42);
        for len in [0, 1, 2, 3, 16, 21] {
            let input: Vec<f64> = (0..len).map(|_| rng.gen_range(-1.0..1.0)).collect();

            for (kernel, alpha) in [
                (wigner as fn(f64, f64, f64) -> f64, 0.001),
                (choi_williams, 0.05),
                (rihaczek, 0.02),
                (cone_shape, 0.001),
                (born_jordan, 0.05),
                (margenau_hill, 0.05),
            ] {
                let optimized = bilinear_tf_distribution(&input, kernel, alpha);
                let reference = naive_reference(&input, kernel, alpha);
                assert_close(&optimized, &reference, 1e-8);
            }
        }
    }

    #[test]
    fn ambiguity_matches_its_definition() {
        let mut rng = StdRng::seed_from_u64(7);
        // 45 is longer than one block of the transpose.
        for len in [1, 8, 45] {
            let input: Vec<f64> = (0..len).map(|_| rng.gen_range(-1.0..1.0)).collect();
            let result = ambiguity(&input);
            assert_eq!(result.len(), len);
            for (eta, row) in result.iter().enumerate() {
                assert_eq!(row.len(), len);
                for (tau, value) in row.iter().enumerate() {
                    let half = tau / 2;
                    let expected: Complex<f64> = (half..len.saturating_sub(half))
                        .map(|t| {
                            input[t + half]
                                * input[t - half]
                                * Complex::from_polar(1.0, -TAU * (eta * t) as f64 / len as f64)
                        })
                        .sum();
                    assert!((value - expected).norm() < 1e-10);
                }
            }
        }
    }

    #[test]
    fn cone_shape_decays_along_tau_at_zero_eta() {
        let decay = (-2.0 * PI * 0.01 * 9.0).exp();
        assert!((cone_shape(0.0, 3.0, 0.01) - decay).abs() < 1e-12);
        // Continuous: the value next to zero is close to the value at zero.
        assert!((cone_shape(1e-9, 3.0, 0.01) - decay).abs() < 1e-9);
        assert_eq!(cone_shape(5.0, 0.0, 0.01), 1.0);
    }

    #[test]
    fn runs_on_realistic_signal_length() {
        let mut input = vec![0.0; 128];
        input.par_iter_mut().for_each(|element| {
            *element = thread_rng().gen_range(-1.0..1.0);
        });
        let result = bilinear_tf_distribution(&input, cone_shape, 0.001);

        assert_eq!(result.len(), 128);
        for row in &result {
            assert_eq!(row.len(), 128);
            assert!(row.iter().all(|value| value.is_finite()));
        }
    }
}
