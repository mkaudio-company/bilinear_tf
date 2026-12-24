# bilinear_tf
[![](https://img.shields.io/crates/v/bilinear_tf.svg)](https://crates.io/crates/bilinear_tf)
[![](https://img.shields.io/crates/l/bilinear_tf.svg)](https://crates.io/crates/bilinear_tf)
[![](https://docs.rs/bilinear_tf/badge.svg)](https://docs.rs/bilinear_tf/)

This crate implements Cohen's class of time-frequency distributions in Rust. It allows computation of the time-frequency distribution of a signal with a chosen kernel function applied in the ambiguity domain.

## Overview

Cohen's class distributions provide a general framework for time-frequency analysis of signals. They are defined in terms of a bilinear transformation of the signal's ambiguity function, allowing for flexible and adaptive time-frequency representations.

## Features

- Compute the ambiguity function of a signal with `ambiguity`.
- Apply a kernel function to the ambiguity function.
- Transform the modified ambiguity function back to the time-frequency domain.
- Use different kernel functions (Wigner, Choi-Williams, Rihaczek, Zhao-Atlas-Marks, Born-Jordan, and Margenau-Hill), or any function of `(eta, tau, alpha)`. `eta` and `tau` are bin indices, so scale `alpha` to the length of the input.
- `O(n^2 log n)` for inputs of any length, on all cores.

## Usage
```rust
use bilinear_tf::*;
use rand::prelude::*;
use rayon::prelude::*;

let mut input = vec![0.0;128];
input.par_iter_mut().for_each(|element| { *element = thread_rng().gen_range(-1.0..1.0); });
let result = bilinear_tf_distribution(&input, cone_shape, 0.001);
```

## Changelog
* Unreleased - Replaced the O(n^3) DFT passes with FFTs (O(n^2 log n)) for any length. Added the `born_jordan` and `margenau_hill` kernels, made `ambiguity` public, and accept an empty input. `cone_shape` now decays along tau at zero eta too, where it used to return 1. Removed the `wide` dependency.
* 0.3.0 - Reworked `bilinear_tf_distribution` to exploit the separability of the exponential kernel, computing it as two DFT passes (O(n^3)) instead of a naive O(n^4) double sum, and SIMD-accelerated the inner dot products.
* 0.2.1 - Added document.
* 0.2.0 - Used rayon for multithreading.
* 0.1.0 - 0.1.1 - Initial release.

# Citation
Cohen, Leon. Time-Frequency Analysis. Prentice Hall, 1995.

Choi, H., & Williams, W. J. "Improved time-frequency representation of multicomponent signals using exponential kernels." IEEE Transactions on Acoustics, Speech, and Signal Processing, vol. 37, no. 6, June 1989, pp. 862–871.

Rihaczek, Jan. "Waveforms Correlated with Quadratic Forms of Themselves." IRE Transactions on Information Theory, vol. 12, no. 3, 1966, pp. 225-231. doi:10.1109/TIT.1966.1053887.

Zhao, Y., Atlas, L. E., & Marks, R. J. "The use of cone-shape kernels for generalized time-frequency representations of nonstationary signals." IEEE Transactions on Acoustics, Speech, and Signal Processing, vol. 38, no. 7, July 1990, pp. 1084–1091.
