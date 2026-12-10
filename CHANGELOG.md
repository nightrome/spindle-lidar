# Changelog

## 1.1.0 (December 2026)
`spindle fit` handles more of the ways in which lidar files store their points. The payloads of the tested lidars
are the same as in 1.0.0.
- `spindle fit` no longer crashes on lidars with a time per point
  ([#1](https://github.com/nightrome/spindle-lidar/pull/1), thanks to Shanmukha Vishnu).
- Times in float seconds or milliseconds on a microsecond grid are accepted
  ([#2](https://github.com/nightrome/spindle-lidar/pull/2), thanks to Anish Mathew Oommen).
- Times as int64 nanoseconds since 1970 are kept exactly. Before, they went through float64 and lost their last digits.
- Times in float32 seconds and float64 seconds since 1970 get a microsecond tick. Times on no tick are rounded to
  about a nanosecond, within the bound of 1 us, instead of failing.
- Float extra fields (such as an elongation or a range rate) are coded in their own type, float32 or float64,
  losslessly or within 2^-42 of their largest value. Before, a sweep with such a field was stored as it is.
- One time per sweep no longer changes the order of the points.
- Tests of `spindle fit` on lidars stored in many ways: containers, point orders, time types and units, intensity
  types, extra fields and numbers of lasers (`tests/test_fit_matrix.py`).

## 1.0.1 (December 2026)
- README: installation from PyPI, Figure 1, the method figure and the comparison table of the paper.
  The code and its output are the same as in 1.0.0.

## 1.0.0 (December 2026)
First release, with the code of the paper
[The Spindle Lidar Codec](https://arxiv.org/abs/2611.37689).
- Encoder and decoder, with byte-identical payloads to the code of the paper.
- Tested configurations of 13 lidars in 10 datasets, and readers of their original data.
- `spindle fit` to make the configuration of another spinning lidar, also for files with lidars of several models
  and no timestamps.
- An adapter for 123D.
- A tutorial notebook, a figure of how Spindle works, a description of the file format and a script that reproduces
  the numbers of the paper on the same sweeps.
