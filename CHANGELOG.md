# Changelog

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
