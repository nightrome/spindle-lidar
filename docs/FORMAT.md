# The Spindle file format

This document describes the bytes of a Spindle file as the package `spindle_lidar` 1.0.0 writes them. It is meant for
anyone who wants to write a decoder in another language, or check that a file is valid. The reference decoder is this
package: `api.decode()` reads the file header and `codec.SpindleCodec.decode()` reads the payload. Where this document
and the code disagree, the code is right. All function names below are relative to the package `spindle_lidar`.

- [Overview](#overview)
- [The file header](#the-file-header)
- [The payload header](#the-payload-header)
- [The container and other building blocks](#the-container-and-other-building-blocks)
- [The payload of one lidar](#the-payload-of-one-lidar)
- [Payload variants](#payload-variants) ([The core of spindle-fast](#the-core-of-spindle-fast))
- [The configuration](#the-configuration)
- [Versions](#versions)

## Overview
A Spindle file holds one sweep of a spinning lidar. It has two parts: a short file header and the payload. The file
header names the configuration of the lidar and states the error bound. The payload holds the coded points and all
other channels of the sweep.

The decoder cannot read a payload without the configuration. The configuration is a JSON file that holds the fixed
tables of the lidar: the laser index of every row of the grid, the laser angles, the order of the lasers within a
firing, the histogram of the intensity and the coder of every extra channel. The shipped configurations are the files
in `spindle_lidar/configs`. A configuration made by `spindle fit` is not shipped, so it must be handed to the decoder
together with the file. The fields that the decoder reads are listed in [The configuration](#the-configuration).

The decoder gives, for a sweep of N points, an array of N x 5 float32 values (x, y, z in meters, the intensity and the
laser index) in the order of the original data, and the value of every extra channel (timestamps, second returns and
so on).

All numbers are little endian. The reference code writes arrays in the byte order of the machine, so it must run on
a little-endian machine, as all common processors are. Floats are IEEE 754 float32 or float64. An integer type is named by its size, for
example uint32 for an unsigned integer of 32 bits. A blob is a byte string whose length is given by its container.
In formulas, `//` is a division that rounds down, `>>` is a shift that rounds down (also for negative numbers), and
`bitlen(x)` is the number of bits of a non-negative integer x (0 for 0).

This document fully specifies the containers, the headers, the order of all streams and how the decoder puts the
points together. The entropy-coded streams use a few coders. For each of them the document names the coder, its
parameters and its contexts, and points to the function that defines it. Where a stream is described in words only,
a decoder in another language should follow that function step by step.

| Part | In this document | Defined in detail by |
|---|---|---|
| File header, payload header, containers | fully | `api.py`, `packing.py` |
| Binary range coder and its integers | fully | `entropy.py`, `one_pass._int_fast()` |
| Sensor positions, direction model, fallback points | fully | `direction.origins()`, `scan.model_from_bytes()` |
| Gap mask, angle corrections, intensity | fully | `one_pass.decode_gaps()`, `one_pass.decode_pass()` |
| Range | the coder, the contexts, the predictor in words | `coding.code_range_grid2()`, `one_pass.decode_pass()` |
| Decoded coordinates | the formula | `one_pass.decode_pass()` |
| Exact intensity of the bright returns | fully | `bright_intensity._decode()` |
| Order | fully | `laser_blocks.decode_positions()`, `kernels_decode.order_skips()` |
| Several lidars, parts, repeated firings | fully | `codec.MultiLidar`, `codec.SpindleCodec` |
| Extra channels | the layout and the coders | `channels.py` |

Every integer that the decoder reads must come out exactly as in the reference, else the entropy decoders lose their
place. The coordinates are a different matter: they go through sines, cosines and float32 rounding, and a decoder that
rounds differently gives points that differ in their last bits. For most files this does not change any other value.
But some extra channels use the decoded points as their context: an `int` channel with the side context `range`, and
the second return with its fields. For such files the decoded points must match the reference bit for bit, so the
decoder must do the arithmetic of `one_pass.decode_pass()` and `codec.to_file()` in the same order.

## The file header
The file header is written by `api.encode()` and read by `api.decode()`.

| Offset | Size | Type | Field |
|---|---|---|---|
| 0 | 4 | bytes | The magic number `SPDL` (ASCII). |
| 4 | 1 | uint8 | The version of the file header, 1. |
| 5 | 1 | uint8 | The length n of the name of the configuration. |
| 6 | n | ASCII | The name of the configuration, e.g. `kitti_hdl64e`. |
| 6 + n | 8 | float64 | The bound in meters: the largest error of every point that was asked for. |
| 14 + n | 1 | uint8 | The number p of lidar poses. |
| 15 + n | 96 p | float64 | Per pose 12 values: the rotation matrix row by row (9), then the translation (3). |
| 15 + n + 96 p | rest | | The payload. |

The decoder refuses a file with another magic number or another version. It finds the configuration by its name: a
shipped configuration, or the file that the environment variable `SPINDLE_CONFIG_<NAME>` points to (`LidarConfig.load()`),
unless the caller hands over a configuration.

A pose maps a point from the frame of its lidar to the frame of the file: `p_file = R p_lidar + t`. The header holds
poses only for a configuration with several lidars of one model whose poses come from the dataset (Argoverse 2, see
`api.poses_in_header()`). Otherwise p is 0. Poses that the reader fits to the points (ZOD) are stored in the payload
instead (see [POSES](#poses)).

The bound in the header is the bound that was asked for. The payload of every lidar states the bound it was coded with
(see [The core header](#the-core-header)), which can be smaller: when a decoded point misses the bound, the encoder codes
the sweep again at 0.98 of the bound, up to four times (`SpindleCodec.encode()`). Every value that depends on the bound
uses the bound of the payload.

The adapter for 123D (`py123d_codec.py`) writes blobs of its own that start with `SP3D`, followed by the version byte
1 (nuScenes) or 2 (the other datasets). Their layout is not described here. `api.decode()` refuses them with a message.
The adapter still reads blobs that start with `SPDL`, as it wrote them before version 1.0.0.

## The payload header
Every payload starts with two bytes: the version of the format (uint8) and the flags (uint8). The encoder writes the
version 5 (`codec.FORMAT_VERSION`), and spindle-fast writes the version 6, whose core payload is that of
[The core of spindle-fast](#the-core-of-spindle-fast). The decoder reads the versions 1 to 6 (see
[Versions](#versions)).

| Flag | Name | Meaning |
|---|---|---|
| 1 | `PART_RUNS` | Only with `PARTS`: the parts are merged by a stream of runs, not by time. |
| 2 | `EXTRA` | Streams of extra channels follow the core payload. |
| 4 | `REPEAT` | The file stores every firing twice in a row (View-of-Delft). |
| 8 | `PARTS` | The file holds lidars of several models (ZOD), one payload per model. |
| 16 | `POSES` | The poses of the lidars are in the payload. |
| 32 | `TIME_ORDER` | The order of the points follows from their lossless times. Only with `EXTRA`. |
| 64 | | Not used. Must be 0. |
| 128 | `PLAIN` | The sweep is stored as it is. Only alone. |

The decoder refuses a payload with a flag that is not used, with `PLAIN` and another flag, or with `PART_RUNS` without
`PARTS` (`SpindleCodec.decode()`).
It looks at the flags in this order: `PLAIN`, `PARTS`, `TIME_ORDER`, `EXTRA`, then the core payload with `REPEAT` or
`POSES`. The encoder writes these combinations:

| Flags | Value | Written for |
|---|---|---|
| none | 0 | A sweep without extra channels: one lidar, or several of one model with their poses in the file header. |
| `POSES` | 16 | Several lidars of one model with their poses in the payload, without extra channels. |
| `EXTRA` | 2 | A sweep with extra channels. |
| `EXTRA` and `POSES` | 18 | As 2 and 16 together. |
| `EXTRA` and `TIME_ORDER` | 34 | A sweep with lossless times, when the order from the times gives the smaller payload. |
| `EXTRA`, `TIME_ORDER` and `POSES` | 50 | As 34 and 16 together. |
| `REPEAT` | 4 | A configuration with `grid.repeated_firings` (no extra channels are allowed then). |
| `PARTS` | 8 | A configuration with the section `parts`, whose parts have times and are in time order. |
| `PARTS` and `PART_RUNS` | 9 | A configuration with the section `parts`, without times or in another order. |
| `PLAIN` | 128 | The last fallback of the encoder, when a sweep cannot be coded within every rule. |

The values of the flags of the payload header are not those of the core header below: the value 64, for example, is the
flag `EXACT` of a core header and is never set in a payload header.

## The container and other building blocks

### pack()
`packing.pack()` joins blobs so that they can be split again. It writes an optional header of a fixed size, then one
byte with the number of blobs n, then n uint32 with the length of every blob, then the blobs one after another. The
reader must know the size of the fixed header. It is 18 bytes for the core payload of one lidar, and there is none
everywhere else. A container therefore holds at most 255 blobs of less than 4 GiB each. `packing.unpack()` splits it
again. Below, `pack(a, b, c)` means the container of the blobs a, b and c without a fixed header.

### Varints
A varint is an unsigned integer with 7 bits per byte, the lowest 7 bits first. Every byte but the last has its highest
bit set (`laser_blocks.put_varint()` and `get_varint()`). This is the varint of LEB128 and Protocol Buffers.

### encode_ints()
`packing.encode_ints()` stores an array of signed integers: one byte with the size of every integer in bytes (1, 2, 4
or 8, the smallest that holds all values), then a Zstandard frame of the integers as signed integers of that size. The
number of integers follows from the size of the decompressed data. The reference encoder uses libzstd at level 19
(the module `compression.zstd` of Python 3.14 and later, else the package zstandard 0.23 or newer; libzstd 1.5.6 and
1.5.7 give the same bytes) and writes the size of the decompressed data into the frame header. The reference decoder
with the package zstandard needs this size, so another encoder must write it too.

### The binary range coder
Most streams are coded with the adaptive binary range coder of LZMA (`entropy.py`). Its state is a 32-bit range and a
32-bit code. A probability p is the chance of a 0 bit, scaled to 2048, and starts at 1024. To decode one bit with p:

```
bound = (range >> 11) * p
if code < bound:
    bit = 0, range = bound, p = p + ((2048 - p) >> 4)
else:
    bit = 1, code = code - bound, range = range - bound, p = p - (p >> 4)
while range < 2^24:
    range = (range << 8) mod 2^32
    code = ((code << 8) | next byte) mod 2^32
```

A stream starts with range = 0xFFFFFFFF, and code takes the first five bytes of the stream one after another as in the
last line above. Bytes past the end of a stream read as 0. Every stream has its own coder state and its own
probabilities, which start fresh at the start of the stream. The encoder (`entropy.enc_bit()`, `enc_finish()`) is that
of LZMA, and it ends a stream with five shifts of its low value.

### Integers of the range coder
An integer is coded as several binary decisions with their own probabilities (`entropy.enc_int()`, `dec_int()`). The
probabilities of one context of an integer are 602 values: a zero flag (index 0), a sign (index 1), 24 prefix bits
(indices 2 to 25) and 24 x 24 suffix bits (from index 26). To decode an integer:
1. Read the zero flag. A 0 means the value 0.
2. For a signed integer, read the sign. A 1 means the value is negative.
3. Find the number of bits e of the magnitude m: e starts at 1 and grows by one while e < 24 and the bit at index
   `2 + e - 1` is 1.
4. m starts at 1 and takes e - 1 more bits, the highest first: the bit of weight 2^i has the index `26 + 24 (e - 1) + i`.

So a magnitude is below 2^24. The range stream of the grid uses a faster variant (`one_pass._int_fast()`): the integer
is always signed, and only the two suffix bits below the leading bit are adaptive. The other `r = max(e - 3, 0)` low
bits follow without a probability, in chunks of at most 16 bits, the highest chunk first. For a chunk of n bits:
`range = range >> n`, `v = code // range`, `code = code - v * range`, then the loop of the range coder above, and
`m = (m << n) | v`.

### Streams of integers with known contexts
`entropy.encode_ints_ctx()` codes a sequence of integers in one range coder stream. Every integer has a context that
the decoder knows before it reads the integer, and every context has its own 602 probabilities. The stream stores
neither the number of integers nor their contexts: the decoder must know both. Below such a stream is called a context
stream. Where it says "one context", every integer has the context 0.

## The payload of one lidar
The core of every payload is the payload of one lidar, written by `codec.SweepCoder` (one lidar) and read by
`SweepCoder.decode()`. It is what follows the payload header when no flag is set.

A sweep of one lidar is a grid of K firings by L rows. L is the length of `lasers.ring_of_row` in the configuration, and
row j is the laser whose laser index is `ring_of_row[j]`. The cell of firing k and row j has the number `c = k L + j`.
"The order of the cells" means by firing, then by row. The values that the decoder computes per cell are the quantized
range q (0 for a cell without a return), the corrections of the two angles and the level of the intensity.

### The core header
The core payload is `pack()` with this header of 18 bytes:

| Offset | Size | Type | Field |
|---|---|---|---|
| 0 | 8 | float64 | The bound in meters that the lidar was coded with (tol). |
| 8 | 4 | uint32 | The number of firings K. |
| 12 | 4 | float32 | The share of the range in the error budget (0.85). |
| 16 | 1 | uint8 | The number of intensity levels, 0 for 256. |
| 17 | 1 | uint8 | The flags of the core. |

| Flag | Name | Meaning |
|---|---|---|
| 1 | `PREDICT_EL` | The elevation corrections are predicted along the scan. |
| 2 | `PREDICT_AZ` | The azimuth corrections are predicted along the scan. |
| 4 | `GAP_MASK` | The cells with a return are coded in a gap stream, else in the range stream. |
| 8 | `BEST_OF` | The range is predicted by the best of seven predictors. |
| 16 | `FAST_FORMAT` | The range and the intensity use the fast streams. Always set: the decoder refuses a core without it. |
| 32 | `CHUNKS` | The grid streams are coded in chunks (`laser_blocks.CHUNKS`). |
| 64 | `EXACT` | A stream with the exact intensity of the bright returns follows the chunk table (`codec.EXACT`). |

The error budget splits the bound over the range and the two angles (`direction.split_budget()`):
`b_r = tol * share * 0.999` and `b_t = tol * sqrt((1 - share^2) / 2) * 0.999`, with the share of the header.

### The blobs
With `CHUNKS`, which the encoder always sets, the core payload holds 8 blobs, or 9 with `EXACT`:

| Blob | Content |
|---|---|
| 0 | The sensor positions: 9 float32. |
| 1 | The laser table of the sweep. |
| 2 | The firing offset, the tilt of the spin axis and the first two firing azimuths: 24 bytes. |
| 3 | The other firing azimuths. |
| 4 | The chunk table with the streams of every chunk. |
| 5 | The exact intensity of the bright returns, only with `EXACT`. |
| next | The cells of the fallback points. |
| next | The coordinates of the fallback points. |
| last | The order. |

Without `CHUNKS` the core payload holds 12 blobs: blobs 0 to 3 as above, then the five streams of the whole grid as one
chunk (gaps, range, elevation corrections, azimuth corrections, intensity), then the two blobs of the fallback points
and the order. The order is always the last blob. It is empty in a core that is coded without its order (several lidars
of one model, `TIME_ORDER`).

### The sensor positions
Blob 0 holds a 3 x 3 matrix of float32, row by row: the rows are the coefficients c0, c1 and c2, the columns x, y and z.
The sensor position of firing k is `o_k = c0 + k c1 + k^2 c2`, in float64 (`direction.origins()`). If all nine values
are 0, every o_k is 0. The encoder stores zeros for the configurations with `sensor_position` `origin`, and fits the
coefficients per sweep for `placeholders` and `fit`.

### The direction model
The direction of every cell is predicted from the laser table and the azimuth of the firing (`scan.model_from_bytes()`).
All angles are integers in steps of `ANGLE_RES = 1e-5` radians, and the firing azimuths in steps of
`FIRING_RES = 0.01` degrees (in radians, `np.radians(0.01)`).

Blob 1 holds a uint16 t, then `encode_ints()` of 2L integers. The laser table of the sweep is the row t of
`lasers.tables` in the configuration plus these integers, or the integers alone if t is 65535. The first L values are
the elevations `q_elev[j]` of the rows, the last L their azimuth offsets `q_offset[j]`.

Blob 2 holds a float32 firing offset, two float32 tilts (tilt0, tilt1), an int64 q0 and an int32 d1. Blob 3 is a context
stream of K - 2 signed integers (one context), the residuals of the firing azimuths
(`kernels_decode.firings_from_residuals()`):

```
q_firing[0] = q0
q_firing[1] = q0 + d1
for k >= 2:
    w = min(16, k - 1)
    q_firing[k] = q_firing[k - 1] + (2 * (q_firing[k - 1] - q_firing[k - 1 - w]) + w) // (2 * w) + residual[k - 2]
```

The azimuth of firing k is `A_k = (q_firing[k] + firing_offset) * FIRING_RES`, with the firing offset as float64.

### The chunks
The grid streams are coded in chunks, so that several threads can decode a sweep. A chunk is a block of rows in a
sector of firings. The chunk table (blob 4, `laser_blocks.write_blocks()` and `read_blocks()`) holds:
- a varint S, then S varints: the number of firings of every sector, from firing 0 on.
- a varint B, then B varints: the number of rows of every block, from row 0 on.
- for every chunk 5 varints: the lengths of its streams.
- the streams of every chunk, one chunk after another.

The chunks come sector by sector, and the blocks of a sector one after another, so chunk number c is block `c mod B` of
sector `c // B`. Without `CHUNKS` there is one chunk, the whole grid.

A chunk with the firings k0 to k1 - 1 and the rows j0 to j1 - 1 is decoded like a lidar of its own with k1 - k0 firings
and j1 - j0 rows. All coder states, probabilities and predictor states start fresh in every chunk, and the neighbours
across the edges of the chunk do not exist. Two things tie a chunk to its place in the lidar. Its firing azimuths,
sensor positions, laser angles and laser offsets are those of its firings and rows. And the laser group of a row in the
contexts is computed from its row in the lidar: `group4(j) = ((j0 + j) * 4) // L`, where j is the row in the chunk.

### The streams of a chunk
A chunk has five streams, each with its own range coder: the gap mask, the range, the elevation corrections, the
azimuth corrections and the intensity. The gap stream is empty without `GAP_MASK`. All but the gap mask are decoded in
one pass over the cells of the chunk in their order (`one_pass.decode_pass()`).

**The gap mask** (`one_pass.decode_gaps()`, with `GAP_MASK`). For every row j of the chunk in turn, the stream holds the
gaps between its returns. Start with prev = 0 and last = -1. Then decode an unsigned integer g with the context
`min(prev, 7) * 4 + group4(j)` (32 contexts) and set `k = last + 1 + g`. If k is at least the number of firings of the
chunk, the row is done. Else the cell (k, j) has a return, prev = k - last, last = k, and the next gap follows.

**The range** (`coding.code_range_grid2()`, written out in `one_pass.decode_pass()`). For every cell in turn:
- Without `GAP_MASK`, one bit says whether the cell has a return: 1 means no return. Its context is
  `(u * 2 + v) * 4 + group4(j)` (16 contexts, one probability each), where u is 1 if row j had a return in the previous
  firing of the chunk and v is 1 if row j - 1 has one in this firing (0 for the first row).
- For a cell with a return, a fast integer r follows, and `q = prediction + r`.

The prediction uses the ranges decoded so far in the chunk: a is the latest return of row j, b the range of row j - 1 in
this firing, c the latest return of row j - 1 and d the return of row j before a. A missing value is 0. Then a takes the
value of b if a is 0, and b, c and d take the value of a where they are 0. The context of r is
`16 * min(bitlen(|a - d| + |b - c|), 15) + min(bitlen(prediction), 15)` (256 contexts). Without `BEST_OF` the prediction
is a. With `BEST_OF` it is one of seven candidates (along the scan, the laser above, planar, MED, the laser below, the
median of three, linear), chosen per row by their past errors: candidate m of row j scores `S[j][m] + 0.5 S[j - 1][m]`
(the second term only for j > 0), and the lowest score wins, the first candidate on a tie. After the cell,
`S[j][m] = 0.7 S[j][m] + min(|q - candidate_m|, 64)` for every candidate. The scores are float64 and start at 0. The
candidates are defined in `one_pass.decode_pass()`. The latest returns of the rows are updated at the end of every
firing.

**The angle corrections** (`kernels_decode.decode_angles()`, written out in `one_pass.decode_pass()`). For every cell with
q > 0, the elevation stream holds one signed integer qel and the azimuth stream one signed integer qaz, both with the
context `min(bitlen(q), 15)` (16 contexts per stream).

**The intensity** (`one_pass.encode_intensity_fast()`, written out in `one_pass.decode_pass()`). The number of levels is
that of the core header, and a level has `num_bits = ceil(log2(levels))` bits. For every cell with q > 0, the level is
coded bit by bit, the highest first, on a binary tree: node starts at 1, `node = 2 node + bit` after every bit, and the
level is `node - 2^num_bits`. A cell without a return has the level 0. Every bit has two 16-bit probabilities of a 1,
pa and pb, which start at 32768. They are selected by the node and by the context
`(g * 4 + group4(j)) * 16 + min(bitlen(q), 15)` (1024 contexts). Here g is the level of row j in the previous firing of
the chunk (0 if that cell had no return) if num_bits is at most 4, else `min(floor(2 log2(level + 1)), 15)` of that
level (`mixing.LOG16`). This stream uses the range coder with 12-bit probabilities and no adaptive p of its own:

```
pr = min(max((pa + pb) >> 5, 1), 4095)
bound = (range >> 12) * (4096 - pr)
if code >= bound: bit = 1, code = code - bound, range = range - bound
else:             bit = 0, range = bound
normalize as in the range coder
pa = pa + (((bit << 16) - pa) >> 4)
pb = pb + (((bit << 16) - pb) >> 6)
```

**The points.** Every cell with q > 0 gives a point. With the grid source `placeholders` (nuScenes) every cell gives a
point, and a cell without a return lies at its sensor position. With the laser angles `E_j = q_elev[j] * ANGLE_RES` and
`D_j = q_offset[j] * ANGLE_RES`, the elevation wave w of the configuration (`lasers.elevation_wave`, zeros if absent) and
the vertical offset h of the configuration (`lasers.vertical_offset`, zeros if absent), `one_pass.decode_pass()` computes
in float64:

```
s_az = sin(A_k) cos(D_j) + cos(A_k) sin(D_j)
c_az = cos(A_k) cos(D_j) - sin(A_k) sin(D_j)
dw = tilt0 c_az + tilt1 s_az + w[j][0] c_az + w[j][1] s_az + w[j][2] (c_az^2 - s_az^2) + w[j][3] (2 s_az c_az)
s_el, c_el = rotate(sin(E_j), cos(E_j), dw)
r = q * 2 b_r
step_el = 2 b_t / max(r, 1e-9)
step_az = step_el / max(c_el, 1e-3)
e_el = P_el[j] + qel * step_el          (P_el[j] = the e_el of the last return of row j in the chunk with PREDICT_EL, else 0)
e_az = P_az[j] + qaz * step_az          (the same with PREDICT_AZ)
s_e, c_e = rotate(s_el, c_el, e_el)
s_a, c_a = rotate(s_az, c_az, e_az)
x = float32(o_k.x + r c_e c_a)
y = float32(o_k.y + r c_e s_a)
z = float32(o_k.z + h[j] + r s_e)
```

`rotate(s0, c0, x)` gives the sine and cosine of an angle plus x from those of the angle: `(s0 c + c0 s, c0 c - s0 s)`,
where s and c are the sine and cosine of x. For |x| <= 0.05 they come from the series
`s = x + x x^2 (-1/6 + x^2 (1/120 + x^2 (-1/5040)))` and
`c = 1 + x^2 (-1/2 + x^2 (1/24 + x^2 (-1/720 + x^2 / 40320)))`, else from the sine and cosine functions. A cell without
a return has e_el = e_az = 0. The intensity of the point is the value of its level (see below), and its laser index is
`ring_of_row[j]`, both as float32.

The value of every level comes from the histogram h of the configuration (`intensity.histogram`, 256 counts), or from a
flat histogram (all ones) with 256 levels (`codec.quantizer_of()`, `scan.HistogramQuantizer`). In float64, an intensity v
from 0 to 255 has the middle `m(v) = (H(v) - h[v] / 2) / sum(h)`, where H(v) is the sum of h up to and including v, and
the level `min(floor(m(v) * levels), levels - 1)`. The value of a level is the mean intensity of its values weighted by h, rounded to the nearest
integer (half to even), or the value of the level below (0 for the first level) if the level has no count.

### The exact intensity of the bright returns
With `EXACT`, the intensity of every point at or above a threshold T is exact (`bright_intensity.py`). The blob holds one
byte T, then one varint per chunk with the length of its stream, then the streams. Let v_T be the value of the level of
the intensity T. In every chunk, the candidates are the decoded points whose intensity is at least v_T, in the order of
their cells. For every candidate the stream holds a flag, a bit with the context `t * 4 + f_row * 2 + f_last`
(8 contexts, one probability each): t is 1 if the decoded intensity is above v_T, f_row is the flag of the last
candidate of the same row in the chunk and f_last the flag of the last candidate of the chunk (both 0 at the start).
A flag 1 is followed by an unsigned integer d with the context 0 if the row has had no flag 1 yet in the chunk, else
`1 + min(bitlen(d of its last flag 1), 7)` (9 contexts). The intensity becomes T + d. A flag 0 sets the intensity to
T - 1 if it is above T - 1. A chunk without candidates has an empty stream, and the encoder leaves out the trailing zero
bytes of every stream.

### The fallback points
The points that the grid does not code within the bound are stored on a Cartesian grid. The first blob holds
`encode_ints()` of their cells (`k L + j`, in the whole grid of the lidar). The second holds `encode_ints()` of three
integers per cell, x, y and z. The decoder replaces x, y and z of the point of each cell by `float32(integer * tol)`,
computed in float64 with the bound of the core header.

### The order
The decoder writes the points of the lidar in a canonical order, then applies the order stream, which says where the
original data differs from it. The canonical order depends on `order.mode` of the configuration:
- `key` and `sequence`: by `k + order.key[j]` (float64), then by the row j (`scan.canonical_order()`).
- `azimuth`: the order blob starts with 9 bytes, an int8 direction (1 or -1) and an int64 start. The key of a point is
  `(direction * a - start) mod 628319`, with
  `a = round((q_firing[k] + firing_offset) * (FIRING_RES / ANGLE_RES)) + q_offset[j]`, computed in float64 with the
  float32 firing offset and rounded half to even. The points are sorted by this key, then by row, then by firing
  (`scan.azimuth_order()`).
- With the grid source `placeholders`, the canonical order is the order of the cells, and the order blob is not read.

In the mode `sequence` the canonical positions with the same `k + order.key[j]` form a tie group. The other modes have
no tie groups. The rest of the order blob is an order stream (`laser_blocks.decode_positions()`), whose first byte says
its kind:
- `0x00`: the original order is the canonical order.
- `0x01`: one range coder stream with a skip for every point.
- `0x02`: the points in pieces.
- `0x03`: the points that moved far, as a list of runs, then the other points.

A skip gives the canonical position of the next point of the original data (`kernels_decode.order_skips()`). Of the
canonical positions that no point has taken yet, the point takes the one after the s lowest, where s is the skip, an
unsigned integer. Without tie groups its context is `min(bitlen(s'), 7)` with s' the previous skip (0 for the first
point, 8 contexts). With tie groups its context is `min(n, 17) - 1`, where n is the number of free positions in the tie
group of the lowest free position (17 contexts).

`0x02` (`laser_blocks._encode_pieces()`): a varint P, then per piece three varints (its number of points m, its first
canonical position f, the length of its stream), then the streams of the pieces. The pieces cover the points of the
original data one after another. A piece with an empty stream has the canonical positions f to f + m - 1 in this
order. Else its stream holds m skips over the positions 0 to m - 1, with the tie groups of the positions f to
f + m - 1, and f is added to every decoded position.

`0x03` (`laser_blocks._encode_exceptions()`): a varint R, then per run three varints: the number of points between the
end of the run before (or the start) and this run, the length of the run minus 1, and the first canonical position of
the run. The x-th point of a run has the canonical position of the run plus x. The rest of the blob is an order stream
of kind `0x00` or `0x02` for all other points, in their order. It gives every such point its rank among the canonical
positions that no run takes, with the tie groups of these positions.

The i-th point of the original data is the point at the canonical position `positions[i]`.

### What the core decodes to
The core of one lidar decodes to N x 5 float32 values (x, y, z, intensity, laser index) in the order of the original
data, and the firing k of every point, which is a context of the extra channels. With the grid source `placeholders`
the points are the whole grid, K x L points. `api.decode()` then removes the placeholders with `codec.from_grid()`.

## Payload variants

### Several lidars of one model
A configuration with `lidars` > 1 describes a file with several lidars of one model (Argoverse 2: two VLP-32C). Lidar i
has the laser indices `i L` to `(i + 1) L - 1` of the file. The number of lidars that the decoder uses is the number of
poses, from the file header or from the payload (see [POSES](#poses)). The core payload is (`codec.MultiLidar`):

```
pack(core of lidar 0, ..., core of lidar n - 1, side)
```

The core of every lidar is a core payload of one lidar, coded in the frame of that lidar without its order (an empty
last blob). Each is decoded in the order of its cells and moved to the frame of the file with its pose (`codec.to_file()`):
`float32(x R[d][0] + y R[d][1] + z R[d][2] + t[d])` for every axis d, in float64, and its laser indices get `i L`
added.

The side blob holds n - 1 float32 phases, one for every lidar but the first (the phase of lidar 0 is 0). Then, for every
lidar i from 1 on, a uint32 size and a context stream of that size with F_i - 1 signed integers (one context), where
F_i is the number of firings of lidar i that have a point. The rest of the side blob is an order stream as above.

The decoder merges the lidars by their firing times (`MultiLidar.decode()`). The points of a lidar in the order of their
cells have the firing count f: 0 for the first firing with a point, one more at every new firing. For lidar i from 1
on, `g_i(0) = 0` and `g_i(f)` is the sum of its first f integers of the side blob. For lidar 0, g is 0. The time of a
point of lidar i in row j is `(f + g_i(f)) + order.key[j] + phase_i`, added in this order in float64. The canonical order
of the file is by (time, lidar, row), and a new tie group starts where the time or the lidar changes. The order stream
of the side blob then gives the original order. For the extra channels, the firing of a point is its firing in its own
lidar plus the number of firings K of the lidars before it.

### POSES
A configuration with `lidar_poses` `payload` (ZOD: two VLP-16) has files without the poses of their lidars, so the reader
fits them and the payload stores them. The flag `POSES` is set, and the core payload is `pack(poses, core)`, where core is
the core payload of several lidars above. poses holds 6 float32 per lidar: the rotation vector (the axis times the angle
in radians) and the translation in meters. The rotation matrix follows from the formula of Rodrigues in float64
(`codec.rotation_of()`): with `theta = |v|`, it is the identity if theta < 1e-12, else `I + sin(theta) K + (1 - cos(theta)) K^2`,
where K is the cross product matrix of `v / theta`.

### PARTS
A configuration with the section `parts` describes a file with lidars of several models (ZOD: one VLS-128 and two
VLP-16). Every part names a configuration and the laser indices lo to hi - 1 that its lidars have in the file. The
payload is (`SpindleCodec._encode_parts()`, `_decode_parts()`):

```
pack(payload of part 0, ..., payload of part P - 1)            (flags PARTS)
pack(payload of part 0, ..., payload of part P - 1, runs)      (flags PARTS and PART_RUNS)
```

Every part payload is a complete payload with its own payload header, coded with the configuration of the part and with
the laser indices minus lo. It is never `PARTS` or `PLAIN`. The decoder decodes every part with its configuration
(`LidarConfig.load_part()`: the file of that name next to the configuration of the file, else a shipped one) and adds lo
to the laser indices. Then it merges the parts:
- With `PART_RUNS` (one blob more than there are parts): runs is `encode_ints()` of pairs (part, number of points)
  that give the part of every run of points in the original order. The k-th point of part p goes to the k-th place
  that the runs give to part p.
- Without it, every part has the extra channel `time` with integer values, and the original order is by (time, part,
  position in the part).

The extra channels of the file are those of the parts, put in the same order as the points.

### REPEAT
A configuration with `grid.repeated_firings` (View-of-Delft) has files that store every firing twice in a row. The
payload is `pack(core, counts)`, where core is what a payload of one lidar holds after its payload header. The decoder
reads it with the flags of the payload header without `REPEAT`, which are 0 in the files that the encoder writes
(`SpindleCodec._decode_core()`). counts holds a uint32 F, the number of firings, then a context stream of F signed
integers (one context): `n_0`, then `n_i - n_(i-1)`.
The decoder cuts the decoded points of the core into runs of n_0, n_1, ... points, in their order, and writes every run
twice in a row (`codec.repeat_firings()`). Such a file has no extra channels.

### EXTRA
Extra channels are all channels of the file besides x, y, z, intensity and laser: timestamps, the column of an organized
cloud, second returns, elongation and so on. The payload is:

```
pack(core, stream of channel 1, ..., stream of channel E)
```

core is what a payload without `EXTRA` holds after its payload header, and the other flags (`POSES`) keep their meaning.
The channels are those of the list `channels` of the configuration without x, y, z, intensity and laser, in the order of
that list (`LidarConfig.extra_channels`). Each stream is decoded by the coder of its channel in the section `extra`
(`channels.make_coder()`). The context of every stream is the laser index and the firing of every decoded point, the
decoded points themselves and the bound of the core header (`channels.Context`). The channel `return2` must be decoded
before the channels `return2_<field>`, which use it.

**Integer streams.** Every coder stores its values as one or more integer streams (`channels.encode_q()`,
`channels.decode_q()`). An integer stream starts with 13 bytes: a uint8 predictor, a float32 step and an int64 base.

| Predictor | Name | The value minus the base is |
|---|---|---|
| 0 | `ORDER` | the value of the point before it, plus the residual. |
| 1 | `LASER` | the value of the latest point of the same laser, plus the residual. |
| 2 | `FIRING` | as `LASER`, plus `round(step * the firings between the two points)`, plus the residual. |
| 3 | `ZERO` | the residual. |
| 4 | `CONST` | 0 for every point. Nothing follows the 13 bytes. |
| 5 | `SAME` | the value of the first point of the same firing plus the offset between the two lasers, plus the residual. |
| 6 | `COLUMN` | the firing of the point. Nothing follows the 13 bytes. |

The predictions, their special cases (the first point, the first point of a laser) and the 9 contexts of the residuals
are defined by `channels._predict()`. An `int` channel with the side contexts `range` or `intensity` multiplies the
context by 8 per side context and adds the bin of the point (`channels._side_contexts()`: the range in bins with the
edges 5, 10, 20, 40, 80, 160 and 320 m, the intensity divided by 32, the first side context the most significant). After
the 13 bytes, one byte says how the residuals are coded:

| Byte | Coder | Defined by |
|---|---|---|
| 0 | A context stream with the contexts of the predictor. | `channels.decode_big()` |
| 1 | `pack(high, low)`: the residual is `high * 2^20 + low`. high is a context stream with the contexts of the predictor, low a context stream of unsigned values with one context. | `channels.decode_big()` |
| 2 | The adaptive coder: as 0, but the context is `context * 12 + min(bitlen(|r|), 11)` of the last residual r of the same laser. | `channels._decode_q_adaptive()` |
| 3 | The fast coder: rANS with up to 32 static tables of symbol frequencies. | `channels._read_tables()`, `channels._decode_q_fast()` |
| 4 | The run coder: the lengths of the runs of zero residuals and the other residuals, in one range coder stream. | `channels._decode_q_runs()` |
| 5 | The fast coder in pieces: as 3, with a uint16 number of pieces first and one rANS stream per piece. | `channels.decode_pieces()` |

The fast coder (3) stores a byte that says whether all residuals are non-negative, then a uint8 number of symbols, a
uint8 number of tables and a uint32 number of used contexts, then `pack(map, frequencies, stream)`. The map and the
frequencies are coded as with the bytes 0 and 1 (`channels.encode_big()`). The stream is made of uint16 words for a
32-bit rANS state with 11-bit frequencies. A residual (zigzag coded unless all are non-negative) below 16 is its own
symbol, a larger one is a symbol for its bit length and its second highest bit, followed by its other bits. The fast
coder in pieces (5) cuts the points into P pieces (the uint16 after the byte 5), piece i covering the points
`(i n) // P` to `((i + 1) n) // P - 1` of n. All pieces share the tables, and each has its own rANS stream and starts
its predictor again.

**Channel coders.** The section `extra` of the configuration gives the coder of every channel and its parameters
(`channels.py`):

| Coder | Parameters | Stream | Decoded value |
|---|---|---|---|
| `int` | `bound` (integer, default 0), `context` (optional: `range`, `intensity`) | One integer stream q. | `q * (2 bound + 1)` |
| `float` | `step`, or `bound` (then the step is 2 bound); `dtype` (`float32` by default, or `float64`) | One integer stream q. | `dtype(q * step)` |
| `time` | `unit` (seconds per tick), `bound` (seconds) | A byte 0 and one integer stream q, or a byte 1 and a table (see below). | `q * (2 b + 1)` ticks, b = `floor(bound / unit + 1e-9)` |
| `return2` | none | `pack(mask, k, escapes, corrections)` (see below). | The mask of the points with a second return, and the x, y, z of the second returns. |
| `pose` | `bound` (meters), `bound_angle` (radians) | `pack(index, table)` (see below). | Roll, pitch, yaw, x, y, z of every point. |

A `time` stream with the byte 1 holds `pack(head, index)`: head is a uint32 U, an int64 t0 and the U - 1 differences
of a table of times as with the bytes 0 and 1 above (one context, `channels.encode_big()`), and index is an integer
stream. The table is t0 plus the running sum of the differences, and the value of a point is
`table[index] * (2 b + 1)` ticks.

A `return2` stream holds four streams (`channels.Return2Coder`). mask is an integer stream over all points (1: the point
has a second return). k and escapes are integer streams over the M points with a second return, in their order, with the
laser and the firing of their first return as context. corrections holds the 3 E integers of the E escaped points as
with the bytes 0 and 1 above (one context). With the first return p of a point, d = |p| and u = p / max(d, 1e-9) in
float64, the second return is `u * (d + k * tol)`, plus `correction * 2 tol / sqrt(3) * 0.999` if it escaped, stored as
float32. A channel `return2_<field>` is coded over the M second returns, with the laser and firing of their first return
and the decoded second returns as their context.

A `pose` stream holds an integer stream index and a table (`channels.PoseCoder`). The table holds a uint32 U, the first
pose (6 float64), a mode byte and the steps of the 6 components of all poses in time order, each a multiple of
`2 (1 - 1e-6)` times `bound_angle` (roll, pitch, yaw) or `bound` (x, y, z). In mode 0 the second differences of these
integers follow (component after component, as with the bytes 0 and 1 above). In mode 1, 24 float64 follow (a cubic
polynomial per component, the highest power first, evaluated as `np.polyval()` does and rounded), then the first
differences of the integers minus the rounded polynomial. The pose of a point is the first pose plus the integers of
its table entry times the steps.

### TIME_ORDER
For a file with lossless times (a channel `time` with the coder `time` and the bound 0, in a configuration without parts
and without repeated firings), the encoder may let the order follow from the times. It codes the payload both ways and
keeps the smaller one. With `TIME_ORDER` the payload is (`SpindleCodec._encode_time_first()`, `_decode_time_first()`):

```
pack(core, time, order, stream of channel 1, ..., stream of channel E)
```

core is the core payload without its order and without a payload header: for one lidar a core payload with an empty
order blob, for several lidars `pack(core of lidar 0, ..., core of lidar n - 1)` without the side blob, and with `POSES`
`pack(poses, that core)`. The decoder:
1. Decodes the core in the order of the cells, the lidars one after another (with the firings of the lidars numbered
   one after another, as above).
2. Decodes the stream time with the context of the points in this order.
3. Sorts the points by (time, lidar, row), keeping the order of the cells where these are equal. The lidar of a laser
   index l is `l // L` and its row is the row of the laser index `l mod L`. A new tie group starts where the time or
   the lidar changes.
4. Applies the order stream, as in [The order](#the-order).
5. Decodes the other extra channels, in the order of the configuration without `time`, with the context of the points
   in their original order.

### PLAIN
A sweep that the encoder cannot code within every rule is stored as it is (`SpindleCodec._encode_plain()`). The payload is:

```
pack(zlib(x, y, z, laser of every point), zlib(intensity of every point), zlib(channel 1), ..., zlib(channel E))
```

The first blob holds 4 float32 per point, the second one float32 per point. Every blob is a zlib stream (RFC 1950).
The channels are the extra channels of the configuration in their order (for a configuration with parts, those of the
file). A channel is stored by `codec.dump_value()`: the byte `A` and an array in the NumPy `.npy` format (without
pickled objects), or for a dictionary of arrays (the second return) the byte `D` and
`pack(JSON list of the names, the value of every name stored the same way)`.

### The core of spindle-fast
A payload of version 6 (written by `api.encode(..., fast=True)`, see `fast.py`) has the same header, flags and variants
as version 5, but its core payload (the first blob with `EXTRA`, the blob after the poses with `POSES`, the first blob
with `REPEAT`) is that of `fast.FastCoder`. With `PARTS` every part is a payload of its own, of version 5 or 6.

For one lidar the core payload is one stream of `fast_core.c`. Where the grid has placeholders (`grid.source` is
`placeholders`, nuScenes), 10 float64 come first: the coefficients of the trajectory of the sensor of
`direction.fit_origins()` (rows c0, c1, c2 for x, y, z), then a distance d. The decoder moves every point nearer than d
to the origin of its laser to the position of the sensor at its firing (the point's index divided by 32, see `direction.origins()`),
so the placeholders come back where they were. For several lidars of one model the core payload is

```
pack(pack(bound, lidars, lengths), stream of lidar 0, ..., stream of lidar n - 1)
```

where `bound` is the bound in meters (float64), and `lidars` and `lengths` are `encode_ints()` of the lidar and the
number of points of every run of points of one lidar in the order of the file. Lidar i is coded in its own frame (the points of the file
moved by the inverse of its pose, then rounded to float32), and the decoder moves its points back as in
[Several lidars of one model](#several-lidars-of-one-model): in float64, rounded to float32 once, its laser indices
plus `i L`, where L is the largest laser index of the configuration plus 1.

A stream (`sf_encode()` and `sf_decode()` in `fast_core.c`) is, in little endian:

| Bytes | Type | Content |
|---|---|---|
| 4 | | `SF1` and the version 1. |
| 8 | int64 | n, the number of points. |
| 8 | int64 | The number of chunks, 1 to 64. |
| 40 | 5 float64 | The bound, the step between firings (radians), the azimuth of firing 0, the step of the range dr and the step s across the ray. |
| 8 | int64 | The mode: 0 for a file stored laser by laser, 1 for one stored firing by firing. |
| 8 | int64 | The options: bit 0 the range image predictor, bits 8 and up the index of the intensity quantizer. |
| 4 | int32 | L, the number of laser indices. |
| 4 | int32 | 1 if the file has placeholders (nuScenes), else 0. |
| 2 L | int16 | The correction of the elevation of every laser, in units of 1e-5 rad. |
| | | 99 tables: a 12-byte mask of the 96 symbols that occur, then a uint16 frequency of each, which sum to 4096. |
| 24 per chunk | 3 int64 | The number of points, of 32-bit rANS words and of bytes of raw bits of every chunk. |
| | | Every chunk: its rANS words (uint32), then its raw bits (read in uint32 words, least significant bit first). |

The lasers come from the configuration: the elevation and the azimuth offset of every laser (the median of the laser
tables), the height of its origin, the elevation wave (KITTI) and the neighbours in elevation. The intensity quantizers
are those of the configuration with its number of levels, doubled up to 256 (`fast.Tables`). Every intensity from
`intensity.exact_from` on gets a level of its own after these (`fast.exact_above()`), so it is decoded exactly. The
contexts of the levels use the number of levels below `exact_from`, and all exact levels share the top class. Every chunk is decoded on
its own, point by point, with two interleaved rANS states (the symbol k of the chunk uses state k mod 2). A value is a
symbol (0 to 95) with raw bits: below 16 the value itself, else its bit length and the bit below the top one, then the
rest as raw bits. Per point the stream holds, in this order: a head symbol (whether the laser is the usual successor of
the previous laser, whether the offsets a and b differ from their prediction), the laser where it is not the
successor, the placeholder flag (only with placeholders), the firing (mode 0: the jump of the firing of the laser; mode
1: the azimuth of a new firing in steps of 1e-5 rad, where a laser repeats), the range residual, the residuals of a and
b where they are not zero, and the intensity level. The predictions and the contexts of every symbol are those of
`chunk_decode()` in `fast_core.c`, which is the reference. A point is `origin + dr qr u + s qa ta + s qb tb`, with u the
direction of its laser at its firing and ta, tb two directions across it, rounded to float32.

For the extra channels the firing of a point is its firing (mode 0) or the azimuth of its firing in steps of the step
between firings (mode 1), minus the smallest of the sweep (of its lidar).

## The configuration
A configuration is a JSON file (`codec.LidarConfig`). The decoder reads these fields:

| Field | Used for |
|---|---|
| `name` | The name in the file header. |
| `lasers.ring_of_row` | The number of rows L and the laser index of every row. |
| `lasers.tables` | The laser tables of the dataset: rows of 2L integers (elevations, then azimuth offsets, in steps of 1e-5 rad). |
| `lasers.vertical_offset` | The height of every row above the origin, in meters (absent or null: 0). |
| `lasers.elevation_wave` | 4 values per row for the elevation over the azimuth (absent or null: 0). |
| `order.mode` | `key`, `sequence` or `azimuth`: the canonical order and its tie groups. |
| `order.key` | The order key of every row (float). |
| `intensity.histogram` | The 256 counts that give the value of every intensity level. |
| `grid.source` | `placeholders`: every cell is a point, and `api.decode()` removes the placeholders. |
| `lidars` | The number of lidars of one model in a file (default 1). |
| `parts` | For a file with lidars of several models: per part `config` (a name) and `lasers` ([lo, hi]). |
| `channels` | The channels of the file. All but x, y, z, intensity and laser are extra channels, in this order. |
| `extra` | The coder of every extra channel and its parameters. |

The configuration also checks itself when it is loaded: `grid.source` `sequence` goes with `order.mode` `sequence`, and
`grid.source` `placeholders` with `sensor_position` `placeholders` (`LidarConfig.to_setup()`). A section `coder` is
refused (`codec.check_format()`). A configuration with `parts` has no `grid`, `order`, `lasers` or `intensity` of its own.

The other fields are used by the reader of the original data or by the encoder only: `reader`, `grid.divisor`,
`grid.sort_azimuth`, `grid.repeated_firings` (the decoder reads the flag `REPEAT` instead), `sensor_position` (the
decoder reads the coefficients of the sensor positions), `intensity.levels` and `intensity.exact_from` (the decoder reads
them from the core header and the exact intensity blob), `lidar_poses` (the decoder reads the flag `POSES`),
`lasers.count`, `lidar`, `datasets`, `format_version` and `fit`.

## Versions
The file header has the version 1 (`api.VERSION`), and the decoder reads only this version. The payload header has the
version of the format: the encoder writes 5 (`codec.FORMAT_VERSION`), spindle-fast writes 6, and the decoder reads 1
to 6 (`codec.READABLE_VERSIONS`).

Up to version 5 the decoder never uses the version to choose how to read a stream: every stream states its own kind (the flags of the
payload header and of the core header, the first byte of an order stream, the predictor and coder bytes of an integer
stream). A payload of a lower version simply uses fewer kinds:

| Version | Kinds that a payload may use from this version on |
|---|---|
| 1 | The core without chunks, the order stream `0x01`, the residual coders 0 to 2. |
| 2 | The residual coders 3 and 4, the predictor `COLUMN`. |
| 3 | `CHUNKS`, the order stream `0x02`. |
| 4 | The order stream `0x03`, the residual coder 5. |
| 5 | `EXACT`, the flag `PART_RUNS` with the blob runs of `PARTS`. |
| 6 | The core of spindle-fast in place of the core of Spindle (the only case where the version decides how to read). |

A new release must decode every file that an older release wrote. A change to the bytes that the encoder writes is
caught by the test `test_round_trip` in `tests/test_spindle.py`, which pins the SHA-256 of the payload of a synthetic
sweep (`PAYLOAD_SHA256`). If an older decoder cannot read the new payloads, the change needs a new `FORMAT_VERSION`,
which is added to `READABLE_VERSIONS` while all lower versions stay in it. The test covers one synthetic sweep of one
lidar. The test `test_stored_file` decodes a file that version 1.0.0 wrote (`tests/data/synthetic_v5.spdl`), and every new
format should add such a file. A decoder in another language should also be checked on files that the reference
wrote for each kind of configuration.
