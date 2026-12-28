# xtclib

[![PyPI version](https://img.shields.io/pypi/v/xtclib)](https://pypi.org/project/xtclib/)
[![PyPI downloads](https://img.shields.io/pypi/dm/xtclib)](https://pypi.org/project/xtclib/)
[![Python versions](https://img.shields.io/pypi/pyversions/xtclib)](https://pypi.org/project/xtclib/)
[![License: LGPL v2.1+](https://img.shields.io/badge/License-LGPL_v2.1+-blue.svg)](https://www.gnu.org/licenses/old-licenses/lgpl-2.1.html)

A fast, standalone Python library for reading and writing [GROMACS XTC](https://manual.gromacs.org/current/reference-manual/file-formats.html#xtc) trajectory files.  Coordinate compression and decompression are implemented in C and wrapped with Cython, giving performance close to native GROMACS routines while requiring **only NumPy** at runtime.

## Why make this?

This package was written to provide a simple, stand-alone, low-dependency reference implementation of the XTC library for reading/writing XTC files. In many cases, we work with XTC files and don't need the dependency overhead of large packages, which often come with their own dependencies, so a lightweight reference implementation felt like a good idea for improved modularity across our ecosystem. The use case here is specifically where reading/writing XTC files is necessary, but we want to avoid installing MDTraj, MDAnalysis, GROMACS, etc. YMMMV in terms of how often this is an issue, of course.

This also removes the need for any kind of topology file to read/write an XTC file - we may in the future OPTIONALLY add this in as a .pdb file to provide a simple objective oriented interface but having separate and independent XTC read/write power is a core basal interface we want access to directly.

## Features

- **Read** XTC files frame-by-frame (iterator) or all-at-once into NumPy arrays.
- **Write** XTC files with full compression, producing output that is bit-identical to GROMACS (see [Compatibility](#compatibility) for the one exception).
- **Zero runtime dependencies** beyond NumPy — no GROMACS installation, no MDTraj, no MDAnalysis required.
- Handles both small systems (intrinsically disordered proteins) and large solvated systems (50 k+ atoms) correctly.
- Pure-C compression core with Cython bindings — no external shared libraries to manage.

## Installation

### From PyPI (stable release)

```bash
pip install xtclib
```

This downloads a prebuilt version, so you don't need a compiler. There are builds for Python 3.9 to 3.15 on macOS 11 or later (Apple Silicon and Intel) and on Linux (x86-64 and ARM, with glibc 2.28 or later, which covers most distributions since 2019). Anywhere else, `pip` builds it from source, which needs a C compiler.

### From GitHub (latest development version)

```bash
pip install git+https://github.com/holehouse-lab/xtclib.git
```

### From source (for local development)

```bash
git clone https://github.com/holehouse-lab/xtclib.git
cd xtclib
pip install -e .
```

Build requirements (`setuptools`, `Cython`, `numpy`) are declared in `pyproject.toml` and installed automatically during the build.

## Quick start

### Reading a trajectory

```python
from xtclib import read_xtc

data = read_xtc("trajectory.xtc")

data["coords"]   # ndarray, shape (nframes, natoms, 3), float32, in nm
data["time"]     # ndarray, shape (nframes,), float32
data["step"]     # ndarray, shape (nframes,), int32
data["box"]      # ndarray, shape (nframes, 3, 3), float32
data["natoms"]   # int
```

### Writing a trajectory

```python
from xtclib import write_xtc

write_xtc(
    "output.xtc",
    coords,                # (nframes, natoms, 3) array in nm
    time=times,            # optional, defaults to [0, 1, 2, ...]
    step=steps,            # optional, defaults to [0, 1, 2, ...]
    box=boxes,             # optional, defaults to zeros
    precision=1000.0,      # optional, default 1000.0
)
```

### Frame-by-frame iteration

For large trajectories where loading everything into memory at once
is impractical, use the `XTCReader` iterator:

```python
from xtclib import XTCReader

with XTCReader("large_trajectory.xtc") as reader:
    for frame in reader:
        print(frame.step, frame.time, frame.coords.shape)
        # frame.coords is (natoms, 3) float32
        # frame.box    is (3, 3)      float32
```

### Round-tripping a file

```python
from xtclib import read_xtc, write_xtc

data = read_xtc("input.xtc")
write_xtc("copy.xtc", data["coords"],
          time=data["time"], step=data["step"], box=data["box"])
```

If the input was written with the default precision of 1000, then the output file will be byte-identical to it. If it wasn't, pass the matching `precision` to `write_xtc()`, otherwise the coordinates get rounded again.

## API reference

### `read_xtc(filename)`

Read an entire XTC file and return a dict of NumPy arrays.

| Key | Type | Description |
|---|---|---|
| `"coords"` | `ndarray (nframes, natoms, 3)` float32 | Atom coordinates in nm |
| `"time"` | `ndarray (nframes,)` float32 | Simulation time (usually ps) |
| `"step"` | `ndarray (nframes,)` int32 | Integration step number |
| `"box"` | `ndarray (nframes, 3, 3)` float32 | Unit-cell box vectors in nm |
| `"natoms"` | `int` | Number of atoms per frame |

### `write_xtc(filename, coords, time=None, step=None, box=None, precision=1000.0)`

Write coordinates to an XTC file with compression.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `filename` | `str` | — | Output file path |
| `coords` | array-like `(nframes, natoms, 3)` | — | Coordinates in nm |
| `time` | array-like `(nframes,)` | `[0, 1, 2, ...]` | Frame times |
| `step` | array-like `(nframes,)` | `[0, 1, 2, ...]` | Step numbers |
| `box` | array-like `(nframes, 3, 3)` or `(3, 3)` | zeros | Box vectors |
| `precision` | `float` | `1000.0` | Precision factor |

### `XTCReader(filename)`

Iterator-based reader.  Yields `XTCFrame` objects with attributes
`step`, `time`, `box`, `coords`, and `natoms`.  Can be used as a
context manager.  Also provides a `read_all()` method that returns the
same dict as `read_xtc()`.

### When things go wrong

`xtclib` raises an error rather than guessing, so you shouldn't ever get silently wrong numbers from bad input:

| Problem | Error |
|---|---|
| File is truncated or corrupt | `IOError` |
| File isn't an XTC file, has no frames, or the number of atoms changes | `ValueError` |
| Coordinates are NaN, infinite, or too large for the precision | `ValueError` |
| `time`, `step` or `box` doesn't match the number of frames | `ValueError` |
| A `step` isn't a whole number, or doesn't fit in 32 bits | `ValueError` |

`write_xtc()` checks everything before it opens the output file, so a mistake won't wipe out a file you already have.

XTC files don't have a checksum, so if a file is damaged in a way that still looks valid, there's no way to tell.

## How XTC compression works

The XTC format uses a lossy compression scheme for 3-D coordinates:

1. **Float → integer**: each coordinate is multiplied by a precision factor (default 1000) and rounded to the nearest integer.  This gives ~0.001 nm (1 pm) resolution.
   
2. **Full-range encoding**: each atom's integer coordinates are encoded relative to the bounding box (`minint`/`maxint`) using a mixed-radix bit-packing scheme.
   
3. **Run-length delta encoding**: consecutive atoms whose inter-atom distances are "small" are encoded as differences from the previous atom, using a smaller bit range.  The small range adapts up or down across the trajectory to track typical bond lengths.
   
4. **Water optimization: within small-delta runs, the first two atoms are swapped (O-H → H-O order) to make the deltas even smaller for water molecules.  This is reversed transparently on reading.

The result is typically around **3× smaller** than raw float arrays. For the two example files it's 3.3× (solvated lysozyme) and 2.5× (synuclein).

## Precision and lossy encoding

XTC is a **lossy** format.  The maximum per-coordinate rounding error is`0.5 / precision` nm:

| Precision | Max error (nm) | Max error (Å) |
|---|---|---|
| 1000 (default) | 0.0005 | 0.005 |
| 10000 | 0.00005 | 0.0005 |
| 100 | 0.005 | 0.05 |

When reading a file that was written with a given precision, `read_xtc` returns the **exact** integer-reconstructed values — there is no additional loss on read.  A `read → write → read` round-trip with the same precision produces bit-identical coordinate arrays.

## Compatibility

Files written by `xtclib` are fully compatible with:

- **GROMACS** (`gmx trjconv`, `gmx trajcat`, etc.)
- **MDTraj** (`mdtraj.load_xtc`)
- **MDAnalysis** (`MDAnalysis.coordinates.XTC`)
- Any tool that reads standard XTC (magic number 1995)

This has been validated by round-trip testing: files written by `xtclib` give identical coordinates when they're read back by MDTraj.

The files themselves are also byte-identical to the ones GROMACS writes, as long as at least one pair of consecutive atoms is within about 8 nm at a precision of 1000 (or 0.8 nm at 1e4, 0.08 nm at 1e5, and so on). Beyond that the GROMACS encoder can overflow, and what it writes depends on how it was compiled. The coordinates are still the same either way.

> **WARNING [2026-12-27]: Files with 9 or fewer atoms:** `xtclib` 0.1.3 and earlier wrote these incorrectly, so nothing else could read them, and it couldn't read valid ones either. If you have any of these files, you'll need to rewrite them.

## System size limits

`xtclib` uses the classic XTC format (magic number 1995) with 32-bit frame sizes, which imposes the following limits:

| Quantity | Limit |
|---|---|
| Atoms per frame | 298,261,617 (GROMACS uses a different format above this) |
| Frames per file | Unlimited (sequential frames, no index) |
| Coordinate range | 2,147,483 nm between the smallest and largest value at precision 1000 (GROMACS itself can only read up to 1,073,741 nm) |
| Compressed frame size | ~2 GB per frame |

## Project structure

```
xtclib/
├── xtclib/
│   ├── __init__.py        # Package entry point
│   ├── reader.py          # XTCReader, read_xtc()
│   ├── writer.py          # write_xtc()
│   ├── _constants.py      # XTC format constants
│   ├── _xtc_core.pyx      # Cython wrapper
│   ├── xdr_xtc.c          # C compression/decompression
│   └── xdr_xtc.h          # C header
├── tests/
│   ├── test_xtclib.py     # Reading, writing and MDTraj compatibility
│   └── test_robustness.py # Spec compliance, bad input and corrupt files
├── example/
│   ├── synuclein_STARLING.xtc   # 140-atom IDP, 400 frames
│   ├── synuclein_STARLING.pdb   # Reference structure
│   └── lysozyme_md.xtc          # 50,949-atom solvated system, 101 frames
├── setup.py
└── pyproject.toml
```

## Running tests

```bash
python -m pytest tests/ -v
```

The test suite validates:

- Reading both example files (shapes, metadata)
- Exact round-trip (read → write → read) for coords, time, step, box
- Byte-identical file sizes after round-trip
- PDB cross-validation (atom count, first-frame coordinates)
- MDTraj compatibility (our written files read back identically)
- Compression of synthetic/random coordinate data
- Files with 9 or fewer atoms, checked against the GROMACS layout
- Rounding that matches GROMACS at high precision
- Clear errors for invalid arguments, and for truncated or corrupt files

## Workflow

The prebuilt versions on PyPI are made by GitHub Actions, using `.github/workflows/wheels.yml`. It runs whenever a version tag (e.g. `v0.1.4`) is pushed, and builds everything on three types of machine:

| Machine | What it builds | Tested there? |
|---|---|---|
| Linux (x86-64) | Linux x86-64 wheels, and the source package | Wheels only |
| Linux (ARM) | Linux ARM wheels | Yes |
| macOS (Intel) | macOS Intel wheels | Yes |
| macOS (Intel) | macOS Apple Silicon wheels | **No** |

**Why are the Apple Silicon wheels built on an Intel Mac?** It's a workaround. GitHub doesn't have enough Apple Silicon machines, so in December 2026 our Apple Silicon job kept being cancelled after 15 minutes without ever starting, and that stopped the whole release. [Other projects have the same problem](https://github.com/actions/runner-images/issues/15291). Intel Macs are much easier to get, and Apple's compiler can build for both types of processor.

The downside is that an Intel Mac can't run Apple Silicon code, so GitHub can't test those wheels. Instead, we test them by hand on an Apple Silicon Mac before each release. The steps are in [`release_protocol.md`](https://github.com/holehouse-lab/xtclib/blob/main/release_protocol.md).

**To undo this** once GitHub has enough machines, add `macos-15` to the `os` list in `wheels.yml`, and delete the `[tool.cibuildwheel.macos]` section from `pyproject.toml`. Each type of Mac then builds and tests its own wheels.

## License

The C compression algorithm is based on the XTC specification as implemented in GROMACS (LGPL-2.1+). 
