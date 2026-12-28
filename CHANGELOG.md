# Changelog

## 0.1.4

**If you've used xtclib 0.1.3 or earlier to write files with 9 or fewer atoms, you'll need to write them again.** Those files weren't valid XTC, so nothing else could read them, and this version can't either (you'll get an error that explains why).

### Fixed

- Files with 9 or fewer atoms now follow the XTC spec, so they work with GROMACS and MDTraj in both directions.
- NaN, infinite and oversized coordinates raise an error. They used to be written as the wrong numbers.
- High precision with a wide box no longer gives garbage coordinates.
- Rounding matches GROMACS at high precision on Apple Silicon.
- Corrupt or truncated files raise an error, and can't read or write outside of allocated memory.
- Valid files with a very wide coordinate range (over 1,073,741 nm at a precision of 1000) no longer crash Python.
- Writing very wide systems can't overflow the output buffer, and frames with more than about 179 million atoms now work.
- Looping over the same `XTCReader` twice at once no longer mixes up the frames.
- `read_all()` always returns every frame, even if you've already iterated over some of them.
- You can now build for several Python versions from the same folder. This used to fail if they needed different versions of NumPy (e.g. 3.12 and then 3.10).

### Changed

- `pip install xtclib` now downloads a prebuilt version on macOS and Linux for Python 3.9 to 3.15, so you don't need a compiler. Before this, the only one was for Python 3.12 on macOS 26.
- `write_xtc()` checks all of its input before it opens the output file, so a mistake won't wipe out a file you already have.
- `write_xtc()` raises a `ValueError` if `time`, `step` or `box` doesn't match the number of frames, if a `step` isn't a whole number that fits in 32 bits, if `precision` isn't positive and finite, or if there are no frames or atoms.
- Truncated files and corrupt coordinate data raise an `IOError`. Some of these used to raise a `struct.error` or `RuntimeError`. You still get a `ValueError` if the magic number is wrong or a frame's two atom counts don't match.
- Python 3.9 or later is now required, because the build tools need it.
- Reading and writing are about a third slower because of the extra checks (110 ms to read and 131 ms to write 101 frames of 50,949 atoms).

### Documentation and tests

- Corrected the README's claims about compression ratio, size limits, and when files are byte-identical to GROMACS.
- Added tests for spec compliance, bad input and corrupt files.
- `pytest` now always tests this copy of the code, even if another version of xtclib is installed.

## 0.1.3 (2026-04-08)

There are no changes to how files are read or written in this release.

- Added `xtclib.__version__`.
- The version number now comes from the git tag (using `versioningit`), instead of being set by hand in two places.

## 0.1.1 and 0.1.2 (2026-04-08)

These two tags point to the same commit, and neither was released on PyPI. Only the README and project metadata changed.

- Added installation instructions for PyPI, GitHub and local development.
- Added sections to the README on why this package exists and on system size limits.
- Added README badges and a link to the source code on GitHub.

## 0.1.0 (2026-04-08)

First release.

- Read XTC files all at once with `read_xtc()`, or one frame at a time with `XTCReader`.
- Write compressed XTC files with `write_xtc()`, with optional times, steps, box vectors and precision.
- Compression and decompression are written in C and wrapped with Cython, so NumPy is the only dependency you need at runtime.
- Included example trajectories for synuclein (140 atoms) and solvated lysozyme (50,949 atoms), along with tests that check them against MDTraj.
