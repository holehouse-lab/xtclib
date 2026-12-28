"""
XTC trajectory writer – uses the compiled C compression extension.
"""

from __future__ import annotations

import os
import struct
from typing import TYPE_CHECKING, BinaryIO

import numpy as np

from xtclib._constants import (
    MAX_ATOMS,
    MAX_SCALED_COORDINATE,
    MAX_UNCOMPRESSED_ATOMS,
    XTC_MAGIC,
)
from xtclib._xtc_core import compress_coords

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

# The format stores steps and compressed sizes as signed 32-bit ints
INT32_MIN = -(2**31)
INT32_MAX = 2**31 - 1


def _check_coords(coords: ArrayLike) -> np.ndarray:
    """
    Convert coordinates to float32 and check their shape.

    Parameters
    ----------
    coords : array_like, shape (nframes, natoms, 3)
        Coordinates in nm.

    Returns
    -------
    coords : ndarray, shape (nframes, natoms, 3), dtype float32
        Coordinates in nm.

    Raises
    ------
    ValueError
        If the shape is wrong, there are no frames or atoms, or there are
        more atoms than the format allows.
    """
    coords = np.asarray(coords, dtype=np.float32)
    if coords.ndim != 3 or coords.shape[2] != 3:
        raise ValueError("coords must have shape (nframes, natoms, 3)")

    nframes, natoms, _ = coords.shape
    if nframes == 0 or natoms == 0:
        raise ValueError("coords must have at least one frame and one atom")
    if natoms > MAX_ATOMS:
        raise ValueError(f"XTC files can't have more than {MAX_ATOMS} atoms, got {natoms}")
    return coords


def _check_precision(precision: float) -> float:
    """
    Check that the precision can be stored as a positive 32-bit float.

    Parameters
    ----------
    precision : float
        Precision factor, in 1/nm.

    Returns
    -------
    precision : float
        The value that will actually be stored, i.e. rounded to float32.

    Raises
    ------
    ValueError
        If the precision, or its inverse, isn't positive and finite.
    """
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        stored = np.float32(precision)
        inverse = np.float32(1.0) / stored
    if not (stored > 0 and np.isfinite(stored) and np.isfinite(inverse)):
        raise ValueError(f"precision must be positive and finite, got {precision}")
    return float(stored)


def _check_coords_fit(coords: np.ndarray, precision: float) -> None:
    """
    Check that every coordinate can be stored at this precision.

    We do this for the whole trajectory before opening the output file, so
    that a bad frame can't leave a half-written file behind.

    Parameters
    ----------
    coords : ndarray, shape (nframes, natoms, 3), dtype float32
        Coordinates in nm.
    precision : float
        Precision factor, in 1/nm.

    Raises
    ------
    ValueError
        If any coordinate is NaN or infinite, or if the coordinates in a
        frame are too large, or too spread out, for 32-bit integers.
    """
    # min and max both pass on any NaNs, so these two arrays are enough. Doing
    # one axis at a time is over 10x faster than coords.min(axis=1) here.
    frame_min = np.stack([coords[:, :, axis].min(axis=1) for axis in range(3)], axis=1)
    frame_max = np.stack([coords[:, :, axis].max(axis=1) for axis in range(3)], axis=1)
    is_finite = np.isfinite(frame_min) & np.isfinite(frame_max)
    if not is_finite.all():
        bad_frames = np.flatnonzero(~is_finite.all(axis=1))
        raise ValueError(
            f"coords has NaN or infinite values in {len(bad_frames)} frame(s), starting "
            f"with frame {bad_frames[0]}. XTC files can't store these."
        )

    # Multiply as float32 because that's what the C code does
    with np.errstate(over="ignore"):
        scaled_min = (frame_min * np.float32(precision)).astype(np.float64)
        scaled_max = (frame_max * np.float32(precision)).astype(np.float64)
        span = scaled_max - scaled_min

    # The -1 allows for each end of the span being rounded by up to 0.5
    fits = (
        (scaled_min >= -MAX_SCALED_COORDINATE)
        & (scaled_max <= MAX_SCALED_COORDINATE)
        & (span < MAX_SCALED_COORDINATE - 1)
    )
    if not fits.all():
        bad_frames = np.flatnonzero(~fits.all(axis=1))
        raise ValueError(
            f"coords are too large to store at a precision of {precision:g} in "
            f"{len(bad_frames)} frame(s), starting with frame {bad_frames[0]}. At this "
            f"precision, values and the range they span must be under "
            f"{MAX_SCALED_COORDINATE / precision:g} nm."
        )


def _check_time(time: ArrayLike | None, nframes: int) -> np.ndarray:
    """
    Get the time of every frame, using 0, 1, 2, ... by default.

    Parameters
    ----------
    time : array_like, shape (nframes,), or None
        Simulation times, usually in ps.
    nframes : int
        Number of frames.

    Returns
    -------
    time : ndarray, shape (nframes,), dtype float32
        Simulation times.

    Raises
    ------
    ValueError
        If there isn't exactly one time per frame.
    """
    if time is None:
        return np.arange(nframes, dtype=np.float32)
    time = np.asarray(time, dtype=np.float32)
    if time.shape != (nframes,):
        raise ValueError(f"time must have shape ({nframes},), got {time.shape}")
    return time


def _check_step(step: ArrayLike | None, nframes: int) -> np.ndarray:
    """
    Get the step number of every frame, using 0, 1, 2, ... by default.

    Parameters
    ----------
    step : array_like, shape (nframes,), or None
        Integration step numbers.
    nframes : int
        Number of frames.

    Returns
    -------
    step : ndarray, shape (nframes,), dtype int32
        Integration step numbers.

    Raises
    ------
    ValueError
        If there isn't exactly one step per frame, or if any step isn't a
        whole number that fits in 32 bits.
    """
    if step is None:
        return np.arange(nframes, dtype=np.int32)
    step = np.asarray(step)
    if step.shape != (nframes,):
        raise ValueError(f"step must have shape ({nframes},), got {step.shape}")
    if not np.all((step >= INT32_MIN) & (step <= INT32_MAX)):
        raise ValueError(
            f"step must be between {INT32_MIN} and {INT32_MAX}, because XTC files store "
            f"it as a 32-bit integer"
        )
    step_int32 = step.astype(np.int32)
    if not np.array_equal(step_int32, step):
        raise ValueError("step must only contain whole numbers")
    return step_int32


def _check_box(box: ArrayLike | None, nframes: int) -> np.ndarray:
    """
    Get the box vectors of every frame, using all zeros by default.

    Parameters
    ----------
    box : array_like, shape (nframes, 3, 3) or (3, 3), or None
        Box vectors in nm. A single matrix is used for every frame.
    nframes : int
        Number of frames.

    Returns
    -------
    box : ndarray, shape (nframes, 3, 3), dtype float32
        Box vectors in nm.

    Raises
    ------
    ValueError
        If the shape is wrong.
    """
    if box is None:
        return np.zeros((nframes, 3, 3), dtype=np.float32)
    box = np.asarray(box, dtype=np.float32)
    if box.shape == (3, 3):
        return np.broadcast_to(box, (nframes, 3, 3))
    if box.shape != (nframes, 3, 3):
        raise ValueError(f"box must have shape ({nframes}, 3, 3) or (3, 3), got {box.shape}")
    return box


def write_xtc(
    filename: str | os.PathLike[str],
    coords: ArrayLike,
    time: ArrayLike | None = None,
    step: ArrayLike | None = None,
    box: ArrayLike | None = None,
    precision: float = 1000.0,
) -> None:
    """
    Write an XTC trajectory file with compressed coordinates.

    Coordinates are converted to integers by multiplying by ``precision``
    and rounding, then compressed using the XTC bit-packing algorithm.
    The output is compatible with GROMACS, MDTraj, MDAnalysis, and all
    other tools that read standard XTC files.

    Parameters
    ----------
    filename : str or os.PathLike
        Output file path.  Any existing file is overwritten.
    coords : array_like, shape (nframes, natoms, 3)
        Atom coordinates in **nanometers**.  Will be cast to float32.
    time : array_like, shape (nframes,), optional
        Simulation time for each frame (usually in ps).  If ``None``,
        defaults to ``[0, 1, 2, ...]``.
    step : array_like, shape (nframes,), optional
        Integration step number for each frame.  If ``None``, defaults
        to ``[0, 1, 2, ...]``.
    box : array_like, shape (nframes, 3, 3) or (3, 3), optional
        Unit-cell box vectors in nm.  A single ``(3, 3)`` matrix is
        broadcast to every frame.  If ``None``, all-zero boxes are
        written (appropriate for non-periodic systems).
    precision : float, optional
        Precision factor for the lossy encoding.  The default 1000.0
        gives ~0.001 nm (1 pm) resolution, matching GROMACS defaults.
        Higher values yield better accuracy but larger files.

    Raises
    ------
    ValueError
        If any argument has the wrong shape, if there are no frames or
        atoms, if ``precision`` isn't positive and finite, if any
        ``step`` isn't a whole number that fits in 32 bits, or if any
        coordinate is NaN, infinite, or too large to store at this
        precision.

    Notes
    -----
    * All of the input is checked before the file is opened, so an
      existing file is never overwritten if there's a problem with it.
    * **Lossy compression**: coordinates are rounded to the nearest
      ``1 / precision`` nm.  With the default ``precision=1000.0`` the
      maximum rounding error is 0.0005 nm.
    * **Water optimization**: the XTC encoder automatically detects
      consecutive atoms with small inter-atom distances (e.g. water
      molecules) and swaps their order internally to improve
      compression.  This swap is reversed on reading, so the output
      coordinates are always in the original order.
    * Frames with 9 or fewer atoms are stored uncompressed as raw
      32-bit floats (XTC specification requirement), so ``precision``
      has no effect on them.
    * The output file is written using the "classic" XTC magic number
      (1995) and 32-bit data sizes.  Systems of up to 298,261,617 atoms
      are supported.

    Examples
    --------
    Write a trajectory and read it back:

    >>> import numpy as np
    >>> from xtclib import write_xtc, read_xtc
    >>> coords = np.random.randn(10, 100, 3).astype(np.float32)
    >>> write_xtc("output.xtc", coords)
    >>> data = read_xtc("output.xtc")
    >>> data["coords"].shape
    (10, 100, 3)

    Round-trip an existing trajectory:

    >>> data = read_xtc("input.xtc")
    >>> write_xtc("copy.xtc", data["coords"], time=data["time"],
    ...           step=data["step"], box=data["box"])

    Use higher precision for sub-picometer accuracy:

    >>> write_xtc("hires.xtc", coords, precision=10000.0)

    See Also
    --------
    read_xtc : Read an XTC file.
    XTCReader : Frame-by-frame reader.
    """
    coords = _check_coords(coords)
    nframes, natoms, _ = coords.shape
    time = _check_time(time, nframes)
    step = _check_step(step, nframes)
    box = _check_box(box, nframes)
    precision = _check_precision(precision)
    if natoms > MAX_UNCOMPRESSED_ATOMS:
        _check_coords_fit(coords, precision)

    with open(filename, "wb") as fp:
        for i in range(nframes):
            _write_frame(fp, natoms, step[i], time[i], box[i], coords[i], precision)


def _write_frame(
    fp: BinaryIO,
    natoms: int,
    step_val: int,
    time_val: float,
    box: np.ndarray,
    frame_coords: np.ndarray,
    precision: float,
) -> None:
    """
    Write a single XTC frame to an open file handle.

    This is an internal helper called by `write_xtc` for each frame.
    It writes the 16-byte header, 36-byte box, a second copy of the atom
    count, and then either raw floats (for <= 9 atoms) or the compressed
    coordinate payload.

    Parameters
    ----------
    fp : file object
        Binary file handle open for writing.
    natoms : int
        Number of atoms.
    step_val : int
        Integration step number.
    time_val : float
        Simulation time.
    box : ndarray, shape (3, 3)
        Box vectors for this frame.
    frame_coords : ndarray, shape (natoms, 3), dtype float32
        Coordinates for this frame in nm.
    precision : float
        Precision factor.
    """
    fp.write(struct.pack(">3if", XTC_MAGIC, natoms, int(step_val), float(time_val)))
    fp.write(box.astype(">f4").tobytes())

    # The coordinate block has its own atom count, which GROMACS writes for
    # every frame, including the small ones (libxdrf.cpp, xdr3dfcoord)
    fp.write(struct.pack(">i", natoms))

    if natoms <= MAX_UNCOMPRESSED_ATOMS:
        fp.write(frame_coords.astype(">f4").tobytes())
        return

    frame_coords = np.ascontiguousarray(frame_coords, dtype=np.float32)
    compressed, minint, maxint, smallidx = compress_coords(frame_coords, precision)
    compressed_size = len(compressed)
    if compressed_size > INT32_MAX:
        raise ValueError(
            f"Compressed frame is {compressed_size} bytes, but XTC files can't store "
            f"more than {INT32_MAX}. Try a lower precision."
        )

    fp.write(struct.pack(">f3i3i", precision, *minint, *maxint))
    fp.write(struct.pack(">2i", smallidx, compressed_size))
    fp.write(compressed)
    # XDR pads all data to a multiple of 4 bytes
    fp.write(b"\x00" * (-compressed_size % 4))
