"""
Pure-Python XTC file reader that delegates coordinate decompression
to the compiled Cython/C extension.
"""

from __future__ import annotations

import os
import struct
from typing import Any, BinaryIO, Iterator

import numpy as np

from xtclib._constants import (
    MAX_ATOMS,
    MAX_UNCOMPRESSED_ATOMS,
    XTC_MAGIC,
    XTC_MAGIC_64BIT,
)
from xtclib._xtc_core import decompress_coords

# Every XTC value is big-endian. These cover the fixed-size parts of a frame.
FRAME_HEADER = struct.Struct(">3if")  # magic, natoms, step, time
BOX = struct.Struct(">9f")
ATOM_COUNT = struct.Struct(">i")
# precision, minint[3], maxint[3], smallidx, compressed size
COMPRESSION_HEADER = struct.Struct(">f3i3iii")

BYTES_PER_COORDINATE = 4


def _read_exactly(fp: BinaryIO, nbytes: int, description: str) -> bytes:
    """
    Read exactly ``nbytes`` from a file, or raise if it ends early.

    Parameters
    ----------
    fp : file object
        Binary file handle open for reading.
    nbytes : int
        Number of bytes to read.
    description : str
        What's being read, for the error message.

    Returns
    -------
    raw : bytes
        The bytes that were read, always of length ``nbytes``.

    Raises
    ------
    IOError
        If the file ends before ``nbytes`` could be read.
    """
    raw = fp.read(nbytes)
    if len(raw) < nbytes:
        raise IOError(
            f"Truncated XTC file: expected {nbytes} bytes of {description} "
            f"but only found {len(raw)}"
        )
    return raw


def _read_uncompressed_coords(fp: BinaryIO, natoms: int) -> np.ndarray:
    """
    Read the coordinates of a small frame, which are stored as plain floats.

    Parameters
    ----------
    fp : file object
        Binary file handle, just after the second atom count.
    natoms : int
        Number of atoms in the frame.

    Returns
    -------
    coords : ndarray, shape (natoms, 3), dtype float32
        Coordinates in nm.

    Raises
    ------
    IOError
        If the file is truncated.
    """
    raw = _read_exactly(fp, natoms * 3 * BYTES_PER_COORDINATE, "coordinates")
    return np.frombuffer(raw, dtype=">f4").astype(np.float32).reshape(natoms, 3)


def _read_compressed_coords(fp: BinaryIO, natoms: int) -> np.ndarray:
    """
    Read and decompress the coordinates of a compressed frame.

    Parameters
    ----------
    fp : file object
        Binary file handle, just after the second atom count.
    natoms : int
        Number of atoms in the frame.

    Returns
    -------
    coords : ndarray, shape (natoms, 3), dtype float32
        Coordinates in nm.

    Raises
    ------
    IOError
        If the file is truncated or the compressed data is corrupt.
    """
    raw_header = _read_exactly(fp, COMPRESSION_HEADER.size, "compression header")
    precision, *bounds, smallidx, compressed_size = COMPRESSION_HEADER.unpack(raw_header)
    if compressed_size <= 0:
        raise IOError(f"Corrupt XTC frame: compressed size is {compressed_size} bytes")

    compressed = _read_exactly(fp, compressed_size, "compressed coordinates")
    # XDR pads all data to a multiple of 4 bytes
    _read_exactly(fp, -compressed_size % 4, "padding")

    try:
        return decompress_coords(compressed, natoms, *bounds, smallidx, precision)
    except RuntimeError as error:
        raise IOError(f"Corrupt XTC frame: {error}") from error


class XTCFrame:
    """
    A single frame from an XTC trajectory.

    Attributes
    ----------
    step : int
        Integration step number.
    time : float
        Simulation time for this frame, typically in ps.
    box : ndarray, shape (3, 3), dtype float32
        Unit-cell box vectors in nm.  Row *i* is the *i*-th box vector.
        For simulations without periodic boundary conditions this will
        be all zeros.
    coords : ndarray, shape (natoms, 3), dtype float32
        Cartesian atom coordinates in nm.
    natoms : int
        Number of atoms in the frame.

    Notes
    -----
    XTCFrame objects are produced by iterating over an `XTCReader`.
    They are lightweight (``__slots__``-based) and do not copy the
    underlying arrays, so mutating ``frame.coords`` will alter the
    data in-place.

    Examples
    --------
    >>> from xtclib import XTCReader
    >>> with XTCReader("traj.xtc") as reader:
    ...     for frame in reader:
    ...         print(frame)
    XTCFrame(step=0, time=0.0, natoms=140)
    """

    __slots__ = ("step", "time", "box", "coords", "natoms")

    def __init__(
        self,
        step: int,
        time: float,
        box: np.ndarray,
        coords: np.ndarray,
        natoms: int,
    ) -> None:
        """Store the frame data. See the class docstring for the parameters."""
        self.step = step
        self.time = time
        self.box = box
        self.coords = coords
        self.natoms = natoms

    def __repr__(self) -> str:
        """Return a one-line summary with the step, time and atom count."""
        return (f"XTCFrame(step={self.step}, time={self.time:.1f}, "
                f"natoms={self.natoms})")


class XTCReader:
    """
    Iterator-based reader for XTC trajectory files.

    Reads frames lazily one at a time, keeping memory usage proportional
    to a single frame.  Can be used as a context manager or iterated
    directly.

    Parameters
    ----------
    filename : str or os.PathLike
        Path to the XTC file.

    Notes
    -----
    * The reader supports the GROMACS "classic" XTC format (magic number
      1995), which every version of GROMACS uses for systems of up to
      298,261,617 atoms.  Bigger systems use a newer format (magic number
      2023) that isn't supported.
    * Frames with 9 or fewer atoms are stored as raw floats (no
      compression); the reader handles both cases transparently.
    * The file is opened in binary mode.  If used as a context manager
      the file is closed on exit; if iterated directly without ``with``,
      each iteration opens (and closes) the file for itself, so several
      can safely run at once.
    * XTC is a *lossy* format: coordinates are stored as integers scaled
      by a precision factor (typically 1000).  This means the effective
      resolution is 0.001 nm (1 pm).

    Examples
    --------
    Context-manager usage (recommended):

    >>> with XTCReader("trajectory.xtc") as reader:
    ...     for frame in reader:
    ...         print(frame.step, frame.coords.shape)
    0 (140, 3)
    1 (140, 3)

    Direct iteration:

    >>> for frame in XTCReader("trajectory.xtc"):
    ...     pass

    Load everything at once:

    >>> data = XTCReader("trajectory.xtc").read_all()
    >>> data["coords"].shape
    (400, 140, 3)
    """

    def __init__(self, filename: str | os.PathLike[str]) -> None:
        """Remember the filename. The file isn't opened until it's needed."""
        self.filename = filename
        self._fp: BinaryIO | None = None

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self) -> XTCReader:
        """Open the file and return the reader."""
        self._fp = open(self.filename, "rb")
        return self

    def __exit__(self, *exc: Any) -> None:
        """Close the file. Any exception is passed on to the caller."""
        if self._fp is not None:
            self._fp.close()
            self._fp = None

    # ------------------------------------------------------------------
    # Iterator
    # ------------------------------------------------------------------

    def __iter__(self) -> Iterator[XTCFrame]:
        """
        Iterate over the frames in the file.

        Inside a ``with`` block this carries on from the current position
        in the file.  Otherwise it opens the file and starts from the
        first frame.

        Yields
        ------
        frame : XTCFrame
            The next frame in the trajectory.
        """
        if self._fp is not None:
            yield from self._iterate_frames(self._fp)
            return
        with open(self.filename, "rb") as fp:
            yield from self._iterate_frames(fp)

    def _iterate_frames(self, fp: BinaryIO) -> Iterator[XTCFrame]:
        """
        Yield frames from an open file until it ends.

        Parameters
        ----------
        fp : file object
            Binary file handle positioned at the start of a frame.

        Yields
        ------
        frame : XTCFrame
            The next frame in the trajectory.
        """
        while True:
            frame = self._read_frame(fp)
            if frame is None:
                return
            yield frame

    # ------------------------------------------------------------------
    # Read all frames at once
    # ------------------------------------------------------------------

    def read_all(self) -> dict[str, Any]:
        """
        Read every frame and return consolidated NumPy arrays.

        This loads the entire trajectory into memory at once.  For very
        large trajectories where memory is a concern, iterate over the
        reader frame-by-frame instead.

        This always reads the whole file from the start, even if you've
        already iterated over some of the frames.

        Returns
        -------
        data : dict
            Dictionary with the following keys:

            ``"coords"`` : ndarray, shape (nframes, natoms, 3), dtype float32
                Atom coordinates in nm.
            ``"time"`` : ndarray, shape (nframes,), dtype float32
                Simulation times (usually ps).
            ``"step"`` : ndarray, shape (nframes,), dtype int32
                Integration step numbers.
            ``"box"`` : ndarray, shape (nframes, 3, 3), dtype float32
                Unit-cell box vectors in nm.
            ``"natoms"`` : int
                Number of atoms per frame.

        Raises
        ------
        ValueError
            If the file contains no frames, isn't an XTC file, or if the
            number of atoms changes part-way through.
        IOError
            If the file is truncated or corrupt.

        Examples
        --------
        >>> from xtclib import XTCReader
        >>> data = XTCReader("trajectory.xtc").read_all()
        >>> data["coords"].shape
        (400, 140, 3)
        >>> data["time"][[0, -1]]
        array([  0., 399.], dtype=float32)
        """
        with open(self.filename, "rb") as fp:
            frames = list(self._iterate_frames(fp))
        if not frames:
            raise ValueError("No frames found in file")

        natoms = frames[0].natoms
        nframes = len(frames)
        for i, frame in enumerate(frames):
            if frame.natoms != natoms:
                raise ValueError(
                    f"Can't combine frames with different numbers of atoms: frame 0 "
                    f"has {natoms} but frame {i} has {frame.natoms}. Use XTCReader to "
                    f"read them one at a time."
                )

        coords = np.empty((nframes, natoms, 3), dtype=np.float32)
        times = np.empty(nframes, dtype=np.float32)
        steps = np.empty(nframes, dtype=np.int32)
        boxes = np.empty((nframes, 3, 3), dtype=np.float32)
        for i, f in enumerate(frames):
            coords[i] = f.coords
            times[i] = f.time
            steps[i] = f.step
            boxes[i] = f.box
        return {
            "coords": coords,
            "time": times,
            "step": steps,
            "box": boxes,
            "natoms": natoms,
        }

    # ------------------------------------------------------------------
    # Internal: read one frame
    # ------------------------------------------------------------------

    def _read_frame(self, fp: BinaryIO) -> XTCFrame | None:
        """
        Read the next frame.

        Parameters
        ----------
        fp : file object
            Binary file handle positioned at the start of a frame.

        Returns
        -------
        frame : XTCFrame or None
            The frame, or ``None`` if we're at the end of the file.

        Raises
        ------
        ValueError
            If this isn't an XTC frame, or the two atom counts differ.
        IOError
            If the file is truncated or corrupt.
        """
        raw_header = fp.read(FRAME_HEADER.size)
        if not raw_header:
            return None
        if len(raw_header) < FRAME_HEADER.size:
            raise IOError("Truncated XTC file: it ends part-way through a frame header")

        magic, natoms, step, time = FRAME_HEADER.unpack(raw_header)
        if magic == XTC_MAGIC_64BIT:
            raise ValueError(
                f"This file uses the 64-bit XTC format (magic number {magic}), which "
                f"isn't supported"
            )
        if magic != XTC_MAGIC:
            raise ValueError(f"Bad XTC magic: {magic:#x} (expected {XTC_MAGIC:#x})")
        if not 1 <= natoms <= MAX_ATOMS:
            raise IOError(f"Corrupt XTC frame: header says there are {natoms} atoms")

        raw_box = _read_exactly(fp, BOX.size, "box vectors")
        box = np.array(BOX.unpack(raw_box), dtype=np.float32).reshape(3, 3)

        # The coordinate block repeats the atom count, whatever the frame size
        raw_count = _read_exactly(fp, ATOM_COUNT.size, "atom count")
        (coordinate_natoms,) = ATOM_COUNT.unpack(raw_count)
        if coordinate_natoms != natoms:
            message = "Atom count mismatch in XTC frame"
            if natoms <= MAX_UNCOMPRESSED_ATOMS:
                message += (
                    f". If this file was written by xtclib 0.1.3 or earlier, then a bug "
                    f"meant that frames with {MAX_UNCOMPRESSED_ATOMS} or fewer atoms "
                    f"weren't valid XTC, and the file needs to be written again"
                )
            raise ValueError(message)

        if natoms <= MAX_UNCOMPRESSED_ATOMS:
            coords = _read_uncompressed_coords(fp, natoms)
        else:
            coords = _read_compressed_coords(fp, natoms)
        return XTCFrame(step, time, box, coords, natoms)


def read_xtc(filename: str | os.PathLike[str]) -> dict[str, Any]:
    """
    Read an entire XTC trajectory file into NumPy arrays.

    This is a convenience wrapper around ``XTCReader.read_all()``.
    All frames are loaded into memory at once.

    Parameters
    ----------
    filename : str or os.PathLike
        Path to the XTC file.

    Returns
    -------
    data : dict
        Dictionary with the following keys:

        ``"coords"`` : ndarray, shape (nframes, natoms, 3), dtype float32
            Atom coordinates in nm.
        ``"time"`` : ndarray, shape (nframes,), dtype float32
            Simulation times (usually ps).
        ``"step"`` : ndarray, shape (nframes,), dtype int32
            Integration step numbers.
        ``"box"`` : ndarray, shape (nframes, 3, 3), dtype float32
            Unit-cell box vectors in nm.
        ``"natoms"`` : int
            Number of atoms per frame.

    Raises
    ------
    ValueError
        If the file contains no frames, isn't an XTC file, or if the
        number of atoms changes part-way through.
    IOError
        If the file is truncated or corrupt.

    Notes
    -----
    XTC is a lossy format.  Coordinates are stored as integers scaled by
    a precision factor (typically 1000), giving an effective resolution
    of ~0.001 nm.  The values returned here exactly match those produced
    by GROMACS and MDTraj.

    Examples
    --------
    >>> from xtclib import read_xtc
    >>> data = read_xtc("simulation.xtc")
    >>> data["coords"].shape
    (101, 50949, 3)
    >>> data["natoms"]
    50949
    >>> data["time"][:3]
    array([0., 1., 2.], dtype=float32)

    See Also
    --------
    XTCReader : Frame-by-frame iterator for memory-efficient access.
    write_xtc : Write coordinates to a new XTC file.
    """
    reader = XTCReader(filename)
    return reader.read_all()
