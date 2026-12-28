"""
Tests that xtclib follows the XTC spec exactly, and that bad input gives a
clear error instead of a crash or the wrong numbers.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from xtclib import XTCReader, read_xtc, write_xtc
from xtclib._xtc_core import compress_coords, decompress_coords

EXAMPLE_DIR = Path(__file__).parent.parent / "example"
SEED = 20261227

# Byte offsets of the fields in a compressed frame
NATOMS_OFFSET = 4
SECOND_NATOMS_OFFSET = 52
PRECISION_OFFSET = 56
MININT_OFFSET = 60
MAXINT_OFFSET = 72
SMALLIDX_OFFSET = 84
COMPRESSED_SIZE_OFFSET = 88


@pytest.fixture
def xtc_path(tmp_path: Path) -> Path:
    """Path for a temporary XTC file."""
    return tmp_path / "test.xtc"


def _random_coords(nframes: int, natoms: int, width_nm: float = 5.0) -> np.ndarray:
    """Make uniform random coordinates (in nm), centred on the origin."""
    rng = np.random.default_rng(SEED)
    return rng.uniform(-width_nm / 2, width_nm / 2, (nframes, natoms, 3)).astype(np.float32)


def _expected_after_rounding(coords: np.ndarray, precision: float) -> np.ndarray:
    """Do the same rounding as GROMACS libxdrf.cpp, but using only NumPy."""
    scaled = (coords * np.float32(precision)).astype(np.float64)
    rounded = (scaled + np.where(coords >= 0, 0.5, -0.5)).astype(np.float32)
    inverse_precision = np.float32(1.0) / np.float32(precision)
    return np.trunc(rounded).astype(np.int32).astype(np.float32) * inverse_precision


def _build_small_frame(coords: np.ndarray, step: int, time: float) -> bytes:
    """Build an uncompressed (<= 9 atom) frame by hand, following libxdrf.cpp."""
    natoms = len(coords)
    header = struct.pack(">3if", 1995, natoms, step, time)
    box = struct.pack(">9f", *[0.0] * 9)
    return header + box + struct.pack(">i", natoms) + coords.astype(">f4").tobytes()


# ── small frames ─────────────────────────────────────────────────────


class TestSmallFrames:
    """Frames with 9 or fewer atoms aren't compressed, but do repeat natoms."""

    @pytest.mark.parametrize("natoms", [1, 5, 9])
    def test_matches_spec_in_both_directions(self, xtc_path: Path, natoms: int) -> None:
        coords = _random_coords(3, natoms)
        expected = b"".join(_build_small_frame(coords[i], i, float(i)) for i in range(3))

        write_xtc(xtc_path, coords)
        assert xtc_path.read_bytes() == expected
        np.testing.assert_array_equal(read_xtc(xtc_path)["coords"], coords)

    @pytest.mark.parametrize("natoms", [1, 5, 9, 10])
    def test_matches_mdtraj(self, tmp_path: Path, natoms: int) -> None:
        formats = pytest.importorskip("mdtraj.formats")
        coords = _random_coords(3, natoms)
        with formats.XTCTrajectoryFile(str(tmp_path / "mdtraj.xtc"), "w") as f:
            f.write(
                coords,
                time=np.arange(3, dtype=np.float32),
                step=np.arange(3),
                box=np.zeros((3, 3, 3), dtype=np.float32),
            )
        write_xtc(tmp_path / "xtclib.xtc", coords)
        mdtraj_bytes = (tmp_path / "mdtraj.xtc").read_bytes()
        assert (tmp_path / "xtclib.xtc").read_bytes() == mdtraj_bytes

    def test_file_from_old_xtclib_gives_helpful_error(self, xtc_path: Path) -> None:
        frame = _build_small_frame(_random_coords(1, 5)[0], 0, 0.0)
        # xtclib <= 0.1.3 left out the second atom count
        xtc_path.write_bytes(frame[:SECOND_NATOMS_OFFSET] + frame[SECOND_NATOMS_OFFSET + 4 :])
        with pytest.raises(ValueError, match="0.1.3 or earlier"):
            read_xtc(xtc_path)


# ── accuracy ─────────────────────────────────────────────────────────


class TestAccuracy:
    @pytest.mark.parametrize("name", ["synuclein_STARLING.xtc", "lysozyme_md.xtc"])
    def test_example_round_trip_is_byte_identical(self, xtc_path: Path, name: str) -> None:
        data = read_xtc(EXAMPLE_DIR / name)
        write_xtc(xtc_path, data["coords"], data["time"], data["step"], data["box"])
        assert xtc_path.read_bytes() == (EXAMPLE_DIR / name).read_bytes()

    @pytest.mark.parametrize(
        ("width_nm", "precision"),
        [(10, 1e3), (100, 1e5), (100, 1e6), (120, 1e7), (1.2e6, 1e3)],
    )
    def test_rounding_matches_gromacs(
        self, xtc_path: Path, width_nm: float, precision: float
    ) -> None:
        # The bigger values catch fused multiply-adds, which round differently.
        # The last two cases need 31 bits per coordinate.
        coords = _random_coords(5, 2000, width_nm)
        write_xtc(xtc_path, coords, precision=precision)
        expected = _expected_after_rounding(coords, precision)
        np.testing.assert_array_equal(read_xtc(xtc_path)["coords"], expected)

    def test_reads_very_wide_mdtraj_file(self, xtc_path: Path) -> None:
        # This is a valid file, but reading it used to crash Python
        formats = pytest.importorskip("mdtraj.formats")
        coords = _random_coords(5, 50, 1.2e6)
        with formats.XTCTrajectoryFile(str(xtc_path), "w") as f:
            f.write(coords)
        expected = _expected_after_rounding(coords, 1000.0)
        np.testing.assert_array_equal(read_xtc(xtc_path)["coords"], expected)

    def test_worst_case_compressed_size(self) -> None:
        # Every coordinate needs 31 bits, so this used to overflow the buffer
        coords = _random_coords(1, 20000, 1.2e6)[0]
        compressed, minint, maxint, smallidx = compress_coords(coords, 1000.0)
        decoded = decompress_coords(compressed, len(coords), *minint, *maxint, smallidx, 1000.0)
        np.testing.assert_array_equal(decoded, _expected_after_rounding(coords, 1000.0))


# ── bad arguments to write_xtc ───────────────────────────────────────


class TestWriteValidation:
    @pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf, 3e6])
    def test_rejects_coords_that_cannot_be_stored(self, xtc_path: Path, bad_value: float) -> None:
        coords = _random_coords(3, 20)
        coords[1, 3, 2] = bad_value
        with pytest.raises(ValueError, match="starting with frame 1"):
            write_xtc(xtc_path, coords)

    def test_rejects_range_that_is_too_wide(self, xtc_path: Path) -> None:
        # Each value fits in 32 bits on its own, but the range doesn't
        coords = _random_coords(1, 20)
        coords[0, 0, 0], coords[0, 1, 0] = -1.5e6, 1.5e6
        with pytest.raises(ValueError, match="too large"):
            write_xtc(xtc_path, coords)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"time": [0.0]}, "time must have shape"),
            ({"time": np.arange(10)}, "time must have shape"),
            ({"step": [0, 1]}, "step must have shape"),
            ({"step": [0, 1, 2**31]}, "step must be between"),
            ({"step": [0.0, 1.5, 2.0]}, "whole numbers"),
            ({"step": [0.0, np.nan, 2.0]}, "step must be between"),
            ({"box": [[5.0, 5.0, 5.0]]}, "box must have shape"),
            ({"box": np.zeros((1, 3, 3))}, "box must have shape"),
            ({"precision": 0.0}, "precision"),
            ({"precision": -1000.0}, "precision"),
            ({"precision": np.nan}, "precision"),
            ({"precision": np.inf}, "precision"),
            ({"precision": 1e39}, "precision"),
        ],
    )
    def test_bad_argument_leaves_existing_file_alone(
        self, xtc_path: Path, kwargs: dict[str, Any], message: str
    ) -> None:
        xtc_path.write_bytes(b"existing data")
        with pytest.raises(ValueError, match=message):
            write_xtc(xtc_path, _random_coords(3, 20), **kwargs)
        assert xtc_path.read_bytes() == b"existing data"

    @pytest.mark.parametrize("shape", [(0, 20, 3), (3, 0, 3), (20, 3), (3, 20, 2)])
    def test_rejects_bad_coords_shape(self, xtc_path: Path, shape: tuple[int, ...]) -> None:
        with pytest.raises(ValueError, match="coords must have"):
            write_xtc(xtc_path, np.zeros(shape, dtype=np.float32))
        assert not xtc_path.exists()

    def test_low_level_compress_checks_array_layout(self) -> None:
        coords = _random_coords(1, 20)[0]
        with pytest.raises(ValueError, match="contiguous"):
            compress_coords(np.asfortranarray(coords))
        with pytest.raises(ValueError, match="shape"):
            compress_coords(coords[:, :2].copy())


# ── truncated and corrupt files ──────────────────────────────────────


class TestCorruptFiles:
    @pytest.mark.parametrize("natoms", [5, 20])
    def test_truncation_at_every_byte(self, xtc_path: Path, natoms: int) -> None:
        write_xtc(xtc_path, _random_coords(1, natoms))
        contents = xtc_path.read_bytes()
        for length in range(1, len(contents)):
            xtc_path.write_bytes(contents[:length])
            with pytest.raises(IOError, match="Truncated"):
                read_xtc(xtc_path)

    @pytest.mark.parametrize(
        ("offset", "value"),
        [
            (0, struct.pack(">i", 1234)),
            (0, struct.pack(">i", 2023)),
            (NATOMS_OFFSET, struct.pack(">i", -5)),
            (NATOMS_OFFSET, struct.pack(">i", 0)),
            (NATOMS_OFFSET, struct.pack(">i", 2**31 - 1)),
            (SECOND_NATOMS_OFFSET, struct.pack(">i", 21)),
            (PRECISION_OFFSET, struct.pack(">f", 0.0)),
            (PRECISION_OFFSET, struct.pack(">f", np.nan)),
            (MAXINT_OFFSET, struct.pack(">i", -(2**31))),
            (MININT_OFFSET, struct.pack(">i", -(2**31))),
            (SMALLIDX_OFFSET, struct.pack(">i", -500000)),
            (SMALLIDX_OFFSET, struct.pack(">i", 500000)),
            (COMPRESSED_SIZE_OFFSET, struct.pack(">i", -1)),
            (COMPRESSED_SIZE_OFFSET, struct.pack(">i", 0)),
            (COMPRESSED_SIZE_OFFSET, struct.pack(">i", 2**31 - 1)),
        ],
    )
    def test_bad_header_field(self, xtc_path: Path, offset: int, value: bytes) -> None:
        write_xtc(xtc_path, _random_coords(1, 20))
        contents = bytearray(xtc_path.read_bytes())
        contents[offset : offset + len(value)] = value
        xtc_path.write_bytes(contents)
        with pytest.raises((ValueError, IOError)):
            read_xtc(xtc_path)

    def test_huge_atom_count_fails_before_allocating(self) -> None:
        with pytest.raises(RuntimeError, match="can't hold"):
            decompress_coords(b"\x00" * 64, 2**31 - 1, 0, 0, 0, 9, 9, 9, 12, 1000.0)

    def test_random_corruption_never_escapes(self, xtc_path: Path) -> None:
        # Some corruption can't be detected (there's no checksum), but it has
        # to either raise a documented error or give the right shape back
        rng = np.random.default_rng(SEED)
        chain = np.cumsum(rng.normal(0, 0.1, (1, 60, 3)), axis=1)
        write_xtc(xtc_path, chain)
        original = np.frombuffer(xtc_path.read_bytes(), dtype=np.uint8)
        nraised = 0
        for _ in range(2000):
            contents = original.copy()
            positions = rng.integers(PRECISION_OFFSET, len(contents), size=3)
            contents[positions] = rng.integers(0, 256, size=3)
            xtc_path.write_bytes(contents.tobytes())
            try:
                assert read_xtc(xtc_path)["coords"].shape == (1, 60, 3)
            except (ValueError, IOError):
                nraised += 1
        assert nraised > 0


# ── reader behaviour ─────────────────────────────────────────────────


class TestReader:
    def test_simultaneous_iterators_are_independent(self, xtc_path: Path) -> None:
        write_xtc(xtc_path, _random_coords(3, 20))
        reader = XTCReader(xtc_path)
        assert [(a.step, b.step) for a, b in zip(reader, reader)] == [(0, 0), (1, 1), (2, 2)]

    def test_read_all_after_partial_iteration(self, xtc_path: Path) -> None:
        write_xtc(xtc_path, _random_coords(3, 20))
        with XTCReader(xtc_path) as reader:
            next(iter(reader))
            assert reader.read_all()["step"].tolist() == [0, 1, 2]

    @pytest.mark.parametrize("second_natoms", [1, 12])
    def test_changing_atom_count(self, xtc_path: Path, second_natoms: int) -> None:
        # A one-atom frame used to be silently broadcast to every atom
        write_xtc(xtc_path, _random_coords(1, 20))
        first = xtc_path.read_bytes()
        write_xtc(xtc_path, _random_coords(1, second_natoms))
        xtc_path.write_bytes(first + xtc_path.read_bytes())

        assert [frame.natoms for frame in XTCReader(xtc_path)] == [20, second_natoms]
        with pytest.raises(ValueError, match="different numbers of atoms"):
            read_xtc(xtc_path)
