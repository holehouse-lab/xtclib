"""
Constants from the XTC file format, shared by the reader and the writer.
"""

# Magic number that starts every frame (GROMACS xdrf.h, XTC_MAGIC)
XTC_MAGIC = 1995

# Magic number for frames with 64-bit sizes, which GROMACS 2023 and later use
# for systems that are too big for the classic format (xdrf.h, XTC_NEW_MAGIC).
# We don't support these, but we do want to give a useful error message.
XTC_MAGIC_64BIT = 2023

# Most atoms allowed in a classic frame (xdrf.h, XTC_1995_MAX_NATOMS)
MAX_ATOMS = 298261617

# Frames with this many atoms or fewer are stored as plain floats instead of
# being compressed (libxdrf.cpp, xdr3dfcoord)
MAX_UNCOMPRESSED_ATOMS = 9

# Largest size of a scaled coordinate (coordinate * precision), and of the
# range they span, that fits in the format. This is the biggest 32-bit float
# that's still a valid 32-bit int (libxdrf.cpp, maxAbsoluteInt)
MAX_SCALED_COORDINATE = 2147483520
