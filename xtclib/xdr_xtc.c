/*
 * XTC coordinate (de)compression – standalone C implementation.
 *
 * Based on the algorithm described in the GROMACS XTC format specification.
 * The XTC compression scheme works by:
 *   1. Converting float coords -> integers via precision multiplier
 *   2. Encoding each atom with a "large" encoding (full range)
 *   3. Runs of atoms whose inter-atom deltas are "small" get encoded
 *      with adaptive variable-length mixed-radix bit packing
 *
 * Reference: GROMACS libxdrf.cpp (LGPL-2.1+)
 */

#include "xdr_xtc.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>

/* ------------------------------------------------------------------ */
/* Magic integers table                                                */
/* ------------------------------------------------------------------ */

/** Index of the first usable entry in magicints[]. Entries before this
 *  are zero and serve as placeholders. */
#define FIRSTIDX 9

/** Largest scaled coordinate magnitude, and largest coordinate range, that
 *  can be stored.  This is nextafterf(INT_MAX, 0), the biggest 32-bit float
 *  that still fits in an int (maxAbsoluteInt in GROMACS libxdrf.cpp). */
#define MAX_ABSOLUTE_INT 2147483520

/**
 * Magic-integer table used for XTC variable-length encoding.
 *
 * Each entry defines the range of values that can be encoded at that
 * "level".  The encoder/decoder use an index into this table (smallidx)
 * to set the small-delta encoding range.  The values roughly follow a
 * geometric progression with ratio ~2^(1/3), i.e. each step increases
 * the representable range by about 26%.
 *
 * NMAGIC is derived as sizeof(magicints)/sizeof(int) and equals the
 * number of entries actually present in the compiled table.
 */
static const int magicints[] = {
    0, 0, 0, 0, 0, 0, 0, 0, 0,
    8, 10, 12, 16, 20, 25, 32, 40, 50, 64, 80,
    101, 128, 161, 203, 256, 322, 406, 512, 645, 812,
    1024, 1290, 1625, 2048, 2580, 3250, 4096, 5060, 6501, 8192,
    10321, 13003, 16384, 20642, 26007, 32768, 41285, 52015, 65536, 82570,
    104031, 131072, 165140, 208063, 262144, 330280, 416127, 524287, 660561, 832255,
    1048576, 1321122, 1664510, 2097152, 2642245, 3329021, 4194304, 5284491, 6658042,
    8388607, 10568983, 13316085, 16777216
};

/** Number of entries in the magicints[] table. */
#define NMAGIC ((int)(sizeof(magicints) / sizeof(magicints[0])))

/* ------------------------------------------------------------------ */
/* Bit I/O buffer                                                      */
/* ------------------------------------------------------------------ */

/**
 * Bit-level I/O buffer for reading or writing packed integers.
 *
 * Maintains a byte-index and a sub-byte bit accumulator so that
 * receivebits() / sendbits() can read/write arbitrary numbers of
 * bits across byte boundaries.
 *
 * For reading:  set `data` to the source buffer and leave `wdata` NULL.
 * For writing:  set `wdata` to a zeroed destination buffer and leave
 *               `data` NULL.
 *
 * Fields:
 *   data      – source byte array (read mode), or NULL.
 *   wdata     – destination byte array (write mode), or NULL.
 *   len       – total number of bytes in data/wdata.
 *   overrun   – set to 1 if a read or write went past `len`.  The access
 *               itself is skipped, so callers only need to check this
 *               flag before trusting the result.
 *   index     – current byte position within data/wdata.
 *   lastbits  – number of valid low-order bits in `lastbyte`.
 *   lastbyte  – sub-byte accumulator holding partial bits that have
 *               been consumed from (read) or not yet flushed to
 *               (write) the byte array.
 */
typedef struct {
    const unsigned char *data;   /* for reading  */
    unsigned char       *wdata;  /* for writing  */
    size_t len;                  /* total bytes  */
    size_t index;                /* byte index   */
    int    overrun;              /* 1 if we ran past len */
    int    lastbits;             /* # valid bits in lastbyte */
    unsigned int lastbyte;       /* accumulator  */
} BitBuf;

/**
 * Initialise a BitBuf for reading from a byte array.
 *
 * @param b     BitBuf to initialise.
 * @param data  Source byte array.
 * @param len   Length of @p data in bytes.
 */
static void bitbuf_init_read(BitBuf *b, const unsigned char *data, size_t len)
{
    b->data     = data;
    b->wdata    = NULL;
    b->len      = len;
    b->index    = 0;
    b->overrun  = 0;
    b->lastbits = 0;
    b->lastbyte = 0;
}

/**
 * Initialise a BitBuf for writing to a byte array.
 *
 * The destination buffer is zeroed on init.
 *
 * @param b     BitBuf to initialise.
 * @param data  Destination byte array (will be zeroed).
 * @param len   Capacity of @p data in bytes.
 */
static void bitbuf_init_write(BitBuf *b, unsigned char *data, size_t len)
{
    b->data     = NULL;
    b->wdata    = data;
    b->len      = len;
    b->index    = 0;
    b->overrun  = 0;
    b->lastbits = 0;
    b->lastbyte = 0;
    memset(data, 0, len);
}

/* ------------------------------------------------------------------ */
/* receivebits / sendbits – bit-level I/O                              */
/* ------------------------------------------------------------------ */

/**
 * Fetch the next byte, or return 0 and flag an overrun at the end.
 *
 * @param b  BitBuf in read mode.
 * @return   The next byte (0..255).
 */
static inline unsigned int next_byte(BitBuf *b)
{
    if (b->index >= b->len)
    {
        b->overrun = 1;
        return 0;
    }
    return b->data[b->index++];
}

/**
 * Store a byte at the current position, or flag an overrun at the end.
 *
 * @param b      BitBuf in write mode.
 * @param value  Byte to store (only the low 8 bits are used).
 * @return       1 if the byte was stored, 0 if the buffer was full.
 */
static inline int store_byte(BitBuf *b, unsigned int value)
{
    if (b->index >= b->len)
    {
        b->overrun = 1;
        return 0;
    }
    b->wdata[b->index] = (unsigned char)(value & 0xffu);
    return 1;
}

/**
 * Read an unsigned integer of @p num_of_bits bits from the buffer.
 *
 * Bits are consumed from the byte array in big-endian order: the first
 * bit read is the most-significant bit of the first unconsumed byte.
 * The function handles reads that straddle byte boundaries by using the
 * sub-byte accumulator in the BitBuf.
 *
 * Reading past the end is safe: missing bytes read as zero and
 * @c b->overrun is set.
 *
 * @param b            BitBuf positioned at the next bit to read.
 * @param num_of_bits  Number of bits to read (0..31).
 *
 * @return  The decoded unsigned value.  The upper (32 - num_of_bits)
 *          bits are guaranteed to be zero.
 */
static inline unsigned int receivebits(BitBuf *b, int num_of_bits)
{
    const unsigned int mask = (1u << num_of_bits) - 1u;
    unsigned int num      = 0;
    int          lastbits = b->lastbits;
    unsigned int lastbyte = b->lastbyte;

    while (num_of_bits >= 8)
    {
        lastbyte = (lastbyte << 8) | next_byte(b);
        num |= (lastbyte >> lastbits) << (num_of_bits - 8);
        num_of_bits -= 8;
    }
    if (num_of_bits > 0)
    {
        if (lastbits < num_of_bits)
        {
            lastbits += 8;
            lastbyte  = (lastbyte << 8) | next_byte(b);
        }
        lastbits -= num_of_bits;
        num |= (lastbyte >> lastbits) & ((1u << num_of_bits) - 1u);
    }
    b->lastbits = lastbits;
    b->lastbyte = lastbyte;
    return num & mask;
}

/**
 * Write the low @p num_of_bits bits of @p num into the buffer.
 *
 * Bits are written in big-endian order.  The function handles writes
 * that straddle byte boundaries via the sub-byte accumulator.  After
 * each call, any partially-filled trailing byte is kept in
 * @c b->lastbyte and flushed to @c b->wdata[b->index] so that the
 * buffer is always in a readable state.
 *
 * Writing past the end is safe: the byte is dropped and @c b->overrun
 * is set, so the caller must check that flag before using the output.
 *
 * @param b            BitBuf positioned at the next bit to write.
 * @param num_of_bits  Number of bits to write (0..31).
 * @param num          Value whose low @p num_of_bits bits are written.
 */
static inline void sendbits(BitBuf *b, int num_of_bits, unsigned int num)
{
    int          lastbits = b->lastbits;
    unsigned int lastbyte = b->lastbyte;

    while (num_of_bits >= 8)
    {
        lastbyte = (lastbyte << 8) | ((num >> (num_of_bits - 8)) & 0xffu);
        b->index += (size_t)store_byte(b, lastbyte >> lastbits);
        num_of_bits -= 8;
    }
    if (num_of_bits > 0)
    {
        lastbyte  = (lastbyte << num_of_bits) | (num & ((1u << num_of_bits) - 1u));
        lastbits += num_of_bits;
        if (lastbits >= 8)
        {
            lastbits -= 8;
            b->index += (size_t)store_byte(b, lastbyte >> lastbits);
        }
    }
    b->lastbits = lastbits;
    b->lastbyte = lastbyte;
    if (lastbits > 0)
    {
        store_byte(b, lastbyte << (8 - lastbits));
    }
}

/* ------------------------------------------------------------------ */
/* sizeofint / sizeofints                                              */
/* ------------------------------------------------------------------ */

/**
 * Return the number of bits needed to represent every value in [0, size].
 *
 * GROMACS does this with a signed counter that overflows for sizes of
 * 2^30 and up, which gives 32 bits and data that GROMACS itself cannot
 * read back.  The unsigned counter here gives 31 bits, which matches
 * xdrfile (used by MDTraj and MDAnalysis) and does round-trip.
 *
 * @param size  Size of the range, at most 2^31 - 1.
 * @return      Number of bits (0..31).
 */
static int sizeofint(unsigned int size)
{
    unsigned int num = 1;
    int num_of_bits  = 0;
    while (size >= num && num_of_bits < 31)
    {
        num_of_bits++;
        num <<= 1;
    }
    return num_of_bits;
}

/**
 * Compute the total number of bits needed to encode a set of integers
 * using mixed-radix (variable-base) packing.
 *
 * Given @p num_of_ints integers where integer i is in [0, sizes[i]),
 * the set can be packed into a single big number by treating each
 * integer as a digit in a mixed-radix system.  This function
 * calculates the number of bits required to hold that combined value.
 *
 * Internally, the product of sizes is computed in a multi-byte
 * (base-256) representation to avoid overflow.
 *
 * @param num_of_ints  Number of integers to pack (typically 3 for XTC).
 * @param sizes        Array of upper bounds, each element < 2^24 for
 *                     the packed path (checked by caller).
 *
 * @return  Total number of bits required.
 */
static int sizeofints(int num_of_ints, const unsigned int sizes[])
{
    int          i, num;
    int          bytes[32];
    unsigned int num_of_bytes, num_of_bits, bytecnt, tmp;

    num_of_bytes = 1;
    bytes[0]     = 1;
    num_of_bits  = 0;
    for (i = 0; i < num_of_ints; i++)
    {
        tmp = 0;
        for (bytecnt = 0; bytecnt < num_of_bytes; bytecnt++)
        {
            tmp            = (unsigned int)bytes[bytecnt] * sizes[i] + tmp;
            bytes[bytecnt] = (int)(tmp & 0xffu);
            tmp          >>= 8;
        }
        while (tmp != 0)
        {
            bytes[bytecnt++] = (int)(tmp & 0xffu);
            tmp >>= 8;
        }
        num_of_bytes = bytecnt;
    }
    num = 1;
    num_of_bytes--;
    while ((unsigned int)bytes[num_of_bytes] >= (unsigned int)num)
    {
        num_of_bits++;
        num *= 2;
    }
    return (int)(num_of_bits + num_of_bytes * 8);
}

/* ------------------------------------------------------------------ */
/* receiveints / sendints – mixed-radix packed integer I/O              */
/* ------------------------------------------------------------------ */

/**
 * Decode three small unsigned integers from a mixed-radix bit pack.
 *
 * This is the inverse of sendints().  It reads @p num_of_bits bits from
 * the buffer, interprets them as a multi-byte integer (least-significant
 * byte first), then successively divides by each element of @p sizes
 * (from last to first) to extract individual values.
 *
 * @param buf          BitBuf positioned at the packed data.
 * @param num_of_bits  Total number of bits to read (as returned by
 *                     sizeofints() for the same sizes[]).  At most 72,
 *                     because every size is at most 2^24.
 * @param sizes        Array of moduli, each in 1..2^24.  Integer i is in
 *                     [0, sizes[i]).
 * @param nums         (output) Decoded integer values.
 *
 * @return  XTC_OK, or XTC_ERR_CORRUPT if the packed number is too big to
 *          have been made from values that respect @p sizes.
 */
static int receiveints(BitBuf *buf, int num_of_bits,
                       const unsigned int sizes[3], unsigned int nums[3])
{
    unsigned int bytes[32];
    unsigned int num, quotient;
    int i, j, num_of_bytes;

    bytes[0] = bytes[1] = bytes[2] = bytes[3] = 0;
    num_of_bytes = 0;
    while (num_of_bits > 8)
    {
        bytes[num_of_bytes++] = receivebits(buf, 8);
        num_of_bits -= 8;
    }
    if (num_of_bits > 0)
    {
        bytes[num_of_bytes++] = receivebits(buf, num_of_bits);
    }
    for (i = 2; i > 0; i--)
    {
        num = 0;
        for (j = num_of_bytes - 1; j >= 0; j--)
        {
            num      = (num << 8) | bytes[j];
            quotient = num / sizes[i];
            bytes[j] = quotient;
            num     -= quotient * sizes[i];
        }
        nums[i] = num;
    }
    nums[0] = bytes[0] | (bytes[1] << 8) | (bytes[2] << 16) | (bytes[3] << 24);

    /* What is left after the divisions is the first value, so it has to fit
       in 32 bits and respect its own limit. */
    for (j = 4; j < num_of_bytes; j++)
    {
        if (bytes[j] != 0)
            return XTC_ERR_CORRUPT;
    }
    return nums[0] < sizes[0] ? XTC_OK : XTC_ERR_CORRUPT;
}

/**
 * Encode a set of small unsigned integers into a mixed-radix bit pack.
 *
 * Combines @p num_of_ints integers into one large number using
 * mixed-radix multiplication (nums[0] + nums[1]*sizes[0] + ...), then
 * writes the result as @p num_of_bits bits to the buffer.
 *
 * The values must satisfy 0 <= nums[i] < sizes[i] for each i.  The
 * maximum supported value of any single sizes[i] is 2^24 - 1
 * (0xFFFFFF) for the packed encoding path; larger ranges are handled
 * by the caller using per-coordinate sendbits() calls instead.
 *
 * @param buf          BitBuf positioned at the write location.
 * @param num_of_ints  Number of integers to encode (typically 3).
 * @param num_of_bits  Total bits to write (from sizeofints()).
 * @param sizes        Array of moduli (upper bounds for each value).
 * @param nums         Array of values to encode.
 */
static void sendints(BitBuf *buf, int num_of_ints, int num_of_bits,
                     const unsigned int sizes[], const unsigned int nums[])
{
    int          i, num_of_bytes, bytecnt;
    unsigned int bytes[32], tmp;

    tmp = nums[0];
    num_of_bytes = 0;
    do
    {
        bytes[num_of_bytes++] = tmp & 0xffu;
        tmp >>= 8;
    } while (tmp != 0);

    for (i = 1; i < num_of_ints; i++)
    {
        tmp = nums[i];
        for (bytecnt = 0; bytecnt < num_of_bytes; bytecnt++)
        {
            tmp            = bytes[bytecnt] * sizes[i] + tmp;
            bytes[bytecnt] = tmp & 0xffu;
            tmp          >>= 8;
        }
        while (tmp != 0)
        {
            bytes[num_of_bytes++] = tmp & 0xffu;
            tmp >>= 8;
        }
        /* num_of_bytes may have grown, but the variable is only updated
           in the inner loop above via bytecnt increment */
        if (num_of_bytes < bytecnt)
            num_of_bytes = bytecnt;
    }

    if (num_of_bits >= num_of_bytes * 8)
    {
        for (i = 0; i < num_of_bytes; i++)
            sendbits(buf, 8, bytes[i]);
        /* Zero-fill the rest a byte at a time: there can be over 32 bits
           left, which is more than one sendbits() call can take. */
        num_of_bits -= num_of_bytes * 8;
        while (num_of_bits >= 8)
        {
            sendbits(buf, 8, 0);
            num_of_bits -= 8;
        }
        sendbits(buf, num_of_bits, 0);
    }
    else
    {
        for (i = 0; i < num_of_bytes - 1; i++)
            sendbits(buf, 8, bytes[i]);
        sendbits(buf, num_of_bits - (num_of_bytes - 1) * 8, bytes[i]);
    }
}

/* ------------------------------------------------------------------ */
/* Small integer helpers                                               */
/* ------------------------------------------------------------------ */

/**
 * Square of x, wrapping modulo 2^32.
 *
 * Used for the distance² comparison in run detection.  GROMACS does this
 * in plain ints, which can overflow once deltas pass 26754 (that's 27 nm
 * at a precision of 1000, but only 0.03 nm at 1e6).  The comparison only
 * picks between two equally valid encodings, so we keep the same wrapped
 * result (which keeps our files byte-identical) but use unsigned maths so
 * that it's well defined.
 */
static unsigned int wrapped_square(int x) { return (unsigned int)x * (unsigned int)x; }

/** Absolute value of an int. */
static int iabs(int x) { return x < 0 ? -x : x; }
/** Minimum of two ints. */
static int imin(int a, int b) { return a < b ? a : b; }
/** Maximum of two ints. */
static int imax(int a, int b) { return a > b ? a : b; }

/* ------------------------------------------------------------------ */
/* Full-range encoding setup (shared by encoder and decoder)           */
/* ------------------------------------------------------------------ */

/**
 * Work out how full-range coordinates are packed for a bounding box.
 *
 * If every axis spans fewer than 2^24 values then all three are packed
 * into one mixed-radix number of @p bitsize bits.  Otherwise @p bitsize
 * is 0 and each axis is stored on its own using @p bitsizeint bits.
 *
 * @param minint      Minimum integer coordinates [x, y, z].
 * @param maxint      Maximum integer coordinates [x, y, z].
 * @param sizeint     (output) Number of distinct values along each axis.
 * @param bitsizeint  (output) Bits per axis, or 0 if packed together.
 * @param bitsize     (output) Total bits if packed together, or 0.
 *
 * @return  XTC_OK, or XTC_ERR_RANGE if the box is inverted or too wide
 *          for 32-bit integers.
 */
static int setup_full_range(const int minint[3], const int maxint[3],
                            unsigned int sizeint[3], int bitsizeint[3],
                            int *bitsize)
{
    int axis;

    for (axis = 0; axis < 3; axis++)
    {
        const int64_t range = (int64_t)maxint[axis] - (int64_t)minint[axis];
        if (range < 0 || range >= MAX_ABSOLUTE_INT)
            return XTC_ERR_RANGE;
        sizeint[axis]    = (unsigned int)range + 1u;
        bitsizeint[axis] = 0;
    }

    if ((sizeint[0] | sizeint[1] | sizeint[2]) <= 0xffffffu)
    {
        *bitsize = sizeofints(3, sizeint);
        return XTC_OK;
    }

    *bitsize = 0;
    for (axis = 0; axis < 3; axis++)
        bitsizeint[axis] = sizeofint(sizeint[axis]);
    return XTC_OK;
}

/* ------------------------------------------------------------------ */
/* xtc_3d_decompress                                                   */
/* ------------------------------------------------------------------ */

/**
 * Convert one integer coordinate back to floats.
 *
 * @param coord          Integer coordinate [x, y, z].
 * @param inv_precision  1 / precision.
 * @param out            (output) Three floats, in nm.
 */
static void store_coord(const int coord[3], float inv_precision, float *out)
{
    out[0] = (float)coord[0] * inv_precision;
    out[1] = (float)coord[1] * inv_precision;
    out[2] = (float)coord[2] * inv_precision;
}

/**
 * Decode one atom stored with the full-range encoding.
 *
 * @param b           BitBuf positioned at the atom.
 * @param minint      Minimum integer coordinates [x, y, z].
 * @param sizeint     Values per axis, from setup_full_range().
 * @param bitsizeint  Bits per axis, from setup_full_range().
 * @param bitsize     Packed bits, from setup_full_range().
 * @param coord       (output) Decoded integer coordinate.
 *
 * @return  XTC_OK, or XTC_ERR_CORRUPT if the atom is outside the box.
 */
static int receive_full_range(BitBuf *b, const int minint[3],
                              const unsigned int sizeint[3],
                              const int bitsizeint[3], int bitsize,
                              int coord[3])
{
    unsigned int offset[3];
    int axis;

    if (bitsize != 0)
    {
        if (receiveints(b, bitsize, sizeint, offset) != XTC_OK)
            return XTC_ERR_CORRUPT;
    }
    else
    {
        for (axis = 0; axis < 3; axis++)
        {
            offset[axis] = receivebits(b, bitsizeint[axis]);
            if (offset[axis] >= sizeint[axis])
                return XTC_ERR_CORRUPT;
        }
    }

    /* offset < sizeint, so this can't go past maxint */
    for (axis = 0; axis < 3; axis++)
        coord[axis] = (int)((int64_t)minint[axis] + (int64_t)offset[axis]);
    return XTC_OK;
}

/**
 * Decode a run of atoms stored as small deltas from the previous atom.
 *
 * The caller must make sure @p out has room for atoms_in_run + 1 atoms
 * and that @p smallidx is a usable index into magicints[].
 *
 * @param b              BitBuf positioned at the first delta.
 * @param atoms_in_run   Number of delta-encoded atoms (at least 1).
 * @param smallidx       Index into magicints[]; also the bits per atom.
 * @param minint         Minimum integer coordinates [x, y, z].
 * @param maxint         Maximum integer coordinates [x, y, z].
 * @param first_coord    The full-range atom that comes before the run.
 * @param inv_precision  1 / precision.
 * @param out            (output) Coordinates in nm for the full-range atom
 *                       and the whole run, in their original order.
 *
 * @return  XTC_OK, or XTC_ERR_CORRUPT if any atom is outside the box.
 */
static int receive_run(BitBuf *b, int atoms_in_run, int smallidx,
                       const int minint[3], const int maxint[3],
                       const int first_coord[3], float inv_precision,
                       float *out)
{
    const unsigned int smallsize    = (unsigned int)magicints[smallidx];
    const unsigned int sizesmall[3] = { smallsize, smallsize, smallsize };
    const int          smallnum     = magicints[smallidx] / 2;
    unsigned int       delta[3];
    int                coord[3];
    int                k, axis;

    memcpy(coord, first_coord, sizeof(coord));
    for (k = 0; k < atoms_in_run; k++)
    {
        if (receiveints(b, smallidx, sizesmall, delta) != XTC_OK)
            return XTC_ERR_CORRUPT;

        for (axis = 0; axis < 3; axis++)
        {
            const int64_t value = (int64_t)coord[axis] + (int64_t)delta[axis] - smallnum;
            if (value < minint[axis] || value > maxint[axis])
                return XTC_ERR_CORRUPT;
            coord[axis] = (int)value;
        }

        if (k == 0)
        {
            /* Water optimization: the encoder swapped the first two atoms,
               so the full-range atom is really the second one. */
            store_coord(coord, inv_precision, out);
            store_coord(first_coord, inv_precision, out + 3);
        }
        else
        {
            store_coord(coord, inv_precision, out + 3 * (k + 1));
        }
    }
    return XTC_OK;
}

int xtc_3d_decompress(const unsigned char *buf, size_t buf_len,
                       int natoms, float precision,
                       const int minint[3], const int maxint[3],
                       int smallidx,
                       float *out_coords)
{
    BitBuf       bb;
    unsigned int sizeint[3];
    int          bitsizeint[3];
    int          bitsize;
    int          is_smaller;
    int          i   = 0;
    int          run = 0;  /* carries over between groups when flag == 0 */
    int          coord[3];
    float        inv_precision;

    if (natoms <= 0 || !(precision > 0.0f) || !isfinite(precision))
        return XTC_ERR_ARGUMENT;

    inv_precision = 1.0f / precision;
    if (!isfinite(inv_precision))
        return XTC_ERR_ARGUMENT;

    /* GROMACS can write NMAGIC here (one past the table) if all the atoms
       are very far apart.  That's fine provided no run ever uses it. */
    if (smallidx < FIRSTIDX || smallidx > NMAGIC)
        return XTC_ERR_CORRUPT;
    if (setup_full_range(minint, maxint, sizeint, bitsizeint, &bitsize) != XTC_OK)
        return XTC_ERR_CORRUPT;

    bitbuf_init_read(&bb, buf, buf_len);

    while (i < natoms)
    {
        float *out = out_coords + (size_t)i * 3;

        if (receive_full_range(&bb, minint, sizeint, bitsizeint, bitsize, coord) != XTC_OK)
            return XTC_ERR_CORRUPT;
        i++;

        is_smaller = 0;
        if (receivebits(&bb, 1) == 1)
        {
            run        = (int)receivebits(&bb, 5);
            is_smaller = run % 3;
            run       -= is_smaller;
            is_smaller--;
        }

        if (run == 0)
        {
            store_coord(coord, inv_precision, out);
        }
        else
        {
            const int atoms_in_run = run / 3;
            if (atoms_in_run > natoms - i || smallidx >= NMAGIC)
                return XTC_ERR_CORRUPT;
            if (receive_run(&bb, atoms_in_run, smallidx, minint, maxint,
                            coord, inv_precision, out) != XTC_OK)
                return XTC_ERR_CORRUPT;
            i += atoms_in_run;
        }

        if (bb.overrun)
            return XTC_ERR_CORRUPT;

        smallidx += is_smaller;
        if (smallidx < FIRSTIDX || smallidx > NMAGIC)
            return XTC_ERR_CORRUPT;
    }

    return XTC_OK;
}

/* ------------------------------------------------------------------ */
/* xtc_3d_compress                                                     */
/* ------------------------------------------------------------------ */

/**
 * Scale one coordinate and round it to the nearest integer.
 *
 * The product must be rounded to a float before the 0.5 is added.  If
 * it's all one float expression then compilers can fuse it into a single
 * multiply-add (clang does on Apple Silicon), which rounds differently
 * from GROMACS for large values.  The double 0.5 matches libxdrf.cpp.
 *
 * @param value      Coordinate in nm.
 * @param precision  Precision factor.
 * @param result     (output) Nearest integer to value * precision.
 *
 * @return  XTC_OK, or XTC_ERR_RANGE if the result doesn't fit in an int
 *          (this includes NaN and infinity).
 */
static int scale_to_int(float value, float precision, int *result)
{
    const float scaled  = value * precision;
    const float rounded = (float)(value >= 0.0f ? scaled + 0.5 : scaled - 0.5);

    /* Written so that NaN fails too, because comparing with NaN is false */
    if (!(fabsf(rounded) <= (float)MAX_ABSOLUTE_INT))
        return XTC_ERR_RANGE;
    *result = (int)rounded;
    return XTC_OK;
}

/**
 * Convert every coordinate to an integer and find the bounding box.
 *
 * @param coords     Input coordinates in nm (natoms * 3 floats).
 * @param natoms     Number of atoms.
 * @param precision  Precision factor.
 * @param ip         (output) Integer coordinates (natoms * 3 ints).
 * @param minint     (output) Minimum integer coordinates [x, y, z].
 * @param maxint     (output) Maximum integer coordinates [x, y, z].
 *
 * @return  XTC_OK, or XTC_ERR_RANGE if a coordinate can't be stored.
 */
static int quantise_coords(const float *coords, int natoms, float precision,
                           int *ip, int minint[3], int maxint[3])
{
    int i, axis;

    minint[0] = minint[1] = minint[2] = INT_MAX;
    maxint[0] = maxint[1] = maxint[2] = INT_MIN;

    for (i = 0; i < natoms; i++)
    {
        for (axis = 0; axis < 3; axis++)
        {
            int value;
            if (scale_to_int(*coords++, precision, &value) != XTC_OK)
                return XTC_ERR_RANGE;
            if (value < minint[axis]) minint[axis] = value;
            if (value > maxint[axis]) maxint[axis] = value;
            *ip++ = value;
        }
    }
    return XTC_OK;
}

/**
 * Smallest Manhattan distance between consecutive atoms.
 *
 * Like wrapped_square(), the sum wraps for enormous distances so that we
 * make the same choices as GROMACS without any undefined behaviour.
 *
 * @param ip      Integer coordinates (natoms * 3 ints), with a range that
 *                has already been checked by setup_full_range().
 * @param natoms  Number of atoms.
 *
 * @return  The smallest distance, or INT_MAX if there's only one atom.
 */
static int min_consecutive_distance(const int *ip, int natoms)
{
    int mindiff = INT_MAX;
    int i;

    for (i = 1; i < natoms; i++)
    {
        const int *previous = ip + ((size_t)i - 1) * 3;
        const int *current  = ip + (size_t)i * 3;
        const int  diff     = (int)((unsigned int)iabs(previous[0] - current[0])
                                    + (unsigned int)iabs(previous[1] - current[1])
                                    + (unsigned int)iabs(previous[2] - current[2]));
        mindiff = imin(mindiff, diff);
    }
    return mindiff;
}

int xtc_3d_compress(const float *coords, int natoms, float precision,
                     unsigned char *out_buf, size_t out_buf_cap, size_t *out_len,
                     int out_minint[3], int out_maxint[3], int *out_smallidx)
{
    int   *ip;
    int    i, k;
    int    minint[3], maxint[3];
    int    mindiff;
    unsigned int sizeint[3], sizesmall[3];
    int    bitsizeint[3], bitsize;
    int    smallidx, maxidx, minidx;
    int    smaller, smallnum, larger;
    int    is_small, is_smaller, run, prevrun;
    int   *thiscoord, prevcoord[3];
    unsigned int tmpcoord[30];
    int    status;
    BitBuf bb;

    if (natoms <= 0 || !(precision > 0.0f) || !isfinite(precision))
        return XTC_ERR_ARGUMENT;

    ip = (int *)malloc((size_t)natoms * 3 * sizeof(int));
    if (!ip)
        return XTC_ERR_MEMORY;

    status = quantise_coords(coords, natoms, precision, ip, minint, maxint);
    if (status == XTC_OK)
        status = setup_full_range(minint, maxint, sizeint, bitsizeint, &bitsize);
    if (status != XTC_OK)
    {
        free(ip);
        return status;
    }

    out_minint[0] = minint[0]; out_minint[1] = minint[1]; out_minint[2] = minint[2];
    out_maxint[0] = maxint[0]; out_maxint[1] = maxint[1]; out_maxint[2] = maxint[2];

    mindiff  = min_consecutive_distance(ip, natoms);
    smallidx = FIRSTIDX;
    while (smallidx < NMAGIC - 1 && magicints[smallidx] < mindiff)
        smallidx++;

    *out_smallidx = smallidx;

    bitbuf_init_write(&bb, out_buf, out_buf_cap);

    maxidx   = imin(NMAGIC - 1, smallidx + 8);
    minidx   = maxidx - 8;
    smaller  = magicints[imax(FIRSTIDX, smallidx - 1)] / 2;
    smallnum = magicints[smallidx] / 2;
    sizesmall[0] = sizesmall[1] = sizesmall[2] = (unsigned int)magicints[smallidx];
    larger   = magicints[maxidx] / 2;

    prevcoord[0] = prevcoord[1] = prevcoord[2] = 0;
    prevrun = -1;
    i       = 0;

    while (i < natoms)
    {
        is_small  = 0;
        thiscoord = ip + (size_t)i * 3;

        if (smallidx < maxidx && i >= 1
            && iabs(thiscoord[0] - prevcoord[0]) < larger
            && iabs(thiscoord[1] - prevcoord[1]) < larger
            && iabs(thiscoord[2] - prevcoord[2]) < larger)
        {
            is_smaller = 1;
        }
        else if (smallidx > minidx)
        {
            is_smaller = -1;
        }
        else
        {
            is_smaller = 0;
        }

        if (i + 1 < natoms)
        {
            if (iabs(thiscoord[0] - thiscoord[3]) < smallnum
                && iabs(thiscoord[1] - thiscoord[4]) < smallnum
                && iabs(thiscoord[2] - thiscoord[5]) < smallnum)
            {
                /* Water optimization: swap */
                int tmp;
                tmp = thiscoord[0]; thiscoord[0] = thiscoord[3]; thiscoord[3] = tmp;
                tmp = thiscoord[1]; thiscoord[1] = thiscoord[4]; thiscoord[4] = tmp;
                tmp = thiscoord[2]; thiscoord[2] = thiscoord[5]; thiscoord[5] = tmp;
                is_small = 1;
            }
        }

        tmpcoord[0] = (unsigned int)(thiscoord[0] - minint[0]);
        tmpcoord[1] = (unsigned int)(thiscoord[1] - minint[1]);
        tmpcoord[2] = (unsigned int)(thiscoord[2] - minint[2]);

        if (bitsize == 0)
        {
            sendbits(&bb, bitsizeint[0], tmpcoord[0]);
            sendbits(&bb, bitsizeint[1], tmpcoord[1]);
            sendbits(&bb, bitsizeint[2], tmpcoord[2]);
        }
        else
        {
            sendints(&bb, 3, bitsize, sizeint, tmpcoord);
        }

        prevcoord[0] = thiscoord[0];
        prevcoord[1] = thiscoord[1];
        prevcoord[2] = thiscoord[2];
        thiscoord   += 3;
        i++;

        run = 0;
        if (is_small == 0 && is_smaller == -1)
            is_smaller = 0;

        while (is_small && run < 8 * 3)
        {
            if (is_smaller == -1
                && (int)(wrapped_square(thiscoord[0] - prevcoord[0])
                         + wrapped_square(thiscoord[1] - prevcoord[1])
                         + wrapped_square(thiscoord[2] - prevcoord[2]))
                    >= (int)wrapped_square(smaller))
            {
                is_smaller = 0;
            }

            tmpcoord[run++] = (unsigned int)(thiscoord[0] - prevcoord[0] + smallnum);
            tmpcoord[run++] = (unsigned int)(thiscoord[1] - prevcoord[1] + smallnum);
            tmpcoord[run++] = (unsigned int)(thiscoord[2] - prevcoord[2] + smallnum);

            prevcoord[0] = thiscoord[0];
            prevcoord[1] = thiscoord[1];
            prevcoord[2] = thiscoord[2];

            i++;
            thiscoord += 3;
            is_small   = 0;
            if (i < natoms
                && iabs(thiscoord[0] - prevcoord[0]) < smallnum
                && iabs(thiscoord[1] - prevcoord[1]) < smallnum
                && iabs(thiscoord[2] - prevcoord[2]) < smallnum)
            {
                is_small = 1;
            }
        }

        if (run != prevrun || is_smaller != 0)
        {
            prevrun = run;
            sendbits(&bb, 1, 1);
            sendbits(&bb, 5, (unsigned int)(run + is_smaller + 1));
        }
        else
        {
            sendbits(&bb, 1, 0);
        }

        for (k = 0; k < run; k += 3)
        {
            sendints(&bb, 3, smallidx, sizesmall, &tmpcoord[k]);
        }

        if (is_smaller != 0)
        {
            smallidx += is_smaller;
            if (is_smaller < 0)
            {
                smallnum = smaller;
                smaller  = magicints[imax(FIRSTIDX, smallidx - 1)] / 2;
            }
            else
            {
                smaller  = smallnum;
                smallnum = magicints[imin(smallidx, NMAGIC - 1)] / 2;
            }
            sizesmall[0] = sizesmall[1] = sizesmall[2] =
                (unsigned int)magicints[imin(smallidx, NMAGIC - 1)];
        }
    }

    if (bb.lastbits != 0)
        bb.index++;

    free(ip);
    if (bb.overrun)
        return XTC_ERR_OVERFLOW;

    *out_len = bb.index;
    return XTC_OK;
}
