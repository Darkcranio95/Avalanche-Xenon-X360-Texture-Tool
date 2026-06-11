#!/usr/bin/env python3
"""
xenon2pc.py - Xbox 360 (Xenon) texture pack decoder.

Reads {name}.thb + {name}.tbb + {name}_N.tstream and writes PC DDS + PNG.
Handles DXT1, DXT5, CTX1 (green+alpha) and uncompressed ARGB8 textures.

Also decodes "ctrlbtns-like" .tbb files: standalone icon sheets (no .thb)
holding N x 64x64 ARGB icons in a 4-quadrant swizzle.

Scans the input dir for every .thb/.tbb pair and decodes them all in one run.

Usage:
    python3 xenon2pc.py [search_dir] [out_base_dir] [--compressed]
      search_dir    where the .thb/.tbb/.tstream files are (default: script dir)
      out_base_dir  output root, one subfolder per char (default: ./xenon2pc_out/)
      --compressed  write raw DXT1 blocks instead of decoded RGBA (smaller,
                    but re-encoding later double-quantises)

Decode pipeline:
    tbb/tstream slice -> swap16 -> unswizzle (Xenos tile order -> linear) -> DDS/PNG
    ARGB8 (0x86) skips swap16 and uses a pixel-level version of the same tiler.

Block formats:
    DXT1 0x52  8 bytes/block
    DXT5 0x54  16 bytes/block (alpha block + DXT1 colour block, 4-colour)
    CTX1 0x7C  8 bytes/block, endpoints are (alpha, green) pairs -> R=0,B=0
    ARGB8 0x86 uncompressed, big-endian (A,R,G,B), no swap16

The tiling is Microsoft's XGAddress2DTiledOffset (see _xg_address_2d_tiled_offset).
Width is aligned up to 32 blocks, which gives the 8192-byte minimum tile for
small textures automatically.
"""

import os
import sys
import struct
from dataclasses import dataclass
from typing import Optional
from PIL import Image


PAGE_SIZE = 4096   # Xenos page size

# When True, decode paths write PNG only and skip the DDS (and its mip build).
# Set per run by decode_all / process_ctrlbtns.
PNG_ONLY = False


# ---- character discovery ----

def _thb_maps_tbb(thb_path: str, tbb_path: str,
                  search_dir: str, stem: str) -> bool:
    """
    True if {stem}.thb really describes {stem}.tbb as a character pack
    (so it goes to decode_all, not the ctrlbtns path).

    A real pack and a ctrlbtns sheet can both have a .oct and a tbb size
    that's a multiple of 16384, so size alone isn't enough. Checks:
      - >= 2 entries
      - every tbb_offset is inside the .tbb
      - >= 80% of entries use a known format
      - looks like a real pack: >= 32 entries, or matching tstreams exist
    ctrlbtns (18 ARGB icons, no tstreams) fails the last test.
    """
    KNOWN = {0x52, 0x54, 0x7C, 0x86}
    try:
        entries  = parse_thb(thb_path)
        tbb_size = os.path.getsize(tbb_path)
    except Exception:
        return False
    if len(entries) < 2:
        return False
    if any(e.tbb_offset > tbb_size for e in entries):
        return False
    n_known = sum(1 for e in entries if e.fmt_code in KNOWN)
    if n_known < len(entries) * 0.8:
        return False
    has_ts = any(e.has_tstream for e in entries) or any(
        os.path.exists(os.path.join(search_dir, f"{stem}_{e.index}.tstream"))
        for e in entries)
    return len(entries) >= 32 or has_ts


def discover_pairs(search_dir: str) -> list[tuple[str, str, str]]:
    """
    Find all {name}.thb that have a matching {name}.tbb.

    Skips stems that discover_ctrlbtns_like will handle (have a .oct AND a tbb
    size that's a multiple of 16384). A .oct alone isn't enough to skip.
    Returns (name, thb_path, tbb_path), sorted. Missing .tbb is warned + skipped.
    """
    results = []
    try:
        entries = sorted(os.listdir(search_dir))
    except OSError as exc:
        print(f"ERROR: cannot list '{search_dir}': {exc}")
        return results

    thb_stems = {
        os.path.splitext(f)[0]
        for f in entries
        if f.lower().endswith(".thb")
    }
    oct_stems = {
        os.path.splitext(f)[0]
        for f in entries
        if f.lower().endswith(".oct")
    }

    for name in sorted(thb_stems):
        tbb_path = os.path.join(search_dir, f"{name}.tbb")
        # only skip if it's actually ctrlbtns-like: .oct present AND tbb size
        # is a clean multiple of 16384. char packs can ship unrelated .oct files.
        if name in oct_stems:
            try:
                tbb_size = os.path.getsize(tbb_path)
            except OSError:
                tbb_size = -1
            thb_path = os.path.join(search_dir, f"{name}.thb")
            if (tbb_size > 0 and tbb_size % _CTRLBTNS_BLOCK_BYTES == 0
                    and not _thb_maps_tbb(thb_path, tbb_path, search_dir, name)):
                continue                         # handled by discover_ctrlbtns_like
        thb_path = os.path.join(search_dir, f"{name}.thb")
        if not os.path.exists(tbb_path):
            print(f"  WARNING: '{name}.thb' found but '{name}.tbb' is missing — skipping")
            continue
        results.append((name, thb_path, tbb_path))

    return results


def discover_ctrlbtns_like(search_dir: str) -> list[tuple[str, str, int]]:
    """
    Find .tbb icon sheets (not character packs). Either rule is enough:
      1. has a matching .oct
      2. no matching .thb AND size is a non-zero multiple of 16384
    Returns (stem, tbb_path, n_textures), sorted.
    """
    results = []
    try:
        entries = sorted(os.listdir(search_dir))
    except OSError as exc:
        print(f"ERROR: cannot list '{search_dir}': {exc}")
        return results

    thb_stems = {
        os.path.splitext(f)[0]
        for f in entries
        if f.lower().endswith(".thb")
    }
    oct_stems = {
        os.path.splitext(f)[0]
        for f in entries
        if f.lower().endswith(".oct")
    }

    for f in entries:
        if not f.lower().endswith(".tbb"):
            continue
        stem     = os.path.splitext(f)[0]
        has_oct  = stem in oct_stems
        has_thb  = stem in thb_stems
        # normal char pair (thb, no oct) -> not an icon sheet
        if has_thb and not has_oct:
            continue
        tbb_path = os.path.join(search_dir, f)
        # thb that really maps this tbb -> it's a char pack, leave it to decode_all
        if has_thb and _thb_maps_tbb(
                os.path.join(search_dir, f"{stem}.thb"),
                tbb_path, search_dir, stem):
            continue
        try:
            size = os.path.getsize(tbb_path)
        except OSError:
            continue
        if size > 0 and size % _CTRLBTNS_BLOCK_BYTES == 0:
            results.append((stem, tbb_path, size // _CTRLBTNS_BLOCK_BYTES))

    return results


# ---- low-level helpers ----

def swap16(data: bytes) -> bytes:
    """Swap adjacent byte pairs (360 big-endian word fix)."""
    b = bytearray(data)
    for i in range(0, len(b) - 1, 2):
        b[i], b[i + 1] = b[i + 1], b[i]
    return bytes(b)


def _compute_tstream_block(cbx: int, cby: int, bits_x: int,
                           bits_y: Optional[int] = None) -> int:
    """
    Old per-size Xenos tiler for DXT1/CTX1: block coord (cbx, cby) -> storage
    slot. Kept for reference; unswizzle_mip now uses _xg_address_2d_tiled_offset.

    bits_x = log2(storage stride). For tstreams = log2(blocks_wide); for
    tbb-only 64x64 pass 5 (the min tile). bits_y = log2(blocks_tall), defaults
    to bits_x. y[] is zero-padded past bits_y for non-square textures.
    Returns sby*(2**bits_x)+sbx.

    bits 5/6/7/8 -> 128/256/512/1024 px. Confirmed against DDS references.
    """
    if bits_y is None:
        bits_y = bits_x

    bits = bits_x

    # c: auto zero-padded when cbx < 2**bits_x; y: explicitly padded past bits_y
    c = [(cbx >> i) & 1 for i in range(bits)]
    y = [(cby >> i) & 1 if i < bits_y else 0 for i in range(bits)]

    blocks_wide = 1 << bits_x

    if bits == 9:   # 512-wide grid (DXT5 X-doubled). Extrapolated from bits 5-8.
        sbx = (c[0]                  |
               (y[0]   << 1)         |
               (c[1]   << 2)         |
               (c[3]   << 3)         |
               ((c[4] ^ y[3]) << 4)  |
               (c[2]   << 5)         |
               (y[1]   << 6)         |
               (y[2]   << 7)         |
               (y[4]   << 8))
        sby = (y[3]              |
               (c[5]   << 1)     |
               (c[6]   << 2)     |
               (c[7]   << 3)     |
               (c[8]   << 4)     |
               (y[5]   << 5))

    elif bits == 8:   # 256x256 block grid -> 1024x1024 px
        sbx = (c[0]                  |
               (y[0]   << 1)         |
               (c[1]   << 2)         |
               (c[3]   << 3)         |
               ((c[4] ^ y[3]) << 4)  |   # bank-select XOR
               (c[2]   << 5)         |
               (y[1]   << 6)         |
               (y[2]   << 7))
        sby = (y[4]              |
               (y[3]   << 1)     |
               (c[5]   << 2)     |
               (c[6]   << 3)     |
               (c[7]   << 4)     |
               (y[5]   << 5)     |
               (y[6]   << 6)     |
               (y[7]   << 7))

    elif bits == 7:   # 128x128 block grid -> 512x512 px
        sbx = (c[0]                  |
               (y[0]   << 1)         |
               (c[1]   << 2)         |
               (c[3]   << 3)         |
               ((c[4] ^ y[3]) << 4)  |   # bank-select XOR
               (c[2]   << 5)         |
               (y[1]   << 6))
        sby = (y[2]              |
               (y[4]   << 1)     |
               (y[3]   << 2)     |
               (c[5]   << 3)     |
               (c[6]   << 4)     |
               (y[5]   << 5)     |
               (y[6]   << 6))

    elif bits == 6:  # 64x64 block grid -> 256x256 px
        sbx = (c[0]                  |
               (y[0]   << 1)         |
               (c[1]   << 2)         |
               (c[3]   << 3)         |
               ((c[4] ^ y[3]) << 4)  |   # bank-select XOR
               (c[2]   << 5))
        sby = (y[1]              |
               (y[2]   << 1)     |
               (y[4]   << 2)     |
               (y[3]   << 3)     |
               (c[5]   << 4)     |
               (y[5]   << 5))

    elif bits == 5:  # 32x32 block grid: 128x128, 128x32, and tbb-only 64x64
        sbx = (c[0]                  |
               (y[0]   << 1)         |
               (c[1]   << 2)         |
               (c[3]   << 3)         |
               ((c[4] ^ y[3]) << 4))    # bank-select XOR
        sby = (c[2]              |
               (y[1]   << 1)     |
               (y[2]   << 2)     |
               (y[4]   << 3)     |
               (y[3]   << 4))

    else:
        # fallback Morton curve. Shouldn't hit this; all known textures are 5-8.
        idx = 0
        for i in range(bits):
            idx |= ((cbx >> i) & 1) << (2 * i)
            idx |= ((cby >> i) & 1) << (2 * i + 1)
        # interleave: sbx in even bits, sby in odd bits
        sbx = 0
        sby = 0
        for i in range(bits):
            sbx |= ((idx >> (2 * i)) & 1) << i
            sby |= ((idx >> (2 * i + 1)) & 1) << i

    return sby * blocks_wide + sbx


def _compute_tstream_block_dxt5(cbx: int, cby: int, bits_x: int,
                                bits_y: Optional[int] = None) -> int:
    """
    Old DXT5 tiler: block coord -> storage slot. Kept for reference;
    unswizzle_mip uses _xg_address_2d_tiled_offset now.

    DXT5 blocks are 16 bytes (2x DXT1), which doubles bytes-per-element and
    reshuffles the bit layout vs DXT1. Recovered by matching 360 slots against
    the linear PS3 ground truth and solving over GF(2). Verified for
    (bits_x,bits_y) = (6,6),(6,5),(7,7),(8,6).

    Storage bit sequence (LSB first), skipping out-of-range bits; first bits_x
    -> sbx, rest -> sby:
        by0, bx0, bx3, (bx4^by3), bx1, bx2,
        by1, by4, by2, by3, bx5, bx6, bx7, by5, by6, by7
    Returns flat slot; *16 for byte offset.
    """
    if bits_y is None:
        bits_y = bits_x

    c = [(cbx >> i) & 1 for i in range(max(bits_x, 8))]
    y = [(cby >> i) & 1 for i in range(max(bits_y, 8))]
    X = c[4] ^ y[3]                      # bank-select XOR

    # (kind, index); 'X' = the precomputed bank-select bit
    seq = [('y', 0), ('c', 0), ('c', 3), ('X', 0), ('c', 1), ('c', 2),
           ('y', 1), ('y', 4), ('y', 2), ('y', 3),
           ('c', 5), ('c', 6), ('c', 7),
           ('y', 5), ('y', 6), ('y', 7)]

    bitvals = []
    for kind, idx in seq:
        if kind == 'X':
            bitvals.append(X)
        elif kind == 'c':
            if idx < bits_x:
                bitvals.append(c[idx])
        else:  # 'y'
            if idx < bits_y:
                bitvals.append(y[idx])

    sbx = 0
    sby = 0
    for i, v in enumerate(bitvals):
        if i < bits_x:
            sbx |= v << i
        else:
            sby |= v << (i - bits_x)

    return sby * (1 << bits_x) + sbx


def _xg_address_2d_tiled_offset(x: int, y: int, blocks_wide: int,
                                block_bytes: int) -> int:
    """
    Microsoft XGAddress2DTiledOffset - the Xenos 2D texture tiler.

    Returns the storage element index (x block_bytes for the byte offset) for a
    block at (x, y). Coords/blocks_wide are in block units; block_bytes is the
    element size (8 for DXT1/CTX1, 16 for DXT5).

    Bit-identical to the old per-size formulas and also handles tall/non-square
    textures (blocks_tall > blocks_wide) that the old branches scrambled.
    Width is aligned up to 32 blocks, giving the 8192-byte min tile for free.
    """
    log_bpp        = block_bytes.bit_length() - 1          # log2(block_bytes)
    aligned_width  = (blocks_wide + 31) & ~31

    macro = ((x >> 5) + (y >> 5) * (aligned_width >> 5)) << (log_bpp + 7)
    micro = (((x & 7) + ((y & 6) << 2)) << log_bpp)
    offset = (macro
              + ((micro & ~0xF) << 1)
              + (micro & 0xF)
              + ((y & 8) << (3 + log_bpp))
              + ((y & 1) << 4))

    return ((((offset & ~0x1FF) << 3)
             + ((offset & 0x1C0) << 2)
             + (offset & 0x3F)
             + ((y & 16) << 7)
             + (((((y & 8) >> 2) + (x >> 3)) & 3) << 6)) >> log_bpp)


def unswizzle_mip(raw: bytes, blocks_wide: int,
                  blocks_tall: Optional[int] = None,
                  storage_bits_x: Optional[int] = None,
                  block_bytes: int = 8) -> bytes:
    """
    Untile one mip level (Xenos tiled -> linear row-major).

    raw            already swap16'd
    blocks_wide    blocks per row    (width // 4)
    blocks_tall    blocks per column (height // 4); defaults to blocks_wide
    storage_bits_x ignored now (the tiler does min-tile alignment internally;
                   kept for API compatibility)
    block_bytes    8 for DXT1/CTX1, 16 for DXT5
    """
    if blocks_tall is None:
        blocks_tall = blocks_wide

    # storage_bits_x is a no-op now: _xg_address_2d_tiled_offset aligns width
    # to 32 blocks, which gives the min-tile storage automatically.
    BLOCK = block_bytes
    total = blocks_wide * blocks_tall
    out   = bytearray(total * BLOCK)

    for cby in range(blocks_tall):
        for cbx in range(blocks_wide):
            src = _xg_address_2d_tiled_offset(cbx, cby, blocks_wide, BLOCK) * BLOCK
            dst = (cby * blocks_wide + cbx) * BLOCK
            if src + BLOCK <= len(raw):
                out[dst : dst + BLOCK] = raw[src : src + BLOCK]
    return bytes(out)


def _argb8_tile_idx(tx: int, ty: int, ntx: int, nty: int) -> int:
    """
    Xenos ARGB8 macro-tile index: interleave ty/tx bits in pairs:
        [ty0, ty1, tx0, tx1, ty2, ty3, ...]
    When one axis runs out of bits the other keeps going. Works for any
    power-of-2 ntx/nty. Confirmed for 128x128 (ntx=4, nty=16).
    """
    a = ntx.bit_length() - 1   # tx bits
    b = nty.bit_length() - 1   # ty bits
    tx_bits = [(tx >> i) & 1 for i in range(a)]
    ty_bits = [(ty >> i) & 1 for i in range(b)]
    idx = 0
    bit = 0
    xi = yi = 0
    while yi < b or xi < a:
        for _ in range(2):
            if yi < b:
                idx |= ty_bits[yi] << bit; bit += 1; yi += 1
        for _ in range(2):
            if xi < a:
                idx |= tx_bits[xi] << bit; bit += 1; xi += 1
    return idx


def unswizzle_argb8_frame(raw: bytes, width: int, height: int) -> bytes:
    """
    Untile one ARGB8 (0x86) frame -> linear.

    32x8 pixel macro-tiles ordered by _argb8_tile_idx, with a bank-select XOR
    on tile row parity inside each tile. No swap16; pixels are big-endian ARGB.
    Confirmed for 128x128.
    """
    BPP  = 4
    tw   = 32
    th   = 8
    ntx  = width  // tw
    nty  = height // th
    out  = bytearray(width * height * BPP)
    src  = memoryview(raw)

    # within-tile LUT per ty parity (bank-select XOR on ty bit0)
    lut = [[], []]
    for ty0 in range(2):
        for li in range(tw * th):
            b   = [(li >> k) & 1 for k in range(8)]
            px  = b[0] | b[1]<<1 | b[3]<<2 | b[4]<<3 | (b[5] ^ ty0)<<4
            py  = b[2] | b[6]<<1 | b[7]<<2
            lut[ty0].append((px, py))

    for ty in range(nty):
        ty0      = ty & 1
        tile_lut = lut[ty0]
        for tx in range(ntx):
            tile_idx  = _argb8_tile_idx(tx, ty, ntx, nty)
            tile_base = tile_idx * tw * th
            for li in range(tw * th):
                px, py = tile_lut[li]
                s = (tile_base + li) * BPP
                d = ((ty * th + py) * width + (tx * tw + px)) * BPP
                if s + BPP <= len(src):   # skip tiles past frame end
                    out[d : d + BPP] = src[s : s + BPP]

    return bytes(out)



# ---- .thb parsing ----

@dataclass
class TexEntry:
    index:       int
    meta_offset: int
    tbb_offset:  int
    tbb_size:    int
    fmt_code:    int    # 0x52 DXT1, 0x54 DXT5, 0x7C CTX1, 0x86 ARGB8
    width:       int
    height:      int
    has_tstream: bool

    @property
    def pixel_size(self) -> int:
        """Bigger axis (= width for square/landscape)."""
        return max(self.width, self.height)

    @property
    def is_square(self) -> bool:
        return self.width == self.height


def parse_thb(thb_path: str) -> list[TexEntry]:
    """
    Parse the texture header bank.

    4-byte BE count, then N x 12-byte entries (3 x BE uint32):
        f1 = offset of the 56-byte metadata block in the .thb
        f2 = this texture's data offset in the .tbb
        f3 = byte count in the .tbb (only reliable for the last entry)

    Metadata block (14 x BE uint32):
        [8]  = format code (0x52/0x54/0x7C/0x86)
        [9]  = packed dims: bits[12:0] = width-1, bits[25:13] = height-1
        [13] = 1 if this texture has a .tstream
    """
    with open(thb_path, "rb") as f:
        data = f.read()

    count = struct.unpack(">I", data[0:4])[0]
    raw   = []
    for i in range(count):
        off = 4 + i * 12
        raw.append(struct.unpack(">III", data[off : off + 12]))

    entries = []
    for i, (f1, f2, f3) in enumerate(raw):
        tbb_size = raw[i + 1][1] - f2 if i < count - 1 else f3
        meta     = struct.unpack(">14I", data[f1 : f1 + 56])
        fmt_code   = meta[8]
        width  = (meta[9] & 0x1FFF) + 1
        height = ((meta[9] >> 13) & 0x1FFF) + 1
        has_stream = bool(meta[13])
        entries.append(TexEntry(i, f1, f2, tbb_size, fmt_code,
                                width, height, has_stream))

    return entries


# ---- DXT1 decode ----

def _decode_dxt1_block(block: bytes) -> list[tuple]:
    """One 8-byte DXT1 block -> 16 (R,G,B,A) tuples."""
    c0, c1 = struct.unpack_from("<HH", block, 0)
    indices = struct.unpack_from("<I",  block, 4)[0]

    def unpack565(c):
        return ((c >> 11) & 0x1F) << 3, ((c >> 5) & 0x3F) << 2, (c & 0x1F) << 3

    r0, g0, b0 = unpack565(c0)
    r1, g1, b1 = unpack565(c1)

    if c0 > c1:
        palette = [
            (r0, g0, b0, 255),
            (r1, g1, b1, 255),
            ((2*r0+r1)//3, (2*g0+g1)//3, (2*b0+b1)//3, 255),
            ((r0+2*r1)//3, (g0+2*g1)//3, (b0+2*b1)//3, 255),
        ]
    else:
        palette = [
            (r0, g0, b0, 255),
            (r1, g1, b1, 255),
            ((r0+r1)//2, (g0+g1)//2, (b0+b1)//2, 255),
            (0, 0, 0, 0),
        ]

    return [palette[(indices >> (row * 8 + col * 2)) & 3]
            for row in range(4) for col in range(4)]


def render_dxt1_to_image(dxt_data: bytes, width: int, height: int) -> Image.Image:
    """Linear DXT1 -> RGBA image."""
    img   = Image.new("RGBA", (width, height))
    px    = img.load()
    bw    = (width  + 3) // 4
    bh    = (height + 3) // 4
    BLOCK = 8
    for by in range(bh):
        for bx in range(bw):
            blk    = dxt_data[(by * bw + bx) * BLOCK : (by * bw + bx + 1) * BLOCK]
            pixels = _decode_dxt1_block(blk)
            for row in range(4):
                for col in range(4):
                    py, pcx = by * 4 + row, bx * 4 + col
                    if pcx < width and py < height:
                        px[pcx, py] = pixels[row * 4 + col]
    return img


# ---- DXT5 / BC3 decode (0x54) ----

def _decode_dxt5_block(block: bytes) -> list[tuple]:
    """
    One 16-byte DXT5 block -> 16 (R,G,B,A) tuples.

    After swap16 the block is standard PC DXT5:
        0-1   alpha endpoints a0, a1
        2-7   alpha indices (48 bits LE)
        8-15  DXT1 colour block (always 4-colour)
    """
    a0, a1 = block[0], block[1]
    alpha_bits = int.from_bytes(block[2:8], 'little')

    if a0 > a1:
        alpha_pal = [a0, a1,
                     (6*a0 + 1*a1 + 3) // 7,
                     (5*a0 + 2*a1 + 3) // 7,
                     (4*a0 + 3*a1 + 3) // 7,
                     (3*a0 + 4*a1 + 3) // 7,
                     (2*a0 + 5*a1 + 3) // 7,
                     (1*a0 + 6*a1 + 3) // 7]
    else:
        alpha_pal = [a0, a1,
                     (4*a0 + 1*a1 + 2) // 5,
                     (3*a0 + 2*a1 + 2) // 5,
                     (2*a0 + 3*a1 + 2) // 5,
                     (1*a0 + 4*a1 + 2) // 5,
                     0, 255]

    # DXT5 colour block is always 4-colour mode
    c0, c1 = struct.unpack_from("<HH", block, 8)
    colour_idx = struct.unpack_from("<I", block, 12)[0]

    def unpack565(c):
        return ((c >> 11) & 0x1F) << 3, ((c >> 5) & 0x3F) << 2, (c & 0x1F) << 3

    r0, g0, b0 = unpack565(c0)
    r1, g1, b1 = unpack565(c1)
    palette = [
        (r0, g0, b0),
        (r1, g1, b1),
        ((2*r0 + r1) // 3, (2*g0 + g1) // 3, (2*b0 + b1) // 3),
        ((r0 + 2*r1) // 3, (g0 + 2*g1) // 3, (b0 + 2*b1) // 3),
    ]

    pixels = []
    for row in range(4):
        for col in range(4):
            i = row * 4 + col
            r, g, b = palette[(colour_idx >> (row * 8 + col * 2)) & 3]
            a       = alpha_pal[(alpha_bits >> (i * 3)) & 7]
            pixels.append((r, g, b, a))
    return pixels



def render_dxt5_to_image(dxt_data: bytes, width: int, height: int) -> Image.Image:
    """Linear DXT5 -> RGBA image."""
    img   = Image.new("RGBA", (width, height))
    px    = img.load()
    bw    = (width  + 3) // 4
    bh    = (height + 3) // 4
    BLOCK = 16
    for by in range(bh):
        for bx in range(bw):
            blk    = dxt_data[(by * bw + bx) * BLOCK : (by * bw + bx + 1) * BLOCK]
            pixels = _decode_dxt5_block(blk)
            for row in range(4):
                for col in range(4):
                    py, pcx = by * 4 + row, bx * 4 + col
                    if pcx < width and py < height:
                        px[pcx, py] = pixels[row * 4 + col]
    return img




def _decode_ctx1_block(block: bytes) -> list[tuple]:
    """
    One 8-byte CTX1 block -> 16 (R,G,B,A) tuples.

    After swap16:
        0-1  endpoint0 = (alpha0, green0)
        2-3  endpoint1 = (alpha1, green1)
        4-7  2-bit indices (same as DXT1 colour indices)
    4-colour vs 3-colour: compare (a<<8)|g, like DXT1's c0/c1.
    Output: R=0, G=green, B=0, A=alpha.
    """
    a0, g0 = block[0], block[1]
    a1, g1 = block[2], block[3]
    ci_raw = struct.unpack_from("<I", block, 4)[0]

    e0_16 = (a0 << 8) | g0
    e1_16 = (a1 << 8) | g1

    if e0_16 > e1_16:
        palette = [
            (a0, g0),
            (a1, g1),
            ((2*a0 + a1 + 1) // 3, (2*g0 + g1 + 1) // 3),
            ((a0 + 2*a1 + 1) // 3, (g0 + 2*g1 + 1) // 3),
        ]
    else:
        palette = [
            (a0, g0),
            (a1, g1),
            ((a0 + a1 + 1) // 2, (g0 + g1 + 1) // 2),
            (0, 0),
        ]

    return [(0, g, 0, a) for a, g in
            [palette[(ci_raw >> (i * 2)) & 3] for i in range(16)]]


def render_ctx1_to_image(ctx_data: bytes, width: int, height: int) -> Image.Image:
    """Linear CTX1 -> RGBA image (green + alpha)."""
    img   = Image.new("RGBA", (width, height))
    px    = img.load()
    bw    = (width  + 3) // 4
    bh    = (height + 3) // 4
    BLOCK = 8
    for by in range(bh):
        for bx in range(bw):
            blk    = ctx_data[(by * bw + bx) * BLOCK : (by * bw + bx + 1) * BLOCK]
            pixels = _decode_ctx1_block(blk)
            for row in range(4):
                for col in range(4):
                    py, pcx = by * 4 + row, bx * 4 + col
                    if pcx < width and py < height:
                        px[pcx, py] = pixels[row * 4 + col]
    return img


# ---- ARGB8 decode (0x86) ----

def render_argb8_to_image(data: bytes, width: int, height: int) -> Image.Image:
    """
    Pre-unswizzled ARGB8 frame -> RGBA image.
    Pixels are big-endian (A,R,G,B), no swap16. Run unswizzle_argb8_frame first;
    this only does the ARGB -> RGBA repack for Pillow.
    """
    img = Image.new("RGBA", (width, height))
    px  = img.load()
    bpp = 4
    for y in range(height):
        for x in range(width):
            idx         = (y * width + x) * bpp
            a, r, g, b  = data[idx], data[idx+1], data[idx+2], data[idx+3]
            px[x, y]    = (r, g, b, a)
    return img


def decode_argb8_multi_entry(e: "TexEntry", tbb_full: bytes,
                              out_dir: str,
                              name: str) -> list[Image.Image]:
    """
    Decode a multi-frame ARGB8 tbb-only container (0x86).
    N frames stored back-to-back, each width*height*4 bytes, no swap16.
    Each frame is unswizzled then rendered.
    Writes {name}_NN_FF_out.dds/.png per frame; returns the frame images.
    """
    frame_bytes = e.width * e.height * 4
    if frame_bytes == 0:
        print(f"    WARNING: zero-size frame for 0x86 entry — skipping")
        return []

    n_frames = e.tbb_size // frame_bytes
    if n_frames == 0:
        print(f"    WARNING: cannot infer ARGB8 frame count "
              f"(tbb_size=0x{e.tbb_size:x}, frame_bytes={frame_bytes})")
        return []

    tbb_base = e.tbb_offset
    images   = []

    for i in range(n_frames):
        frame_data = tbb_full[tbb_base + i * frame_bytes :
                               tbb_base + (i + 1) * frame_bytes]
        frame_data = unswizzle_argb8_frame(frame_data, e.width, e.height)
        img = render_argb8_to_image(frame_data, e.width, e.height)
        tag = f"{name}_{e.index:02d}_{i:02d}"

        # single-mip RGBA DDS (these are usually env maps; mips made downstream)
        if not PNG_ONLY:
            dds_path = os.path.join(out_dir, f"{tag}_out.dds")
            rgba     = img.tobytes()
            with open(dds_path, "wb") as f:
                f.write(build_rgba_dds_header(e.width, e.height, 1) + rgba)
            print(f"    [{i:02d}] DDS → {dds_path}  (RGBA uncompressed, 1 mip)")

        png_path = os.path.join(out_dir, f"{tag}_out.png")
        img.save(png_path)

        avg, uni = _img_stats(img)
        print(f"         PNG → {png_path}  avg_RGB={avg}  {uni} unique colours")
        images.append(img)

    return images


# ---- DDS header builders ----

def build_dxt1_dds_header(width: int, height: int, mip_count: int) -> bytes:
    """128-byte DDS header for DXT1."""
    hdr = bytearray(128)
    hdr[0:4] = b"DDS "
    struct.pack_into("<I", hdr,  4, 124)
    struct.pack_into("<I", hdr,  8, 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x80000)
    struct.pack_into("<I", hdr, 12, height)
    struct.pack_into("<I", hdr, 16, width)
    linear = max(1, (width + 3) // 4) * max(1, (height + 3) // 4) * 8
    struct.pack_into("<I", hdr, 20, linear)
    struct.pack_into("<I", hdr, 28, mip_count)
    struct.pack_into("<I", hdr, 76, 32)
    struct.pack_into("<I", hdr, 80, 0x4)        # DDPF_FOURCC
    hdr[84:88] = b"DXT1"
    caps = 0x1000
    if mip_count > 1:
        caps |= 0x8 | 0x400000
    struct.pack_into("<I", hdr, 108, caps)
    return bytes(hdr)


def build_dxt5_dds_header(width: int, height: int, mip_count: int) -> bytes:
    """128-byte DDS header for DXT5."""
    hdr = bytearray(128)
    hdr[0:4] = b"DDS "
    struct.pack_into("<I", hdr,  4, 124)
    struct.pack_into("<I", hdr,  8, 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000 | 0x80000)
    struct.pack_into("<I", hdr, 12, height)
    struct.pack_into("<I", hdr, 16, width)
    linear = max(1, (width + 3) // 4) * max(1, (height + 3) // 4) * 16
    struct.pack_into("<I", hdr, 20, linear)
    struct.pack_into("<I", hdr, 28, mip_count)
    struct.pack_into("<I", hdr, 76, 32)
    struct.pack_into("<I", hdr, 80, 0x4)        # DDPF_FOURCC
    hdr[84:88] = b"DXT5"
    caps = 0x1000
    if mip_count > 1:
        caps |= 0x8 | 0x400000
    struct.pack_into("<I", hdr, 108, caps)
    return bytes(hdr)


def build_rgba_dds_header(width: int, height: int, mip_count: int) -> bytes:
    """128-byte DDS header for uncompressed 32-bit RGBA."""
    hdr = bytearray(128)
    hdr[0:4] = b"DDS "
    struct.pack_into("<I", hdr,  4, 124)
    struct.pack_into("<I", hdr,  8, 0x1 | 0x2 | 0x4 | 0x1000 | 0x8)
    struct.pack_into("<I", hdr, 12, height)
    struct.pack_into("<I", hdr, 16, width)
    struct.pack_into("<I", hdr, 20, width * 4)
    struct.pack_into("<I", hdr, 28, mip_count)
    struct.pack_into("<I", hdr, 76, 32)
    struct.pack_into("<I", hdr, 80, 0x41)        # DDPF_RGB | DDPF_ALPHAPIXELS
    struct.pack_into("<I", hdr, 88, 32)
    struct.pack_into("<I", hdr, 92,  0x000000FF) # R mask
    struct.pack_into("<I", hdr, 96,  0x0000FF00) # G mask
    struct.pack_into("<I", hdr, 100, 0x00FF0000) # B mask
    struct.pack_into("<I", hdr, 104, 0xFF000000) # A mask
    caps = 0x1000
    if mip_count > 1:
        caps |= 0x8 | 0x400000
    struct.pack_into("<I", hdr, 108, caps)
    return bytes(hdr)


# ---- ctrlbtns-like .tbb decoder (icon sheets, no .thb) ----

# one 64x64 ARGB block in the raw .tbb
_CTRLBTNS_BLOCK_BYTES   = 16384
_CTRLBTNS_TEXTURE_COUNT = 18

# names for the canonical 18-icon ctrlbtns.tbb sheet
CTRLBTNS_TEXTURE_NAMES = [
    "button_a", "button_y", "button_x", "button_b",
    "ltrigger", "rtrigger", "lbutton", "rbutton",
    "button_back", "button_start",
    "lstick", "rstick",
    "dpad", "dpadlr", "dpadud",
    "fonticon_gold", "fonticon_timer", "fonticon_bonus",
]


def _unswizzle_ctrlbtns_block(pixels: bytes) -> bytearray:
    """
    Untile one 16384-byte ctrlbtns block (64x64 ARGB, 4x 32x32 quadrants).
    Raw stores 4 chunks of 1024 pixels in a custom tile order (reverse
    engineered from ctrlbtns.tbb vs a button_a.dds reference).
    Returns linear ARGB, row-major, 64 wide.
    """
    W = H = 64
    out = bytearray(W * H * 4)
    for quad_y in range(2):
        for quad_x in range(2):
            chunk = quad_y * 2 + quad_x
            for local_y in range(32):
                for local_x in range(32):
                    p     = local_y // 2
                    phase = (p // 4) % 2
                    left  = local_x < 16
                    if (phase == 0 and left) or (phase == 1 and not left):
                        bin_row = p * 2
                    else:
                        bin_row = p * 2 + 1
                    x_half  = local_x % 16
                    bin_col = (x_half // 4) * 8 + (local_y % 2) * 4 + (x_half % 4)
                    src = (chunk * 1024 + bin_row * 32 + bin_col) * 4
                    dst = ((quad_y * 32 + local_y) * W + (quad_x * 32 + local_x)) * 4
                    out[dst : dst + 4] = pixels[src : src + 4]
    return out


def _argb_to_rgba(argb_buf: bytearray) -> bytearray:
    """
    ARGB (A,R,G,B) -> RGBA (R,G,B,A).
    build_rgba_dds_header puts R at byte 0, so data must be RGBA to match it.
    """
    rgba = bytearray(len(argb_buf))
    for p in range(0, len(argb_buf), 4):
        a, r, g, b  = argb_buf[p], argb_buf[p+1], argb_buf[p+2], argb_buf[p+3]
        rgba[p]     = r
        rgba[p + 1] = g
        rgba[p + 2] = b
        rgba[p + 3] = a
    return rgba


def process_ctrlbtns(tbb_path: str, output_dir: str = ".",
                     stem: str = "", png_only: bool = False) -> None:
    """
    Decode a ctrlbtns-like .tbb -> one DDS/PNG per icon.
    Each icon is 64x64 ARGB, 4-quadrant swizzle. N = size // 16384.
    Naming: ctrlbtns+18 -> CTRLBTNS_TEXTURE_NAMES, else {stem}_{i:02d},
    no stem -> texture_{i:02d}. No .thb/.tstream needed.
    """
    os.makedirs(output_dir, exist_ok=True)

    global PNG_ONLY
    PNG_ONLY = png_only

    with open(tbb_path, "rb") as fh:
        tbb_data = fh.read()

    n_textures = len(tbb_data) // _CTRLBTNS_BLOCK_BYTES
    if n_textures == 0:
        print(f"  WARNING: {os.path.basename(tbb_path)} too small to contain "
              f"any 64×64 ARGB block — skipping")
        return

    if len(tbb_data) % _CTRLBTNS_BLOCK_BYTES != 0:
        print(f"  WARNING: {os.path.basename(tbb_path)} size {len(tbb_data)} "
              f"not a clean multiple of {_CTRLBTNS_BLOCK_BYTES} — "
              f"trailing bytes ignored")

    if stem == "ctrlbtns" and n_textures == _CTRLBTNS_TEXTURE_COUNT:
        tex_names = CTRLBTNS_TEXTURE_NAMES
    elif stem:
        tex_names = [f"{stem}_{i:02d}" for i in range(n_textures)]
    else:
        tex_names = [f"texture_{i:02d}" for i in range(n_textures)]

    blocks = [
        tbb_data[i * _CTRLBTNS_BLOCK_BYTES : (i + 1) * _CTRLBTNS_BLOCK_BYTES]
        for i in range(n_textures)
    ]

    print("=" * 62)
    print(f"  xenon2pc — {os.path.basename(tbb_path)}  "
          f"({n_textures} textures, 64×64 ARGB, ctrlbtns-like)")
    print(f"  Output dir: {output_dir}")
    print("=" * 62)

    for i, icon_name in enumerate(tex_names):
        argb     = _unswizzle_ctrlbtns_block(blocks[i])
        rgba     = _argb_to_rgba(argb)
        if not PNG_ONLY:
            dds_path = os.path.join(output_dir, f"{icon_name}.dds")
            with open(dds_path, "wb") as fh:
                fh.write(build_rgba_dds_header(64, 64, 1) + rgba)

        # PNG next to the DDS, like the other decode paths
        png_path = os.path.join(output_dir, f"{icon_name}.png")
        img      = Image.frombytes("RGBA", (64, 64), rgba)
        img.save(png_path)

        if PNG_ONLY:
            print(f"  [{i:02d}] {icon_name}.png")
        else:
            print(f"  [{i:02d}] {icon_name}.dds + .png  "
                  f"({os.path.getsize(dds_path):,} bytes)")

    print("=" * 62)
    print(f"  {os.path.basename(tbb_path)} done — {n_textures} textures written.")
    print("=" * 62)


# ---- composite ----

def make_composite(dxt1_img: Image.Image, ctx1_img: Image.Image) -> Image.Image:
    """
    Merge a DXT1 body texture with its CTX1 pair.
    RGB from the body, alpha from CTX1's A (mask), CTX1 green blended 50%.
    """
    body_r, body_g, body_b, _ = dxt1_img.split()
    chroma_g, _, _, chroma_a  = ctx1_img.split()
    blended_g = Image.blend(body_g, chroma_g, alpha=0.5)
    return Image.merge("RGBA", (body_r, blended_g, body_b, chroma_a))


# ---- mip chain builder ----

def build_full_mip_chain(img: Image.Image) -> list[Image.Image]:
    """
    Full LANCZOS mip chain from an RGBA image. Halves each level down to 1x1;
    level 0 is the original. LANCZOS gives cleaner mid mips than re-compressed
    DXT1 ones.
    """
    mips = [img]
    w, h = img.size
    while w > 1 or h > 1:
        w = max(1, w // 2)
        h = max(1, h // 2)
        mips.append(mips[-1].resize((w, h), Image.LANCZOS))
    return mips


# ---- mip loading ----

def _load_mip0_mip1_tstream(e: TexEntry, tbb_full: bytes,
                             tstream_path: str,
                             block_bytes: int = 8) -> tuple[bytes, bytes]:
    """
    mip0 from the tstream, mip1 from the start of the tbb slice.
    Works for square and non-square. block_bytes: 8 DXT1/CTX1, 16 DXT5.
    """
    bw0 = e.width  // 4
    bh0 = e.height // 4
    bw1 = max(1, bw0 // 2)
    bh1 = max(1, bh0 // 2)
    mip1_expected = bw1 * bh1 * block_bytes

    with open(tstream_path, "rb") as f:
        raw_ts = f.read()

    mip0 = unswizzle_mip(swap16(raw_ts), bw0, bh0, block_bytes=block_bytes)

    tbb_slice = tbb_full[e.tbb_offset : e.tbb_offset + e.tbb_size]
    # mip1 sits at the start of the tbb slice, no padding
    mip1 = unswizzle_mip(swap16(tbb_slice[:mip1_expected]), bw1, bh1,
                         block_bytes=block_bytes) \
           if mip1_expected <= len(tbb_slice) else b""
    return mip0, mip1


def _load_mip0_mip1_tbb(e: TexEntry, tbb_full: bytes,
                         block_bytes: int = 8) -> tuple[bytes, bytes]:
    """
    mip0 (and mip1 if present) for tbb-only entries.
    Each mip is page-aligned in the tbb: mip0 first, mip1 next.
    block_bytes: 8 DXT1/CTX1, 16 DXT5.
    """
    tbb_slice = tbb_full[e.tbb_offset : e.tbb_offset + e.tbb_size]

    bw0 = e.width  // 4
    bh0 = e.height // 4
    bw1 = max(1, bw0 // 2)
    bh1 = max(1, bh0 // 2)

    # min tile is bits=5 (32x32 block grid); storage scales with block_bytes
    bits_x0      = bw0.bit_length() - 1
    sbits_x0     = max(bits_x0, 5)
    mip0_storage = (1 << sbits_x0) ** 2 * block_bytes

    bits_x1      = bw1.bit_length() - 1
    sbits_x1     = max(bits_x1, 5)
    mip1_storage = (1 << sbits_x1) ** 2 * block_bytes

    # each mip starts on a page boundary
    def _page_align(n: int) -> int:
        return ((n + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE

    mip0_page = _page_align(mip0_storage)

    mip0 = unswizzle_mip(swap16(tbb_slice[:mip0_storage]), bw0, bh0, sbits_x0,
                         block_bytes=block_bytes)

    mip1 = b""
    if len(tbb_slice) >= mip0_page + mip1_storage:
        raw1 = tbb_slice[mip0_page : mip0_page + mip1_storage]
        mip1 = unswizzle_mip(swap16(raw1), bw1, bh1, sbits_x1,
                             block_bytes=block_bytes)

    return mip0, mip1


# ---- per-texture decode ----

def _img_stats(img: Image.Image) -> tuple:
    w, h  = img.size
    rgb   = img.convert("RGB")
    pix   = [rgb.getpixel((x, y)) for x in range(w) for y in range(h)]
    n     = len(pix)
    avg   = tuple(sum(p[c] for p in pix) // n for c in range(3))
    return avg, len(set(pix))


def decode_dxt1_entry(e: TexEntry, tbb_full: bytes,
                      tstream_path: Optional[str],
                      out_dir: str,
                      name: str,
                      uncompressed: bool = True) -> Image.Image:
    """
    Decode a DXT1 entry -> DDS + PNG, return the preview image.

    uncompressed=True (default): render to RGBA, build a LANCZOS mip chain,
      write RGBA DDS. Bigger files but avoids double-quantising on re-encode.
    uncompressed=False: write the raw DXT1 blocks as-is (smaller, lossy later).
    """
    tag = f"{name}_{e.index:02d}"

    if tstream_path:
        mip0, mip1 = _load_mip0_mip1_tstream(e, tbb_full, tstream_path)
    else:
        mip0, mip1 = _load_mip0_mip1_tbb(e, tbb_full)

    dds_path = os.path.join(out_dir, f"{tag}_out.dds")
    img0 = render_dxt1_to_image(mip0, e.width, e.height)

    if PNG_ONLY:
        pass
    elif uncompressed:
        # decode mip0, build LANCZOS chain, write RGBA DDS. Drops the baked
        # mip1 (it was DXT1-quantised); LANCZOS is cleaner from level 1 on.
        mips  = build_full_mip_chain(img0)
        rgba  = b"".join(m.tobytes() for m in mips)
        with open(dds_path, "wb") as f:
            f.write(build_rgba_dds_header(e.width, e.height, len(mips)) + rgba)
        print(f"    DDS  → {dds_path}  ({128 + len(rgba):,} bytes, "
              f"{len(mips)} mip, RGBA uncompressed)")
    else:
        n_mips = 2 if mip1 else 1
        with open(dds_path, "wb") as f:
            f.write(build_dxt1_dds_header(e.width, e.height, n_mips) + mip0 + mip1)
        print(f"    DDS  → {dds_path}  ({128 + len(mip0) + len(mip1):,} bytes, "
              f"{n_mips} mip, DXT1)")

    png_path = os.path.join(out_dir, f"{tag}_out.png")
    img0.save(png_path)
    avg, uni = _img_stats(img0)
    print(f"    PNG  → {png_path}  avg_RGB={avg}  {uni} unique colours")
    return img0


def decode_dxt5_entry(e: TexEntry, tbb_full: bytes,
                      tstream_path: Optional[str],
                      out_dir: str,
                      name: str,
                      uncompressed: bool = True) -> Image.Image:
    """
    Decode a DXT5 entry -> DDS + PNG, return the preview image.
    uncompressed=True: render to RGBA + LANCZOS mips. False: raw DXT5 blocks.
    """
    tag = f"{name}_{e.index:02d}"

    if tstream_path:
        mip0, mip1 = _load_mip0_mip1_tstream(e, tbb_full, tstream_path,
                                               block_bytes=16)
    else:
        mip0, mip1 = _load_mip0_mip1_tbb(e, tbb_full, block_bytes=16)

    dds_path = os.path.join(out_dir, f"{tag}_out.dds")
    img0 = render_dxt5_to_image(mip0, e.width, e.height)

    if PNG_ONLY:
        pass
    elif uncompressed:
        mips  = build_full_mip_chain(img0)
        rgba  = b"".join(m.tobytes() for m in mips)
        with open(dds_path, "wb") as f:
            f.write(build_rgba_dds_header(e.width, e.height, len(mips)) + rgba)
        print(f"    DDS  → {dds_path}  ({128 + len(rgba):,} bytes, "
              f"{len(mips)} mip, RGBA uncompressed)")
    else:
        n_mips = 2 if mip1 else 1
        with open(dds_path, "wb") as f:
            f.write(build_dxt5_dds_header(e.width, e.height, n_mips) + mip0 + mip1)
        print(f"    DDS  → {dds_path}  ({128 + len(mip0) + len(mip1):,} bytes, "
              f"{n_mips} mip, DXT5)")

    png_path = os.path.join(out_dir, f"{tag}_out.png")
    img0.save(png_path)
    avg, uni = _img_stats(img0)
    print(f"    PNG  → {png_path}  avg_RGB={avg}  {uni} unique colours")
    return img0


def decode_ctx1_entry(e: TexEntry, tbb_full: bytes,
                      tstream_path: Optional[str],
                      out_dir: str,
                      name: str) -> Image.Image:
    """Decode a CTX1 entry -> RGBA DDS + PNG, return the image."""
    tag = f"{name}_{e.index:02d}"

    if tstream_path:
        mip0, mip1 = _load_mip0_mip1_tstream(e, tbb_full, tstream_path)
    else:
        mip0, mip1 = _load_mip0_mip1_tbb(e, tbb_full)

    n_mips = 2 if mip1 else 1
    img0   = render_ctx1_to_image(mip0, e.width, e.height)
    img1   = render_ctx1_to_image(mip1, max(1, e.width // 2),
                                  max(1, e.height // 2)) if (mip1 and not PNG_ONLY) else None

    if not PNG_ONLY:
        dds_path = os.path.join(out_dir, f"{tag}_out.dds")
        rgba0 = img0.tobytes()
        rgba1 = img1.tobytes() if img1 else b""
        with open(dds_path, "wb") as f:
            f.write(build_rgba_dds_header(e.width, e.height, n_mips) + rgba0 + rgba1)
        print(f"    DDS  → {dds_path}  ({128 + len(rgba0) + len(rgba1):,} bytes, "
              f"{n_mips} mip, RGBA)")

    png_path = os.path.join(out_dir, f"{tag}_out.png")
    img0.save(png_path)
    avg, uni = _img_stats(img0)
    print(f"    PNG  → {png_path}  avg_RGB={avg}  {uni} unique colours")
    return img0


def decode_multi_tbb_entry(e: TexEntry, tbb_full: bytes,
                           out_dir: str,
                           name: str,
                           uncompressed: bool = True) -> list[Image.Image]:
    """
    Decode a multi-texture tbb-only container (6-face cubemap, mip-major).
    All six mip0 faces come first, then mip1, etc. - but only mip0 is needed
    (PC mips are rebuilt with LANCZOS). Each face's mip0 slot is the min tile
    aligned_w*aligned_h*block_bytes at its TRUE declared size.
    Detection fixed at 6 faces. Writes {name}_NN_FF_out.dds/.png; returns images.
    """
    CUBEMAP_FACES = 6
    bw0 = e.width  // 4
    bh0 = e.height // 4

    # format-aware block size + renderer. DXT5 = 16-byte blocks, CTX1 = 8-byte
    # green+alpha. Don't hardwire DXT1 here or a DXT5 cubemap reads scrambled.
    block_bytes = 16 if e.fmt_code == 0x54 else 8
    if e.fmt_code == 0x54:
        render_fn = render_dxt5_to_image
    elif e.fmt_code == 0x7C:
        render_fn = render_ctx1_to_image
    else:
        render_fn = render_dxt1_to_image

    # per-face min-tile slot: block grid padded up to 32 on both axes.
    # 8-byte fmt sub-128 face = 32*32*8 = 8192; DXT5 = 32*32*16 = 16384.
    # using the 8192 floor for DXT5 under-reads each face by half (bottom
    # half of the image goes missing).
    aw = (bw0 + 31) & ~31
    ah = (bh0 + 31) & ~31
    mip0_storage = aw * ah * block_bytes

    n_frames = CUBEMAP_FACES
    if e.tbb_size < n_frames * mip0_storage:
        # not enough data for six faces -> clip
        n_frames = max(1, e.tbb_size // mip0_storage)
        print(f"    WARNING: tbb_size=0x{e.tbb_size:x} holds only {n_frames} "
              f"frame(s) at {mip0_storage} B/frame")

    mip0_base = e.tbb_offset

    images = []
    for i in range(n_frames):
        off  = mip0_base + i * mip0_storage
        raw0 = tbb_full[off : off + mip0_storage]
        mip0 = unswizzle_mip(swap16(raw0), bw0, bh0, block_bytes=block_bytes)

        img     = render_fn(mip0, e.width, e.height)
        tag     = f"{name}_{e.index:02d}_{i:02d}"

        if not PNG_ONLY:
            dds_path = os.path.join(out_dir, f"{tag}_out.dds")
            if uncompressed:
                # LANCZOS mip chain from decoded RGBA (same quality fix as DXT1)
                mips = build_full_mip_chain(img)
                rgba = b"".join(m.tobytes() for m in mips)
                with open(dds_path, "wb") as f:
                    f.write(build_rgba_dds_header(e.width, e.height, len(mips)) + rgba)
                mip_info = f"{len(mips)} mip, RGBA uncompressed"
            elif e.fmt_code == 0x54:
                with open(dds_path, "wb") as f:
                    f.write(build_dxt5_dds_header(e.width, e.height, 1) + mip0)
                mip_info = "1 mip, DXT5"
            elif e.fmt_code == 0x7C:
                # CTX1 has no DDS fourcc -> emit decoded RGBA
                rgba = img.tobytes()
                with open(dds_path, "wb") as f:
                    f.write(build_rgba_dds_header(e.width, e.height, 1) + rgba)
                mip_info = "1 mip, RGBA (CTX1)"
            else:
                with open(dds_path, "wb") as f:
                    f.write(build_dxt1_dds_header(e.width, e.height, 1) + mip0)
                mip_info = "1 mip, DXT1"

        png_path = os.path.join(out_dir, f"{tag}_out.png")
        img.save(png_path)

        avg, uni = _img_stats(img)
        if not PNG_ONLY:
            print(f"    [{i:02d}] DDS → {dds_path}  ({mip_info})")
        print(f"         PNG → {png_path}  avg_RGB={avg}  {uni} unique colours")
        images.append(img)

    return images


# ---- main driver ----

def decode_all(
    name:         str,
    thb_path:     str,
    tbb_path:     str,
    tstream_dir:  str,
    out_dir:      str,
    uncompressed: bool = True,
    progress_callback=None,
    png_only: bool = False,
) -> None:
    """
    Decode every texture for one character.

    name        stem shared by .thb/.tbb/.tstream (e.g. 'woody')
    thb_path    {name}.thb
    tbb_path    {name}.tbb
    tstream_dir folder holding {name}_N.tstream
    out_dir     output dir (created if missing)
    """

    os.makedirs(out_dir, exist_ok=True)

    global PNG_ONLY
    PNG_ONLY = png_only

    print("=" * 62)
    print(f"  xenon2pc — character: {name}")
    mode_str = ("PNG only (no DDS)" if png_only else
                ("RGBA uncompressed + LANCZOS mips" if uncompressed else "DXT1 compressed"))
    print(f"  DXT1 output mode: {mode_str}")
    print(f"  Output dir: {out_dir}")
    print("=" * 62)

    entries = parse_thb(thb_path)
    print(f"\n[1] {thb_path}: {len(entries)} entries")

    with open(tbb_path, "rb") as f:
        tbb_full = f.read()
    print(f"    {tbb_path}: {len(tbb_full):,} bytes")

    # index -> tstream path, for entries whose tstream is on disk
    present: dict[int, str] = {}
    for e in entries:
        if not e.has_tstream:
            continue
        path = os.path.join(tstream_dir, f"{name}_{e.index}.tstream")
        if os.path.exists(path):
            present[e.index] = path

    fmt_name = {0x52: "DXT1", 0x54: "DXT5", 0x7C: "CTX1", 0x86: "ARGB8"}
    print(f"    Tstreams on disk: {sorted(present.keys())}\n")

    decoded: dict[int, tuple] = {}   # index -> (img, fmt_code, w, h)

    _n_entries = len(entries)
    for _ei, e in enumerate(entries):
        if progress_callback:
            progress_callback(_ei + 1, _n_entries)
        ts = present.get(e.index)

        # ---- tbb-only path ----
        if not ts and not e.has_tstream:

            # ARGB8 (0x86): uncompressed, frames back-to-back, no swap16
            if e.fmt_code == 0x86:
                frame_bytes = e.width * e.height * 4
                n_frames    = e.tbb_size // frame_bytes if frame_bytes else 0
                fmtstr      = "ARGB8"
                print(f"  [{e.index:02d}] {fmtstr}  {e.width}×{e.height}×{n_frames}"
                      f"  (ARGB8 multi-frame, Xenos-tiled V9)"
                      f"  ← tbb[0x{e.tbb_offset:06x}]")
                imgs = decode_argb8_multi_entry(e, tbb_full, out_dir, name)
                for sub_i, img in enumerate(imgs):
                    decoded[e.index * 100 + sub_i] = (img, e.fmt_code,
                                                       e.width, e.height)
                print()
                continue

            # DXT1/CTX1 multi-texture container (6-face cubemap). Detect by
            # whether at least six full faces fit at the true mip0 slot size.
            # Requiring six (not two) avoids false positives on plain 64x64
            # tbb textures, which are ~2 min-tiles and carry their own mips.
            bw_e         = e.width // 4
            bh_e         = e.height // 4
            block_bytes  = 16 if e.fmt_code == 0x54 else 8
            # 32-block-aligned min tile (8192 for 8-byte fmts, 16384 for DXT5)
            mip0_storage = ((bw_e + 31) & ~31) * ((bh_e + 31) & ~31) * block_bytes
            faces_fit    = e.tbb_size // mip0_storage

            if faces_fit >= 6:
                fmtstr = fmt_name.get(e.fmt_code, f"0x{e.fmt_code:02X}")
                print(f"  [{e.index:02d}] {fmtstr}  {e.width}×{e.height}×6"
                      f"  (multi-texture cubemap)"
                      f"  ← tbb[0x{e.tbb_offset:06x}]")
                imgs = decode_multi_tbb_entry(e, tbb_full, out_dir, name, uncompressed)
                for sub_i, img in enumerate(imgs):
                    decoded[e.index * 100 + sub_i] = (img, e.fmt_code,
                                                       e.width, e.height)
                print()
                continue

            # plain tbb-only single texture falls through to the standard
            # decode_dxt1/ctx1 paths below (ts=None)

        elif not ts and e.has_tstream:
            # flag says it has a tstream but the file isn't on disk -> warn
            # (used to be skipped silently)
            print(f"  [{e.index:02d}] {fmt_name.get(e.fmt_code, f'0x{e.fmt_code:02X}')}"
                  f"  {e.width}×{e.height}  has_tstream — "
                  f"'{name}_{e.index}.tstream' NOT FOUND, skipped")
            continue

        fmtstr = fmt_name.get(e.fmt_code, f"0x{e.fmt_code:02X}")
        bits_x  = (e.width  // 4).bit_length() - 1
        bits_y  = (e.height // 4).bit_length() - 1
        sbits_x = max(bits_x, 5) if not ts else bits_x
        dim_str = f"{e.width}×{e.height}"
        src_str = (f"← {name}_{e.index}.tstream" if ts
                   else f"← tbb[0x{e.tbb_offset:06x}]  (tbb-only)")

        if bits_y == bits_x and sbits_x == bits_x:
            bits_str = f"bits={bits_x}"
        elif bits_y == bits_x:
            bits_str = f"bits={bits_x}  storage=bits={sbits_x}"
        else:
            bits_str = f"bits_x={bits_x} bits_y={bits_y}"
            if sbits_x != bits_x:
                bits_str += f"  storage=bits={sbits_x}"

        print(f"  [{e.index:02d}] {fmtstr}  {dim_str}  ({bits_str})  {src_str}")

        if e.fmt_code == 0x52:
            img = decode_dxt1_entry(e, tbb_full, ts, out_dir, name, uncompressed)
        elif e.fmt_code == 0x54:
            img = decode_dxt5_entry(e, tbb_full, ts, out_dir, name, uncompressed)
        elif e.fmt_code == 0x7C:
            img = decode_ctx1_entry(e, tbb_full, ts, out_dir, name)
        else:
            print(f"    Skipped — unknown format 0x{e.fmt_code:02X}")
            continue

        decoded[e.index] = (img, e.fmt_code, e.width, e.height)
        print()

    print("\n" + "=" * 62)
    print("  Done.")
    print("=" * 62)


if __name__ == "__main__":
    args  = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {a for a in sys.argv[1:] if a.startswith("--")}

    # frozen = PyInstaller exe
    if getattr(sys, 'frozen', False):
        default_dir = os.path.dirname(sys.executable)
    else:
        default_dir = os.path.dirname(os.path.abspath(__file__))

    search_dir   = args[0] if len(args) > 0 else default_dir
    out_base_dir = args[1] if len(args) > 1 else "xenon2pc_out"
    uncompressed = "--compressed" not in flags

    pairs   = discover_pairs(search_dir)
    orphans = discover_ctrlbtns_like(search_dir)

    if not pairs and not orphans:
        print(f"No decodable .tbb files found in '{search_dir}'. Nothing to do.")
        sys.exit(0)

    # ctrlbtns-like .tbb files (no .thb, size % 16384 == 0)
    if orphans:
        print(f"Found {len(orphans)} ctrlbtns-like .tbb file(s) in '{search_dir}':")
        for stem, tbb_path, n_tex in orphans:
            print(f"  {stem}.tbb  ({n_tex} textures)")
        print()
        for stem, tbb_path, n_tex in orphans:
            orphan_out = os.path.join(out_base_dir, stem)
            process_ctrlbtns(tbb_path, orphan_out, stem=stem)
            print()

    # .thb/.tbb character pairs
    if pairs:
        print(f"Found {len(pairs)} character(s) in '{search_dir}':")
        for name, thb_path, tbb_path in pairs:
            print(f"  {name}  ({thb_path}, {tbb_path})")
        print()

        for name, thb_path, tbb_path in pairs:
            out_dir = os.path.join(out_base_dir, name)
            decode_all(
                name        = name,
                thb_path    = thb_path,
                tbb_path    = tbb_path,
                tstream_dir = search_dir,
                out_dir     = out_dir,
                uncompressed= uncompressed,
            )
            print()

    # warn about any .tbb that didn't get routed anywhere
    try:
        all_entries = sorted(os.listdir(search_dir))
    except OSError:
        all_entries = []

    paired_stems   = {name for name, _, _ in pairs}
    orphan_stems   = {stem for stem, _, _ in orphans}
    handled_stems  = paired_stems | orphan_stems

    for f in all_entries:
        if not f.lower().endswith(".tbb"):
            continue
        stem = os.path.splitext(f)[0]
        if stem not in handled_stems:
            tbb_path = os.path.join(search_dir, f)
            has_thb  = os.path.exists(os.path.join(search_dir, f"{stem}.thb"))
            size     = os.path.getsize(tbb_path)
            if has_thb:
                print(f"  WARNING: '{stem}.tbb' + '.thb' found but not decoded — "
                      f"check for a matching .oct that prevented routing. "
                      f"tbb size={size} ({size // _CTRLBTNS_BLOCK_BYTES if size % _CTRLBTNS_BLOCK_BYTES == 0 else 'not ctrlbtns-sized'})")
            else:
                print(f"  WARNING: '{stem}.tbb' found with no matching .thb — "
                      f"cannot decode without header file")
