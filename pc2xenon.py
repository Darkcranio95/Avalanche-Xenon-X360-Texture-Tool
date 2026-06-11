#!/usr/bin/env python3
"""
pc2xenon.py - Xbox 360 (Xenon) texture pack encoder. Reverse of xenon2pc.py.

Takes the DDS/PNG files xenon2pc produced and re-encodes them back into the
360 .thb/.tbb/.tstream format. The original .thb is used as a template (all
metadata, offsets and format fields stay), only the pixel data in .tbb and
.tstream changes.

Usage:
    python3 pc2xenon.py [src_dir] [orig_dir] [out_dir]
      src_dir   xenon2pc output root (default: ./xenon2pc_out/)
                {name}/{name}_NN_out.dds      DXT1/DXT5/CTX1, RGBA
                {name}/{name}_NN_FF_out.dds   multi-texture / ARGB8 sub-frames
                {stem}/{icon}.dds             ctrlbtns icon sheets
      orig_dir  folder with the original .thb/.tbb/.tstream templates
                (default: script dir; the .thb is copied to out unchanged)
      out_dir   output (default: ./pc2xenon_out/)
                writes {name}.thb {name}.tbb {name}_N.tstream

Encode pipeline (reverse of xenon2pc):
    DXT1/CTX1: PNG/DDS -> encode -> reswizzle -> swap16 -> tstream/tbb
    ARGB8 (0x86): PNG -> big-endian ARGB -> reswizzle (no swap16) -> tbb
    ctrlbtns: DDS/PNG -> ARGB -> 4-quadrant reswizzle -> tbb

Source files: PNG is preferred (that's what you edit). If no PNG, falls back
to DDS. Raw DXT1/DXT5 DDS mip0 is reused as-is (no recompression).

Mip chain: mip0 from the source, mip1+ via LANCZOS halving down to 4px.
tstream entries: mip0 -> tstream, mip1+ -> tbb. tbb-only: all mips in tbb,
page-aligned. Multi-texture: mip-major (all face mip0s, then mip1s...).
"""

import os
import sys
import struct
import shutil
from dataclasses import dataclass
from typing import Optional
from PIL import Image


PAGE_SIZE = 4096   # Xenos page size

# one 64x64 ARGB block in a ctrlbtns-like .tbb
_CTRLBTNS_BLOCK_BYTES   = 16384
_CTRLBTNS_TEXTURE_COUNT = 18

# names for the 18-icon ctrlbtns.tbb sheet (matches xenon2pc)
CTRLBTNS_TEXTURE_NAMES = [
    "button_a", "button_y", "button_x", "button_b",
    "ltrigger", "rtrigger", "lbutton", "rbutton",
    "button_back", "button_start",
    "lstick", "rstick",
    "dpad", "dpadlr", "dpadud",
    "fonticon_gold", "fonticon_timer", "fonticon_bonus",
]


# ---- low-level helpers (kept in sync with xenon2pc) ----

def swap16(data: bytes) -> bytes:
    """Swap adjacent byte pairs (360 big-endian word fix)."""
    b = bytearray(data)
    for i in range(0, len(b) - 1, 2):
        b[i], b[i + 1] = b[i + 1], b[i]
    return bytes(b)


def _xg_address_2d_tiled_offset(x: int, y: int, blocks_wide: int,
                                block_bytes: int) -> int:
    """
    Microsoft XGAddress2DTiledOffset - same tiler xenon2pc uses to untile.
    Returns the storage element index (x block_bytes for the byte offset) for a
    block at (x, y). block_bytes: 8 DXT1/CTX1, 16 DXT5. Width is aligned up to
    32 blocks (gives the min tile pool).
    """
    log_bpp        = block_bytes.bit_length() - 1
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


# ---- reswizzle (inverse of xenon2pc's unswizzle_mip) ----

def reswizzle_mip(linear: bytes,
                  blocks_wide: int,
                  blocks_tall: Optional[int] = None,
                  storage_bits_x: Optional[int] = None,
                  block_bytes: int = 8) -> bytes:
    """
    Tile one mip level: linear row-major blocks -> Xenos tiled storage.
    Inverse of unswizzle_mip - writes each block to its XGAddress slot.

    blocks_wide     blocks per row    (width // 4)
    blocks_tall     blocks per column (height // 4); defaults to blocks_wide
    storage_bits_x  ignored (tiler handles min-tile alignment); kept for API
    block_bytes     8 DXT1/CTX1, 16 DXT5

    Output is swap16'd, ready to write into .tstream/.tbb.
    """
    if blocks_tall is None:
        blocks_tall = blocks_wide

    BLOCK         = block_bytes
    aligned_wide  = (blocks_wide + 31) & ~31
    aligned_tall  = (blocks_tall + 31) & ~31
    out           = bytearray(aligned_wide * aligned_tall * BLOCK)

    for cby in range(blocks_tall):
        for cbx in range(blocks_wide):
            slot    = _xg_address_2d_tiled_offset(cbx, cby, blocks_wide, BLOCK)
            dst_off = slot * BLOCK
            src_off = (cby * blocks_wide + cbx) * BLOCK
            out[dst_off : dst_off + BLOCK] = linear[src_off : src_off + BLOCK]

    return swap16(bytes(out))


# ---- ARGB8 reswizzle (0x86, inverse of unswizzle_argb8_frame) ----

def _argb8_tile_idx(tx: int, ty: int, ntx: int, nty: int) -> int:
    """Xenos ARGB8 macro-tile index. Interleaves ty/tx bits in pairs."""
    a = ntx.bit_length() - 1
    b = nty.bit_length() - 1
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


def reswizzle_argb8_frame(linear: bytes, width: int, height: int) -> bytes:
    """
    Reswizzle one ARGB8 frame: linear row-major -> Xenos tile order.
    Inverse of unswizzle_argb8_frame. No swap16 (ARGB8 is big-endian).
    """
    BPP  = 4
    tw   = 32
    th   = 8
    ntx  = width  // tw
    nty  = height // th
    out  = bytearray(width * height * BPP)
    lin  = memoryview(linear)

    # within-tile LUT per ty parity; same as decoder, src/dst roles swapped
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
                d = (tile_base + li) * BPP                          # write -> raw
                s = ((ty * th + py) * width + (tx * tw + px)) * BPP  # read <- linear
                out[d : d + BPP] = lin[s : s + BPP]

    return bytes(out)


def _image_to_argb_frame(img: Image.Image) -> bytes:
    """RGBA image -> big-endian ARGB bytes (A,R,G,B). No swap16."""
    rgba = img.convert("RGBA")
    w, h = rgba.size
    out  = bytearray(w * h * 4)
    for y in range(h):
        for x in range(w):
            r, g, b, a = rgba.getpixel((x, y))
            idx        = (y * w + x) * 4
            out[idx],   out[idx+1], out[idx+2], out[idx+3] = a, r, g, b
    return bytes(out)


def encode_argb8_multi_entry(e: "TexEntry", src_dir: str,
                              char_name: str, tbb: bytearray) -> int:
    """
    Re-encode a multi-frame ARGB8 container (0x86). Reverse of
    decode_argb8_multi_entry. N frames back-to-back, no padding:
    PNG -> RGBA -> big-endian ARGB -> reswizzle -> tbb.
    Sources: {char_name}_NN_FF_out.png. Returns frames encoded.
    """
    frame_bytes = e.width * e.height * 4
    if frame_bytes == 0:
        print(f"      WARNING: zero-size ARGB8 frame — skipping")
        return 0
    n_frames = e.tbb_size // frame_bytes
    if n_frames == 0:
        print(f"      WARNING: cannot infer ARGB8 frame count "
              f"(tbb_size=0x{e.tbb_size:x}, frame_bytes={frame_bytes}) — skipping")
        return 0

    encoded = 0
    for i in range(n_frames):
        stem   = f"{char_name}_{e.index:02d}_{i:02d}"
        result = load_source(src_dir, stem)
        if result is None:
            print(f"      [{i:02d}] source not found — frame unchanged")
            continue
        img, _ = result
        if img.size != (e.width, e.height):
            img = img.resize((e.width, e.height), Image.LANCZOS)
        argb_raw   = _image_to_argb_frame(img)
        reswizzled = reswizzle_argb8_frame(argb_raw, e.width, e.height)
        off = e.tbb_offset + i * frame_bytes
        tbb[off : off + frame_bytes] = reswizzled
        print(f"      [{i:02d}] encoded {stem}")
        encoded += 1

    print(f"      [{e.index:02d}] {encoded}/{n_frames} ARGB8 frames re-encoded")
    return encoded



# ---- DXT1 encoder ----

def _to565(r: int, g: int, b: int) -> int:
    return ((r >> 3) << 11) | ((g >> 2) << 5) | (b >> 3)


def _from565(v: int) -> tuple:
    return ((v >> 11) & 31) * 8, ((v >> 5) & 63) * 4, (v & 31) * 8


def _encode_dxt1_block(block_rgba: list) -> bytes:
    """
    16 RGBA tuples (4x4 block) -> 8-byte DXT1.
    Bounding-box endpoints in RGB. Opaque -> 4-colour (c0>c1); any alpha<128
    -> 3-colour + transparent (c0<=c1). Index bits: pixel[row][col] at
    row*8 + col*2.
    """
    rgb             = [(p[0], p[1], p[2]) for p in block_rgba]
    has_transparent = any(p[3] < 128 for p in block_rgba)

    rmin = min(p[0] for p in rgb); rmax = max(p[0] for p in rgb)
    gmin = min(p[1] for p in rgb); gmax = max(p[1] for p in rgb)
    bmin = min(p[2] for p in rgb); bmax = max(p[2] for p in rgb)

    c0 = _to565(rmax, gmax, bmax)
    c1 = _to565(rmin, gmin, bmin)

    if has_transparent:
        # 3-colour mode needs c0 <= c1
        if c0 > c1:
            c0, c1 = c1, c0
            rmax, rmin = rmin, rmax
            gmax, gmin = gmin, gmax
            bmax, bmin = bmin, bmax
    else:
        # 4-colour mode needs c0 > c1
        if c0 < c1:
            c0, c1 = c1, c0
            rmax, rmin = rmin, rmax
            gmax, gmin = gmin, gmax
            bmax, bmin = bmin, bmax
        # all pixels same 565 value -> force c0 > c1
        if c0 == c1:
            c0 = min(c0 + 1, 0xFFFF)

    # rebuild palette from the quantised endpoints so index search matches decode
    p0 = _from565(c0)
    p1 = _from565(c1)
    if not has_transparent:
        pal   = [p0, p1,
                 ((2*p0[0]+p1[0])//3, (2*p0[1]+p1[1])//3, (2*p0[2]+p1[2])//3),
                 ((p0[0]+2*p1[0])//3, (p0[1]+2*p1[1])//3, (p0[2]+2*p1[2])//3)]
        valid = [0, 1, 2, 3]
    else:
        pal   = [p0, p1,
                 ((p0[0]+p1[0])//2, (p0[1]+p1[1])//2, (p0[2]+p1[2])//2),
                 None]
        valid = [0, 1, 2]

    indices = 0
    for i, (r, g, b, a) in enumerate(block_rgba):
        if has_transparent and a < 128:
            idx = 3
        else:
            best = 0; best_d = 10**9
            for j in valid:
                pr, pg, pb = pal[j]
                d = (r-pr)**2 + (g-pg)**2 + (b-pb)**2
                if d < best_d:
                    best_d = d; best = j
            idx = best
        row, col = i // 4, i % 4
        indices |= idx << (row * 8 + col * 2)

    return struct.pack("<HHI", c0, c1, indices)


def encode_dxt1(img: Image.Image) -> bytes:
    """RGBA image -> linear DXT1 blocks. Padded to a 4x4 multiple first."""
    w, h  = img.size
    bw    = (w + 3) // 4
    bh    = (h + 3) // 4
    rgba  = img.convert("RGBA")
    # pad up to a full 4x4 grid
    if w % 4 or h % 4:
        padded = Image.new("RGBA", (bw * 4, bh * 4))
        padded.paste(rgba, (0, 0))
        rgba = padded
    pixels = list(rgba.getdata())
    pw     = bw * 4            # padded width
    out    = bytearray(bw * bh * 8)

    for by in range(bh):
        for bx in range(bw):
            block = [pixels[(by*4+row)*pw + (bx*4+col)]
                     for row in range(4) for col in range(4)]
            off   = (by * bw + bx) * 8
            out[off : off + 8] = _encode_dxt1_block(block)

    return bytes(out)


# ---- CTX1 encoder ----

def _encode_ctx1_block(block_rgba: list) -> bytes:
    """
    16 RGBA tuples -> 8-byte CTX1. Input: R=0, G=green, B=0, A=alpha.
    Block (pre-swap16): 0-1 endpoint0 (alpha0,green0), 2-3 endpoint1,
    4-7 indices (DXT1 layout). Compare key = (alpha<<8)|green.
    """
    ag   = [(p[3], p[1]) for p in block_rgba]          # (alpha, green)
    keys = [(a << 8) | g for a, g in ag]

    max_k = max(keys); min_k = min(keys)
    a0, g0 = (max_k >> 8) & 0xFF, max_k & 0xFF
    a1, g1 = (min_k >> 8) & 0xFF, min_k & 0xFF

    e0 = (a0 << 8) | g0
    e1 = (a1 << 8) | g1

    if e0 > e1:
        pal = [(a0, g0), (a1, g1),
               ((2*a0+a1+1)//3, (2*g0+g1+1)//3),
               ((a0+2*a1+1)//3, (g0+2*g1+1)//3)]
    else:
        pal = [(a0, g0), (a1, g1),
               ((a0+a1+1)//2, (g0+g1+1)//2), (0, 0)]

    indices = 0
    for i, (a, g) in enumerate(ag):
        best = 0; best_d = 10**9
        for j, (pa, pg) in enumerate(pal):
            d = (a-pa)**2 + (g-pg)**2
            if d < best_d:
                best_d = d; best = j
        row, col = i // 4, i % 4
        indices |= best << (row * 8 + col * 2)

    return bytes([a0, g0, a1, g1]) + struct.pack("<I", indices)


def encode_ctx1(img: Image.Image) -> bytes:
    """RGBA image (G=green, A=alpha, R=B=0) -> linear CTX1 blocks."""
    w, h  = img.size
    bw    = (w + 3) // 4
    bh    = (h + 3) // 4
    rgba  = img.convert("RGBA")
    if w % 4 or h % 4:
        padded = Image.new("RGBA", (bw*4, bh*4))
        padded.paste(rgba, (0, 0))
        rgba = padded
    pixels = list(rgba.getdata())
    pw     = bw * 4
    out    = bytearray(bw * bh * 8)

    for by in range(bh):
        for bx in range(bw):
            block = [pixels[(by*4+row)*pw + (bx*4+col)]
                     for row in range(4) for col in range(4)]
            off   = (by * bw + bx) * 8
            out[off : off + 8] = _encode_ctx1_block(block)

    return bytes(out)


# ---- DXT5 / BC3 encoder (0x54) ----

def _encode_dxt5_block(block_rgba: list) -> bytes:
    """
    16 RGBA tuples -> 16-byte DXT5 (PC layout, pre-swap16):
        0-1   alpha endpoints a0, a1
        2-7   3-bit alpha indices (48 bits LE)
        8-15  DXT1 colour block, always 4-colour (c0>c1)
    Alpha uses 8-value mode (a0>a1). reswizzle_mip does the swap16 to 360 order.
    """
    alphas = [p[3] for p in block_rgba]
    a0 = max(alphas)          # 8-value mode needs a0 > a1
    a1 = min(alphas)
    if a0 == a1:              # avoid equal endpoints
        if a0 > 0:
            a1 = a0 - 1
        else:
            a0 = 1

    alpha_pal = [a0, a1,
                 (6*a0 + 1*a1 + 3) // 7,
                 (5*a0 + 2*a1 + 3) // 7,
                 (4*a0 + 3*a1 + 3) // 7,
                 (3*a0 + 4*a1 + 3) // 7,
                 (2*a0 + 5*a1 + 3) // 7,
                 (1*a0 + 6*a1 + 3) // 7]

    alpha_bits = 0
    for i, a in enumerate(alphas):
        best = 0; best_d = 1 << 30
        for j, pa in enumerate(alpha_pal):
            d = (a - pa) * (a - pa)
            if d < best_d:
                best_d = d; best = j
        alpha_bits |= best << (i * 3)
    alpha_idx_bytes = alpha_bits.to_bytes(6, "little")

    # colour block: always 4-colour (c0>c1), bounding box in RGB
    rgb  = [(p[0], p[1], p[2]) for p in block_rgba]
    rmin = min(p[0] for p in rgb); rmax = max(p[0] for p in rgb)
    gmin = min(p[1] for p in rgb); gmax = max(p[1] for p in rgb)
    bmin = min(p[2] for p in rgb); bmax = max(p[2] for p in rgb)

    c0 = _to565(rmax, gmax, bmax)
    c1 = _to565(rmin, gmin, bmin)
    if c0 < c1:
        c0, c1 = c1, c0
    if c0 == c1:
        c0 = min(c0 + 1, 0xFFFF)

    p0 = _from565(c0)
    p1 = _from565(c1)
    pal = [p0, p1,
           ((2*p0[0]+p1[0])//3, (2*p0[1]+p1[1])//3, (2*p0[2]+p1[2])//3),
           ((p0[0]+2*p1[0])//3, (p0[1]+2*p1[1])//3, (p0[2]+2*p1[2])//3)]

    colour_idx = 0
    for i, (r, g, b, _a) in enumerate(block_rgba):
        best = 0; best_d = 1 << 30
        for j in range(4):
            pr, pg, pb = pal[j]
            d = (r-pr)**2 + (g-pg)**2 + (b-pb)**2
            if d < best_d:
                best_d = d; best = j
        row, col = i // 4, i % 4
        colour_idx |= best << (row * 8 + col * 2)

    return (bytes([a0, a1]) + alpha_idx_bytes
            + struct.pack("<HHI", c0, c1, colour_idx))


def encode_dxt5(img: Image.Image) -> bytes:
    """RGBA image -> linear DXT5 blocks."""
    w, h  = img.size
    bw    = (w + 3) // 4
    bh    = (h + 3) // 4
    rgba  = img.convert("RGBA")
    if w % 4 or h % 4:
        padded = Image.new("RGBA", (bw*4, bh*4))
        padded.paste(rgba, (0, 0))
        rgba = padded
    pixels = list(rgba.getdata())
    pw     = bw * 4
    out    = bytearray(bw * bh * 16)
    for by in range(bh):
        for bx in range(bw):
            block = [pixels[(by*4+row)*pw + (bx*4+col)]
                     for row in range(4) for col in range(4)]
            off   = (by * bw + bx) * 16
            out[off : off + 16] = _encode_dxt5_block(block)
    return bytes(out)


def _block_bytes_for(fmt_code: int) -> int:
    """16 for DXT5 (0x54), else 8 (DXT1/CTX1)."""
    return 16 if fmt_code == 0x54 else 8


# ---- ctrlbtns-like .tbb encoder (reverse of process_ctrlbtns) ----

def _rgba_to_argb(rgba_buf: bytearray) -> bytearray:
    """
    RGBA (R,G,B,A) -> ARGB (A,R,G,B). Reverse of _argb_to_rgba.
    Raw .tbb stores ARGB; decoded DDS is RGBA.
    """
    argb = bytearray(len(rgba_buf))
    for p in range(0, len(rgba_buf), 4):
        r, g, b, a  = rgba_buf[p], rgba_buf[p+1], rgba_buf[p+2], rgba_buf[p+3]
        argb[p]     = a
        argb[p + 1] = r
        argb[p + 2] = g
        argb[p + 3] = b
    return argb


def _reswizzle_ctrlbtns_block(linear: bytes) -> bytearray:
    """
    Reswizzle one 16384-byte ctrlbtns block (64x64 ARGB): linear row-major ->
    4-quadrant raw tile order. Inverse of _unswizzle_ctrlbtns_block (same
    address math, copy direction swapped).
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
                    dst = (chunk * 1024 + bin_row * 32 + bin_col) * 4   # write -> raw
                    src = ((quad_y * 32 + local_y) * W + (quad_x * 32 + local_x)) * 4  # read <- linear
                    out[dst : dst + 4] = linear[src : src + 4]
    return out


def rebuild_ctrlbtns(orig_tbb_path: str, src_dir: str,
                     stem: str, out_dir: str,
                     progress_callback=None) -> None:
    """
    Re-encode a ctrlbtns-like .tbb from source DDS/PNG. Reverse of
    process_ctrlbtns. Per icon (search: {icon}_out.png/.dds, {icon}.png/.dds):
    RGBA -> ARGB -> reswizzle -> write. Slots with no source keep the original.
    Naming: ctrlbtns+18 -> CTRLBTNS_TEXTURE_NAMES, else {stem}_{i:02d}.
    """
    os.makedirs(out_dir, exist_ok=True)

    with open(orig_tbb_path, "rb") as fh:
        orig_data = fh.read()

    n_textures = len(orig_data) // _CTRLBTNS_BLOCK_BYTES
    if n_textures == 0:
        print(f"  WARNING: {os.path.basename(orig_tbb_path)} too small — skipping")
        return

    if len(orig_data) % _CTRLBTNS_BLOCK_BYTES != 0:
        print(f"  WARNING: {os.path.basename(orig_tbb_path)} size {len(orig_data)} "
              f"not a clean multiple of {_CTRLBTNS_BLOCK_BYTES} — "
              f"trailing bytes preserved unchanged")

    if stem == "ctrlbtns" and n_textures == _CTRLBTNS_TEXTURE_COUNT:
        tex_names = CTRLBTNS_TEXTURE_NAMES
    elif stem:
        tex_names = [f"{stem}_{i:02d}" for i in range(n_textures)]
    else:
        tex_names = [f"texture_{i:02d}" for i in range(n_textures)]

    tbb = bytearray(orig_data)

    print("=" * 62)
    print(f"  pc2xenon — {os.path.basename(orig_tbb_path)}  "
          f"({n_textures} textures, 64×64 ARGB, ctrlbtns-like)")
    print(f"  Output dir: {out_dir}")
    print("=" * 62)

    encoded = 0
    _n_tex = len(tex_names)
    for i, icon_name in enumerate(tex_names):
        if progress_callback:
            progress_callback(i + 1, _n_tex)
        result = load_source(src_dir, icon_name)
        if result is None:
            print(f"  [{i:02d}] {icon_name} — no source found, unchanged")
            continue

        img, _ = result
        if img.size != (64, 64):
            img = img.resize((64, 64), Image.LANCZOS)

        rgba_buf = bytearray(img.convert("RGBA").tobytes())
        argb_buf = _rgba_to_argb(rgba_buf)
        raw_blk  = _reswizzle_ctrlbtns_block(bytes(argb_buf))
        off      = i * _CTRLBTNS_BLOCK_BYTES
        tbb[off : off + _CTRLBTNS_BLOCK_BYTES] = raw_blk
        print(f"  [{i:02d}] {icon_name} — encoded")
        encoded += 1

    out_path = os.path.join(out_dir, f"{stem}.tbb")
    with open(out_path, "wb") as fh:
        fh.write(tbb)

    changed = sum(1 for a, b in zip(orig_data, tbb) if a != b)
    print(f"  Written → {out_path}  ({len(tbb):,} bytes, "
          f"{encoded}/{n_textures} updated, {changed:,} bytes changed)")
    print("=" * 62)



# ---- DDS / mip helpers ----

def _from565_tuple(v: int) -> tuple:
    return ((v>>11)&31)*8, ((v>>5)&63)*4, (v&31)*8


def _dxt1_to_image(dxt: bytes, w: int, h: int) -> Image.Image:
    """Minimal DXT1 decode, for reading DXT1 DDS sources."""
    img = Image.new("RGBA", (w, h))
    bw  = (w+3)//4; bh = (h+3)//4
    for by in range(bh):
        for bx in range(bw):
            blk  = dxt[(by*bw+bx)*8 : (by*bw+bx+1)*8]
            c0, c1 = struct.unpack_from("<HH", blk)
            idx    = struct.unpack_from("<I", blk, 4)[0]
            p0 = _from565_tuple(c0); p1 = _from565_tuple(c1)
            if c0 > c1:
                pal = [p0+(255,), p1+(255,),
                       tuple((2*p0[i]+p1[i])//3 for i in range(3))+(255,),
                       tuple((p0[i]+2*p1[i])//3 for i in range(3))+(255,)]
            else:
                pal = [p0+(255,), p1+(255,),
                       tuple((p0[i]+p1[i])//2 for i in range(3))+(255,),
                       (0, 0, 0, 0)]
            for row in range(4):
                for col in range(4):
                    px, py = bx*4+col, by*4+row
                    if px < w and py < h:
                        img.putpixel((px, py), pal[(idx>>(row*8+col*2))&3])
    return img


def _load_dds(path: str) -> tuple:
    """
    Load a DDS. Returns (PIL image, raw_dxt1_or_dxt5_or_None).
    DXT1: (decoded RGBA, raw bytes) - raw kept for zero-loss mip0 passthrough.
    DXT5: (blank image, raw bytes). RGBA: (image, None).
    """
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"DDS ":
        raise ValueError(f"Not a DDS file: {path}")

    h         = struct.unpack_from("<I", data, 12)[0]
    w         = struct.unpack_from("<I", data, 16)[0]
    pf_flags  = struct.unpack_from("<I", data, 80)[0]

    if pf_flags & 0x4:   # DDPF_FOURCC
        if data[84:88] == b"DXT1":
            raw = data[128 : 128 + (w//4)*(h//4)*8]
            return _dxt1_to_image(raw, w, h), raw
        if data[84:88] == b"DXT5":
            # raw DXT5 (--compressed mode). Not decoded for preview; raw kept
            # for zero-loss passthrough.
            raw = data[128 : 128 + (w//4)*(h//4)*16]
            return Image.new("RGBA", (w, h)), raw

    # uncompressed RGBA
    img = Image.frombytes("RGBA", (w, h), data[128 : 128 + w*h*4])
    return img, None


def load_source(src_dir: str, stem: str) -> Optional[tuple]:
    """
    Find and load a source image for one texture entry. PNG preferred (that's
    what you edit). Search order:
        {stem}_out.png, {stem}.png, {stem}_out.dds, {stem}.dds
    Returns (PIL image, raw_or_None) or None. raw is non-None only for raw
    DXT1/DXT5 DDS, reused for mip0 to skip a recompression round-trip.
    """
    for suffix in (f"{stem}_out.png", f"{stem}.png",
                   f"{stem}_out.dds", f"{stem}.dds"):
        path = os.path.join(src_dir, suffix)
        if not os.path.exists(path):
            continue
        if path.lower().endswith(".png"):
            return Image.open(path).convert("RGBA"), None
        else:
            return _load_dds(path)
    return None


# ---- THB parsing (same as xenon2pc) ----

@dataclass
class TexEntry:
    index:       int
    meta_offset: int
    tbb_offset:  int
    tbb_size:    int
    fmt_code:    int    # 0x52 DXT1 | 0x7C CTX1
    width:       int
    height:      int
    has_tstream: bool


def parse_thb(thb_path: str) -> list:
    with open(thb_path, "rb") as f:
        data = f.read()
    count = struct.unpack(">I", data[0:4])[0]
    raw   = [struct.unpack(">III", data[4+i*12 : 4+i*12+12]) for i in range(count)]
    out   = []
    for i, (f1, f2, f3) in enumerate(raw):
        tbb_size   = raw[i+1][1] - f2 if i < count-1 else f3
        meta       = struct.unpack(">14I", data[f1 : f1+56])
        width      = (meta[9] & 0x1FFF) + 1
        height     = ((meta[9] >> 13) & 0x1FFF) + 1
        has_stream = bool(meta[13])
        out.append(TexEntry(i, f1, f2, tbb_size, meta[8], width, height, has_stream))
    return out


# ---- mip chain ----

def _page_align(n: int) -> int:
    return ((n + PAGE_SIZE - 1) // PAGE_SIZE) * PAGE_SIZE


def build_mip_chain(img: Image.Image, fmt_code: int) -> list:
    """
    Encode a full mip chain from an RGBA image. Halves with LANCZOS down to
    4px (1 block). Returns [mip0_blocks, mip1_blocks, ...] of encoded bytes.
    """
    if fmt_code == 0x52:
        encoder = encode_dxt1
    elif fmt_code == 0x54:
        encoder = encode_dxt5
    else:
        encoder = encode_ctx1
    mips    = [img]
    w, h    = img.size
    while w > 4 or h > 4:
        w = max(4, w // 2)
        h = max(4, h // 2)
        mips.append(mips[-1].resize((w, h), Image.LANCZOS))
    return [encoder(m) for m in mips]


# ---- tstream writer ----

def write_tstream(mip0_linear: bytes, e: TexEntry, out_path: str,
                  block_bytes: int = 8) -> None:
    """
    Reswizzle mip0 and write the tstream file (just mip0, no padding/mip1).
    """
    bw   = e.width  // 4
    bh   = e.height // 4
    data = reswizzle_mip(mip0_linear, bw, bh, block_bytes=block_bytes)
    with open(out_path, "wb") as f:
        f.write(data)
    print(f"      tstream → {out_path}  ({len(data):,} bytes)")


# ---- TBB patchers ----

def patch_tbb_tstream_entry(mip_chain: list, e: TexEntry, tbb: bytearray,
                            block_bytes: int = 8) -> None:
    """
    Write mip1+ for a tstream entry into the TBB. mip1 starts at tbb_offset,
    later levels page-aligned after each. (mip0 lives in the tstream.)
    """
    bw0    = e.width  // 4
    bh0    = e.height // 4
    cursor = e.tbb_offset

    for level, linear in enumerate(mip_chain[1:], start=1):
        bw = max(1, bw0 >> level)
        bh = max(1, bh0 >> level)
        swizzled = reswizzle_mip(linear, bw, bh, block_bytes=block_bytes)

        end = cursor + len(swizzled)
        if end > e.tbb_offset + e.tbb_size:
            print(f"      NOTE: mip{level} ({len(swizzled):,} B) exceeds tbb_size "
                  f"({e.tbb_size:,} B) — chain truncated at mip{level-1}")
            break

        tbb[cursor : end] = swizzled
        cursor = _page_align(end)

    print(f"      TBB mips 1..{len(mip_chain)-1} @ 0x{e.tbb_offset:06x}  "
          f"({cursor - e.tbb_offset:,} bytes used of {e.tbb_size:,})")


def patch_tbb_only_entry(mip_chain: list, e: TexEntry, tbb: bytearray,
                         block_bytes: int = 8) -> None:
    """
    Write all mips for a tbb-only entry. Each level is a page-aligned pool
    starting at tbb_offset (mip0 first, then mip1, ...).
    """
    bw0    = e.width  // 4
    bh0    = e.height // 4
    cursor = e.tbb_offset

    for level, linear in enumerate(mip_chain):
        bw    = max(1, bw0 >> level)
        bh    = max(1, bh0 >> level)
        swizzled = reswizzle_mip(linear, bw, bh, block_bytes=block_bytes)

        end = cursor + len(swizzled)
        if end > e.tbb_offset + e.tbb_size:
            print(f"      NOTE: mip{level} ({len(swizzled):,} B) exceeds tbb_size "
                  f"({e.tbb_size:,} B) — chain truncated at mip{level-1}")
            break

        tbb[cursor : end] = swizzled
        cursor = _page_align(end)

    print(f"      TBB mips 0..{len(mip_chain)-1} @ 0x{e.tbb_offset:06x}  "
          f"({cursor - e.tbb_offset:,} bytes used of {e.tbb_size:,})")


# ---- multi-texture container (6-face cubemap, mip-major) ----

def patch_multi_tbb_entry(e: TexEntry, src_dir: str,
                           char_name: str, tbb: bytearray) -> None:
    """
    Re-encode a 6-face cubemap container, all stored mip levels (so an edit
    holds at distance, not just up close).

    Layout (mip-major): [f0 m0][f1 m0]...[f5 m0][f0 m1]...
    Every level uses the same min-tile slot as mip0 (slot = aligned per face);
    lower levels just leave more of the slot zero-padded.
    Levels stored = tbb_size / (6 * slot). For each face the LANCZOS chain is
    regenerated and each level encoded into its [level][face] slot.
    """
    CUBEMAP_FACES = 6
    bw0          = e.width  // 4
    bh0          = e.height // 4
    block_bytes  = 16 if e.fmt_code == 0x54 else 8
    # 32-block-aligned min-tile slot per face (8192 for 8-byte, 16384 for DXT5).
    # must match decode_multi_tbb_entry or faces/mips land at wrong offsets.
    slot         = ((bw0 + 31) & ~31) * ((bh0 + 31) & ~31) * block_bytes

    n_faces = CUBEMAP_FACES
    if e.tbb_size < n_faces * slot:
        n_faces = max(1, e.tbb_size // slot)

    # stored mip levels = how many 6-face groups fit
    n_levels = max(1, e.tbb_size // (n_faces * slot))

    # encoder matching the entry format
    if e.fmt_code == 0x54:
        encoder = encode_dxt5
    elif e.fmt_code == 0x7C:
        encoder = encode_ctx1
    else:
        encoder = encode_dxt1

    patched = 0
    for i in range(n_faces):
        stem   = f"{char_name}_{e.index:02d}_{i:02d}"
        result = load_source(src_dir, stem)
        if result is None:
            print(f"      [{e.index:02d}:{i:02d}] source not found — face unchanged")
            continue
        img, raw_dxt1 = result
        if img.size != (e.width, e.height):
            img = img.resize((e.width, e.height), Image.LANCZOS)

        # build the LANCZOS chain for this face, one level per stored slot
        w, h = e.width, e.height
        for level in range(n_levels):
            if level == 0 and raw_dxt1 is not None and e.fmt_code != 0x54:
                linear = raw_dxt1                       # reuse raw DXT1/CTX1 mip0
            else:
                lvl_img = img if level == 0 else img.resize(
                    (max(4, w), max(4, h)), Image.LANCZOS)
                linear  = encoder(lvl_img)
            bw, bh   = max(1, w // 4), max(1, h // 4)
            swizzled = reswizzle_mip(linear, bw, bh, block_bytes=block_bytes)
            off      = e.tbb_offset + (level * n_faces + i) * slot
            tbb[off : off + slot] = swizzled[:slot].ljust(slot, b"\x00")
            w = max(4, w // 2)
            h = max(4, h // 2)

        patched += 1
        print(f"      [{e.index:02d}:{i:02d}] encoded {stem} ({n_levels} mip level(s))")

    print(f"      [{e.index:02d}] {patched}/{n_faces} faces re-encoded "
          f"({n_levels} mip level(s), {slot} B/slot)")


# ---- per-character rebuild ----

def rebuild_character(name:        str,
                      thb_path:    str,
                      tbb_path:    str,
                      tstream_dir: str,
                      src_dir:     str,
                      out_dir:     str,
                      progress_callback=None) -> None:
    """Rebuild .thb/.tbb/.tstream for one character."""
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 64)
    print(f"  pc2xenon v3 — character: {name}")
    print(f"  src_dir : {src_dir}")
    print(f"  out_dir : {out_dir}")
    print("=" * 64)

    entries = parse_thb(thb_path)
    print(f"\n[parse] {thb_path}  ({len(entries)} entries)")

    with open(tbb_path, "rb") as f:
        orig_tbb = f.read()
    tbb = bytearray(orig_tbb)
    print(f"[load]  {tbb_path}  ({len(tbb):,} bytes)\n")

    fmt_name = {0x52: "DXT1", 0x54: "DXT5", 0x7C: "CTX1", 0x86: "ARGB8"}
    encoded  = 0
    skipped  = 0

    _n_entries = len(entries)
    for _ei, e in enumerate(entries):
        if progress_callback:
            progress_callback(_ei + 1, _n_entries)
        fmtstr = fmt_name.get(e.fmt_code, f"0x{e.fmt_code:02X}")

        if not e.has_tstream:
            # ARGB8 multi-frame (0x86) - check before the DXT1/CTX1 multi check
            if e.fmt_code == 0x86:
                frame_bytes = e.width * e.height * 4
                n_frames    = e.tbb_size // frame_bytes if frame_bytes else 0
                print(f"  [{e.index:02d}] {fmtstr}  {e.width}×{e.height}×{n_frames}"
                      f"  (ARGB8 multi-frame)")
                encode_argb8_multi_entry(e, src_dir, name, tbb)
                print()
                encoded += 1
                continue

            # DXT1/CTX1 multi-texture (6-face cubemap)
            bw_e         = e.width // 4
            bh_e         = e.height // 4
            block_bytes  = 16 if e.fmt_code == 0x54 else 8
            # 32-block-aligned min tile (8192 for 8-byte, 16384 for DXT5)
            mip0_storage = ((bw_e + 31) & ~31) * ((bh_e + 31) & ~31) * block_bytes
            faces_fit    = e.tbb_size // mip0_storage
            if faces_fit >= 6:
                print(f"  [{e.index:02d}] {fmtstr}  {e.width}×{e.height}×6"
                      f"  (multi-texture cubemap)")
                patch_multi_tbb_entry(e, src_dir, name, tbb)
                print()
                encoded += 1
                continue

        # ---- find source image ----
        stem   = f"{name}_{e.index:02d}"
        result = load_source(src_dir, stem)

        if result is None:
            bits_x = (e.width  // 4).bit_length() - 1
            bits_y = (e.height // 4).bit_length() - 1
            print(f"  [{e.index:02d}] {fmtstr}  {e.width}×{e.height}"
                  f"  bits_x={bits_x}  — no source found, entry unchanged")
            print()
            skipped += 1
            continue

        img, raw_dxt1 = result
        block_bytes = _block_bytes_for(e.fmt_code)
        bits_x  = (e.width  // 4).bit_length() - 1
        bits_y  = (e.height // 4).bit_length() - 1
        src_tag = (f"{name}_{e.index}.tstream" if e.has_tstream
                   else f"tbb[0x{e.tbb_offset:06x}]")
        print(f"  [{e.index:02d}] {fmtstr}  {e.width}×{e.height}"
              f"  bits_x={bits_x} bits_y={bits_y} bpb={block_bytes}  → {src_tag}")

        # ---- build mip chain ----
        # mip0: reuse raw blocks when the DDS already holds raw DXT1/DXT5
        # (no recompression); else encode from RGBA. mip1+: always LANCZOS.
        raw_passthrough = (raw_dxt1 is not None and e.fmt_code in (0x52, 0x54))
        mip_chain   = build_mip_chain(img, e.fmt_code)
        mip0_linear = raw_dxt1 if raw_passthrough else mip_chain[0]

        # ---- write ----
        if e.has_tstream:
            ts_out = os.path.join(out_dir, f"{name}_{e.index}.tstream")
            write_tstream(mip0_linear, e, ts_out, block_bytes=block_bytes)
            patch_tbb_tstream_entry(mip_chain, e, tbb, block_bytes=block_bytes)
        else:
            patch_tbb_only_entry(mip_chain, e, tbb, block_bytes=block_bytes)

        src_note = "raw passthrough" if raw_passthrough else "re-encoded"
        print(f"      mip0: {src_note}  |  {len(mip_chain)} levels total")
        print()
        encoded += 1

    # ---- write patched TBB ----
    out_tbb = os.path.join(out_dir, f"{name}.tbb")
    with open(out_tbb, "wb") as f:
        f.write(tbb)
    changed = sum(1 for a, b in zip(orig_tbb, tbb) if a != b)
    print(f"[write] TBB → {out_tbb}  ({len(tbb):,} bytes, {changed:,} bytes changed)")

    # ---- copy THB unchanged ----
    out_thb = os.path.join(out_dir, f"{name}.thb")
    shutil.copy2(thb_path, out_thb)
    print(f"[copy]  THB → {out_thb}  (metadata preserved)")

    print(f"\n  {encoded} entries re-encoded, {skipped} skipped (no source)")
    print("\n" + "=" * 64)
    print("  Done.")
    print("=" * 64)
    return encoded, skipped


# ---- character discovery (same as xenon2pc) ----

def _thb_maps_tbb(thb_path: str, tbb_path: str,
                  orig_dir: str, stem: str) -> bool:
    """
    True if {stem}.thb really describes {stem}.tbb as a character pack
    (-> rebuild_character, not the ctrlbtns path). Checks: >= 2 entries,
    every tbb_offset inside the .tbb, >= 80% known formats, and looks like a
    pack (>= 32 entries or matching tstreams). See xenon2pc._thb_maps_tbb.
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
        os.path.exists(os.path.join(orig_dir, f"{stem}_{e.index}.tstream"))
        for e in entries)
    return len(entries) >= 32 or has_ts


def discover_pairs(orig_dir: str, warnings: list = None) -> list:
    """
    Find .thb/.tbb pairs in orig_dir, skipping stems that go to
    discover_ctrlbtns_like (have a .oct AND tbb size % 16384 == 0).
    If warnings (a list) is passed, integrity problems are appended to it too.
    """
    results = []
    try:
        entries = sorted(os.listdir(orig_dir))
    except OSError as exc:
        msg = f"cannot list '{orig_dir}': {exc}"
        print(f"ERROR: {msg}")
        if warnings is not None:
            warnings.append(msg)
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
    tbb_stems = {
        os.path.splitext(f)[0]
        for f in entries
        if f.lower().endswith(".tbb")
    }

    for name in sorted(thb_stems):
        tbb_path = os.path.join(orig_dir, f"{name}.tbb")
        # skip only if it'll be handled as a ctrlbtns sheet: .oct present AND
        # tbb size a clean multiple of _CTRLBTNS_BLOCK_BYTES
        thb_path = os.path.join(orig_dir, f"{name}.thb")
        if name in oct_stems:
            try:
                tbb_size = os.path.getsize(tbb_path)
            except OSError:
                tbb_size = -1
            if (tbb_size > 0 and tbb_size % _CTRLBTNS_BLOCK_BYTES == 0
                    and not _thb_maps_tbb(thb_path, tbb_path, orig_dir, name)):
                continue   # handled by discover_ctrlbtns_like

        if not os.path.exists(tbb_path):
            msg = f"'{name}.thb' found but '{name}.tbb' missing — skipped"
            print(f"  WARNING: {msg}")
            if warnings is not None:
                warnings.append(msg)
            continue
        results.append((name, thb_path, tbb_path))

    # a .tbb with no sibling .thb can't be paired -> warn so it isn't lost
    for name in sorted(tbb_stems - thb_stems - oct_stems):
        msg = f"'{name}.tbb' found but no '{name}.thb' — not packable as a character"
        print(f"  WARNING: {msg}")
        if warnings is not None:
            warnings.append(msg)

    return results


def discover_ctrlbtns_like(orig_dir: str) -> list:
    """
    Find ctrlbtns-like .tbb icon sheets in orig_dir. Either rule is enough:
      1. has a matching .oct
      2. no matching .thb AND size is a non-zero multiple of 16384
    Returns (stem, tbb_path, n_textures), sorted.
    """
    results = []
    try:
        entries = sorted(os.listdir(orig_dir))
    except OSError as exc:
        print(f"ERROR: cannot list '{orig_dir}': {exc}")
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
        stem    = os.path.splitext(f)[0]
        has_oct = stem in oct_stems
        has_thb = stem in thb_stems
        if has_thb and not has_oct:
            continue
        tbb_path = os.path.join(orig_dir, f)
        if has_thb and _thb_maps_tbb(
                os.path.join(orig_dir, f"{stem}.thb"),
                tbb_path, orig_dir, stem):
            continue   # real character pack -> rebuild_character
        try:
            size = os.path.getsize(tbb_path)
        except OSError:
            continue
        if size > 0 and size % _CTRLBTNS_BLOCK_BYTES == 0:
            results.append((stem, tbb_path, size // _CTRLBTNS_BLOCK_BYTES))

    return results


# ---- CLI ----

def repack_all(src_dir: str, orig_dir: str, out_base: str,
               progress_callback=None) -> dict:
    """
    Repack modded DDS/PNG in src_dir back to .thb/.tbb/.tstream.

    src_dir           modded textures (xenon2pc_out; per-char subfolders or flat)
    orig_dir          original .thb/.tbb/.tstream templates
    out_base          where to write the new packed files
    progress_callback optional fn(item_name, tex_done, tex_total)

    Returns a summary dict:
        characters, ctrlbtns, encoded, skipped (ints),
        warnings (list[str]), nothing (bool - True if nothing re-encodable)
    """
    warnings = []
    pairs   = discover_pairs(orig_dir, warnings)
    orphans = discover_ctrlbtns_like(orig_dir)

    # ---- scope to what was actually extracted ----
    # if src_dir has per-char subfolders, only repack those (stops a
    # multi-char orig_dir from dragging in every other .tbb). flat src dirs
    # fall through unchanged.
    try:
        subdirs = {d for d in os.listdir(src_dir)
                   if os.path.isdir(os.path.join(src_dir, d))}
    except OSError:
        subdirs = set()

    if subdirs:
        kept_pairs   = [p for p in pairs   if p[0] in subdirs]
        kept_orphans = [o for o in orphans if o[0] in subdirs]
        for name, _, _ in pairs:
            if name not in subdirs:
                print(f"  [scope] '{name}' has no folder in src — ignored")
        for stem, _, _ in orphans:
            if stem not in subdirs:
                print(f"  [scope] '{stem}' has no folder in src — ignored")
        pairs, orphans = kept_pairs, kept_orphans

    summary = {"characters": 0, "ctrlbtns": 0, "encoded": 0,
               "skipped": 0, "warnings": warnings, "nothing": False}

    if not pairs and not orphans:
        msg = (f"No matching characters to pack: src folder has no subfolder "
               f"matching any .thb/.tbb in '{orig_dir}'.")
        print(msg)
        warnings.append(msg)
        summary["nothing"] = True
        return summary

    def _make_cb(item_name):
        if not progress_callback:
            return None
        return lambda d, t: progress_callback(item_name, d, t)

    # ctrlbtns-like .tbb files
    if orphans:
        print(f"Found {len(orphans)} ctrlbtns-like .tbb file(s) in '{orig_dir}':")
        for stem, tbb_path, n_tex in orphans:
            print(f"  {stem}.tbb  ({n_tex} textures)")
        print()
        for stem, tbb_path, n_tex in orphans:
            orphan_src = os.path.join(src_dir, stem)
            if not os.path.isdir(orphan_src):
                orphan_src = src_dir
            out_dir = os.path.join(out_base, stem)
            rebuild_ctrlbtns(tbb_path, orphan_src, stem, out_dir,
                             progress_callback=_make_cb(stem))
            summary["ctrlbtns"] += 1
            print()

    # .thb/.tbb character pairs
    if pairs:
        print(f"Found {len(pairs)} character(s) in '{orig_dir}':")
        for name, _, _ in pairs:
            print(f"  {name}")
        print()

        for name, thb_path, tbb_path in pairs:
            # decoded files: src_dir/{name}/ first, then flat src_dir/
            char_src = os.path.join(src_dir, name)
            if not os.path.isdir(char_src):
                char_src = src_dir
            out_dir = os.path.join(out_base, name)

            result = rebuild_character(
                name        = name,
                thb_path    = thb_path,
                tbb_path    = tbb_path,
                tstream_dir = orig_dir,
                src_dir     = char_src,
                out_dir     = out_dir,
                progress_callback=_make_cb(name),
            )
            summary["characters"] += 1
            if result:
                enc, skp = result
                summary["encoded"] += enc
                summary["skipped"] += skp
            print()

    return summary


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]

    # defaults: decoded DDS from ./xenon2pc_out/, templates from the script dir
    if getattr(sys, "frozen", False):
        script_dir = os.path.dirname(sys.executable)
    else:
        script_dir = os.path.dirname(os.path.abspath(__file__))

    src_dir  = args[0] if len(args) > 0 else "xenon2pc_out"
    orig_dir = args[1] if len(args) > 1 else script_dir
    out_base = args[2] if len(args) > 2 else "pc2xenon_out"

    repack_all(src_dir, orig_dir, out_base)

