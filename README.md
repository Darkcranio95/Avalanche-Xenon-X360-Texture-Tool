# Avalanche Texture Tool (X360)

A little tool for unpacking and repacking the Xbox 360 (Xenon) texture format used by Avalanche games(Octane engine). It pulls textures out of the `.thb` / `.tbb` / `.tstream` files into plain DDS + PNG you can actually edit, then packs your edits back into the 360 format.

## What it does

- **Extract:** `.thb` + `.tbb` (+ `.tstream`) → `.dds` and `.png`
- **Pack:** your edited `.dds` / `.png` → back into `.thb` / `.tbb` / `.tstream`

Supported texture formats:

| Format | Code | Notes |
| --- | --- | --- |
| DXT1 | `0x52` | 8 bytes/block |
| DXT5 | `0x54` | 16 bytes/block |
| CTX1 | `0x7C` | green + alpha, R and B come out 0 |
| ARGB8 | `0x86` | uncompressed, big-endian, can be multi-frame |

It also handles "ctrlbtns-like" sheets - those are standalone `.tbb` icon sheets (button prompts and stuff) that don't have a `.thb` header. They're 18 × 64×64 ARGB icons in a 4-quadrant swizzle and get detected separately.

## The files

There are three scripts and they call each other, so keep them in the same folder:

- **`xenon2pc.py`** — the decoder (360 → PC). Has all the unswizzle / detile logic. Can be run on its own from the command line.
- **`pc2xenon.py`** — the encoder (PC → 360). Reverse of the above. Uses the *original* `.thb` as a template so all the offsets and metadata stay correct — it only swaps the pixel data.
- **`Avalanche_TexTool_360_.py`** — the Tkinter GUI. This is the thing most people will run. The two big buttons just call `decode_all` / `repack_all` under the hood.

If `pc2xenon.py` isn't sitting next to the GUI, the PACK button just gets disabled (the EXTRACT side still works).

## Requirements

- Python 3.x (uses `list[tuple[...]]` type hints so you want 3.9+)
- [Pillow](https://pypi.org/project/Pillow/)

```bash
pip install pillow
```

Tkinter ships with most Python installs. On some Linux distros you might need `sudo apt install python3-tk`.

## How to use (GUI)

1. Grab a character `.zip` from the game. Copy the `.thb` / `.tbb` files into a folder. The `.tstream` files usually live in a separate `.tszip` folder — put those in there too.
2. Run the GUI:
   ```bash
   python Avalanche_TexTool_360_.py
   ```
3. Hit **EXTRACT**. It asks for the input folder (where your `.thb`/`.tbb` are), then an output folder. Results go into a `xenon2pc_out/` subfolder, one folder per character.
4. Edit the textures. **PNG is the one to edit** — that's what the packer prefers.
5. Hit **PACK**. Point it at that same `xenon2pc_out` folder, then at the folder with the *original* `.thb`/`.tbb` files (it needs those as templates). Output lands in `pc2xenon_out/`.

There's a **"PNG only"** checkbox on extract. Turn it on if you don't care about DDS — it skips writing the DDS files and building their mips, which is faster and saves disk. Repacking still works fine because the packer falls back to PNG when there's no DDS.

## How to use (command line)

You don't have to use the GUI. Both scripts run standalone:

```bash
# extract everything in a folder
python xenon2pc.py [search_dir] [out_base_dir] [--compressed]
(--compressed I don't really use but left in)

# repack
python pc2xenon.py [src_dir] [orig_dir] [out_dir]
```

For `xenon2pc.py`:
- `search_dir` — where the `.thb`/`.tbb`/`.tstream` files are (defaults to the script's folder)
- `out_base_dir` — output root, one subfolder per character (defaults to `./xenon2pc_out/`)
- `--compressed` — write raw DXT1 blocks instead of decoded RGBA. Smaller, but re-encoding later double-quantises, so probably don't.

## How it works (short version)

If you care about the swizzling stuff:

**Decode:** `tbb`/`tstream` slice → `swap16` (fixes the 360 big-endian words) → unswizzle from the Xenos tile order to linear → write DDS/PNG. ARGB8 skips the `swap16` and uses a pixel-level version of the same tiler. The tiling is Microsoft's `XGAddress2DTiledOffset`. Width gets aligned up to 32 blocks, which automatically gives you the 8192-byte minimum tile for small textures.

**Encode:** basically all of that in reverse. PNG/DDS → encode → reswizzle → `swap16` → back into the `tstream`/`tbb`. Mip chains get rebuilt with LANCZOS halving down to 4px. `mip0` goes to the `tstream`, `mip1+` go into the `tbb`.

Raw DXT1/DXT5 DDS `mip0` gets reused as-is so you don't recompress and lose quality.

## Known limitations / notes

- It's a v1.
- Detecting whether a `.tbb` is a real character pack vs. an icon sheet is heuristic-based (entry count, format codes, whether tstreams exist, size being a multiple of 16384). It mostly gets it right, but a weird file could get misrouted — the CLI prints a warning for any `.tbb` it couldn't place.
- An entry can claim it has a `.tstream` that isn't on disk. Older versions skipped these silently; now it warns instead.

## Links

- TS3 Discord: https://discord.gg/JFh2HPuJnX
- C2 Discord: https://discord.gg/NefJaKgkMV

## Credits

Tool by **Darkcranio** and some AI(this is a python practice piece for me). Format reverse-engineering, decode/encode logic.
