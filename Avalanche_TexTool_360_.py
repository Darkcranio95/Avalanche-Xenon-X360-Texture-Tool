import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import os
import sys
import webbrowser
from PIL import Image, ImageTk

from xenon2pc import (decode_all, discover_pairs,
                      discover_ctrlbtns_like, process_ctrlbtns)
try:
    from pc2xenon import repack_all
except ImportError:
    # pc2xenon not next to us -> pack button disabled
    repack_all = None

def get_base_dir():
    """Folder the program lives in (handles .py and frozen .exe)."""
    if getattr(sys, 'frozen', False):
        return os.path.dirname(sys.executable)
    else:
        return os.path.dirname(os.path.abspath(__file__))

def resource_path(relative_path):
    """Path to a bundled resource. Works in dev and under PyInstaller."""
    try:
        base_path = sys._MEIPASS   # PyInstaller temp dir
    except Exception:
        base_path = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base_path, relative_path)

def extract_textures():
    search_dir = filedialog.askdirectory(title="Select folder with .thb + .tbb files")
    if not search_dir:
        return

    chosen_dir = filedialog.askdirectory(title="Select output folder", initialdir=get_base_dir())
    if not chosen_dir:
        return
    # make xenon2pc_out under the chosen folder, one subfolder per char
    out_dir = os.path.join(chosen_dir, "xenon2pc_out")
    os.makedirs(out_dir, exist_ok=True)

    pairs   = discover_pairs(search_dir)
    orphans = discover_ctrlbtns_like(search_dir)   # icon sheets w/o a .thb
    if not pairs and not orphans:
        messagebox.showwarning("No files found", 
            f"No .thb/.tbb pairs found in:\n{search_dir}")
        return

    status_label = tk.Label(progress_area, text="", font=("Arial", 11, "bold"),
                            bg="#4A4A4A", fg="white")
    status_label.pack(pady=(6, 0))
    progress = ttk.Progressbar(progress_area, length=400, mode='determinate')
    progress.pack(pady=(2, 10))
    root.update()

    total = len(pairs) + len(orphans)
    success_count = 0
    failures = []   # (name, reason)

    for i, (name, thb, tbb) in enumerate(pairs):
        status_label['text'] = name
        progress['value'] = 0
        root.update()

        def on_tex(done, tex_total, _n=name):
            progress['value'] = (done / tex_total) * 100 if tex_total else 100
            root.update()

        try:
            char_out_dir = os.path.join(out_dir, name)

            decode_all(
                name=name,
                thb_path=thb,
                tbb_path=tbb,
                tstream_dir=search_dir,
                out_dir=char_out_dir,
                uncompressed=True,
                progress_callback=on_tex,
                png_only=png_only_var.get()
            )
            success_count += 1
        except Exception as e:
            print(f"Error decoding {name}: {e}")
            failures.append((name, str(e)))

        progress['value'] = 100
        root.update()

    # ctrlbtns-like icon sheets: no .thb, so decode_all can't handle them.
    # Use process_ctrlbtns instead (extract used to skip these).
    for stem, tbb_path, n_tex in orphans:
        status_label['text'] = stem
        progress['value'] = 0
        root.update()
        try:
            ctrl_out_dir = os.path.join(out_dir, stem)
            process_ctrlbtns(tbb_path, ctrl_out_dir, stem, png_only=png_only_var.get())
            success_count += 1
        except Exception as e:
            print(f"Error decoding {stem}: {e}")
            failures.append((stem, str(e)))
        progress['value'] = 100
        root.update()

    status_label.destroy()
    progress.destroy()

    msg = f"Extraction complete!\nSuccessfully processed {success_count}/{total} texture packs."
    if failures:
        shown = failures[:12]
        extra = len(failures) - len(shown)
        flines = "\n".join(f"  • {n}: {r}" for n, r in shown)
        if extra > 0:
            flines += f"\n  • …and {extra} more"
        messagebox.showwarning(
            "Extraction finished — with errors",
            msg + f"\n\n{len(failures)} pack(s) FAILED:\n" + flines)
    else:
        messagebox.showinfo("Done", msg)

def show_features():
    """Popup with the Discord links and a short how-to."""
    win = tk.Toplevel(root)
    win.title("Features")
    win.configure(bg="#4A4A4A")
    win.resizable(False, False)
    win.transient(root)
    win.grab_set()

    pad = tk.Frame(win, bg="#4A4A4A")
    pad.pack(fill="both", expand=True, padx=20, pady=16)

    def heading(txt):
        tk.Label(pad, text=txt, font=("Arial", 13, "bold"),
                 bg="#4A4A4A", fg="white", anchor="w",
                 justify="left").pack(fill="x", pady=(8, 2))

    def body(txt):
        tk.Label(pad, text=txt, font=("Arial", 10),
                 bg="#4A4A4A", fg="#dddddd", anchor="w",
                 justify="left", wraplength=520).pack(fill="x", pady=(0, 2))

    def link(label, url):
        row = tk.Frame(pad, bg="#4A4A4A")
        row.pack(fill="x", pady=(0, 2))
        tk.Label(row, text=label, font=("Arial", 11, "bold"),
                 bg="#4A4A4A", fg="white").pack(side="left")
        lk = tk.Label(row, text=url, font=("Arial", 11, "underline"),
                      bg="#4A4A4A", fg="#7fc7ff", cursor="hand2")
        lk.pack(side="left", padx=(6, 0))
        lk.bind("<Button-1>", lambda _e, u=url: webbrowser.open(u))

    link("TS3 Disc:", "https://discord.gg/JFh2HPuJnX")
    link("C2 Disc:",  "https://discord.gg/NefJaKgkMV")

    heading("Tutorial:")
    body("• V1 EXTRACT/REPACK tool for the Xenon 360 format.")
    body("• How to use: Textures are in TBB/TBH/OCT/tstream pairs. "
         "Open character .zip, copy these files into a folder. Tstreams are "
         "in a separate folder called .tszip. Put the exe near where the "
         "tbb/tbh/tstream files are. Start the exe: press the big buttons, "
         "whichever you like. Both buttons ask you for the input folder "
         "first, then the output folder.")
    body("    • For repacking, PNG is prioritized — edit those. The repack "
         "part will create mips during repacking. If you don't care about "
         "DDS and its separate mips (most of you won't) then you can delete "
         "the DDS files and keep PNG only for texture editing. If no PNG is present there is fallback logic to use DDS instead.")

    tk.Button(pad, text="Close", command=win.destroy,
              font=("Arial", 11, "bold"), bg="#008CBA", fg="white",
              activebackground="#007B9A", width=12).pack(pady=(14, 0))

    # centre over main window
    win.update_idletasks()
    rx, ry = root.winfo_rootx(), root.winfo_rooty()
    rw, rh = root.winfo_width(), root.winfo_height()
    ww, wh = win.winfo_width(), win.winfo_height()
    win.geometry(f"+{rx + (rw - ww)//2}+{ry + (rh - wh)//2}")


def pack_textures():
    if repack_all is None:
        messagebox.showerror("Error", "pc2xenon.py tool was not found/imported successfully.")
        return

    # 1) modded textures must be the xenon2pc_out folder
    modded_dir = filedialog.askdirectory(title="Select the 'xenon2pc_out' folder (modded DDS/PNG)")
    if not modded_dir:
        return
    if os.path.basename(os.path.normpath(modded_dir)).lower() != "xenon2pc_out":
        messagebox.showwarning("Wrong folder", "Choose xenon2pc_out folder.")
        return

    # 2) originals must contain at least one .tbb/.thb/.oct
    orig_dir = filedialog.askdirectory(title="Select folder containing ORIGINAL .thb/.tbb/.tstream files")
    if not orig_dir:
        return
    try:
        valid_exts = (".tbb", ".thb", ".oct")
        has_files = any(f.lower().endswith(valid_exts) for f in os.listdir(orig_dir))
    except Exception:
        has_files = False
    if not has_files:
        messagebox.showwarning("No files found", "Choose a folder where there are TBB/TBH files.")
        return

    # 3) output goes next to xenon2pc_out, named pc2xenon_out
    out_dir = os.path.join(os.path.dirname(os.path.normpath(modded_dir)), "pc2xenon_out")
    os.makedirs(out_dir, exist_ok=True)

    status_label = tk.Label(progress_area, text="", font=("Arial", 11, "bold"),
                            bg="#4A4A4A", fg="white")
    status_label.pack(pady=(6, 0))
    progress = ttk.Progressbar(progress_area, length=400, mode='determinate')
    progress.pack(pady=(2, 10))
    root.update()

    def on_progress(item_name, done, total):
        if status_label['text'] != item_name:
            status_label['text'] = item_name
        progress['value'] = (done / total) * 100 if total else 100
        root.update()

    try:
        summary = repack_all(modded_dir, orig_dir, out_dir, progress_callback=on_progress)
        status_label.destroy()
        progress.destroy()

        summary = summary or {}
        warnings = summary.get("warnings", [])

        # nothing re-encodable -> treat as failure, not success
        if summary.get("nothing"):
            messagebox.showwarning(
                "Nothing packed",
                "No packable .thb/.tbb character pairs were found in the "
                "selected original folder.\n\nMake sure you picked the folder "
                "with the ORIGINAL .thb + .tbb (+ .tstream) files.")
            return

        lines = [
            f"Characters packed : {summary.get('characters', 0)}",
            f"Icon sheets packed : {summary.get('ctrlbtns', 0)}",
            f"Textures re-encoded : {summary.get('encoded', 0)}",
            f"Entries unchanged   : {summary.get('skipped', 0)} (no edited source)",
            "",
            f"Files saved to:\n{out_dir}",
        ]
        if warnings:
            shown = warnings[:12]
            extra = len(warnings) - len(shown)
            wtext = "\n".join(f"  • {w}" for w in shown)
            if extra > 0:
                wtext += f"\n  • …and {extra} more"
            messagebox.showwarning(
                "Repacking complete — with warnings",
                "\n".join(lines)
                + "\n\nWarnings (some files were skipped):\n" + wtext)
        else:
            messagebox.showinfo("Done", "Repacking complete!\n\n" + "\n".join(lines))
    except Exception as e:
        status_label.destroy()
        progress.destroy()
        messagebox.showerror("Error", f"An error occurred during packing:\n{e}")


# ---- GUI ----

root = tk.Tk()
root.title("Avalanche Texture Tool (X360) v1")
root.geometry("550x570")
root.configure(bg="#4A4A4A")
root.resizable(False, False)

# Features button, top-right corner
features_btn = tk.Button(root, text="Features", command=show_features,
                         font=("Arial", 10, "bold"), bg="#5f5f5f", fg="white",
                         activebackground="#6f6f6f", bd=0, padx=10, pady=4)
features_btn.place(relx=1.0, x=-10, y=10, anchor="ne")

# logo area
image_frame = tk.Frame(root, bg="#4A4A4A")
image_frame.pack(pady=(20, 0))

img_size      = (100, 100)             # logo + carslogo
profile_size  = (80, 80)              # profile 20% smaller

# row 1: logo + carslogo side by side, row 2: profile centred under them
top_row = tk.Frame(image_frame, bg="#4A4A4A")
top_row.pack()
bottom_row = tk.Frame(image_frame, bg="#4A4A4A")
bottom_row.pack()

# logo (row 1 left)
try:
    logo_path = resource_path("logo.png")
    logo_img = Image.open(logo_path).resize(img_size, Image.LANCZOS)
    logo_photo = ImageTk.PhotoImage(logo_img)
    logo_label = tk.Label(top_row, image=logo_photo, bg="#4A4A4A")
    logo_label.pack(side="left", padx=20)
except Exception as e:
    print("Logo error:", e)

# carslogo (row 1 right)
try:
    carslogo_path = resource_path("carslogo.png")
    carslogo_img = Image.open(carslogo_path).resize(img_size, Image.LANCZOS)
    carslogo_photo = ImageTk.PhotoImage(carslogo_img)
    carslogo_label = tk.Label(top_row, image=carslogo_photo, bg="#4A4A4A")
    carslogo_label.pack(side="left", padx=20)
except Exception as e:
    print("Cars logo error:", e)

# profile (row 2, centred)
try:
    profile_path = resource_path("profile.png")
    profile_img = Image.open(profile_path).resize(profile_size, Image.LANCZOS)
    profile_photo = ImageTk.PhotoImage(profile_img)
    profile_label = tk.Label(bottom_row, image=profile_photo, bg="#4A4A4A")
    profile_label.pack(pady=(8, 0))
except Exception as e:
    print("Profile error:", e)

# divider under the logos
divider = tk.Frame(root, height=2, bg="#5f5f5f")
divider.pack(fill="x", padx=40, pady=(12, 8))

# title
title_label = tk.Label(root, text="Avalanche Texture Tool", 
                       font=("Arial", 24, "bold"), bg="#4A4A4A", fg="white")
title_label.pack(pady=(10, 1))

x360_label = tk.Label(root, text="(X360)", 
                      font=("Arial", 18, "bold"), bg="#4A4A4A", fg="#cccccc")
x360_label.pack(pady=(0, 1))

subtitle = tk.Label(root, text="by Darkcranio", 
                    font=("Arial", 13), bg="#4A4A4A", fg="#bbbbbb")
subtitle.pack(pady=(0, 4))

# buttons
extract_btn = tk.Button(root, text="EXTRACT  .thb/.tbb → DDS/PNG", 
                        command=extract_textures, 
                        font=("Arial", 13, "bold"), height=2, width=48,
                        bg="#4CAF50", fg="white", activebackground="#45a049")
extract_btn.pack(pady=(4, 6))

pack_btn = tk.Button(root, text="PACK  DDS/PNG → .thb/.tbb", 
                     command=pack_textures, 
                     font=("Arial", 13, "bold"), height=2, width=48,
                     bg="#008CBA", fg="white", activebackground="#007B9A")
pack_btn.pack(pady=(0, 6))

# PNG-only: skip writing DDS (and its mip build) to save time/disk.
# Repack still works because pc2xenon falls back to PNG when no DDS exists.
png_only_var = tk.BooleanVar(value=False)
png_only_chk = tk.Checkbutton(
    root, text="PNG only (skip DDS — faster extract)",
    variable=png_only_var, onvalue=True, offvalue=False,
    font=("Arial", 11, "bold"), bg="#4A4A4A", fg="white",
    activebackground="#4A4A4A", activeforeground="white",
    selectcolor="#4A4A4A", bd=0, highlightthickness=0)
png_only_chk.pack(pady=(0, 6))

# progress bar + status text live here
progress_area = tk.Frame(root, bg="#4A4A4A")
progress_area.pack(side="top", fill="x", pady=(2, 0))

root.mainloop()