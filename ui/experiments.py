"""Side-by-side comparison of stored experiments, independent of the active run."""
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from rendering.experiments import compare, export_comparison
from rendering.export import OUTPUT_DIR
from .theme import COLORS


def compare_saved(parent):
    options = dict(parent=parent, initialdir=OUTPUT_DIR, filetypes=[("Run summary", "*.json")])
    a = filedialog.askopenfilename(title="Choose the baseline run", **options)
    if not a:
        return
    
    b = filedialog.askopenfilename(title="Choose the second run", **options)
    if not b:
        return
    
    try:
        report = compare(a, b)
    except (OSError, ValueError, OverflowError, RecursionError, TypeError) as exc:
        messagebox.showerror("Cannot compare runs", str(exc), parent=parent)
        return
    
    win = tk.Toplevel(parent)
    win.title("AeroFlux · Compare results")
    win.geometry("850x650")
    win.minsize(720, 510)
    win.transient(parent)

    body = ttk.Frame(win, padding=18)
    body.pack(fill="both", expand=True)

    def save():
        path = filedialog.asksaveasfilename(parent=win, title="Export comparison", defaultextension=".csv", filetypes=[("CSV table", "*.csv"), ("Full comparison", "*.json")])
        if path:
            try:
                export_comparison(report, path)
            except (OSError, ValueError) as exc:
                messagebox.showerror("Cannot export comparison", str(exc), parent=win)

    ttk.Button(body, text="Export comparison…", command=save).pack(side="bottom", anchor="e", pady=(10, 0))
    for label, key in (("A", "baseline"), ("B", "selected")):
        snap = report[key]
        settings = snap["settings"]
        grid = " × ".join(str(snap["summary"].get(f"grid_n{d}", "—")) for d in "xyz")
        mode = "Viscous" if settings.get("viscous") else "Potential"
        ttk.Label(body, text=f"{label}    {snap['name']}   ·   {snap['model']}   ·   {mode}   ·   {grid}", style="Title.TLabel", wraplength=760).pack(anchor="w", pady=3)
    
    changes = []
    before, after = (report[key]["settings"] for key in ("baseline", "selected"))
   
    for key in sorted(before.keys() | after.keys()):
        if before.get(key) != after.get(key):
            changes.append(f"{key.replace('_', ' ')} {before.get(key, '—')} → {after.get(key, '—')}")
    
    ttk.Label(body, text="   ·   ".join(changes) or "Same input settings", wraplength=760, style="Muted.TLabel").pack(anchor="w", pady=6)
    ttk.Label(body, text="Δ = B − A     ·     % uses |A|     ·     — near zero     ·     Unvalidated loads", style="Muted.TLabel").pack(anchor="w", pady=(0, 6))
    
    box = tk.Text(body, height=4, bg=COLORS["card"], fg=COLORS["warn"], wrap="word", padx=8, pady=6, bd=0)
    box.pack(side="bottom", fill="x", pady=(10, 0))
    box.insert("1.0", "\n".join(report["warnings"]) or "No input compatibility warnings. Review the original run advice.")
    box.configure(state="disabled")
    
    table = ttk.Treeview(body, columns=("metric", "baseline", "selected", "delta", "percent"), show="headings", height=len(report["metrics"]))
    
    for key, title in zip(table["columns"], ("Metric", "A", "B", "Δ", "%")):
        table.heading(key, text=title)
        table.column(key, width=200 if key == "metric" else 128, anchor="w" if key == "metric" else "e")
    
    for row in report["metrics"]:
        table.insert("", "end", values=(row["metric"], f"{row['baseline']:.6g}", f"{row['selected']:.6g}",f"{row['delta']:+.5g}", "—" if row["percent"] is None else f"{row['percent']:+.2f}%"))
    
    scroll = ttk.Scrollbar(body, orient="vertical", command=table.yview)
    scroll.pack(side="right", fill="y")
    table.configure(yscrollcommand=scroll.set)
    table.pack(fill="both", expand=True)
