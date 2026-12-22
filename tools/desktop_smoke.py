"""Run the native Tk workflow on a desktop or under xvfb-run. No user input."""
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from formulas.drs import DRS_FILE
from formulas.prescribed_solver import PrescribedCpSolver
from rendering.export import write_run
from rendering.experiments import compare
from rendering.scene_settings import FIELDS
from ui.app import App

def main():
    errors = []
    app = App(PrescribedCpSolver())
    app.report_callback_exception = lambda _kind, exc, _trace: errors.append(str(exc))

    def settle():
        end = time.monotonic() + 120
        while app._active and time.monotonic() < end and not errors:
            app.update()
            time.sleep(0.01)
        app.update()
        if errors or app._active:
            raise RuntimeError(errors or f"Timed out waiting for {list(app._active)}")

    def save(result, **kwargs):
        return write_run(result, root, **kwargs)

    try:
        with TemporaryDirectory() as root, patch("ui.app.write_run", save), \
                patch("ui.app.messagebox.showerror", side_effect=lambda title, text: errors.append(text)), \
                patch("ui.app.messagebox.askyesno", return_value=True):
            
            app._load(DRS_FILE)
            settle()
            app.preset.set("DRS test")
            app._apply_preset()
            app.compare_btn.invoke()
            app.start_btn.invoke()
            app.start_btn.invoke()
            settle()

            if app.result is not None or list(Path(root).iterdir()):
                raise RuntimeError("Cancelled job published a result.")
            
            app.start_btn.invoke()
            settle()
            if not app._can_export() or app.result.closed_result is None:
                raise RuntimeError("Missing current DRS comparison.")
            
            for field in FIELDS:
                app.scene.set_field(field)
                app.scene.view("side")
                app.scene.fit("flow")
                app.update()
                app.scene.snapshot(Path(root) / f"{field}.png")

            compare(app.out_folder / "closed.json", app.out_folder / "summary.json")

            app.lock_btn.invoke()
            if app._can_export():
                raise RuntimeError("Changed settings left the result current.")
            
            app.restart()
            app.start()
            if "run" not in app._active:
                raise RuntimeError("Failed to start a new run after restart.")
            
            # Close while workers still own simulation tasks.
            app._close()
            if errors:
                raise RuntimeError(errors)
            
    finally:
        if not app._closing:
            app._close()
            
    print("Desktop load, cancellation, paired solve, fields, export, reset and shutdown passed.")


if __name__ == "__main__":
    main()
