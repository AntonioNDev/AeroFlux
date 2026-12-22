import sys
from formulas.prescribed_solver import PrescribedCpSolver

def main() -> None:
    if sys.platform == "win32":
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass

    from ui.app import App

    App(solver=PrescribedCpSolver()).mainloop()

if __name__ == "__main__":
    main()
