"""Refresh the vector PDF exports used by LaTeX after editing the SVGs."""
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]
STEMS = ("fig1_framework", "fig2_audit")

def main():
    inkscape = shutil.which("inkscape")
    if not inkscape:
        try:
            import cairosvg
        except (ImportError, OSError) as exc:
            raise SystemExit(
                "Install Inkscape, or install CairoSVG and its Cairo system library. "
                "No conversion is needed to compile the unchanged poster."
            ) from exc
    output = ROOT / "svg-inkscape"
    output.mkdir(exist_ok=True)
    for stem in STEMS:
        source = ROOT / "figures" / f"{stem}.svg"
        target = output / f"{stem}_svg-raw.pdf"
        if inkscape:
            subprocess.run([
                inkscape, str(source), "--export-type=pdf",
                f"--export-filename={target}", "--export-text-to-path",
            ], check=True)
        else:
            cairosvg.svg2pdf(url=str(source), write_to=str(target))
        print(f"Exported {target.relative_to(ROOT)}")

if __name__ == "__main__":
    main()
