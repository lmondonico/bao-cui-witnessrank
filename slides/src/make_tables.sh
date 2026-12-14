# Render every slides/tables/*.tex to a transparent 600 dpi PNG and an SVG; the PDF is only an intermediate.
set -euo pipefail
cd "$(dirname "$0")/../tables"
for tex in *.tex; do
  stem="${tex%.tex}"
  tectonic --chatter minimal -o . "$tex"
  pdftocairo -png -r 600 -transp -singlefile "$stem.pdf" "$stem"
  pdftocairo -svg "$stem.pdf" "$stem.svg"
  rm "$stem.pdf"
done
