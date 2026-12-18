set -eu
cd "$(dirname "$0")"
for round in 1 2 3; do
 for doc in supplementary main; do
  pdflatex -interaction=nonstopmode -halt-on-error "$doc.tex" > "$doc.build" || { tail -20 "$doc.build"; exit 1; }
 done
done
