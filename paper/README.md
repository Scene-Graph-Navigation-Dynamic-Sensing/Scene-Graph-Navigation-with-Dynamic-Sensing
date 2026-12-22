# Draft paper 1: recognition-free change hypotheses (RA-L)

`main.tex` (IEEEtran, journal mode), `references.bib`, `figures/` (made by `make_figures.py` from `data/`).

Build:

```bash
python3 make_figures.py
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

`data/` holds copies of the server runs used by the figures (layout 0 of the Isaac Sim H3 trials, the room_0
seen-floor map, the H4 growth fit). Orange boxes and [TBD] in the PDF mark the open work:

| Where | Missing |
|---|---|
| Abstract, intro, Table II, Fig. 3 | H3 search results (10-12 layouts, McNemar, path ratio) |
| Setup, Table II | Baseline B3 (detection-only belief search) and the oracle |
| Change detection | Held-out Infinigen episodes with the v6 settings fixed |
| Depth budget | False changes on real recordings of an unchanged room, with pose refinement (the ZED 2i error itself is measured) |
| Prompt size | Held-out query split and a second LLM |
| Ablations | Without vanished / appeared; ranking only vs prompt; seen-empty test off |
| Qualitative, Fig. 6 | Real Go2 trial |
| Related work | Read DAAAM, STILL, HSGNav method sections; 2027 work |
| Method | Optional: describing appeared regions with P. Nipun's describer (co-authorship) |
| References | Entries with "TODO verify" in `references.bib` |
| Front matter | Authors, affiliations, acknowledgment |
