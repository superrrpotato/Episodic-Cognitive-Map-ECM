"""Combine the independent notebook exports into one source CSV per figure.

Run all notebooks first. Only the Python standard library is needed here.
"""

import argparse
import csv
import fnmatch
import hashlib
import io
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
FIGURES = {
    "2": "ABCD", "3": "ABC", "4": "BCEFGHJK", "5": "CDEF", "6": "ABCD",
    "S1": "ABCD", "S2": "AB", "S3": "AB", "S4": "ABCD", "S5": "ABCDEFGH",
    "S6": "AB", "S7": "ABC", "S8": "", "S9": "ABCDEF",
}
ID_FIELDS = ["panel_id", "table_id", "source_row", "source_file"]
NOTES = """# Source data for the Episodic Cognitive Map experiments

Each CSV contains one figure. Filter panel_id to select a panel and table_id
to select a table. For example, Fig4G contains the episodes and Fig4G_decisions
contains the action votes. The identifiers in this guide match panel_index.csv.
A–H in S5 denote the eight graph examples in reading order. S8 is unlettered.
Schematic artwork and hand-drawn examples are outside this dataset.

The combined file uses the union of the original column names. A blank can
mean that a field does not apply to a table or was empty in the source.
It never implies zero. Numeric strings retain the precision of the original CSV.
source_row is the one-based data record in source_file, excluding the header.
Paths starting with outputs/ are relative to the panels directory. Paths with
resources.zip! identify members of the input archive in that directory. The
table map below lists the primary input or generating module for each panel.

## Interpreting the measurements

- Fig. 2 uses 16 transitions in C and varies the number of transitions in D.
  The graded Gaussian width equals one quarter of that length. Each setting
  has ten repeats. The Dijkstra mean is unshifted. Shading uses population SD.
- Fig. 3 includes graph-level records for the plotted comparisons. Divide
  total_cost by 1,000 tests per graph. For B, ECM keeps its pool at capacity.
  The Dijkstra reference is calculated from total_distance divided by n_tests.
  The complete records, including controls, are in recursive/data/per_graph.csv.
- Fig. 4 includes node positions, feature matrices and decisions where applicable.
  Fig. 5D contains the per-visit risk probabilities used by the simulation.
  In E and F, all paths are shown in the data, with frequencies relative to all trials.
- Fig. 5C, 6A–B and S2–S3 include checkpoint observations. Repeated summary
  fields are shared statistics, not additional independent observations.
  Checkpoint units differ between algorithms. MAC equivalents and FLOPs are
  analytical counts. Fig. 6C–D include per-environment measurements in addition
  to summary curves. Multiply mean_path_accident by 100 for percentage points.
- S1C–D report unassisted success within 64 transitions and conditional lengths
  on the same solved pairs. In C, x is walks per node. In D it counts states.
  Summary statistics weight the ten graphs equally and use sample SD.
- S4 uses lattice coordinates. S5 records counts of ordered pairs by path length.
  The full arrays for all six bounds are in topology/data/FigS5[A-H].npz.
  S6 measures graph-level percentages. S7C identifies displayed trials.
- S8 reports the first qualifying checkpoint for the square-root length rule.
  Missing times represent graphs that did not qualify. Means and 95% bootstrap
  intervals are conditional on qualification. The full curves are in scaling/data/.
- S9 contains the plotted summary, the graph means, and the five draws per graph.
  Each separate row type has its own table_id. Aggregate draws within graph first.

See panels/METHODS.md for definitions, units, seeds and simulation instructions.

## Input and table map

"""


def panel_names(fig):
    return ["Fig" + fig + letter for letter in (FIGURES[fig] or [""])]


def read_table(raw, name):
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    header = next(reader, [])
    if (not header or len(set(header)) != len(header) or
            set(header).intersection(ID_FIELDS) or not all(header)):
        raise ValueError(f"{name}: invalid column names")
    records = []
    for i, row in enumerate(reader, 1):
        if len(row) != len(header) or not any(row):
            raise ValueError(f"{name}: invalid data record {i}")
        records.append(dict(zip(header, row)))
    if not records:
        raise ValueError(f"{name}: empty table")
    return records


def extra_tables(panel, primary):
    """Select the supporting replicates for panels whose plots use aggregates."""
    if panel in ("Fig3B", "Fig3C"):
        def plotted(row):
            if row["condition"] != "RSI":
                return False
            if panel == "Fig3B":
                return row["capacity"] == "100000"
            return row["episodes"] in (row["capacity"], "1000000")
        yield "trials", "recursive/data/per_graph.csv", plotted
        yield "shortest", "recursive/data/shortest_paths.csv", None
    if panel in ("Fig6C", "Fig6D"):
        yield "replicates", primary, None
    if panel == "FigS8":
        yield "graphs", "scaling/data/per_graph.csv", lambda r: r["rule"] == "Square root"
    if panel.startswith("FigS9"):
        letter = "ABCDEF".index(panel[-1])
        blocked = str([0, 5, 10][letter // 2])
        method = ["ECM", "SF-GPI"][letter % 2]

        def selected(row):
            return row["blocked"] == blocked and row["method"] == method
        yield "graphs", "blocking/data/per_graph.csv", selected
        yield "draws", "blocking/data/draws.csv", selected


def export_suffixes(panel):
    yield ""
    if panel.startswith("Fig4"):
        yield "_features"
        yield "_nodes"
        if panel[-1] in "GHJK":
            yield "_decisions"
    if panel in ("FigS1C", "FigS1D"):
        yield "_summary"


def combined_figure(fig, index, outputs, archive):
    records, guide = [], [f"### Figure {fig}", ""]
    headers = dict.fromkeys(ID_FIELDS)

    def append(panel_id, table, filename, data, select=None):
        count = 0
        for i, row in enumerate(read_table(data, filename), 1):
            if select is not None and not select(row):
                continue
            headers.update(dict.fromkeys(row))
            records.append(dict(panel_id=panel_id, table_id=table,
                                source_row=i, source_file=filename, **row))
            count += 1
        if not count:
            raise ValueError(f"{table}: no matching records")
        guide.append(f"  - {table} ({count:,} rows) from {filename}")

    for panel in panel_names(fig):
        info = index[panel]
        primary = info["primary_input"]
        if primary.endswith(".py"):
            source = primary
        else:
            primary = info["group"] + "/data/" + primary
            if not fnmatch.filter(archive.namelist(), primary):
                raise ValueError(f"{panel}: missing archive input {primary}")
            source = "resources.zip!" + primary
        guide.append(f"- {panel} · {info['title']} · {source}")
        for suffix in export_suffixes(panel):
            table = panel + suffix
            source_path = Path(panel) / (table + ".csv")
            path = outputs / source_path
            if not path.is_file():
                raise FileNotFoundError(f"Run {panel}.ipynb to generate {path}")
            append(panel, table, "outputs/" + source_path.as_posix(), path.read_bytes())
        for label, member, selector in extra_tables(panel, primary):
            append(panel, panel + "_" + label, "resources.zip!" + member,
                   archive.read(member), selector)
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(headers), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    return stream.getvalue().encode("utf-8"), len(records), "\n".join(guide)


def build(index_path, outputs, resources, destination):
    entries = read_table(index_path.read_bytes(), str(index_path))
    index = {r["panel"]: r for r in entries}
    expected = {p for f in FIGURES for p in panel_names(f)}
    if set(index) != expected or len(entries) != len(expected):
        raise ValueError("Expected one entry per experimental panel. Check panel_index.csv.")
    checksum = resources.with_suffix(".sha256")
    if checksum.is_file() and hashlib.sha256(resources.read_bytes()).hexdigest() != checksum.read_text().split()[0]:
        raise ValueError(f"Input archive does not match {checksum}")
    files = {}
    guide = []
    with ZipFile(resources) as archive:
        for fig in FIGURES:
            content, count, detail = combined_figure(fig, index, outputs, archive)
            files[f"Figure_{fig}.csv"] = content
            guide.append(detail)
            print(f"Figure {fig}: {count:,} rows")
    files["README.md"] = (NOTES + "\n\n".join(guide) + "\n").encode("utf-8")
    destination.parent.mkdir(exist_ok=True, parents=True)
    with ZipFile(destination, "w") as archive:
        for name, content in files.items():
            entry = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, content, compress_type=ZIP_DEFLATED)
    print(f"{len(index)} panels in {len(FIGURES)} figure tables. Created {destination}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=HERE / "panel_index.csv")
    parser.add_argument("--outputs", type=Path, help="Defaults to outputs beside the index")
    parser.add_argument("--resources", type=Path, help="Defaults to resources.zip beside the index")
    parser.add_argument("--out", "--output", type=Path, default=HERE.parent / "Source_Data.zip")
    args = parser.parse_args()
    base = args.index.parent
    build(args.index, args.outputs or base / "outputs", args.resources or base / "resources.zip", args.out)


if __name__ == "__main__":
    main()
